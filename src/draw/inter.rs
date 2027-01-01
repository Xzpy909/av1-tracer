//! Predicting blocks from other frames, or from an earlier part of the same frame.

use super::blocks::Painter;
use super::Drawing;
use crate::block::{mode, BlockInfo, BlockSize, TxSize};
use crate::header::INTRA_FRAME;
use crate::predict::blend::{self, Mask};
use crate::predict::copy::CopySource;
use crate::predict::inter::{
    predict, Buffers, Limit, Motion, Rounding, Source, ToAverage, ToPrediction, ToSamples, MAX_SIZE,
};
use crate::predict::intra::IntraMode;
use crate::predict::warp::Warp;
use crate::sample::Sample;
use crate::tile::{Compound, MotionMode, PlannedBlock, WarpSamples};

/// Space for predictions that will be combined.
pub(super) struct Predictions<T> {
    buffers: Buffers<T>,
    /// Two predictions with more precision than samples.
    parts: [Vec<i16>; 2],
    /// A prediction that is mixed with what is already in the frame.
    other: Vec<T>,
    mask: Box<Mask>,
}

impl<T: Sample> Default for Predictions<T> {
    fn default() -> Self {
        const AREA: usize = MAX_SIZE * MAX_SIZE;
        Predictions {
            buffers: Buffers::default(),
            parts: [vec![0; AREA], vec![0; AREA]],
            other: vec![T::default(); AREA],
            mask: Box::new([0; AREA]),
        }
    }
}

/// The planes of the reference frames, by the number of the frame.
pub(super) type Sources<'a, T> = [Option<[Source<'a, T>; 3]>; 8];

/// A rectangle of samples in one plane.
#[derive(Clone, Copy)]
struct Area {
    plane: usize,
    row: usize,
    column: usize,
    width: usize,
    height: usize,
}

impl<T: Sample> Drawing<T> {
    /// How many rows of an area lie inside of the frame.
    fn visible_rows(&self, area: Area) -> usize {
        let end = (self.header.size.mi_rows * 4) >> self.shifts(area.plane).1;
        area.height.min(end - area.row)
    }
}

impl<T: Sample> Painter<'_, T> {
    /// Loads the samples early that a block needs from other frames.
    pub fn load_early(&mut self, block: &PlannedBlock) {
        let info = &block.info;
        let predictions = info.references.into_iter().zip(info.mv);
        for (reference, mv) in predictions.take(1 + usize::from(info.is_compound())) {
            let reference = reference.max(0) as usize;
            let Some(sources) = &mut self.sources[reference] else { continue };
            let count = if block.has_chroma { 3 } else { 1 };
            for (plane, source) in sources[..count].iter_mut().enumerate() {
                let (shift_x, shift_y) = self.drawing.shifts(plane);
                let size = if plane > 0 { block.uv_size } else { info.size };
                let area = Area {
                    plane,
                    row: (block.row >> shift_y) * 4,
                    column: (block.column >> shift_x) * 4,
                    width: size.width(),
                    height: size.height(),
                };
                source.load_early(&Motion {
                    row: area.row,
                    column: area.column,
                    width: area.width,
                    height: area.height,
                    rows: self.drawing.visible_rows(area),
                    mv,
                    shift_x,
                    shift_y,
                    scale: self.drawing.scales[reference],
                    filters: info.filters(),
                });
            }
        }
    }

    /// Predicts all planes of a block. If it is warped, this takes the next samples.
    pub fn predict_inter<'s>(
        &mut self,
        block: &PlannedBlock,
        warp_samples: &mut impl Iterator<Item = &'s WarpSamples>,
    ) {
        let size = block.info.size;
        let warp = match block.motion_mode {
            MotionMode::Warped => {
                let center = (
                    block.row * 4 + size.height() / 2 - 1,
                    block.column * 4 + size.width() / 2 - 1,
                );
                let samples = warp_samples.next().map_or(&[][..], WarpSamples::as_slice);
                Warp::estimate(center, block.info.mv[0], samples)
            }
            _ => None,
        };
        for plane in 0..if block.has_chroma { 3 } else { 1 } {
            let (shift_x, shift_y) = self.drawing.shifts(plane);
            let plane_size = if plane > 0 { block.uv_size } else { size };
            let area = Area {
                plane,
                row: (block.row >> shift_y) * 4,
                column: (block.column >> shift_x) * 4,
                width: plane_size.width(),
                height: plane_size.height(),
            };
            if block.use_intrabc {
                self.copy_block(block, area);
                continue;
            }
            if let Some(inter_intra) = block.inter_intra {
                let position = (area.row / 4, area.column / 4);
                let size = TxSize::from_log2(plane_size.width_log2(), plane_size.height_log2());
                let mode = IntraMode { mode: inter_intra.mode, ..IntraMode::default() };
                self.predict_intra(block, plane, position, size, mode);
            }
            let own_width = size.width() >> shift_x;
            let own_height = size.height() >> shift_y;
            let is_shared = own_width < area.width || own_height < area.height;
            if is_shared && self.are_all_inter(block, area) {
                // Each part of the color planes is predicted like the luma block at its place.
                let first_row = (block.row >> shift_y) << shift_y;
                let first_column = (block.column >> shift_x) << shift_x;
                for (r, y) in (0..area.height).step_by(own_height).enumerate() {
                    for (c, x) in (0..area.width).step_by(own_width).enumerate() {
                        let source = self.drawing.blocks[(first_row + r, first_column + c)];
                        let part = Area {
                            row: area.row + y,
                            column: area.column + x,
                            width: own_width,
                            height: own_height,
                            ..area
                        };
                        self.predict_area(block, &source, part, None);
                    }
                }
            } else {
                self.predict_area(block, &block.info, area, warp.as_ref());
            }
            if block.motion_mode == MotionMode::Overlapped {
                self.mix_with_neighbors(block, plane_size, area);
            }
        }
    }

    /// Whether all blocks that share an area of a color plane are predicted from other frames.
    fn are_all_inter(&self, block: &PlannedBlock, area: Area) -> bool {
        let (shift_x, shift_y) = self.drawing.shifts(area.plane);
        let row = (block.row >> shift_y) << shift_y;
        let column = (block.column >> shift_x) << shift_x;
        (row..row + ((area.height / 4) << shift_y)).all(|row| {
            let columns = column..column + ((area.width / 4) << shift_x);
            columns
                .into_iter()
                .all(|column| self.block_at(Some(row), Some(column)).is_some_and(|b| !b.is_intra()))
        })
    }

    /// Predicts an area with the reference frames and vectors of `source`, which usually is the
    /// block itself.
    fn predict_area(
        &mut self,
        block: &PlannedBlock,
        source: &BlockInfo,
        area: Area,
        warp: Option<&Warp>,
    ) {
        let bit_depth = self.drawing.sequence.info.bit_depth;
        let shifts = self.drawing.shifts(area.plane);
        let size = (area.width, area.height);
        let predictions = &mut self.predictions;
        let grid = &mut self.planes[area.plane];
        let stride = grid.stride();
        let output = grid.tail_mut(area.row, area.column);
        let mut predictor = Predictor {
            drawing: self.drawing,
            sources: &mut self.sources,
            buffers: &mut predictions.buffers,
            block,
            source,
            area,
            shifts,
            warp,
        };

        if !source.is_compound() {
            let rounding = ToSamples::new(bit_depth);
            let Some(inter_intra) = block.inter_intra else {
                predictor.predict(0, rounding, output, stride);
                return;
            };
            let other = &mut predictions.other;
            predictor.predict(0, rounding, other, area.width);
            match inter_intra.wedge {
                Some(index) => {
                    if area.plane == 0 {
                        blend::wedge_mask(&mut predictions.mask, block.info.size, index, false);
                    }
                    let mask = &predictions.mask;
                    let other = &other[..area.width * area.height];
                    blend::mix_intra_with_mask(other, mask, shifts, output, stride, area.width);
                }
                None => {
                    let other = &other[..area.width * area.height];
                    blend::mix_intra(other, inter_intra.mode, output, stride, size);
                }
            }
            return;
        }

        let [first, second] = &mut predictions.parts;
        predictor.predict(0, ToPrediction, first, area.width);
        if matches!(block.compound, Compound::Average) && predictor.warp(1).is_none() {
            let rounding = ToAverage::new(first, area.width, bit_depth);
            predictor.predict_block(1, rounding, output, stride);
            return;
        }
        predictor.predict(1, ToPrediction, second, area.width);
        let parts = [first, second].map(|part| &part[..area.width * area.height]);
        let mask = &mut predictions.mask;
        match block.compound {
            Compound::Average => {
                blend::mix(parts, [8, 8], bit_depth, output, stride, area.width);
                return;
            }
            Compound::Distance => {
                let weights = self.drawing.distance_weights(source.references);
                blend::mix(parts, weights, bit_depth, output, stride, area.width);
                return;
            }
            // The masks are made for luma, and used again for the color planes.
            Compound::Wedge { index, sign } if area.plane == 0 => {
                blend::wedge_mask(mask, block.info.size, index, sign);
            }
            Compound::Difference { inverse } if area.plane == 0 => {
                blend::difference_mask(mask, parts, size, bit_depth, inverse);
            }
            _ => {}
        }
        blend::mix_with_mask(parts, mask, shifts, bit_depth, output, stride, area.width);
    }

    /// Mixes the edges of a block with predictions that use the vectors of its neighbors.
    fn mix_with_neighbors(&mut self, block: &PlannedBlock, plane_size: BlockSize, area: Area) {
        let size = block.info.size;
        let frame_size = &self.drawing.header.size;
        let (shift_x, shift_y) = self.drawing.shifts(area.plane);
        if self.block_at(block.row.checked_sub(1), Some(block.column)).is_some()
            && plane_size >= BlockSize::B8x8
        {
            let limit = (size.width_log2() - 2).min(4);
            let end = (block.column + size.width4()).min(frame_size.mi_cols);
            let mut column = block.column;
            let mut count = 0;
            while count < limit && column < end {
                let other = self.drawing.blocks[(block.row - 1, column | 1)];
                let step = other.size.width4().clamp(2, 16);
                if !other.is_intra() {
                    count += 1;
                    let part = Area {
                        column: (column * 4) >> shift_x,
                        width: area.width.min((step * 4) >> shift_x),
                        height: (area.height / 2).min(32 >> shift_y),
                        ..area
                    };
                    self.mix_with_neighbor(block, &other, part, true);
                }
                column += step;
            }
        }
        if self.block_at(Some(block.row), block.column.checked_sub(1)).is_some() {
            let limit = (size.height_log2() - 2).min(4);
            let end = (block.row + size.height4()).min(frame_size.mi_rows);
            let mut row = block.row;
            let mut count = 0;
            while count < limit && row < end {
                let other = self.drawing.blocks[(row | 1, block.column - 1)];
                let step = other.size.height4().clamp(2, 16);
                if !other.is_intra() {
                    count += 1;
                    let part = Area {
                        row: (row * 4) >> shift_y,
                        width: (area.width / 2).min(32 >> shift_x),
                        height: area.height.min((step * 4) >> shift_y),
                        ..area
                    };
                    self.mix_with_neighbor(block, &other, part, false);
                }
                row += step;
            }
        }
    }

    fn mix_with_neighbor(
        &mut self,
        block: &PlannedBlock,
        other: &BlockInfo,
        area: Area,
        is_above: bool,
    ) {
        let shifts = self.drawing.shifts(area.plane);
        let predictions = &mut self.predictions;
        let mut predictor = Predictor {
            drawing: self.drawing,
            sources: &mut self.sources,
            buffers: &mut predictions.buffers,
            block,
            source: other,
            area,
            shifts,
            warp: None,
        };
        let rounding = ToSamples::new(self.drawing.sequence.info.bit_depth);
        let samples = &mut predictions.other;
        predictor.predict_block(0, rounding, samples, area.width);
        let samples = &samples[..area.width * area.height];
        let grid = &mut self.planes[area.plane];
        let stride = grid.stride();
        let output = grid.tail_mut(area.row, area.column);
        let size = (area.width, area.height);
        if is_above {
            blend::mix_from_above(samples, output, stride, size);
        } else {
            blend::mix_from_left(samples, output, stride, size);
        }
    }

    /// Copies a block from an earlier part of the frame.
    fn copy_block(&mut self, block: &PlannedBlock, area: Area) {
        let shifts = self.drawing.shifts(area.plane);
        let (place, size) = ((area.row, area.column), (area.width, area.height));
        let source = CopySource::new(place, size, block.info.mv[0], shifts);
        let first_line = self.drawing.first_line(self.index, shifts.1);
        let picture = &self.drawing.picture;
        let grid = &mut self.planes[area.plane];
        let copy = &mut self.predictions.other;
        copy.resize(MAX_SIZE * MAX_SIZE + 2 * MAX_SIZE + 1, T::default());
        for (row, copy) in source.rows().zip(copy.chunks_exact_mut(source.columns().len())) {
            let band = picture.band_of(row, shifts.1);
            let samples = match row >= first_line {
                true => grid.view(),
                false => picture.bands(area.plane, band, band),
            };
            copy.copy_from_slice(samples.row(row, source.columns()));
        }
        let stride = grid.stride();
        source.draw(copy, grid.tail_mut(area.row, area.column), stride);
    }
}

/// Predicts an area from one of the reference frames of a block.
struct Predictor<'a, 'b, T> {
    drawing: &'a Drawing<T>,
    sources: &'b mut Sources<'a, T>,
    buffers: &'b mut Buffers<T>,
    block: &'b PlannedBlock,
    /// The block whose vectors are used.
    source: &'b BlockInfo,
    area: Area,
    shifts: (usize, usize),
    warp: Option<&'b Warp>,
}

impl<'a: 'b, 'b, T: Sample> Predictor<'a, 'b, T> {
    /// The number of a reference frame.
    fn reference(&self, list: usize) -> usize {
        self.source.references[list].max(0) as usize
    }

    /// How the area is warped.
    fn warp(&self, list: usize) -> Option<&'b Warp> {
        let drawing = self.drawing;
        if self.area.width < 8 || self.area.height < 8 || drawing.header.integer_mv {
            return None;
        }
        let is_global = matches!(self.block.info.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV);
        let reference = self.reference(list);
        self.warp.or_else(|| match is_global && !drawing.scales[reference].is_scaled() {
            true => drawing.global_warps[reference].as_ref(),
            false => None,
        })
    }

    /// Predicts the area, and warps it if necessary.
    fn predict<R: Limit>(
        &mut self,
        list: usize,
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
    ) {
        let Some(warp) = self.warp(list) else {
            self.predict_block(list, rounding, output, stride);
            return;
        };
        let (reference, area) = (self.reference(list), self.area);
        let Some(sources) = &mut self.sources[reference] else { return };
        warp.predict::<T, R>(
            &mut sources[area.plane],
            (area.row, area.column),
            (area.width, area.height),
            self.shifts,
            self.drawing.sequence.info.bit_depth,
            rounding,
            output,
            stride,
        );
    }

    /// Predicts the area with a motion vector.
    fn predict_block<R: Rounding>(
        &mut self,
        list: usize,
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
    ) {
        let (reference, area) = (self.reference(list), self.area);
        let Some(sources) = &mut self.sources[reference] else { return };
        let motion = Motion {
            row: area.row,
            column: area.column,
            width: area.width,
            height: area.height,
            rows: self.drawing.visible_rows(area),
            mv: self.source.mv[list],
            shift_x: self.shifts.0,
            shift_y: self.shifts.1,
            scale: self.drawing.scales[reference],
            filters: self.source.filters(),
        };
        let bit_depth = self.drawing.sequence.info.bit_depth;
        let source = &mut sources[area.plane];
        predict(source, &motion, bit_depth, self.buffers, rounding, output, stride);
    }
}

impl<T> Drawing<T> {
    /// Weights for two predictions, depending on how far away their frames are. The sum is 16.
    fn distance_weights(&self, references: [i8; 2]) -> [i32; 2] {
        const WEIGHTS: [[i32; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
        const LIMITS: [[i32; 2]; 3] = [[2, 3], [2, 5], [2, 7]];
        let sequence = &self.sequence;
        let [second, first] = references.map(|reference| {
            let hint = self.header.order_hints[reference.max(INTRA_FRAME) as usize];
            sequence.relative_distance(hint, self.header.order_hint).abs().min(31)
        });
        let order = usize::from(first <= second);
        let index = if first == 0 || second == 0 {
            3
        } else {
            let is_enough = |limits: &[i32; 2]| {
                let (a, b) = (first * limits[order], second * limits[1 - order]);
                if order == 1 {
                    a > b
                } else {
                    a < b
                }
            };
            LIMITS.iter().position(is_enough).unwrap_or(3)
        };
        [WEIGHTS[index][order], WEIGHTS[index][1 - order]]
    }
}
