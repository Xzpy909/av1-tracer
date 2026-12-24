//! Predicting blocks from other frames, or from an earlier part of the same frame.

use super::inter_modes::{Compound, MotionMode};
use super::residual::IntraMode;
use super::{Block, Tile};
use crate::block::{mode, BlockInfo, BlockSize, TxSize};
use crate::frame::Reference;
use crate::header::{SequenceHeader, INTRA_FRAME};
use crate::predict::blend::{self, Mask};
use crate::predict::inter::{
    predict, Buffers, Motion, Rounding, Source, ToPrediction, ToSamples, MAX_SIZE,
};
use crate::predict::warp::Warp;

/// Space for predictions that will be combined.
pub(super) struct Predictions {
    buffers: Buffers,
    /// Two predictions with more precision than samples.
    parts: [Vec<i16>; 2],
    /// A prediction that is mixed with what is already in the frame.
    other: Vec<u16>,
    mask: Box<Mask>,
}

impl Default for Predictions {
    fn default() -> Self {
        const AREA: usize = MAX_SIZE * MAX_SIZE;
        Predictions {
            buffers: Buffers::default(),
            parts: [vec![0; AREA], vec![0; AREA]],
            other: vec![0; AREA],
            mask: Box::new([0; AREA]),
        }
    }
}

/// A rectangle of samples in one plane.
#[derive(Clone, Copy)]
struct Area {
    plane: usize,
    row: usize,
    column: usize,
    width: usize,
    height: usize,
}

impl<'a> Tile<'a> {
    /// Predicts all planes of a block.
    pub(super) fn predict_inter(&mut self, block: &Block) {
        let size = block.info.size;
        let warp = match block.motion_mode {
            MotionMode::Warped => {
                let center = (
                    block.row * 4 + size.height() / 2 - 1,
                    block.column * 4 + size.width() / 2 - 1,
                );
                Warp::estimate(center, block.info.mv[0], block.warp_samples.as_slice())
            }
            _ => None,
        };
        for plane in 0..if block.has_chroma { 3 } else { 1 } {
            let (shift_x, shift_y) = self.shifts(plane);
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
                let mode = IntraMode { mode: inter_intra.mode, angle_delta: 0, filter: None };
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
                        let source = self.output.blocks[(first_row + r, first_column + c)];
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
    fn are_all_inter(&self, block: &Block, area: Area) -> bool {
        let (shift_x, shift_y) = self.shifts(area.plane);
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
    fn predict_area(&mut self, block: &Block, source: &BlockInfo, area: Area, warp: Option<&Warp>) {
        let bit_depth = self.frame.sequence.info.bit_depth;
        let shifts = self.shifts(area.plane);
        let size = (area.width, area.height);
        let predictions = &mut self.predictions;
        let buffers = &mut predictions.buffers;
        let grid = &mut self.output.planes[area.plane];
        let stride = grid.stride();
        let output = grid.tail_mut(area.row, area.column);
        let predictor = Predictor { tile: self.frame, block, source, area, shifts, warp };

        if !source.is_compound() {
            let rounding = ToSamples::new(bit_depth);
            let Some(inter_intra) = block.inter_intra else {
                predictor.predict(0, buffers, rounding, output, stride);
                return;
            };
            let other = &mut predictions.other;
            predictor.predict(0, buffers, rounding, other, area.width);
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

        for (list, part) in predictions.parts.iter_mut().enumerate() {
            predictor.predict(list, buffers, ToPrediction, part, area.width);
        }
        let parts = [&predictions.parts[0], &predictions.parts[1]];
        let parts = parts.map(|part| &part[..area.width * area.height]);
        let mask = &mut predictions.mask;
        match block.compound {
            Compound::Average => {
                blend::mix(parts, [8, 8], bit_depth, output, stride, area.width);
                return;
            }
            Compound::Distance => {
                let weights = self.frame.distance_weights(source.references);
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
    fn mix_with_neighbors(&mut self, block: &Block, plane_size: BlockSize, area: Area) {
        let size = block.info.size;
        let frame_size = &self.frame.header.size;
        let (shift_x, shift_y) = self.shifts(area.plane);
        if block.above.is_some() && plane_size >= BlockSize::B8x8 {
            let limit = (size.width_log2() - 2).min(4);
            let end = (block.column + size.width4()).min(frame_size.mi_cols);
            let mut column = block.column;
            let mut count = 0;
            while count < limit && column < end {
                let other = self.output.blocks[(block.row - 1, column | 1)];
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
        if block.left.is_some() {
            let limit = (size.height_log2() - 2).min(4);
            let end = (block.row + size.height4()).min(frame_size.mi_rows);
            let mut row = block.row;
            let mut count = 0;
            while count < limit && row < end {
                let other = self.output.blocks[(row | 1, block.column - 1)];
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

    fn mix_with_neighbor(&mut self, block: &Block, other: &BlockInfo, area: Area, is_above: bool) {
        let shifts = self.shifts(area.plane);
        let predictions = &mut self.predictions;
        let predictor =
            Predictor { tile: self.frame, block, source: other, area, shifts, warp: None };
        let rounding = ToSamples::new(self.frame.sequence.info.bit_depth);
        let samples = &mut predictions.other;
        predictor.predict_block(0, &mut predictions.buffers, rounding, samples, area.width);
        let samples = &samples[..area.width * area.height];
        let grid = &mut self.output.planes[area.plane];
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
    fn copy_block(&mut self, block: &Block, area: Area) {
        let (shift_x, shift_y) = self.shifts(area.plane);
        let mv = block.info.mv[0];
        // In units of 1/16 sample. Only color planes can have fractions, which are always 1/2.
        let (row, column) =
            ((2 * i32::from(mv.row)) >> shift_y, (2 * i32::from(mv.col)) >> shift_x);
        let (half_y, half_x) = (usize::from(row & 8 != 0), usize::from(column & 8 != 0));
        let first_row = (area.row as i32 + (row >> 4)) as usize;
        let first_column = (area.column as i32 + (column >> 4)) as usize;
        let columns = first_column..first_column + area.width + half_x;
        let width = columns.len();
        let grid = &mut self.output.planes[area.plane];
        let copy = &mut self.predictions.other;
        copy.resize(MAX_SIZE * MAX_SIZE + 2 * MAX_SIZE + 1, 0);
        for (y, copy) in copy.chunks_exact_mut(width).take(area.height + half_y).enumerate() {
            copy.copy_from_slice(grid.row(first_row + y, columns.clone()));
        }
        for y in 0..area.height {
            let output = grid.row_mut(area.row + y, area.column..area.column + area.width);
            let above = &copy[y * width..][..width];
            let below = &copy[(y + half_y) * width..][..width];
            for (x, output) in output.iter_mut().enumerate() {
                let corners = [above[x], above[x + half_x], below[x], below[x + half_x]];
                *output = ((corners.map(u32::from).iter().sum::<u32>() + 2) >> 2) as u16;
            }
        }
    }
}

/// Predicts an area from one of the reference frames of a block.
struct Predictor<'a, 'b> {
    tile: &'a super::FrameContext<'a>,
    block: &'b Block,
    /// The block whose vectors are used.
    source: &'b BlockInfo,
    area: Area,
    shifts: (usize, usize),
    warp: Option<&'b Warp>,
}

impl Predictor<'_, '_> {
    fn reference(&self, list: usize) -> Option<(usize, &Reference)> {
        let reference = self.source.references[list];
        let index = usize::try_from(reference).ok()?;
        Some((index, self.tile.references[index]?))
    }

    fn plane<'r>(&self, reference: &'r Reference) -> Source<'r> {
        let picture = &reference.picture;
        let (width, height) = picture.size.plane_size(self.shifts.0, self.shifts.1);
        Source { samples: &picture.planes[self.area.plane], width, height }
    }

    /// Predicts the area, and warps it if necessary.
    fn predict<R: Rounding>(
        &self,
        list: usize,
        buffers: &mut Buffers,
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
    ) {
        let Some((index, reference)) = self.reference(list) else { return };
        let area = self.area;
        let is_global = matches!(self.block.info.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV);
        let warp = if area.width < 8 || area.height < 8 || self.tile.header.integer_mv {
            None
        } else if self.warp.is_some() {
            self.warp
        } else if is_global && !self.tile.scales[index].is_scaled() {
            self.tile.global_warps[index].as_ref()
        } else {
            None
        };
        match warp {
            Some(warp) => warp.predict(
                &self.plane(reference),
                (area.row, area.column),
                (area.width, area.height),
                self.shifts,
                self.tile.sequence.info.bit_depth,
                rounding,
                output,
                stride,
            ),
            None => self.predict_block(list, buffers, rounding, output, stride),
        }
    }

    /// Predicts the area with a motion vector.
    fn predict_block<R: Rounding>(
        &self,
        list: usize,
        buffers: &mut Buffers,
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
    ) {
        let Some((index, reference)) = self.reference(list) else { return };
        let area = self.area;
        let motion = Motion {
            row: area.row,
            column: area.column,
            width: area.width,
            height: area.height,
            mv: self.source.mv[list],
            shift_x: self.shifts.0,
            shift_y: self.shifts.1,
            scale: self.tile.scales[index],
            filters: self.source.filters,
        };
        let bit_depth = self.tile.sequence.info.bit_depth;
        predict(&self.plane(reference), &motion, bit_depth, buffers, rounding, output, stride);
    }
}

impl super::FrameContext<'_> {
    /// Weights for two predictions, depending on how far away their frames are. The sum is 16.
    fn distance_weights(&self, references: [i8; 2]) -> [i32; 2] {
        const WEIGHTS: [[i32; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
        const LIMITS: [[i32; 2]; 3] = [[2, 3], [2, 5], [2, 7]];
        let sequence: &SequenceHeader = self.sequence;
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
