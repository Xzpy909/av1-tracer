//! Predicting blocks and adding what the transforms give.

use super::inter::Predictions;
use super::Drawing;
use crate::block::{mode, BlockInfo, TxSize};
use crate::grid::Grid;
use crate::predict::intra::{EdgeFilter, IntraPredictor};
use crate::tile::{palette_areas, Plan, PlannedBlock, PlannedTransform};
use crate::transform::{Coefficients, Transform};
use std::ops::Range;

/// How to predict an area from the samples around it.
#[derive(Clone, Copy)]
pub(super) struct IntraMode {
    pub mode: u8,
    /// Changes the angle of directional modes, in steps of 3 degrees.
    pub angle_delta: i8,
    /// Replaces the mode by one that predicts samples from others in the same area.
    pub filter: Option<usize>,
}

/// Which parts of the superblock can be used to predict others, for one plane. Each bit stands for
/// 4x4 samples. The first bit and the first row are for the samples around the superblock.
type DecodedParts = [u64; 34];

/// Makes the samples of a row of superblocks, before the filters.
///
/// Positions called `row` and `column` are in units of 4 luma samples, unless a comment says
/// something else.
pub(super) struct Painter<'a> {
    pub drawing: &'a Drawing,
    /// The number of the row.
    pub index: usize,
    pub planes: &'a mut [Grid<u16>],
    pub predictions: &'a mut Predictions,
    coefficients: &'a mut Coefficients,
    /// Where the current tile is.
    rows: Range<usize>,
    columns: Range<usize>,
    /// Where the current superblock is.
    superblock: (usize, usize),
    decoded_parts: [DecodedParts; 3],
    /// How much of the line above the row is there.
    known_above: usize,
}

/// The palettes of a block: the colors of each plane, and the color of each sample.
struct Palettes<'a> {
    colors: &'a [[u16; 8]; 3],
    /// For luma and for both color planes.
    indices: [&'a [u8]; 2],
}

/// Takes the first items from a list.
fn take<'a, T>(list: &mut &'a [T], count: usize) -> &'a [T] {
    let (first, rest) = list.split_at(count);
    *list = rest;
    first
}

impl<'a> Painter<'a> {
    pub fn new(
        drawing: &'a Drawing,
        index: usize,
        planes: &'a mut [Grid<u16>],
        predictions: &'a mut Predictions,
        coefficients: &'a mut Coefficients,
        is_above_known: bool,
    ) -> Self {
        Painter {
            drawing,
            index,
            planes,
            predictions,
            coefficients,
            rows: 0..0,
            columns: 0..0,
            superblock: (0, 0),
            decoded_parts: [[0; 34]; 3],
            known_above: if is_above_known { usize::MAX } else { 0 },
        }
    }

    /// Makes the blocks of a tile.
    pub fn draw(&mut self, plan: &Plan) {
        self.rows = plan.rows.clone();
        self.columns = plan.columns.clone();
        let size = self.drawing.sequence.superblock_size() / 4;
        let mut transforms = &plan.transforms[..];
        let mut coefficients = &plan.coefficients[..];
        let mut colors = &plan.colors[..];
        let mut color_indices = &plan.color_indices[..];
        let mut warp_samples = plan.warp_samples.iter();
        let mut is_first = true;
        for block in &plan.blocks {
            let superblock = (block.row & !(size - 1), block.column & !(size - 1));
            if is_first || superblock != self.superblock {
                if !is_first {
                    self.finish_superblock(size);
                }
                is_first = false;
                self.superblock = superblock;
                self.reset_decoded_parts(size);
            }

            if block.info.is_inter {
                self.predict_inter(block, &mut warp_samples);
                for plane in 0..if block.has_chroma { 3 } else { 1 } {
                    let (shift_x, shift_y) = self.drawing.shifts(plane);
                    let size = if plane > 0 { block.uv_size } else { block.info.size };
                    let place = (block.row >> shift_y, block.column >> shift_x);
                    self.mark_decoded(plane, place, (size.width4(), size.height4()));
                }
            }
            let mut palettes = None;
            if block.info.palette_sizes != [0; 2] {
                let areas = palette_areas(&block.info, block.uv_size);
                let indices = areas.map(|(width, height)| take(&mut color_indices, width * height));
                palettes = Some(Palettes { colors: &take(&mut colors, 1)[0], indices });
            }
            for transform in take(&mut transforms, block.transforms) {
                let (plane, size) = (usize::from(transform.plane), transform.size);
                let place = (usize::from(transform.row), usize::from(transform.column));
                if !block.info.is_inter {
                    self.predict_transform(block, plane, place, size, palettes.as_ref());
                    self.mark_decoded(plane, place, (size.width4(), size.height4()));
                }
                if transform.count > 0 {
                    for coefficient in take(&mut coefficients, usize::from(transform.count)) {
                        self.coefficients.values[coefficient.position()] = coefficient.value();
                    }
                    self.add_transform(block, transform);
                }
            }
        }
        self.finish_superblock(size);
    }

    /// Lets the row below use the last line of a superblock.
    fn finish_superblock(&self, size: usize) {
        let columns = self.superblock.1..self.superblock.1 + size;
        self.drawing.hand_over_line(self.index, self.planes, columns);
    }

    /// At the start of a superblock, the parts above and to the left of it are known if they are
    /// in the same tile. The ones below on the left are not.
    fn reset_decoded_parts(&mut self, size: usize) {
        let (row, column) = self.superblock;
        for plane in 0..self.planes.len() {
            let (shift_x, shift_y) = self.drawing.shifts(plane);
            let width = (self.columns.end - column) >> shift_x;
            let height = (self.rows.end - row) >> shift_y;
            let parts = &mut self.decoded_parts[plane];
            parts.fill(0);
            // The bit for the corner, and `width` bits after it
            parts[0] = (1 << (width.min((size >> shift_x) + 1) + 1)) - 1;
            parts[1..=height.min(size >> shift_y)].fill(1);
        }
    }

    /// Allows predicting others from an area. Everything is in units of 4 samples of the plane.
    fn mark_decoded(
        &mut self,
        plane: usize,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) {
        let (shift_x, shift_y) = self.drawing.shifts(plane);
        let y = row - (self.superblock.0 >> shift_y);
        let x = column - (self.superblock.1 >> shift_x);
        let bits = ((1 << width) - 1) << (x + 1);
        for part in &mut self.decoded_parts[plane][y + 1..][..height] {
            *part |= bits;
        }
    }

    /// The block at a position, if it is in the current tile.
    pub fn block_at(&self, row: Option<usize>, column: Option<usize>) -> Option<BlockInfo> {
        let (row, column) = (row?, column?);
        let inside = self.rows.contains(&row) && self.columns.contains(&column);
        inside.then(|| self.drawing.blocks[(row, column)])
    }

    /// Predicts the area of a transform. The position is in units of 4 samples of the plane.
    fn predict_transform(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        palettes: Option<&Palettes>,
    ) {
        let kind = plane.min(1);
        match palettes {
            Some(palettes) if block.info.palette_sizes[kind] > 0 => {
                self.predict_from_palette(block, plane, place, size, palettes);
            }
            _ => {
                let mode = IntraMode {
                    mode: [block.info.mode, block.info.uv_mode][kind],
                    angle_delta: block.angle_delta[kind],
                    filter: block.filter_intra.filter(|_| plane == 0),
                };
                self.predict_intra(block, plane, place, size, mode);
                if mode.mode == mode::CFL {
                    self.add_luma_changes(block, plane, place, size);
                }
            }
        }
    }

    /// Adds the transformed coefficients.
    fn add_transform(&mut self, block: &PlannedBlock, planned: &PlannedTransform) {
        let transform = Transform {
            size: planned.size,
            kind: planned.kind,
            lossless: block.lossless,
            columns: usize::from(planned.columns),
            rows: usize::from(planned.rows),
            bit_depth: self.drawing.sequence.info.bit_depth,
        };
        let output = &mut self.planes[usize::from(planned.plane)];
        let stride = output.stride();
        let place = (usize::from(planned.row) * 4, usize::from(planned.column) * 4);
        transform.add(self.coefficients, output.tail_mut(place.0, place.1), stride);
    }

    fn predict_from_palette(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        palettes: &Palettes,
    ) {
        let (shift_x, shift_y) = self.drawing.shifts(plane);
        let y = (row - (block.row >> shift_y)) * 4;
        let x = (column - (block.column >> shift_x)) * 4;
        let colors = &palettes.colors[plane];
        let block_size = if plane > 0 { block.uv_size } else { block.info.size };
        let width = block_size.width();
        let indices = palettes.indices[plane.min(1)][y * width + x..].chunks(width);
        for (y, indices) in indices.enumerate().take(size.height()) {
            let columns = column * 4..column * 4 + size.width();
            let row = self.planes[plane].row_mut(row * 4 + y, columns);
            for (sample, &index) in row.iter_mut().zip(indices) {
                *sample = colors[usize::from(index % 8)];
            }
        }
    }

    /// Predicts an area of a block from the samples around it. The position is in units of 4
    /// samples of the plane.
    pub(super) fn predict_intra(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        IntraMode { mode, angle_delta, filter }: IntraMode,
    ) {
        let (shift_x, shift_y) = self.drawing.shifts(plane);
        let bit_depth = self.drawing.sequence.info.bit_depth;
        let (width, height) = (size.width(), size.height());
        let mut predictor = IntraPredictor::new(size.width_log2(), size.height_log2(), bit_depth);

        // The neighbors of this block. Those of the color planes can be further away.
        let (above, left) = self.neighbors(block, plane);
        let have_above = above.is_some() || row > block.row >> shift_y;
        let have_left = left.is_some() || column > block.column >> shift_x;
        predictor.have_above = have_above;
        predictor.have_left = have_left;

        let part_row = row - (self.superblock.0 >> shift_y);
        let part_column = column - (self.superblock.1 >> shift_x);
        let parts = &self.decoded_parts[plane];
        let is_decoded = |row: usize, column: usize| parts[row] >> column & 1 == 1;
        let have_above_right = is_decoded(part_row, part_column + size.width4() + 1);
        let have_below_left = is_decoded(part_row + size.height4() + 1, part_column);

        let (y, x) = (row * 4, column * 4);
        let frame_size = &self.drawing.header.size;
        let end_x = (frame_size.mi_cols * 4) >> shift_x;
        let end_y = (frame_size.mi_rows * 4) >> shift_y;
        let base = 1 << (bit_depth - 1);

        if part_row == 0 && have_above {
            // The line above belongs to another task.
            let count = if have_above_right { 2 * width } else { width };
            let end = ((x + count).min(end_x) << shift_x).div_ceil(4);
            if self.known_above < end {
                self.known_above =
                    self.drawing.take_line(self.index, self.planes, self.known_above, end);
            }
        }
        let samples = &self.planes[plane];

        let edge = predictor.above_mut();
        if have_above {
            let count = if have_above_right { 2 * width } else { width };
            let count = count.min(end_x - x).min(edge.len());
            let row = samples.row(y - 1, x..x + count);
            edge[..count].copy_from_slice(row);
            edge[count..].fill(row[count - 1]);
        } else {
            edge.fill(if have_left { samples[(y, x - 1)] } else { base - 1 });
        }
        let edge = predictor.left_mut();
        if have_left {
            let count = if have_below_left { 2 * height } else { height };
            let count = count.min(end_y - y).min(edge.len());
            for (i, value) in edge[..count].iter_mut().enumerate() {
                *value = samples[(y + i, x - 1)];
            }
            let last = edge[count - 1];
            edge[count..].fill(last);
        } else {
            edge.fill(if have_above { samples[(y - 1, x)] } else { base + 1 });
        }
        predictor.set_corner(match (have_above, have_left) {
            (true, true) => samples[(y - 1, x - 1)],
            (true, false) => samples[(y - 1, x)],
            (false, true) => samples[(y, x - 1)],
            (false, false) => base,
        });

        let output = &mut self.planes[plane];
        let stride = output.stride();
        let output = output.tail_mut(y, x);
        if let Some(filter) = filter {
            predictor.predict_filtered(filter, output, stride);
        } else if mode::is_directional(mode) {
            const ANGLES: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
            let angle = ANGLES[usize::from(mode - mode::V)] + 3 * i32::from(angle_delta);
            let filter = self.drawing.sequence.intra_edge_filter.then(|| EdgeFilter {
                is_smooth: is_smooth(above, plane) || is_smooth(left, plane),
                visible_width: width.min(end_x - x),
                visible_height: height.min(end_y - y),
            });
            predictor.predict_directional(angle as usize, filter, output, stride);
        } else {
            predictor.predict(mode, output, stride);
        }
    }

    /// The blocks above and to the left whose prediction modes matter for a plane.
    fn neighbors(
        &self,
        block: &PlannedBlock,
        plane: usize,
    ) -> (Option<BlockInfo>, Option<BlockInfo>) {
        // Color samples of small blocks belong to the last of them, at an odd position.
        let (row, column) = (block.row, block.column);
        let (shift_x, shift_y) = self.drawing.shifts(plane);
        let first_row = row >> shift_y << shift_y;
        let first_column = column >> shift_x << shift_x;
        let above = self.block_at(first_row.checked_sub(1), Some(first_column + shift_x));
        let left = self.block_at(Some(first_row + shift_y), first_column.checked_sub(1));
        (above, left)
    }

    /// Adds the differences between luma samples and their average to a color plane.
    fn add_luma_changes(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) {
        let (shift_x, shift_y) = self.drawing.shifts(plane);
        let (width, height) = (size.width(), size.height());
        let (luma, color) = self.planes.split_at_mut(1);
        let luma = &luma[0];
        let color = &mut color[plane - 1];

        // Luma samples behind the last transform that starts inside the frame are not decoded.
        let frame_size = &self.drawing.header.size;
        let end = |start: usize, count: usize, step: usize, limit: usize| {
            (start + (limit - start).div_ceil(step) * step).min(start + count) * 4
        };
        let info = &block.info;
        let luma_size = if block.lossless { TxSize::T4x4 } else { block.tx_size };
        let end_x = end(block.column, info.size.width4(), luma_size.width4(), frame_size.mi_cols);
        let end_y = end(block.row, info.size.height4(), luma_size.height4(), frame_size.mi_rows);

        // Averages of the luma samples at each place, in units of 1/8
        let mut values = [0i32; 32 * 32];
        let mut sum = 0;
        for y in 0..height {
            let luma_y = ((row * 4 + y) << shift_y).min(end_y - (1 << shift_y));
            for x in 0..width {
                let luma_x = ((column * 4 + x) << shift_x).min(end_x - (1 << shift_x));
                let mut total = 0;
                for dy in 0..=shift_y {
                    for dx in 0..=shift_x {
                        total += i32::from(luma[(luma_y + dy, luma_x + dx)]);
                    }
                }
                let value = total << (3 - shift_x - shift_y);
                values[y * width + x] = value;
                sum += value;
            }
        }
        let area_log2 = size.width_log2() + size.height_log2();
        let average = (sum + (1 << area_log2 >> 1)) >> area_log2;
        let alpha = i32::from(block.cfl_alpha[plane - 1]);
        let max = (1 << self.drawing.sequence.info.bit_depth) - 1;
        for (y, values) in values.chunks_exact(width).enumerate().take(height) {
            let columns = column * 4..column * 4 + width;
            for (sample, value) in color.row_mut(row * 4 + y, columns).iter_mut().zip(values) {
                let change = alpha * (value - average);
                // Rounded to the nearest number, and away from zero in the middle
                let change = ((change.abs() + 32) >> 6) * change.signum();
                *sample = (i32::from(*sample) + change).clamp(0, max) as u16;
            }
        }
    }
}

/// Whether a block uses one of the smooth modes in a plane.
fn is_smooth(block: Option<BlockInfo>, plane: usize) -> bool {
    let smooth = mode::SMOOTH..=mode::SMOOTH_H;
    match block {
        Some(b) if plane == 0 => smooth.contains(&b.mode),
        Some(b) => b.is_intra() && smooth.contains(&b.uv_mode),
        None => false,
    }
}
