//! Predicting blocks and adding what the transforms give.

use super::{Block, Tile};
use crate::block::{mode, BlockInfo, TxSize};
use crate::predict::intra::{EdgeFilter, IntraPredictor};
use crate::transform::Transform;

/// How to predict an area from the samples around it.
#[derive(Clone, Copy)]
pub(super) struct IntraMode {
    pub mode: u8,
    /// Changes the angle of directional modes, in steps of 3 degrees.
    pub angle_delta: i8,
    /// Replaces the mode by one that predicts samples from others in the same area.
    pub filter: Option<usize>,
}

impl Tile<'_> {
    pub(super) fn predict_and_add_residual(&mut self, block: &Block) {
        if block.info.is_inter {
            self.predict_inter(block);
        }
        let size = block.info.size;
        let planes = if block.has_chroma { 3 } else { 1 };
        // Large blocks are decoded in parts of 64x64 samples.
        for chunk_row in (0..size.height4()).step_by(16) {
            for chunk_column in (0..size.width4()).step_by(16) {
                for plane in 0..planes {
                    self.decode_transforms(block, plane, chunk_row, chunk_column);
                }
            }
        }
    }

    /// Decodes the transform blocks of one plane in up to 64x64 luma samples. The position is
    /// the one inside the block.
    fn decode_transforms(
        &mut self,
        block: &Block,
        plane: usize,
        chunk_row: usize,
        chunk_column: usize,
    ) {
        let size = block.info.size;
        let (shift_x, shift_y) = self.shifts(plane);
        let block_size = if plane > 0 { block.uv_size } else { size };
        let chunk_width = block_size.width4().min(16 >> shift_x);
        let chunk_height = block_size.height4().min(16 >> shift_y);
        let row = (block.row + chunk_row) >> shift_y;
        let column = (block.column + chunk_column) >> shift_x;
        if block.info.is_inter && !block.lossless && plane == 0 {
            for y in (0..chunk_height).step_by(block_size.max_tx_size().height4()) {
                for x in (0..chunk_width).step_by(block_size.max_tx_size().width4()) {
                    self.decode_tx_tree(block, row + y, column + x, block_size.max_tx_size());
                }
            }
            return;
        }
        let tx_size = match plane {
            _ if block.lossless => TxSize::T4x4,
            0 => block.tx_size,
            _ => block_size.uv_tx_size(),
        };
        for y in (0..chunk_height).step_by(tx_size.height4()) {
            for x in (0..chunk_width).step_by(tx_size.width4()) {
                self.decode_transform(block, plane, (row + y, column + x), tx_size);
            }
        }
    }

    /// Decodes the luma transforms in an area, whose sizes have been read before.
    fn decode_tx_tree(&mut self, block: &Block, row: usize, column: usize, area: TxSize) {
        let frame_size = &self.frame.header.size;
        if row >= frame_size.mi_rows || column >= frame_size.mi_cols {
            return;
        }
        let size = self.output.tx_sizes[(row, column)];
        if area.width() <= size.width() && area.height() <= size.height() {
            self.decode_transform(block, 0, (row, column), area);
            return;
        }
        let part = area.split();
        for y in (0..area.height4()).step_by(part.height4()) {
            for x in (0..area.width4()).step_by(part.width4()) {
                self.decode_tx_tree(block, row + y, column + x, part);
            }
        }
    }

    /// Predicts the area of a transform if the block is an intra block, and adds the transformed
    /// coefficients. The position is in units of 4 samples of the plane.
    fn decode_transform(
        &mut self,
        block: &Block,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) {
        let (shift_x, shift_y) = self.shifts(plane);
        let frame_size = &self.frame.header.size;
        if row >= frame_size.mi_rows >> shift_y || column >= frame_size.mi_cols >> shift_x {
            return;
        }
        if !block.info.is_inter {
            let kind = plane.min(1);
            if block.info.palette_sizes[kind] > 0 {
                self.predict_from_palette(block, plane, (row, column), size);
            } else {
                let mode = IntraMode {
                    mode: [block.info.mode, block.info.uv_mode][kind],
                    angle_delta: block.angle_delta[kind],
                    filter: block.filter_intra.filter(|_| plane == 0),
                };
                self.predict_intra(block, plane, (row, column), size, mode);
                if mode.mode == mode::CFL {
                    self.add_luma_changes(block, plane, (row, column), size);
                }
            }
        }
        if !block.info.skip {
            if let Some(coded) = self.read_coefficients(block, plane, (row, column), size) {
                let transform = Transform {
                    size,
                    kind: coded.kind,
                    lossless: block.lossless,
                    columns: coded.columns,
                    rows: coded.rows,
                    bit_depth: self.frame.sequence.info.bit_depth,
                };
                let output = &mut self.output.planes[plane];
                let stride = output.stride();
                let samples = output.tail_mut(row * 4, column * 4);
                transform.add(&mut self.coefficients, samples, stride);
            }
        }
        let (first_row, first_column) = self.superblock;
        let y = row - (first_row >> shift_y);
        let x = column - (first_column >> shift_x);
        let bits = ((1 << size.width4()) - 1) << (x + 1);
        for part in &mut self.decoded_parts[plane][y + 1..][..size.height4()] {
            *part |= bits;
        }
    }

    fn predict_from_palette(
        &mut self,
        block: &Block,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) {
        let (shift_x, shift_y) = self.shifts(plane);
        let y = (row - (block.row >> shift_y)) * 4;
        let x = (column - (block.column >> shift_x)) * 4;
        let colors = &self.palettes.colors[plane];
        let indices = self.palettes.indices[plane.min(1)][y * 64 + x..].chunks(64);
        for (y, indices) in indices.enumerate().take(size.height()) {
            let columns = column * 4..column * 4 + size.width();
            let row = self.output.planes[plane].row_mut(row * 4 + y, columns);
            for (sample, &index) in row.iter_mut().zip(indices) {
                *sample = colors[usize::from(index % 8)];
            }
        }
    }

    /// Predicts an area of a block from the samples around it. The position is in units of 4
    /// samples of the plane.
    pub(super) fn predict_intra(
        &mut self,
        block: &Block,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        IntraMode { mode, angle_delta, filter }: IntraMode,
    ) {
        let (shift_x, shift_y) = self.shifts(plane);
        let bit_depth = self.frame.sequence.info.bit_depth;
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

        let samples = &self.output.planes[plane];
        let (y, x) = (row * 4, column * 4);
        let frame_size = &self.frame.header.size;
        let end_x = (frame_size.mi_cols * 4) >> shift_x;
        let end_y = (frame_size.mi_rows * 4) >> shift_y;
        let base = 1 << (bit_depth - 1);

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

        let output = &mut self.output.planes[plane];
        let stride = output.stride();
        let output = output.tail_mut(y, x);
        if let Some(filter) = filter {
            predictor.predict_filtered(filter, output, stride);
        } else if mode::is_directional(mode) {
            const ANGLES: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
            let angle = ANGLES[usize::from(mode - mode::V)] + 3 * i32::from(angle_delta);
            let filter = self.frame.sequence.intra_edge_filter.then(|| EdgeFilter {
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
    fn neighbors(&self, block: &Block, plane: usize) -> (Option<BlockInfo>, Option<BlockInfo>) {
        if plane == 0 {
            return (block.above, block.left);
        }
        // Color samples of small blocks belong to the last of them, at an odd position.
        let (row, column) = (block.row, block.column);
        let first_row = if self.shift_y > 0 { row & !1 } else { row };
        let first_column = if self.shift_x > 0 { column & !1 } else { column };
        let above = self.block_at(first_row.checked_sub(1), Some(first_column + self.shift_x));
        let left = self.block_at(Some(first_row + self.shift_y), first_column.checked_sub(1));
        (above, left)
    }

    /// Adds the differences between luma samples and their average to a color plane.
    fn add_luma_changes(
        &mut self,
        block: &Block,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) {
        let (shift_x, shift_y) = (self.shift_x, self.shift_y);
        let (width, height) = (size.width(), size.height());
        let (luma, color) = self.output.planes.split_at_mut(1);
        let luma = &luma[0];
        let color = &mut color[plane - 1];

        // Luma samples behind the last transform that starts inside the frame are not decoded.
        let frame_size = &self.frame.header.size;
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
        let max = (1 << self.frame.sequence.info.bit_depth) - 1;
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
