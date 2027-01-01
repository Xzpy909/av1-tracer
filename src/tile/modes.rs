//! Reading how each block is predicted.

use super::{set_few, Block, Tile, TransformPart};
use crate::block::{flag, mode, BlockInfo, BlockSize, TxSize};
use crate::error::{DecodeError, Result};
use crate::header::{Feature, TxMode};

/// How the mode of a block nearby selects the probabilities for luma modes.
pub(crate) fn mode_context(mode: u8) -> usize {
    const CONTEXTS: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];
    CONTEXTS[usize::from(mode)]
}

/// Selects the probabilities for whether a transform of an inter block is split. The last two
/// numbers are the width of the transforms above, and the height of those to the left.
pub(crate) fn split_context(block: BlockSize, size: TxSize, above: u8, left: u8) -> usize {
    let max = block.max_tx_depth();
    usize::from(size.longer() != max) * 3
        + (4 - max) * 6
        + usize::from(usize::from(above) < size.width())
        + usize::from(usize::from(left) < size.height())
}

/// Finds the segment that a block is likely to have, and the context for reading it. These depend
/// on the segments of the blocks above, to the left and at the corner between them.
pub(crate) fn predict_segment(
    above: Option<u8>,
    left: Option<u8>,
    corner: Option<u8>,
) -> (u8, usize) {
    match (above, left, corner) {
        (Some(above), Some(left), Some(corner)) => {
            let predicted = if corner == above { above } else { left };
            let context = match (corner == above, corner == left) {
                (true, true) => 2,
                (false, false) if above != left => 0,
                _ => 1,
            };
            (predicted, context)
        }
        _ => (above.or(left).unwrap_or(0), 0),
    }
}

/// Finds the number that stands for a segment. Small numbers are for segments that are close to
/// the predicted one. `count` is the number of segments.
pub(crate) fn code_segment(segment: u8, predicted: u8, count: u8) -> u8 {
    let last = count - 1;
    let distance = segment.abs_diff(predicted);
    if distance <= predicted.min(last - predicted) {
        2 * distance - u8::from(segment > predicted)
    } else if 2 * predicted < count {
        segment
    } else {
        last - segment
    }
}

/// The opposite of `code_segment`. Returns nothing if there is no such segment.
fn decode_segment(coded: u8, predicted: u8, count: u8) -> Option<u8> {
    let last = count - 1;
    let predicted = predicted.min(last);
    let segment = if coded <= 2 * predicted.min(last - predicted) {
        match coded % 2 {
            1 => predicted + coded.div_ceil(2),
            _ => predicted - coded / 2,
        }
    } else if 2 * predicted < count {
        coded
    } else {
        last.checked_sub(coded)?
    };
    (segment < count).then_some(segment)
}

impl Tile<'_> {
    /// Reads everything about a block except for palettes, transform sizes and coefficients.
    pub(super) fn read_mode_info(&mut self, block: &mut Block) -> Result<()> {
        if self.frame.header.frame_type.is_intra() {
            self.read_intra_frame_mode_info(block)
        } else {
            self.read_inter_frame_mode_info(block)
        }
    }

    fn read_intra_frame_mode_info(&mut self, block: &mut Block) -> Result<()> {
        let header = self.frame.header;
        let segmentation = &header.segmentation;
        if segmentation.before_skip {
            self.read_intra_segment(block)?;
        }
        self.read_skip(block);
        if !segmentation.before_skip {
            self.read_intra_segment(block)?;
        }
        block.lossless = header.lossless[usize::from(block.info.segment_id)];
        self.read_cdef(block);
        self.read_deltas(block);
        block.use_intrabc = header.intrabc && self.symbols.flag(&mut self.cdfs.modes.intrabc);
        if block.use_intrabc {
            return self.read_block_copy(block);
        }
        let context = |b: Option<BlockInfo>| b.map_or(0, |b| mode_context(b.mode));
        let (above, left) = (context(block.neighbors.above), context(block.neighbors.left));
        let cdf = &mut self.cdfs.modes.intra_frame_y_mode[above][left];
        block.info.mode = self.symbols.symbol(cdf) as u8;
        self.read_intra_details(block);
        Ok(())
    }

    /// Reads what follows the luma mode of an intra block.
    pub(super) fn read_intra_details(&mut self, block: &mut Block) {
        let size = block.info.size;
        let luma_mode = block.info.mode;
        let has_angles = size >= BlockSize::B8x8;
        if has_angles && mode::is_directional(luma_mode) {
            block.angle_delta[0] = self.read_angle_delta(luma_mode);
        }
        let largest_side = size.width().max(size.height());
        if block.has_chroma {
            let allow_cfl = match block.lossless {
                true => block.uv_size == BlockSize::B4x4,
                false => largest_side <= 32,
            };
            let modes = &mut self.cdfs.modes;
            let uv_mode = if allow_cfl {
                self.symbols.symbol(&mut modes.uv_mode_with_cfl[usize::from(luma_mode)])
            } else {
                self.symbols.symbol(&mut modes.uv_mode_without_cfl[usize::from(luma_mode)])
            } as u8;
            block.info.set_uv_mode(uv_mode);
            if uv_mode == mode::CFL {
                block.cfl_alpha = self.read_cfl_alphas();
            }
            if has_angles && mode::is_directional(uv_mode) {
                block.angle_delta[1] = self.read_angle_delta(uv_mode);
            }
        }
        if has_angles && largest_side <= 64 && self.frame.header.screen_content {
            self.read_palettes(block);
        }
        let no_palette = block.info.palette_sizes()[0] == 0;
        let allowed = self.frame.sequence.filter_intra && luma_mode == mode::DC && no_palette;
        let modes = &mut self.cdfs.modes;
        if allowed
            && largest_side <= 32
            && self.symbols.flag(&mut modes.filter_intra[size as usize])
        {
            block.filter_intra = Some(self.symbols.symbol(&mut modes.filter_intra_mode) as u8);
        }
    }

    fn read_angle_delta(&mut self, mode: u8) -> i8 {
        let cdf = &mut self.cdfs.modes.angle_delta[usize::from(mode - mode::V)];
        self.symbols.symbol(cdf) as i8 - 3
    }

    /// Reads by how much the color planes follow luma, in units of 1/8.
    fn read_cfl_alphas(&mut self) -> [i8; 2] {
        let modes = &mut self.cdfs.modes;
        // Each sign can be zero, minus or plus, but at least one is not zero.
        let signs = self.symbols.symbol(&mut modes.cfl_sign) + 1;
        let signs = [signs / 3, signs % 3];
        [0, 1].map(|i| {
            if signs[i] == 0 {
                return 0;
            }
            let context = (signs[i] - 1) * 3 + signs[1 - i];
            let alpha = self.symbols.symbol(&mut modes.cfl_alpha[context]) as i8 + 1;
            if signs[i] == 1 {
                -alpha
            } else {
                alpha
            }
        })
    }

    pub(super) fn read_skip(&mut self, block: &mut Block) {
        let segmentation = &self.frame.header.segmentation;
        let is_skipped = segmentation.has(block.info.segment_id, Feature::Skip);
        let skip = segmentation.before_skip && is_skipped || {
            let context = block.neighbors.skip_context();
            self.symbols.flag(&mut self.cdfs.modes.skip[context])
        };
        block.info.set(flag::SKIP, skip);
    }

    fn read_intra_segment(&mut self, block: &mut Block) -> Result<()> {
        if self.frame.header.segmentation.enabled {
            block.info.segment_id = self.read_segment(block)?;
        }
        Ok(())
    }

    /// Reads a segment, which is likely to be that of a block nearby.
    pub(super) fn read_segment(&mut self, block: &Block) -> Result<u8> {
        let above = block.neighbors.above.map(|b| b.segment_id);
        let left = block.neighbors.left.map(|b| b.segment_id);
        let corner = match (above, left) {
            (Some(_), Some(_)) => self.block_at(Some(block.row - 1), Some(block.column - 1)),
            _ => None,
        };
        let (predicted, context) = predict_segment(above, left, corner.map(|b| b.segment_id));
        if block.info.has(flag::SKIP) {
            return Ok(predicted);
        }
        let coded = self.symbols.symbol(&mut self.cdfs.modes.segment_id[context]);
        let count = self.frame.header.segmentation.last_active_segment + 1;
        decode_segment(coded as u8, predicted, count)
            .ok_or(DecodeError::Invalid("segment out of range"))
    }

    /// Reads which filter to use for the 64x64 samples around a block, once for each of them.
    pub(super) fn read_cdef(&mut self, block: &Block) {
        let header = self.frame.header;
        if block.info.has(flag::SKIP)
            || header.coded_lossless
            || !self.frame.sequence.cdef
            || header.intrabc
        {
            return;
        }
        let (row, column) = (block.row / 16, block.column / 16);
        if self.plan.cdef[(row, column)] != -1 {
            return;
        }
        let index = self.symbols.bits(u32::from(header.cdef.bits)) as i8;
        let rows = row..row + block.info.size.height4().div_ceil(16);
        let columns = column..column + block.info.size.width4().div_ceil(16);
        self.plan.cdef.fill(rows, columns, index);
    }

    /// Reads changes of the quantizer and the loop filter, once for each superblock.
    pub(super) fn read_deltas(&mut self, block: &mut Block) {
        if !std::mem::take(&mut self.read_deltas) {
            return;
        }
        let is_superblock = match self.frame.sequence.superblock_128 {
            true => block.info.size == BlockSize::B128x128,
            false => block.info.size == BlockSize::B64x64,
        };
        let deltas = &self.frame.header.deltas;
        if !(is_superblock && block.info.has(flag::SKIP)) {
            let modes = &mut self.cdfs.modes;
            let symbols = &mut self.symbols;
            // Values above 2 are written in another way.
            let mut read_delta = |cdf: &mut [u16; 5]| {
                let mut value = symbols.symbol(cdf) as i32;
                if value == 3 {
                    let bits = symbols.bits(3) + 1;
                    value = symbols.bits(bits) as i32 + (1 << bits) + 1;
                }
                if value > 0 && symbols.bit() {
                    -value
                } else {
                    value
                }
            };
            let delta = read_delta(&mut modes.delta_q);
            if delta != 0 {
                let index = i32::from(self.quantizer_index) + (delta << deltas.quantizer_shift);
                self.quantizer_index = index.clamp(1, 255) as u8;
            }
            if deltas.loop_filter {
                let count = match (deltas.loop_filter_multi, self.planes) {
                    (false, _) => 1,
                    (true, 1) => 2,
                    (true, _) => 4,
                };
                for i in 0..count {
                    let cdf = match deltas.loop_filter_multi {
                        true => &mut modes.delta_lf_multi[i],
                        false => &mut modes.delta_lf,
                    };
                    let delta = read_delta(cdf) << deltas.loop_filter_shift;
                    self.delta_lf[i] = (i32::from(self.delta_lf[i]) + delta).clamp(-63, 63) as i8;
                }
            }
        }
        if deltas.loop_filter {
            self.plan.level_changes.push(self.delta_lf);
        }
    }

    /// Reads the sizes of the luma transforms.
    pub(super) fn read_tx_sizes(&mut self, block: &mut Block) {
        let size = block.info.size;
        let select = self.frame.header.tx_mode == TxMode::Select
            && size > BlockSize::B4x4
            && !block.lossless;
        let max = size.max_tx_size();
        let (row, column) = (block.row, block.column);
        let (width, height) = (size.width4(), size.height4());
        let (above, left) = (self.above.index(0, column), self.left.index(0, row));
        if select && block.info.has(flag::INTER) && !block.info.has(flag::SKIP) {
            let first = self.plan.parts.len();
            for row in (row..row + height).step_by(max.height4()) {
                for column in (column..column + width).step_by(max.width4()) {
                    self.read_tx_tree(block, row, column, max, 0);
                }
            }
            if self.plan.parts[first..].iter().all(|part| part.size == max) {
                // The size of the block is enough.
                self.plan.parts.truncate(first);
            }
            block.parts = first..self.plan.parts.len();
            return;
        }

        block.tx_size = if block.lossless {
            TxSize::T4x4
        } else if select && !(block.info.has(flag::SKIP) && block.info.has(flag::INTER)) {
            let modes = &mut self.cdfs.modes;
            let above_width = match block.neighbors.above {
                Some(b) if b.has(flag::INTER) => b.size.width(),
                Some(_) => usize::from(self.above.tx_sizes[above]),
                None => 0,
            };
            let left_height = match block.neighbors.left {
                Some(b) if b.has(flag::INTER) => b.size.height(),
                Some(_) => usize::from(self.left.tx_sizes[left]),
                None => 0,
            };
            let context =
                usize::from(above_width >= max.width()) + usize::from(left_height >= max.height());
            let depth = match size.max_tx_depth() {
                0 | 1 => self.symbols.symbol(&mut modes.tx_depth_8[context]),
                n => self.symbols.symbol(&mut modes.tx_depth_16_to_64[n - 2][context]),
            };
            (0..depth).fold(max, |size, _| size.split())
        } else {
            max
        };
        self.set_tx_size(row, column, (width, height), block.tx_size);
        if block.info.has(flag::SKIP) && block.info.has(flag::INTER) {
            set_few(&mut self.above.tx_sizes, above, width, size.width() as u8);
            set_few(&mut self.left.tx_sizes, left, height, size.height() as u8);
        }
    }

    /// Keeps the transform size along the edges of an area, given in units of 4 samples.
    fn set_tx_size(
        &mut self,
        row: usize,
        column: usize,
        (width, height): (usize, usize),
        size: TxSize,
    ) {
        let above = self.above.index(0, column);
        set_few(&mut self.above.tx_sizes, above, width, size.width() as u8);
        let left = self.left.index(0, row);
        set_few(&mut self.left.tx_sizes, left, height, size.height() as u8);
    }

    /// Reads whether to split a transform, up to twice.
    fn read_tx_tree(
        &mut self,
        block: &mut Block,
        row: usize,
        column: usize,
        size: TxSize,
        depth: usize,
    ) {
        let frame_size = &self.frame.header.size;
        if row >= frame_size.mi_rows || column >= frame_size.mi_cols {
            return;
        }
        let split = size != TxSize::T4x4 && depth < 2 && {
            let above = self.above.tx_sizes[self.above.index(0, column)];
            let left = self.left.tx_sizes[self.left.index(0, row)];
            let context = split_context(block.info.size, size, above, left);
            self.symbols.flag(&mut self.cdfs.modes.txfm_split[context])
        };
        if !split {
            self.set_tx_size(row, column, (size.width4(), size.height4()), size);
            block.tx_size = size;
            let [row, column] = [row - block.row, column - block.column].map(|place| place as u8);
            self.plan.parts.push(TransformPart { row, column, size });
            return;
        }
        let part = size.split();
        for y in (0..size.height4()).step_by(part.height4()) {
            for x in (0..size.width4()).step_by(part.width4()) {
                self.read_tx_tree(block, row + y, column + x, part, depth + 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_are_decoded() {
        for count in 1..=8 {
            for predicted in 0..count {
                let coded = |segment| code_segment(segment, predicted, count);
                assert_eq!(coded(predicted), 0);
                for segment in 0..count {
                    assert_eq!(decode_segment(coded(segment), predicted, count), Some(segment));
                }
                let mut all: Vec<u8> = (0..count).map(coded).collect();
                all.sort_unstable();
                assert_eq!(all, Vec::from_iter(0..count));
            }
        }
    }

    #[test]
    fn segments_are_predicted() {
        let predict = |above, left, corner| predict_segment(above, left, corner);
        assert_eq!(predict(None, None, None), (0, 0));
        assert_eq!(predict(Some(3), None, None), (3, 0));
        assert_eq!(predict(None, Some(5), None), (5, 0));
        assert_eq!(predict(Some(3), Some(5), Some(3)), (3, 1));
        assert_eq!(predict(Some(3), Some(5), Some(5)), (5, 1));
        assert_eq!(predict(Some(3), Some(3), Some(5)), (3, 1));
        assert_eq!(predict(Some(3), Some(5), Some(7)), (5, 0));
        assert_eq!(predict(Some(3), Some(3), Some(3)), (3, 2));
    }
}
