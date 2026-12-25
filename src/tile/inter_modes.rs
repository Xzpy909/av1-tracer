//! Reading how blocks are predicted from other frames.

use super::candidates::Candidates;
use super::{Block, Tile};
use crate::block::{mode, BlockSize, Mv};
use crate::error::{DecodeError, Result};
use crate::header::{
    Feature, MotionKind, ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME, INTRA_FRAME,
    LAST2_FRAME, LAST3_FRAME, LAST_FRAME, NONE,
};
use crate::predict::inter::BILINEAR;

/// How the motion of a block is described.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MotionMode {
    /// All samples move by the same vector.
    #[default]
    Simple,
    /// The edges are mixed with predictions that use the vectors of the neighbors.
    Overlapped,
    /// The block is also rotated, scaled or sheared.
    Warped,
}

/// How the two predictions of a block are combined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Compound {
    #[default]
    Average,
    /// The closer frame has more weight.
    Distance,
    /// Each prediction is used on one side of a line.
    Wedge { index: usize, sign: bool },
    /// The weights depend on the difference between the predictions.
    Difference { inverse: bool },
}

/// An intra prediction that is mixed with the inter prediction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InterIntra {
    pub mode: u8,
    /// Which line separates the predictions. Without one, the intra prediction fades out.
    pub wedge: Option<usize>,
}

impl Tile<'_> {
    pub(super) fn read_inter_frame_mode_info(&mut self, block: &mut Block) -> Result<()> {
        let header = self.frame.header;
        self.read_inter_segment(block, true)?;
        self.read_skip_mode(block);
        if block.info.skip_mode {
            block.info.skip = true;
        } else {
            self.read_skip(block);
        }
        if !header.segmentation.before_skip {
            self.read_inter_segment(block, false)?;
        }
        block.lossless = header.lossless[usize::from(block.info.segment_id)];
        self.read_cdef(block);
        self.read_deltas(block);
        self.read_is_inter(block);
        if block.info.is_inter {
            self.read_inter_block(block)
        } else {
            let group = block.info.size.group();
            block.info.mode = self.symbols.symbol(&mut self.cdfs.modes.y_mode[group]) as u8;
            self.read_intra_details(block);
            Ok(())
        }
    }

    /// Reads the segment, either before or after it is known whether the block is skipped.
    fn read_inter_segment(&mut self, block: &mut Block, before_skip: bool) -> Result<()> {
        let segmentation = &self.frame.header.segmentation;
        if !segmentation.enabled {
            return Ok(());
        }
        if !segmentation.update_map {
            block.info.segment_id = self.previous_segment(block);
            return Ok(());
        }
        if before_skip && !segmentation.before_skip {
            return Ok(());
        }
        let (width, height) = (block.info.size.width4(), block.info.size.height4());
        let (above, left) = (self.above.index(0, block.column), self.left.index(0, block.row));
        let mut is_predicted = false;
        if segmentation.temporal_update && (before_skip || !block.info.skip) {
            let context = usize::from(self.above.segment_predicted[above])
                + usize::from(self.left.segment_predicted[left]);
            let cdf = &mut self.cdfs.modes.segment_id_predicted[context];
            is_predicted = self.symbols.flag(cdf);
        }
        block.info.segment_id =
            if is_predicted { self.previous_segment(block) } else { self.read_segment(block)? };
        self.above.segment_predicted[above..][..width].fill(is_predicted);
        self.left.segment_predicted[left..][..height].fill(is_predicted);
        Ok(())
    }

    /// The smallest segment number that an earlier frame had in this area.
    fn previous_segment(&self, block: &Block) -> u8 {
        let Some(previous) = self.frame.previous_segments else { return 0 };
        let size = &self.frame.header.size;
        let rows = block.row..(block.row + block.info.size.height4()).min(size.mi_rows);
        let columns = block.column..(block.column + block.info.size.width4()).min(size.mi_cols);
        rows.flat_map(|row| previous.row(row, columns.clone())).copied().min().unwrap_or(0)
    }

    /// Reads whether the block uses the two closest frames, without any further details.
    fn read_skip_mode(&mut self, block: &mut Block) {
        let header = self.frame.header;
        let size = block.info.size;
        let segment = block.info.segment_id;
        let is_special = [Feature::Skip, Feature::Reference, Feature::GlobalMotion]
            .into_iter()
            .any(|feature| header.segmentation.has(segment, feature));
        if header.skip_mode.is_none() || is_special || size.width() < 8 || size.height() < 8 {
            return;
        }
        let context = block.neighbors.skip_mode_context();
        block.info.skip_mode = self.symbols.flag(&mut self.cdfs.modes.skip_mode[context]);
    }

    fn read_is_inter(&mut self, block: &mut Block) {
        let segmentation = &self.frame.header.segmentation;
        let segment = block.info.segment_id;
        block.info.is_inter = if block.info.skip_mode {
            true
        } else if let Some(reference) = segmentation.feature(segment, Feature::Reference) {
            reference != i32::from(INTRA_FRAME)
        } else if segmentation.has(segment, Feature::GlobalMotion) {
            true
        } else {
            let context = block.neighbors.is_inter_context();
            self.symbols.flag(&mut self.cdfs.modes.is_inter[context])
        };
    }

    fn read_inter_block(&mut self, block: &mut Block) -> Result<()> {
        let header = self.frame.header;
        let segmentation = &header.segmentation;
        let segment = block.info.segment_id;
        self.read_references(block);
        let candidates = self.surroundings().find_candidates(block.located());
        let is_compound = block.info.is_compound();

        block.info.mode = if block.info.skip_mode {
            mode::NEAREST_NEAREST_MV
        } else if segmentation.has(segment, Feature::Skip)
            || segmentation.has(segment, Feature::GlobalMotion)
        {
            mode::GLOBAL_MV
        } else {
            self.read_inter_mode(&candidates, is_compound)
        };
        let index = self.read_candidate_index(block.info.mode, &candidates);
        for list in 0..1 + usize::from(is_compound) {
            let single_mode = single_mode(block.info.mode, list);
            let position = match single_mode {
                mode::NEAREST_MV => 0,
                mode::NEW_MV if candidates.count <= 1 => 0,
                _ => index,
            };
            block.info.mv[list] = match single_mode {
                mode::GLOBAL_MV => candidates.global[list],
                mode::NEW_MV => {
                    let difference = self.read_mv(0);
                    add_vectors(candidates.vectors(position)[list], difference)?
                }
                _ => candidates.vectors(position)[list],
            };
        }

        self.read_inter_intra(block);
        self.read_motion_mode(block);
        self.read_compound(block);
        self.read_filters(block);
        Ok(())
    }

    fn read_references(&mut self, block: &mut Block) {
        let header = self.frame.header;
        let segment = block.info.segment_id;
        let size = block.info.size;
        if let (true, Some(references)) = (block.info.skip_mode, header.skip_mode) {
            block.info.references = references;
            return;
        }
        if let Some(reference) = header.segmentation.feature(segment, Feature::Reference) {
            block.info.references = [reference as i8, NONE];
            return;
        }
        if header.segmentation.has(segment, Feature::Skip)
            || header.segmentation.has(segment, Feature::GlobalMotion)
        {
            block.info.references = [LAST_FRAME, NONE];
            return;
        }
        let neighbors = &block.neighbors;
        let counts = neighbors.reference_counts();
        let may_be_compound = header.reference_select && size.width4().min(size.height4()) >= 2;
        let modes = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        if may_be_compound && symbols.flag(&mut modes.comp_mode[neighbors.compound_context()]) {
            let is_two_directions =
                symbols.flag(&mut modes.comp_ref_type[neighbors.direction_context()]);
            block.info.references = if is_two_directions {
                let cdfs = &mut modes.comp_ref;
                let first = if symbols.flag(&mut cdfs[counts.last3_or_golden()][0]) {
                    if symbols.flag(&mut cdfs[counts.golden()][2]) {
                        GOLDEN_FRAME
                    } else {
                        LAST3_FRAME
                    }
                } else if symbols.flag(&mut cdfs[counts.last2()][1]) {
                    LAST2_FRAME
                } else {
                    LAST_FRAME
                };
                let cdfs = &mut modes.comp_bwd_ref;
                let second = if symbols.flag(&mut cdfs[counts.altref()][0]) {
                    ALTREF_FRAME
                } else if symbols.flag(&mut cdfs[counts.altref2()][1]) {
                    ALTREF2_FRAME
                } else {
                    BWDREF_FRAME
                };
                [first, second]
            } else {
                let cdfs = &mut modes.uni_comp_ref;
                if symbols.flag(&mut cdfs[counts.future()][0]) {
                    [BWDREF_FRAME, ALTREF_FRAME]
                } else if !symbols.flag(&mut cdfs[counts.not_last2()][1]) {
                    [LAST_FRAME, LAST2_FRAME]
                } else if symbols.flag(&mut cdfs[counts.golden()][2]) {
                    [LAST_FRAME, GOLDEN_FRAME]
                } else {
                    [LAST_FRAME, LAST3_FRAME]
                }
            };
            return;
        }
        let cdfs = &mut modes.single_ref;
        let reference = if symbols.flag(&mut cdfs[counts.future()][0]) {
            if symbols.flag(&mut cdfs[counts.altref()][1]) {
                ALTREF_FRAME
            } else if symbols.flag(&mut cdfs[counts.altref2()][5]) {
                ALTREF2_FRAME
            } else {
                BWDREF_FRAME
            }
        } else if symbols.flag(&mut cdfs[counts.last3_or_golden()][2]) {
            if symbols.flag(&mut cdfs[counts.golden()][4]) {
                GOLDEN_FRAME
            } else {
                LAST3_FRAME
            }
        } else if symbols.flag(&mut cdfs[counts.last2()][3]) {
            LAST2_FRAME
        } else {
            LAST_FRAME
        };
        block.info.references = [reference, NONE];
    }

    fn read_inter_mode(&mut self, candidates: &Candidates, is_compound: bool) -> u8 {
        let modes = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        if is_compound {
            const CONTEXTS: [[u8; 5]; 3] = [[0, 1, 1, 1, 1], [1, 2, 3, 4, 4], [4, 4, 5, 6, 7]];
            let context = CONTEXTS[candidates.ref_mv_context / 2][candidates.new_mv_context.min(4)];
            let cdf = &mut modes.compound_mode[usize::from(context)];
            return mode::NEAREST_NEAREST_MV + symbols.symbol(cdf) as u8;
        }
        if !symbols.flag(&mut modes.new_mv[candidates.new_mv_context]) {
            mode::NEW_MV
        } else if !symbols.flag(&mut modes.zero_mv[candidates.zero_mv_context]) {
            mode::GLOBAL_MV
        } else if !symbols.flag(&mut modes.ref_mv[candidates.ref_mv_context]) {
            mode::NEAREST_MV
        } else {
            mode::NEAR_MV
        }
    }

    /// Reads which candidate to use.
    fn read_candidate_index(&mut self, block_mode: u8, candidates: &Candidates) -> usize {
        let first = match block_mode {
            mode::NEW_MV | mode::NEW_NEW_MV => 0,
            mode::NEAR_MV | mode::NEAR_NEAR_MV | mode::NEAR_NEW_MV | mode::NEW_NEAR_MV => 1,
            _ => return 0,
        };
        for index in first..first + 2 {
            if candidates.count <= index + 1 {
                // There is nothing to choose from.
                return index;
            }
            let context = candidates.drl_context(index);
            if !self.symbols.flag(&mut self.cdfs.modes.drl_mode[context]) {
                return index;
            }
        }
        first + 2
    }

    /// Reads the difference between a motion vector and its candidate.
    pub(super) fn read_mv(&mut self, context: usize) -> [i32; 2] {
        let joint = self.symbols.symbol(&mut self.cdfs.modes.mv[context].joint);
        let row = if joint & 2 != 0 { self.read_mv_component(context, 0) } else { 0 };
        let col = if joint & 1 != 0 { self.read_mv_component(context, 1) } else { 0 };
        [row, col]
    }

    fn read_mv_component(&mut self, context: usize, component: usize) -> i32 {
        let header = self.frame.header;
        let cdfs = &mut self.cdfs.modes.mv[context].components[component];
        let symbols = &mut self.symbols;
        let is_negative = symbols.flag(&mut cdfs.sign);
        let class = symbols.symbol(&mut cdfs.class);
        let integer;
        let mut fraction = 3;
        let mut high_precision = 1;
        if class == 0 {
            integer = symbols.symbol(&mut cdfs.class0_bit);
            if !header.integer_mv {
                fraction = symbols.symbol(&mut cdfs.class0_fr[integer]);
            }
            if header.high_precision_mv {
                high_precision = symbols.symbol(&mut cdfs.class0_hp);
            }
        } else {
            let bits = (0..class).map(|i| symbols.symbol(&mut cdfs.bits[i]) << i).sum::<usize>();
            integer = (1 << class) + bits;
            if !header.integer_mv {
                fraction = symbols.symbol(&mut cdfs.fr);
            }
            if header.high_precision_mv {
                high_precision = symbols.symbol(&mut cdfs.hp);
            }
        }
        let magnitude = (integer * 8 + fraction * 2 + high_precision + 1) as i32;
        if is_negative {
            -magnitude
        } else {
            magnitude
        }
    }

    /// Reads whether an intra prediction is mixed in.
    fn read_inter_intra(&mut self, block: &mut Block) {
        let size = block.info.size;
        let is_allowed = self.frame.sequence.interintra
            && !block.info.skip_mode
            && !block.info.is_compound()
            && (BlockSize::B8x8..=BlockSize::B32x32).contains(&size);
        let modes = &mut self.cdfs.modes;
        if !is_allowed || !self.symbols.flag(&mut modes.inter_intra[size.group() - 1]) {
            return;
        }
        const MODES: [u8; 4] = [mode::DC, mode::V, mode::H, mode::SMOOTH];
        let mode = MODES[self.symbols.symbol(&mut modes.inter_intra_mode[size.group() - 1])];
        let has_wedge = self.symbols.flag(&mut modes.wedge_inter_intra[size as usize]);
        let wedge = has_wedge.then(|| self.symbols.symbol(&mut modes.wedge_index[size as usize]));
        block.info.references[1] = INTRA_FRAME;
        block.inter_intra = Some(InterIntra { mode, wedge });
    }

    fn read_motion_mode(&mut self, block: &mut Block) {
        let header = self.frame.header;
        let size = block.info.size;
        let [reference, other] = block.info.references;
        let is_global = !header.integer_mv
            && matches!(block.info.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV)
            && header.global_motion[reference as usize].kind > MotionKind::Translation;
        if block.info.skip_mode
            || !header.motion_mode_switchable
            || size.width().min(size.height()) < 8
            || is_global
            || other != NONE
            || !self.surroundings().has_inter_neighbors(block.located())
        {
            return;
        }
        block.warp_samples = self.surroundings().find_warp_samples(block.located());
        let may_warp = !header.integer_mv
            && !block.warp_samples.as_slice().is_empty()
            && header.warped_motion
            && !self.frame.scales[reference as usize].is_scaled();
        let modes = &mut self.cdfs.modes;
        let mode = if may_warp {
            self.symbols.symbol(&mut modes.motion_mode[size as usize])
        } else {
            self.symbols.symbol(&mut modes.use_obmc[size as usize])
        };
        block.motion_mode = [MotionMode::Simple, MotionMode::Overlapped, MotionMode::Warped][mode];
    }

    /// Reads how two predictions are combined.
    fn read_compound(&mut self, block: &mut Block) {
        block.info.compound_idx = true;
        if block.info.skip_mode || !block.info.is_compound() {
            return;
        }
        let sequence = self.frame.sequence;
        let size = block.info.size;
        let modes = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        if sequence.masked_compound {
            let context = block.neighbors.mask_context();
            block.info.comp_group_idx = symbols.flag(&mut modes.comp_group_idx[context]);
        }
        if !block.info.comp_group_idx {
            if sequence.distance_weights {
                let header = self.frame.header;
                let [first, second] = block.info.references.map(|reference| {
                    let hint = header.order_hints[reference as usize];
                    sequence.relative_distance(hint, header.order_hint).abs()
                });
                let context = block.neighbors.weight_context(first == second);
                block.info.compound_idx = symbols.flag(&mut modes.compound_idx[context]);
                if !block.info.compound_idx {
                    block.compound = Compound::Distance;
                }
            }
            return;
        }
        let is_wedge = size.has_wedges() && !symbols.flag(&mut modes.compound_type[size as usize]);
        block.compound = if is_wedge {
            let index = symbols.symbol(&mut modes.wedge_index[size as usize]);
            Compound::Wedge { index, sign: symbols.bit() }
        } else {
            Compound::Difference { inverse: symbols.bit() }
        };
    }

    /// Reads the interpolation filters.
    fn read_filters(&mut self, block: &mut Block) {
        let header = self.frame.header;
        if let Some(filter) = header.interpolation {
            block.info.filters = [filter; 2];
            return;
        }
        let size = block.info.size;
        let references = block.info.references;
        let is_translation = |reference: i8| {
            header.global_motion[reference as usize].kind == MotionKind::Translation
        };
        let is_large = size.width().min(size.height()) >= 8;
        let is_needed = match block.info.mode {
            _ if block.info.skip_mode || block.motion_mode == MotionMode::Warped => false,
            mode::GLOBAL_MV if is_large => is_translation(references[0]),
            mode::GLOBAL_GLOBAL_MV if is_large => references.into_iter().any(is_translation),
            _ => true,
        };
        if !is_needed {
            return;
        }
        let has_two = self.frame.sequence.dual_filter;
        for direction in 0..if has_two { 2 } else { 1 } {
            let context = block.neighbors.filter_context(references, direction);
            let cdf = &mut self.cdfs.modes.interp_filter[context];
            block.info.filters[direction] = self.symbols.symbol(cdf) as u8;
        }
        if !has_two {
            block.info.filters[1] = block.info.filters[0];
        }
    }

    /// Reads a vector that points to another place in the same frame.
    pub(super) fn read_block_copy(&mut self, block: &mut Block) -> Result<()> {
        block.info.is_inter = true;
        block.info.filters = [BILINEAR; 2];
        let candidates = self.surroundings().find_candidates(block.located());
        let superblock = if self.frame.sequence.superblock_128 { 128 } else { 64 };
        let mut predicted = candidates.vectors(0)[0];
        if predicted == Mv::ZERO {
            predicted = candidates.vectors(1)[0];
        }
        if predicted == Mv::ZERO {
            predicted = if block.row < self.rows.start + superblock / 4 {
                Mv::new(0, -(superblock as i32 + 256) * 8)
            } else {
                Mv::new(-(superblock as i32) * 8, 0)
            };
        }
        let difference = self.read_mv(1);
        let mv = add_vectors(predicted, difference)?;
        block.info.mv[0] = mv;
        self.check_block_copy(block, superblock)
            .then_some(())
            .ok_or(DecodeError::Invalid("a block is copied from a place that is not decoded yet"))
    }

    /// Whether the source of a copied block has been decoded long enough ago.
    fn check_block_copy(&self, block: &Block, superblock: usize) -> bool {
        let mv = block.info.mv[0];
        let size = block.info.size;
        let (width, height) = (size.width() as i32, size.height() as i32);
        if mv.row % 8 != 0 || mv.col % 8 != 0 {
            return false;
        }
        let top = block.row as i32 * 4 + i32::from(mv.row / 8);
        let left = block.column as i32 * 4 + i32::from(mv.col / 8);
        let (bottom, right) = (top + height, left + width);
        // Small blocks also stand for the color samples of their neighbors.
        let extra_x = if block.has_chroma && width < 8 && self.shift_x > 0 { 4 } else { 0 };
        let extra_y = if block.has_chroma && height < 8 && self.shift_y > 0 { 4 } else { 0 };
        if top - extra_y < self.rows.start as i32 * 4
            || left - extra_x < self.columns.start as i32 * 4
            || bottom > self.rows.end as i32 * 4
            || right > self.columns.end as i32 * 4
        {
            return false;
        }
        let row = (block.row * 4 / superblock) as i32;
        let source_row = (bottom - 1) / superblock as i32;
        let column = (block.column / 16) as i32;
        let source_column = (right - 1) >> 6;
        let per_row = (self.columns.len() as i32 - 1) / 16 + 1;
        const DELAY: i32 = 4;
        if source_row * per_row + source_column >= row * per_row + column - DELAY {
            return false;
        }
        let gradient = 1 + DELAY + i32::from(superblock == 128);
        source_row <= row && source_column < column - DELAY + gradient * (row - source_row)
    }
}

/// How one of the vectors of a block is written.
fn single_mode(block_mode: u8, list: usize) -> u8 {
    use mode::*;
    let modes = match block_mode {
        NEAREST_NEAREST_MV => [NEAREST_MV, NEAREST_MV],
        NEAR_NEAR_MV => [NEAR_MV, NEAR_MV],
        NEAREST_NEW_MV => [NEAREST_MV, NEW_MV],
        NEW_NEAREST_MV => [NEW_MV, NEAREST_MV],
        NEAR_NEW_MV => [NEAR_MV, NEW_MV],
        NEW_NEAR_MV => [NEW_MV, NEAR_MV],
        GLOBAL_GLOBAL_MV => [GLOBAL_MV, GLOBAL_MV],
        NEW_NEW_MV => [NEW_MV, NEW_MV],
        single => [single, single],
    };
    modes[list]
}

/// Adds a difference to a vector. The result has to stay below 2048 samples.
fn add_vectors(mv: Mv, [row, col]: [i32; 2]) -> Result<Mv> {
    let row = i32::from(mv.row) + row;
    let col = i32::from(mv.col) + col;
    if row.abs() >= 1 << 14 || col.abs() >= 1 << 14 {
        return Err(DecodeError::Invalid("a motion vector is too long"));
    }
    Ok(Mv::new(row, col))
}
