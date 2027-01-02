//! Reading how blocks are predicted from other frames.

use super::candidates::Candidates;
use super::{Block, Reader};
use crate::block::{flag, mode, BlockSize, Mv};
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
    Wedge { index: u8, sign: bool },
    /// The weights depend on the difference between the predictions.
    Difference { inverse: bool },
}

/// An intra prediction that is mixed with the inter prediction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InterIntra {
    pub mode: u8,
    /// Which line separates the predictions. Without one, the intra prediction fades out.
    pub wedge: Option<u8>,
}

impl Reader<'_> {
    pub(super) fn read_inter_frame_mode_info(&mut self, block: &mut Block) -> Result<()> {
        let header = self.frame.header;
        let segmentation = &header.segmentation;
        if segmentation.enabled {
            self.read_inter_segment(block, true)?;
        }
        self.read_skip_mode(block);
        if block.info.has(flag::SKIP_MODE) {
            block.info.set(flag::SKIP, true);
        } else {
            self.read_skip(block);
        }
        if segmentation.enabled && !segmentation.before_skip {
            self.read_inter_segment(block, false)?;
        }
        block.lossless = header.lossless[usize::from(block.info.segment_id)];
        self.read_cdef(block);
        self.read_deltas(block);
        self.read_is_inter(block);
        if block.info.has(flag::INTER) {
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
        if segmentation.temporal_update && (before_skip || !block.info.has(flag::SKIP)) {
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
        if header.skip_mode.is_none() || size.width() < 8 || size.height() < 8 {
            return;
        }
        if header.segmentation.before_skip {
            let has = |feature| header.segmentation.has(block.info.segment_id, feature);
            if has(Feature::Skip) || has(Feature::Reference) || has(Feature::GlobalMotion) {
                return;
            }
        }
        let context = block.neighbors.skip_mode_context();
        block.info.set(flag::SKIP_MODE, self.symbols.flag(&mut self.cdfs.modes.skip_mode[context]));
    }

    fn read_is_inter(&mut self, block: &mut Block) {
        let segment = block.info.segment_id;
        let segmentation = self.frame.header.segmentation.if_special();
        let reference = segmentation.and_then(|s| s.feature(segment, Feature::Reference));
        let is_inter = if block.info.has(flag::SKIP_MODE) {
            true
        } else if let Some(reference) = reference {
            reference != i32::from(INTRA_FRAME)
        } else if segmentation.is_some_and(|s| s.has(segment, Feature::GlobalMotion)) {
            true
        } else {
            let context = block.neighbors.is_inter_context();
            self.symbols.flag(&mut self.cdfs.modes.is_inter[context])
        };
        block.info.set(flag::INTER, is_inter);
    }

    fn read_inter_block(&mut self, block: &mut Block) -> Result<()> {
        let segment = block.info.segment_id;
        let is_global = self.frame.header.segmentation.if_special().is_some_and(|s| {
            s.has(segment, Feature::Skip) || s.has(segment, Feature::GlobalMotion)
        });
        self.read_references(block, is_global);
        let mut candidates = Candidates::default();
        self.surroundings().find_nearest(block.located(), &mut candidates);
        let is_compound = block.info.is_compound();

        block.info.mode = if block.info.has(flag::SKIP_MODE) {
            mode::NEAREST_NEAREST_MV
        } else if is_global {
            mode::GLOBAL_MV
        } else {
            self.read_inter_mode(&candidates, is_compound)
        };
        if !candidates.are_enough_for(block.info.mode) {
            self.surroundings().find_others(block.located(), &mut candidates);
        }
        let index = self.read_candidate_index(block.info.mode, &candidates);
        for list in 0..1 + usize::from(is_compound) {
            let single_mode = mode::single(block.info.mode, list);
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

    /// Reads the reference frames. Without any of them, `is_global` tells that the segment follows the
    /// motion of the whole frame.
    fn read_references(&mut self, block: &mut Block, is_global: bool) {
        let header = self.frame.header;
        let segment = block.info.segment_id;
        let size = block.info.size;
        if let (true, Some(references)) = (block.info.has(flag::SKIP_MODE), header.skip_mode) {
            block.info.references = references;
            return;
        }
        if let Some(segmentation) = header.segmentation.if_special() {
            let reference = segmentation.feature(segment, Feature::Reference);
            if let Some(reference) = reference.or(is_global.then_some(LAST_FRAME.into())) {
                block.info.references = [reference as i8, NONE];
                return;
            }
        }
        let neighbors = &block.neighbors;
        let contexts = neighbors.reference_contexts();
        let may_be_compound = header.reference_select && size.width4().min(size.height4()) >= 2;
        let modes = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        if may_be_compound && symbols.flag(&mut modes.comp_mode[neighbors.compound_context()]) {
            let is_two_directions =
                symbols.flag(&mut modes.comp_ref_type[neighbors.direction_context()]);
            block.info.references = if is_two_directions {
                let cdfs = &mut modes.comp_ref;
                let first = if symbols.flag(&mut cdfs[contexts.last3_or_golden()][0]) {
                    if symbols.flag(&mut cdfs[contexts.golden()][2]) {
                        GOLDEN_FRAME
                    } else {
                        LAST3_FRAME
                    }
                } else if symbols.flag(&mut cdfs[contexts.last2()][1]) {
                    LAST2_FRAME
                } else {
                    LAST_FRAME
                };
                let cdfs = &mut modes.comp_bwd_ref;
                let second = if symbols.flag(&mut cdfs[contexts.altref()][0]) {
                    ALTREF_FRAME
                } else if symbols.flag(&mut cdfs[contexts.altref2()][1]) {
                    ALTREF2_FRAME
                } else {
                    BWDREF_FRAME
                };
                [first, second]
            } else {
                let cdfs = &mut modes.uni_comp_ref;
                if symbols.flag(&mut cdfs[contexts.future()][0]) {
                    [BWDREF_FRAME, ALTREF_FRAME]
                } else if !symbols.flag(&mut cdfs[contexts.not_last2()][1]) {
                    [LAST_FRAME, LAST2_FRAME]
                } else if symbols.flag(&mut cdfs[contexts.golden()][2]) {
                    [LAST_FRAME, GOLDEN_FRAME]
                } else {
                    [LAST_FRAME, LAST3_FRAME]
                }
            };
            return;
        }
        let cdfs = &mut modes.single_ref;
        let reference = if symbols.flag(&mut cdfs[contexts.future()][0]) {
            if symbols.flag(&mut cdfs[contexts.altref()][1]) {
                ALTREF_FRAME
            } else if symbols.flag(&mut cdfs[contexts.altref2()][5]) {
                ALTREF2_FRAME
            } else {
                BWDREF_FRAME
            }
        } else if symbols.flag(&mut cdfs[contexts.last3_or_golden()][2]) {
            if symbols.flag(&mut cdfs[contexts.golden()][4]) {
                GOLDEN_FRAME
            } else {
                LAST3_FRAME
            }
        } else if symbols.flag(&mut cdfs[contexts.last2()][3]) {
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
            let context =
                mode::compound_context(candidates.new_mv_context, candidates.ref_mv_context);
            let cdf = &mut modes.compound_mode[context];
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
        let Some(first) = mode::first_candidate(block_mode) else { return 0 };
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
            && !block.info.has(flag::SKIP_MODE)
            && !block.info.is_compound()
            && (BlockSize::B8x8..=BlockSize::B32x32).contains(&size);
        let modes = &mut self.cdfs.modes;
        if !is_allowed || !self.symbols.flag(&mut modes.inter_intra[size.group() - 1]) {
            return;
        }
        const MODES: [u8; 4] = [mode::DC, mode::V, mode::H, mode::SMOOTH];
        let mode = MODES[self.symbols.symbol(&mut modes.inter_intra_mode[size.group() - 1])];
        let has_wedge = self.symbols.flag(&mut modes.wedge_inter_intra[size as usize]);
        let index = &mut modes.wedge_index[size as usize];
        let wedge = has_wedge.then(|| self.symbols.symbol(index) as u8);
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
        if block.info.has(flag::SKIP_MODE)
            || !header.motion_mode_switchable
            || size.width().min(size.height()) < 8
            || is_global
            || other != NONE
            || !self.surroundings().has_inter_neighbors(block.located())
        {
            return;
        }
        let may_warp = !header.integer_mv
            && header.warped_motion
            && !self.frame.scales[reference as usize].is_scaled()
            && self.surroundings().has_warp_samples(block.located());
        let modes = &mut self.cdfs.modes;
        let mode = if may_warp {
            self.symbols.symbol(&mut modes.motion_mode[size as usize])
        } else {
            self.symbols.symbol(&mut modes.use_obmc[size as usize])
        };
        block.motion_mode = [MotionMode::Simple, MotionMode::Overlapped, MotionMode::Warped][mode];
        if block.motion_mode == MotionMode::Warped {
            let samples = self.surroundings().find_warp_samples(block.located());
            self.plan.warp_samples.push(samples);
        }
    }

    /// Reads how two predictions are combined.
    fn read_compound(&mut self, block: &mut Block) {
        block.info.set(flag::SAME_WEIGHT, true);
        if block.info.has(flag::SKIP_MODE) || !block.info.is_compound() {
            return;
        }
        let sequence = self.frame.sequence;
        let size = block.info.size;
        let modes = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        if sequence.masked_compound {
            let context = block.neighbors.mask_context();
            block.info.set(flag::MASKED, symbols.flag(&mut modes.comp_group_idx[context]));
        }
        if !block.info.has(flag::MASKED) {
            if sequence.distance_weights {
                let header = self.frame.header;
                let [first, second] = block.info.references.map(|reference| {
                    let hint = header.order_hints[reference as usize];
                    sequence.relative_distance(hint, header.order_hint).abs()
                });
                let context = block.neighbors.weight_context(first == second);
                block.info.set(flag::SAME_WEIGHT, symbols.flag(&mut modes.compound_idx[context]));
                if !block.info.has(flag::SAME_WEIGHT) {
                    block.compound = Compound::Distance;
                }
            }
            return;
        }
        let is_wedge = size.has_wedges() && !symbols.flag(&mut modes.compound_type[size as usize]);
        block.compound = if is_wedge {
            let index = symbols.symbol(&mut modes.wedge_index[size as usize]) as u8;
            Compound::Wedge { index, sign: symbols.bit() }
        } else {
            Compound::Difference { inverse: symbols.bit() }
        };
    }

    /// Reads the interpolation filters.
    fn read_filters(&mut self, block: &mut Block) {
        let header = self.frame.header;
        if let Some(filter) = header.interpolation {
            block.info.set_filters([filter; 2]);
            return;
        }
        let size = block.info.size;
        let references = block.info.references;
        let is_translation = |reference: i8| {
            header.global_motion[reference as usize].kind == MotionKind::Translation
        };
        let is_large = size.width().min(size.height()) >= 8;
        let is_needed = match block.info.mode {
            _ if block.info.has(flag::SKIP_MODE) || block.motion_mode == MotionMode::Warped => {
                false
            }
            mode::GLOBAL_MV if is_large => is_translation(references[0]),
            mode::GLOBAL_GLOBAL_MV if is_large => references.into_iter().any(is_translation),
            _ => true,
        };
        if !is_needed {
            return;
        }
        let has_two = self.frame.sequence.dual_filter;
        let mut filters = [0; 2];
        for direction in 0..if has_two { 2 } else { 1 } {
            let context = block.neighbors.filter_context(references, direction);
            let cdf = &mut self.cdfs.modes.interp_filter[context];
            filters[direction] = self.symbols.symbol(cdf) as u8;
        }
        if !has_two {
            filters[1] = filters[0];
        }
        block.info.set_filters(filters);
    }

    /// Reads a vector that points to another place in the same frame.
    pub(super) fn read_block_copy(&mut self, block: &mut Block) -> Result<()> {
        block.info.set(flag::INTER, true);
        block.info.set_filters([BILINEAR; 2]);
        let predicted = self.surroundings().predict_copy(block.located());
        let difference = self.read_mv(1);
        let mv = add_vectors(predicted, difference)?;
        block.info.mv[0] = mv;
        self.surroundings()
            .allows_copy(block.located(), block.has_chroma, mv)
            .then_some(())
            .ok_or(DecodeError::Invalid("a block is copied from a place that is not decoded yet"))
    }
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
