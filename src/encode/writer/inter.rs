//! Writing how blocks are predicted from other frames.

use super::BlockWriter;
use crate::block::{mode, BlockSize, Mv};
use crate::cdf::{MvCdfs, MvComponentCdfs};
use crate::encode::plan::{InterMode, PlannedBlock};
use crate::encode::symbol::SymbolSink;
use crate::header::{
    FrameHeader, ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME, INTRA_FRAME, LAST2_FRAME,
    LAST3_FRAME, LAST_FRAME,
};
use crate::tile::neighbors::Neighbors;

impl<S: SymbolSink> BlockWriter<'_, S> {
    pub fn neighbors(&self, block: &PlannedBlock) -> Neighbors {
        self.surroundings.neighbors(block.row, block.column)
    }

    /// Writes whether a block is predicted from another frame or place, if this is possible.
    pub fn is_inter(&mut self, block: &PlannedBlock) {
        let is_inter = block.inter.is_some();
        if self.frame.inter.is_some() {
            let context = self.neighbors(block).is_inter_context();
            self.symbols.flag(is_inter, &mut self.cdfs.modes.is_inter[context]);
        } else if self.frame.header.intrabc {
            self.symbols.flag(is_inter, &mut self.cdfs.modes.intrabc);
        }
    }

    /// Writes how a block is predicted from another frame or place.
    pub fn inter_mode(&mut self, block: &PlannedBlock, inter: &InterMode) {
        if inter.references[0] == INTRA_FRAME {
            return self.vector_difference(inter.mv[0], inter.predicted[0], 1);
        }
        let neighbors = self.neighbors(block);
        self.references(block.size, inter.references, &neighbors);
        self.motion(inter);
        self.motion_mode(block.size, inter);
        self.filters(block.size, inter, &neighbors);
    }

    /// Writes one or two reference frames.
    pub fn references(&mut self, size: BlockSize, references: [i8; 2], neighbors: &Neighbors) {
        let contexts = neighbors.reference_contexts();
        let modes = &mut self.cdfs.modes;
        let [first, second] = references;
        let is_compound = second >= LAST_FRAME;
        if self.frame.header.reference_select && size.width4().min(size.height4()) >= 2 {
            self.symbols.flag(is_compound, &mut modes.comp_mode[neighbors.compound_context()]);
        }
        if !is_compound {
            let cdfs = &mut modes.single_ref;
            let mut flag = |value: bool, context: usize, index: usize| {
                self.symbols.flag(value, &mut cdfs[context][index]);
            };
            flag(first >= BWDREF_FRAME, contexts.future(), 0);
            if first >= BWDREF_FRAME {
                flag(first == ALTREF_FRAME, contexts.altref(), 1);
                if first != ALTREF_FRAME {
                    flag(first == ALTREF2_FRAME, contexts.altref2(), 5);
                }
            } else {
                flag(first >= LAST3_FRAME, contexts.last3_or_golden(), 2);
                if first >= LAST3_FRAME {
                    flag(first == GOLDEN_FRAME, contexts.golden(), 4);
                } else {
                    flag(first == LAST2_FRAME, contexts.last2(), 3);
                }
            }
            return;
        }
        let is_two_directions = first < BWDREF_FRAME && second >= BWDREF_FRAME;
        let cdf = &mut modes.comp_ref_type[neighbors.direction_context()];
        self.symbols.flag(is_two_directions, cdf);
        if is_two_directions {
            let cdfs = &mut modes.comp_ref;
            let is_far = first >= LAST3_FRAME;
            self.symbols.flag(is_far, &mut cdfs[contexts.last3_or_golden()][0]);
            if is_far {
                self.symbols.flag(first == GOLDEN_FRAME, &mut cdfs[contexts.golden()][2]);
            } else {
                self.symbols.flag(first == LAST2_FRAME, &mut cdfs[contexts.last2()][1]);
            }
            let cdfs = &mut modes.comp_bwd_ref;
            self.symbols.flag(second == ALTREF_FRAME, &mut cdfs[contexts.altref()][0]);
            if second != ALTREF_FRAME {
                self.symbols.flag(second == ALTREF2_FRAME, &mut cdfs[contexts.altref2()][1]);
            }
        } else {
            let cdfs = &mut modes.uni_comp_ref;
            self.symbols.flag(first == BWDREF_FRAME, &mut cdfs[contexts.future()][0]);
            if first != BWDREF_FRAME {
                self.symbols.flag(second != LAST2_FRAME, &mut cdfs[contexts.not_last2()][1]);
                if second != LAST2_FRAME {
                    self.symbols.flag(second == GOLDEN_FRAME, &mut cdfs[contexts.golden()][2]);
                }
            }
        }
    }

    /// Writes the mode and the motion vectors.
    pub fn motion(&mut self, inter: &InterMode) {
        let contexts = &inter.contexts;
        let (new_mv, zero_mv, ref_mv) = (
            usize::from(contexts.new_mv),
            usize::from(contexts.zero_mv),
            usize::from(contexts.ref_mv),
        );
        let modes = &mut self.cdfs.modes;
        if inter.references[1] >= LAST_FRAME {
            let context = mode::compound_context(new_mv, ref_mv);
            let number = usize::from(inter.mode - mode::NEAREST_NEAREST_MV);
            self.symbols.symbol(number, &mut modes.compound_mode[context]);
        } else {
            self.symbols.flag(inter.mode != mode::NEW_MV, &mut modes.new_mv[new_mv]);
            if inter.mode != mode::NEW_MV {
                self.symbols.flag(inter.mode != mode::GLOBAL_MV, &mut modes.zero_mv[zero_mv]);
                if inter.mode != mode::GLOBAL_MV {
                    self.symbols.flag(inter.mode == mode::NEAR_MV, &mut modes.ref_mv[ref_mv]);
                }
            }
        }

        // Which candidate it is
        if let Some(first) = mode::first_candidate(inter.mode) {
            for i in first..first + 2 {
                if usize::from(contexts.count) <= i + 1 {
                    break;
                }
                let goes_on = usize::from(inter.index) > i;
                let context = usize::from(contexts.drl[i]);
                self.symbols.flag(goes_on, &mut modes.drl_mode[context]);
                if !goes_on {
                    break;
                }
            }
        }
        let count = if inter.references[1] >= LAST_FRAME { 2 } else { 1 };
        for list in 0..count {
            if mode::single(inter.mode, list) == mode::NEW_MV {
                self.new_vector(inter.mv[list], inter.predicted[list]);
            }
        }
    }

    /// Writes how the samples of a block move, if there is a choice.
    pub fn motion_mode(&mut self, size: BlockSize, inter: &InterMode) {
        let modes = &mut self.cdfs.modes;
        let mode = inter.motion_mode as usize;
        match inter.motion_modes {
            0 | 1 => {}
            2 => self.symbols.symbol(mode, &mut modes.use_obmc[size as usize]),
            _ => self.symbols.symbol(mode, &mut modes.motion_mode[size as usize]),
        }
    }

    /// Writes a new vector to another frame.
    pub fn new_vector(&mut self, mv: Mv, predicted: Mv) {
        self.vector_difference(mv, predicted, 0);
    }

    /// Writes the difference between a vector and its candidate. `kind` is 1 for vectors in the
    /// same frame, and otherwise 0.
    fn vector_difference(&mut self, mv: Mv, predicted: Mv, kind: usize) {
        let row = i32::from(mv.row) - i32::from(predicted.row);
        let col = i32::from(mv.col) - i32::from(predicted.col);
        if kind == 0 && self.symbols.vector([row, col]) {
            return;
        }
        let cdfs = &mut self.cdfs.modes.mv[kind];
        write_difference(self.symbols, cdfs, self.frame.header, [row, col]);
    }

    /// Writes the interpolation filters.
    pub fn filters(&mut self, size: BlockSize, inter: &InterMode, neighbors: &Neighbors) {
        if self.frame.header.interpolation.is_some() || !inter.has_filters(size) {
            return;
        }
        for direction in 0..if self.frame.sequence.dual_filter { 2 } else { 1 } {
            let context = neighbors.filter_context(inter.references, direction);
            let cdf = &mut self.cdfs.modes.interp_filter[context];
            self.symbols.symbol(usize::from(inter.filters[direction]), cdf);
        }
    }
}

/// Writes a difference between two vectors, which has a vertical and a horizontal part.
fn write_difference(
    symbols: &mut impl SymbolSink,
    cdfs: &mut MvCdfs,
    header: &FrameHeader,
    difference: [i32; 2],
) {
    let joint = usize::from(difference[0] != 0) * 2 + usize::from(difference[1] != 0);
    symbols.symbol(joint, &mut cdfs.joint);
    for (difference, cdfs) in difference.into_iter().zip(&mut cdfs.components) {
        if difference != 0 {
            write_component(symbols, cdfs, header, difference);
        }
    }
}

/// Writes the vertical or the horizontal part of a difference between two vectors. It must not be
/// zero.
fn write_component(
    symbols: &mut impl SymbolSink,
    cdfs: &mut MvComponentCdfs,
    header: &FrameHeader,
    difference: i32,
) {
    symbols.flag(difference < 0, &mut cdfs.sign);
    let size = difference.unsigned_abs() as usize - 1;
    let (integer, fraction, high_precision) = (size >> 3, size >> 1 & 3, size & 1);
    let class = integer.max(1).ilog2() as usize;
    symbols.symbol(class, &mut cdfs.class);
    let (fraction_cdf, high_precision_cdf) = if class == 0 {
        symbols.symbol(integer, &mut cdfs.class0_bit);
        (&mut cdfs.class0_fr[integer], &mut cdfs.class0_hp)
    } else {
        for (i, cdf) in cdfs.bits.iter_mut().enumerate().take(class) {
            symbols.flag(integer >> i & 1 == 1, cdf);
        }
        (&mut cdfs.fr, &mut cdfs.hp)
    };
    if !header.integer_mv {
        symbols.symbol(fraction, fraction_cdf);
    }
    if header.high_precision_mv {
        symbols.symbol(high_precision, high_precision_cdf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::Cdfs;
    use crate::encode::costs::{BitCounter, VectorCosts};
    use crate::encode::tests::Random;
    use crate::encode::{key_frame_header, sequence_header};
    use crate::header::{ChromaLayout, ColorInfo, FrameSize};

    /// The cost of a vector is the sum of the costs of its symbols.
    #[test]
    fn vectors_cost_the_same() {
        let mut random = Random::new(1);
        let mut cdfs = Cdfs::new(0).modes.mv[0].clone();
        let size = FrameSize::new(64, 64);
        let sequence = sequence_header(&size, 8, ChromaLayout::Yuv420, ColorInfo::default());
        let mut header = key_frame_header(&sequence, size, 100);
        for (integer_mv, high_precision_mv) in [(false, false), (false, true), (true, false)] {
            (header.integer_mv, header.high_precision_mv) = (integer_mv, high_precision_mv);
            let mut costs = VectorCosts::default();
            costs.update(&cdfs, &header);
            for i in 0..400 {
                let limit = [9, 40, 1024][i % 3];
                let mut part = || random.below(2 * limit + 1) as i32 - limit as i32;
                let difference = [part(), part()];
                let mut counter = BitCounter::default();
                write_difference(&mut counter, &mut cdfs, &header, difference);
                let mut known = BitCounter::new(&costs);
                assert!(known.vector(difference));
                assert_eq!(known.parts(), counter.parts(), "{difference:?}");
            }
            assert!(!BitCounter::new(&costs).vector([1025, 0]));
        }
    }
}
