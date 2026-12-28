//! What the blocks above and to the left of a block say about it: they select the probabilities
//! for how it is predicted.

use crate::block::{flag, BlockInfo};
use crate::header::{
    ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME, INTRA_FRAME, LAST2_FRAME, LAST3_FRAME,
    LAST_FRAME,
};
use std::cmp::Ordering;

/// The blocks next to the upper left corner of another one, if they are in the same tile.
#[derive(Clone, Copy, Default)]
pub(crate) struct Neighbors {
    pub above: Option<BlockInfo>,
    pub left: Option<BlockInfo>,
}

impl Neighbors {
    fn iter(&self) -> impl Iterator<Item = &BlockInfo> {
        [&self.above, &self.left].into_iter().flatten()
    }

    /// For whether the block has no coefficients.
    pub fn skip_context(&self) -> usize {
        self.iter().filter(|b| b.has(flag::SKIP)).count()
    }

    /// For whether the block uses the two closest frames, without any further details.
    pub fn skip_mode_context(&self) -> usize {
        self.iter().filter(|b| b.has(flag::SKIP_MODE)).count()
    }

    /// For whether the block is predicted from other frames.
    pub fn is_inter_context(&self) -> usize {
        match (self.above.map(|b| b.is_intra()), self.left.map(|b| b.is_intra())) {
            (Some(true), Some(true)) => 3,
            (Some(above), Some(left)) => usize::from(above || left),
            (Some(one), None) | (None, Some(one)) => 2 * usize::from(one),
            (None, None) => 0,
        }
    }

    pub fn reference_counts(&self) -> ReferenceCounts {
        let mut counts = [0; 8];
        for reference in self.iter().flat_map(|b| b.references) {
            if reference > INTRA_FRAME {
                counts[reference as usize] += 1;
            }
        }
        ReferenceCounts(counts)
    }

    /// For whether the block has two reference frames.
    pub fn compound_context(&self) -> usize {
        let single = |b: &BlockInfo| usize::from(is_future(b.references[0]));
        match (&self.above, &self.left) {
            (None, None) => 1,
            (Some(one), None) | (None, Some(one)) => {
                if one.is_compound() {
                    3
                } else {
                    single(one)
                }
            }
            (Some(above), Some(left)) => match (above.is_compound(), left.is_compound()) {
                (false, false) => single(above) ^ single(left),
                (true, true) => 4,
                (false, true) => {
                    2 + usize::from(is_future(above.references[0]) || above.is_intra())
                }
                (true, false) => 2 + usize::from(is_future(left.references[0]) || left.is_intra()),
            },
        }
    }

    /// For whether both reference frames lie in the same direction.
    pub fn direction_context(&self) -> usize {
        /// Whether both reference frames of a compound block lie in the same direction.
        fn has_one_direction(b: &BlockInfo) -> bool {
            b.is_compound() && is_future(b.references[0]) == is_future(b.references[1])
        }
        let one = |b: &BlockInfo| usize::from(has_one_direction(b));
        match (&self.above, &self.left) {
            (Some(above), Some(left)) if !above.is_intra() && !left.is_intra() => {
                let [first, second] = [above.references[0], left.references[0]];
                let is_same = usize::from(is_future(first) == is_future(second));
                match (above.is_compound(), left.is_compound()) {
                    (false, false) => 1 + 2 * is_same,
                    (false, true) if has_one_direction(left) => 3 + is_same,
                    (true, false) if has_one_direction(above) => 3 + is_same,
                    (false, true) | (true, false) => 1,
                    (true, true) => match one(above) + one(left) {
                        0 => 0,
                        1 => 2,
                        _ => 3 + usize::from((first == BWDREF_FRAME) == (second == BWDREF_FRAME)),
                    },
                }
            }
            (Some(above), Some(left)) => {
                if above.is_compound() {
                    1 + 2 * one(above)
                } else if left.is_compound() {
                    1 + 2 * one(left)
                } else {
                    2
                }
            }
            (Some(other), None) | (None, Some(other)) if other.is_compound() => 4 * one(other),
            _ => 2,
        }
    }

    /// For whether two predictions are combined with a mask.
    pub fn mask_context(&self) -> usize {
        self.sum_of_choices(|b| b.has(flag::MASKED), 3).min(5)
    }

    /// For whether two predictions have the same weight. `is_centered` tells whether both frames
    /// are equally far away.
    pub fn weight_context(&self, is_centered: bool) -> usize {
        self.sum_of_choices(|b| b.has(flag::SAME_WEIGHT), 1) + if is_centered { 3 } else { 0 }
    }

    /// Counts how often something was chosen. Blocks with one reference frame count as `altref`
    /// if it is the last one.
    fn sum_of_choices(&self, choice: fn(&BlockInfo) -> bool, altref: usize) -> usize {
        let value = |b: &BlockInfo| match b.is_compound() {
            true => usize::from(choice(b)),
            false if b.references[0] == ALTREF_FRAME => altref,
            false => 0,
        };
        self.iter().map(value).sum()
    }

    /// For the interpolation filter in a direction, by those of the blocks with the same
    /// reference frame.
    pub fn filter_context(&self, references: [i8; 2], direction: usize) -> usize {
        let filter = |other: Option<BlockInfo>| {
            other
                .filter(|b| b.references.contains(&references[0]))
                .map_or(3, |b| usize::from(b.filters()[direction]))
        };
        let context = match (filter(self.left), filter(self.above)) {
            (left, above) if left == above => left,
            (3, above) => above,
            (left, 3) => left,
            _ => 3,
        };
        context + 8 * direction + 4 * usize::from(references[1] >= LAST_FRAME)
    }
}

/// How often the blocks above and to the left use each reference frame. This gives a context for
/// each step on the way to the reference frame of a block.
pub(crate) struct ReferenceCounts([u8; 8]);

impl ReferenceCounts {
    /// A context that says which of two groups of reference frames is more common.
    fn compare(&self, first: &[i8], second: &[i8]) -> usize {
        let sum = |group: &[i8]| group.iter().map(|&frame| self.0[frame as usize]).sum::<u8>();
        match sum(first).cmp(&sum(second)) {
            Ordering::Less => 0,
            Ordering::Equal => 1,
            Ordering::Greater => 2,
        }
    }

    pub fn future(&self) -> usize {
        self.compare(
            &[LAST_FRAME, LAST2_FRAME, LAST3_FRAME, GOLDEN_FRAME],
            &[BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME],
        )
    }

    pub fn last3_or_golden(&self) -> usize {
        self.compare(&[LAST_FRAME, LAST2_FRAME], &[LAST3_FRAME, GOLDEN_FRAME])
    }

    pub fn last2(&self) -> usize {
        self.compare(&[LAST_FRAME], &[LAST2_FRAME])
    }

    pub fn golden(&self) -> usize {
        self.compare(&[LAST3_FRAME], &[GOLDEN_FRAME])
    }

    pub fn altref(&self) -> usize {
        self.compare(&[BWDREF_FRAME, ALTREF2_FRAME], &[ALTREF_FRAME])
    }

    pub fn altref2(&self) -> usize {
        self.compare(&[BWDREF_FRAME], &[ALTREF2_FRAME])
    }

    /// For the second of two frames in the past, if the first is the last one.
    pub fn not_last2(&self) -> usize {
        self.compare(&[LAST2_FRAME], &[LAST3_FRAME, GOLDEN_FRAME])
    }
}

fn is_future(reference: i8) -> bool {
    reference >= BWDREF_FRAME
}
