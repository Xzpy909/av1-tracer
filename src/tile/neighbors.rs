//! What the blocks above and to the left of a block say about it: they select the probabilities
//! for how it is predicted.

use crate::block::{flag, BlockInfo};
use crate::header::{
    ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME, LAST2_FRAME, LAST3_FRAME, LAST_FRAME,
    NONE,
};
use std::hint::select_unpredictable as select;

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

    pub fn reference_contexts(&self) -> ReferenceContexts {
        let weights = |other: &Option<BlockInfo>| {
            let [first, second] = other.as_ref().map_or([NONE; 2], |b| b.references);
            WEIGHTS[(first + 1) as usize % 16] + WEIGHTS[(second + 1) as usize % 16]
        };
        let sums = weights(&self.above) + weights(&self.left);
        // The upper bits tell whether a sum is at least 4, and whether it is larger.
        let bits = |offset: u64| (sums + offset * EACH) >> 7 & EACH;
        ReferenceContexts(bits(128 - 4) + bits(128 - 5))
    }

    /// For whether the block has two reference frames.
    pub fn compound_context(&self) -> usize {
        // There is a row for each kind of block above: none, one frame in the past, one in the
        // future, intra, and compound. The columns are for those to the left.
        const CONTEXTS: [[u8; 8]; 8] = [
            [1, 0, 1, 0, 3, 0, 0, 0],
            [0, 0, 1, 0, 2, 0, 0, 0],
            [1, 1, 0, 1, 3, 0, 0, 0],
            [0, 0, 1, 0, 3, 0, 0, 0],
            [3, 2, 3, 3, 4, 0, 0, 0],
            [0; 8],
            [0; 8],
            [0; 8],
        ];
        let kind = |other: &Option<BlockInfo>| {
            other.as_ref().map_or(0, |b| {
                let single = select(is_future(b.references[0]), 2, 1);
                select(b.is_compound(), 4, select(b.is_intra(), 3, single))
            })
        };
        usize::from(CONTEXTS[kind(&self.above) % 8][kind(&self.left) % 8])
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
        // The filter that both have, or the one that is known, by those to the left and above
        const CONTEXTS: [[u8; 4]; 4] = [[0, 3, 3, 0], [3, 1, 3, 1], [3, 3, 2, 2], [0, 1, 2, 3]];
        let filter = |other: &Option<BlockInfo>| {
            other.as_ref().map_or(3, |b| {
                let [first, second] = b.references.map(|other| other == references[0]);
                select(first | second, usize::from(b.filters()[direction]), 3)
            })
        };
        let context = CONTEXTS[filter(&self.left) % 4][filter(&self.above) % 4];
        usize::from(context) + 8 * direction + 4 * usize::from(references[1] >= LAST_FRAME)
    }
}

/// Two groups of reference frames for each step on the way to those of a block.
const GROUPS: [(&[i8], &[i8]); 7] = [
    (
        &[LAST_FRAME, LAST2_FRAME, LAST3_FRAME, GOLDEN_FRAME],
        &[BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME],
    ),
    (&[LAST_FRAME, LAST2_FRAME], &[LAST3_FRAME, GOLDEN_FRAME]),
    (&[LAST_FRAME], &[LAST2_FRAME]),
    (&[LAST3_FRAME], &[GOLDEN_FRAME]),
    (&[BWDREF_FRAME, ALTREF2_FRAME], &[ALTREF_FRAME]),
    (&[BWDREF_FRAME], &[ALTREF2_FRAME]),
    (&[LAST2_FRAME], &[LAST3_FRAME, GOLDEN_FRAME]),
];

/// A one in each byte
const EACH: u64 = u64::from_ne_bytes([1; 8]);

/// For each reference frame from `NONE` on a number with a byte for each of the groups: 2 if the frame
/// is in the first group, 0 if it is in the second, and otherwise 1.
const WEIGHTS: [u64; 16] = {
    const fn has(group: &[i8], frame: i8) -> bool {
        let mut i = 0;
        while i < group.len() {
            if group[i] == frame {
                return true;
            }
            i += 1;
        }
        false
    }
    let mut weights = [EACH; 16];
    let mut step = 0;
    while step < GROUPS.len() {
        let mut frame = LAST_FRAME;
        while frame <= ALTREF_FRAME {
            let weight = &mut weights[(frame + 1) as usize];
            *weight += (has(GROUPS[step].0, frame) as u64) << (8 * step);
            *weight -= (has(GROUPS[step].1, frame) as u64) << (8 * step);
            frame += 1;
        }
        step += 1;
    }
    weights
};

/// A context for each step on the way to the reference frames of a block. It says which of two groups
/// of frames the blocks above and to the left use more often: 2 if it is the first, 0 if it is the
/// second, and 1 if both are equally common.
#[derive(Clone, Copy)]
pub(crate) struct ReferenceContexts(u64);

impl ReferenceContexts {
    fn context(self, step: usize) -> usize {
        usize::from((self.0 >> (8 * step)) as u8)
    }

    pub fn future(self) -> usize {
        self.context(0)
    }

    pub fn last3_or_golden(self) -> usize {
        self.context(1)
    }

    pub fn last2(self) -> usize {
        self.context(2)
    }

    pub fn golden(self) -> usize {
        self.context(3)
    }

    pub fn altref(self) -> usize {
        self.context(4)
    }

    pub fn altref2(self) -> usize {
        self.context(5)
    }

    /// For the second of two frames in the past, if the first is the last one.
    pub fn not_last2(self) -> usize {
        self.context(6)
    }
}

fn is_future(reference: i8) -> bool {
    reference >= BWDREF_FRAME
}
