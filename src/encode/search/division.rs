//! Dividing the squares of images, in all ways that are worth trying.
//!
//! Most of the time goes into other ways to divide squares, and many of them turn out to be of no
//! use. A few signs tell how much one of them will probably save, and how long it takes to find
//! out. The logarithms of both are close to weighted sums of the signs, and so is the logarithm of
//! what it saves in each unit of time. The more has been tried, the more signs there are.
//!
//! The weights come from searches that tried everything in some places, in images of all kinds, with
//! several qualities and speeds. After that, many small changes of them were measured in the
//! encoder itself. For photos, the scores of SSIMULACRA2 and Butteraugli decided this, because
//! people see errors in large blocks better than the cost of a block tells.
//!
//! In videos, this was no better than the simpler guess in the module `worth`.

use super::super::effort::Kind;
use super::super::logarithm::log2;
use super::super::plan::{PlannedBlock, Square};
use super::{Search, Tries};
use crate::tile::Partition;

/// The weights of the signs for squares of all sizes. Each list starts with a number that is always
/// added. Then come the weights for `first_signs`, `Signs::add_block` and `rate_halves`, in this
/// order.
struct Weights {
    /// For trying squares with 16, 32 and 64 samples on each side as a single block
    whole: [&'static [f32]; 3],
    /// For splitting them into quarters after that
    quarters: [&'static [f32]; 3],
    /// For splitting squares with 8, 16, 32 and 64 samples on each side into two halves after that
    halves: [&'static [f32]; 4],
}

/// For photos and drawings.
const PHOTOS: Weights = Weights {
    whole: [
        &[0.31, -0.04, -0.14, 0.79, -0.08, -0.26, -0.01, -0.27, 0.35, 0.7],
        &[-0.45, 0.07, -0.18, 1.34, -0.14, -0.36, -0.01, -0.39, 0.24, 0.98],
        &[-2.38, 0.17, -0.34, 1.33, -0.38, -0.32, 0.03, -0.3, 0.34, 0.26],
    ],
    quarters: [
        &[-12.46, 0.1, 0.1, -0.72, 0.2, -0.22, -0.02, 0.34, 2.08, -0.08, 2.68, -0.16, 1.39],
        &[-9.92, -0.17, 0.22, -0.5, 0.19, -0.76, 0.08, 0.42, 1.02, -0.07, 2.06, -0.15, 1.6],
        &[-4.85, -0.06, 0.2, 0.16, -0.13, -0.65, 0.08, 0.24, 0.38, 0.09, 1.33, -0.12, 0.57],
    ],
    halves: [
        &[
            -15.67, 0.52, 0.21, -0.76, 0.37, -0.61, 0.0, 0.0, 0.0, -0.01, 1.1, -0.23, 0.26, 0.0,
            3.11, 0.0, 0.0, 0.0,
        ],
        &[
            -9.51, 0.3, 0.1, -0.23, 0.13, -0.74, 0.02, 0.09, 1.69, 0.04, -0.47, -0.25, 0.45, -1.38,
            3.29, -22.69, 1.04, -0.42,
        ],
        &[
            -6.26, 0.33, 0.15, 0.07, 0.02, -1.02, 0.07, 0.13, 1.45, 0.08, -0.68, -0.31, 0.3, -1.79,
            2.78, -21.67, 1.1, -0.39,
        ],
        &[
            -5.94, -0.5, 0.17, -0.03, -0.1, -0.07, -0.01, -0.02, 0.37, -0.11, -4.77, -0.26, 0.41,
            -1.47, 5.38, -62.61, 0.0, -0.71,
        ],
    ],
};

/// For images with text.
const SCREENSHOTS: Weights = Weights {
    whole: [
        &[-2.42, -0.34, 0.01, 0.17, -0.2, -0.2, 0.04, 0.04, 0.3, -0.01],
        &[-1.3, -0.23, -0.03, 0.98, -0.32, -0.19, -0.04, -0.05, 0.13, 0.07],
        &[-2.53, 0.78, 0.02, 0.98, -0.31, -0.27, 0.06, -0.2, -1.2, -0.18],
    ],
    quarters: [
        &[-6.99, 0.12, 0.01, -0.64, 0.29, 0.25, -0.01, 0.17, 0.55, -0.07, 1.2, -0.05, -1.31],
        &[-5.25, -0.16, 0.0, -0.22, 0.06, 0.01, 0.01, 0.18, 0.47, 0.0, 0.7, 0.0, -0.64],
        &[-3.9, -0.6, -0.02, -0.26, 0.09, -0.34, 0.04, 0.07, 0.47, 0.23, 0.98, -0.11, -0.66],
    ],
    halves: [
        &[
            -8.53, -0.3, 0.11, -0.62, 0.35, 0.04, -0.05, 0.0, 0.0, 0.0, -0.14, 0.07, -1.33, 0.0,
            1.34, 0.0, 0.0, 0.0,
        ],
        &[
            -6.39, 0.08, -0.06, -0.17, 0.08, 0.01, -0.01, 0.12, 0.12, 0.0, 1.16, -0.1, -0.5, -0.66,
            -0.23, -5.56, 1.34, -0.76,
        ],
        &[
            -6.45, -0.31, -0.1, 0.21, 0.08, -0.27, 0.02, 0.1, 0.56, 0.0, 0.85, -0.1, -0.91, -0.28,
            0.02, -13.24, 1.55, -0.78,
        ],
        &[
            -7.53, 0.17, -0.1, 0.54, 0.21, -0.1, 0.07, 0.0, -2.72, 0.0, 0.25, -0.21, -0.35, 0.56,
            0.05, -14.43, 2.12, -1.01,
        ],
    ],
};

/// How much it can be better or worse to split a square into quarters that stay whole, compared
/// with the best way so far. Beyond this, it makes no difference any more.
const QUARTERS_RANGE: [f32; 2] = [-0.2, 0.4];

/// Hardly any square had a higher cost when the weights were learned, so they only know what is
/// worth trying up to there.
const HIGHEST_COST: f32 = 7.0;

/// What is known about a square, as numbers. The more has been tried, the more of them there are.
#[derive(Clone, Copy, Default)]
struct Signs {
    list: [f32; Self::MOST],
    count: usize,
}

impl Signs {
    /// The largest number of signs.
    const MOST: usize = 17;

    fn add(&mut self, signs: &[f32]) {
        self.list[self.count..][..signs.len()].copy_from_slice(signs);
        self.count += signs.len();
    }

    /// Adds what is known after a square has been tried as a single block. The block is missing if
    /// it costs more than the limit. Then this is the cost.
    ///
    /// 1. The cost
    /// 2. The square of this number
    /// 3. Whether the transforms are smaller than the block
    fn add_block(&mut self, square: Square, block: Option<&PlannedBlock>, cost: f32) {
        let samples = (16 * square.length4().pow(2)) as f32;
        let cost = logarithm(cost / samples).min(HIGHEST_COST);
        let is_split = block.is_some_and(|block| block.tx_size != block.size.max_tx_size());
        self.add(&[cost, cost * cost, number(is_split)]);
    }

    /// The logarithm of what something will probably save in each unit of time.
    fn weigh(&self, weights: &[f32]) -> f32 {
        let (first, weights) = weights.split_first().expect("there is always one");
        assert_eq!(weights.len(), self.count);
        let products = weights.iter().zip(&self.list).map(|(weight, sign)| weight * sign);
        first + products.sum::<f32>()
    }
}

/// What the quarters of a square have in common.
#[derive(Clone, Copy, Default)]
struct Quarters {
    /// Whether the square has been split into quarters. Otherwise nothing is known about them.
    are_known: bool,
    /// In how many rows, and in how many columns, both quarters are single blocks that are predicted
    /// in the same way.
    alike: [f32; 2],
}

impl Search<'_> {
    /// Tries a square of an image as a single block, and then divides it in all ways that are worth
    /// trying.
    pub(super) fn divide(&mut self, tries: &mut Tries) {
        use Partition::{Horizontal, None, Split, Vertical};
        let square = tries.square;
        if !self.allows(square, None) {
            // It is at the end of the image.
            for way in [Split, Horizontal, Vertical] {
                self.try_partition(tries, way);
            }
            return;
        }
        let mut signs = self.first_signs(square);
        if !self.is_block_worth(square, &signs) {
            self.try_partition(tries, Split);
            return;
        }
        self.try_partition(tries, None);
        let whole = tries.comparison.cost;
        let block = tries.comparison.is_current.then(|| {
            let blocks = self.plan.blocks_from(tries.comparison.start);
            blocks[0]
        });
        signs.add_block(square, block.as_ref(), whole);
        // If the block costs more than the limit, quarters are most likely to help.
        let has_quarters =
            square.log2 > 3 && (block.is_none() || self.are_quarters_worth(square, &signs));
        if has_quarters {
            self.try_partition(tries, Split);
        }
        let quarters = self.look_at_quarters(tries, has_quarters);
        let rate = |s: &Self, tries: &Tries, way| s.rate_halves(tries, &signs, &quarters, way);
        let mut ways = [Horizontal, Vertical];
        // The first one can be so good that there is less left for the other.
        if rate(self, tries, Vertical) > rate(self, tries, Horizontal) {
            ways.reverse();
        }
        for way in ways {
            if rate(self, tries, way) > self.effort.halves {
                self.try_partition(tries, way);
            }
        }
        let cost = tries.comparison.cost;
        if square.log2 > 3 {
            if self.effort.uneven_parts.allows(cost, square.length4().pow(2) * 16) {
                self.try_uneven_parts(tries);
            }
        } else if cost < whole {
            // Quarters are only of use if halves are better than the whole block.
            self.try_partition(tries, Split);
        }
    }

    /// Finds out what tells how to divide a square, before anything has been tried. The signs are:
    ///
    /// 1. The quantizer of the image
    /// 2. How much the contrast differs between the quarters
    /// 3. The size of the blocks above and to the left, compared with its own
    /// 4. How much the size differs between those above and those to the left
    /// 5. What the draft says about the cost as a single block
    /// 6. The square of this number
    /// 7. How much this differs between the quarters
    /// 8. The cost as a single block, compared with that of the quarters
    /// 9. How much errors count
    fn first_signs(&mut self, square: Square) -> Signs {
        let length = square.length4();
        let weight =
            self.frame.quality.average_weight(0, (square.row, square.column), (length, length));
        let quantizer = f32::from(self.frame.header.quantization.base_index) / 64.0 - 2.0;
        let [above, left] = self.edges.sizes_around(square);
        // In samples with 8 bits
        let unit = f32::from(1u16 << (self.frame.sequence.info.bit_depth - 8));
        let (lowest, highest) =
            range(self.contrasts.of_quarters(square).map(|value| value / unit.powi(2)));
        self.quality.start_block([weight; 3]);
        let price = self.quality.estimate_prices[0] / (16 * length * length) as f32;
        let [whole, quarters] =
            [0, 1].map(|splits| logarithm(self.draft.parts(square, splits) * price));
        let differences = match square.log2 {
            // Nothing is known about their quarters.
            3 => 0.0,
            _ => {
                let costs = square.quarters().map(|quarter| self.draft.whole(quarter));
                let (lowest, highest) = range(costs.map(|cost| logarithm(4.0 * cost * price)));
                highest - lowest
            }
        };
        let mut signs = Signs::default();
        signs.add(&[
            quantizer,
            log2(highest + 1.0) - log2(lowest + 1.0),
            (above + left) / 2.0,
            (above - left).abs(),
            whole,
            whole * whole,
            differences,
            whole - quarters,
            log2(weight),
        ]);
        signs
    }

    /// Whether it is worth trying a square as a single block, before anything else.
    fn is_block_worth(&self, square: Square, signs: &Signs) -> bool {
        // In most JPEG files, the color planes have only half as many rows and columns. A transform
        // there belongs to 16x16 luma samples.
        if square.log2 == 3 || square.log2 == 4 && self.frame.jpeg_share.is_some() {
            return true;
        }
        signs.weigh(self.weights().whole[square.log2 - 4]) > self.effort.whole
    }

    /// Whether it is worth splitting a square into quarters, after it has been tried as a single
    /// block.
    fn are_quarters_worth(&self, square: Square, signs: &Signs) -> bool {
        square.log2 > 3
            && signs.weigh(self.weights().quarters[square.log2 - 4]) > self.effort.quarters
    }

    /// Looks at the best way to divide a square, after it has been tried as a single block and maybe
    /// as quarters.
    fn look_at_quarters(&self, tries: &Tries, are_known: bool) -> Quarters {
        let blocks = self.plan.blocks_from(tries.comparison.start);
        let quarters = tries.square.quarters().map(|quarter| {
            let is_same = |block: &&PlannedBlock| {
                (block.row, block.column) == (quarter.row, quarter.column)
                    && block.size.width() == block.size.height()
                    && block.size.width_log2() == quarter.log2
            };
            blocks.iter().find(is_same)
        });
        let are_alike = |a: usize, b: usize| {
            let (Some(a), Some(b)) = (quarters[a], quarters[b]) else { return 0.0 };
            number(match (a.inter, b.inter) {
                (Some(a), Some(b)) => (a.references, a.mv) == (b.references, b.mv),
                (None, None) => {
                    a.luma == b.luma && (a.palette_sizes[0] > 0) == (b.palette_sizes[0] > 0)
                }
                _ => false,
            })
        };
        Quarters {
            are_known,
            alike: [are_alike(0, 1) + are_alike(2, 3), are_alike(0, 2) + are_alike(1, 3)],
        }
    }

    /// How much it is worth to split a square into two halves in a certain way, after everything
    /// else has been tried. This has to be more than `Effort::halves`. The signs are:
    ///
    /// 1. Whether the square has been split into quarters
    /// 2. The cost of the best way so far
    /// 3. The cost of four quarters that are single blocks, compared with this
    /// 4. How many of the halves have two quarters that are single blocks and look alike
    /// 5. The same for halves in the other direction
    fn rate_halves(
        &self,
        tries: &Tries,
        signs: &Signs,
        quarters: &Quarters,
        partition: Partition,
    ) -> f32 {
        let square = tries.square;
        let samples = (16 * square.length4().pow(2)) as f32;
        let best = tries.comparison.cost;
        let sum: f32 = tries.parts[Partition::Split as usize].iter().sum();
        let change = match quarters.are_known && sum < f32::INFINITY {
            true => log2(sum.max(1e-3)) - log2(best.max(1e-3)),
            false => 0.0,
        };
        let [mut along, mut across] = quarters.alike;
        if partition == Partition::Vertical {
            (along, across) = (across, along);
        }
        let mut signs = *signs;
        signs.add(&[
            number(quarters.are_known),
            logarithm(best / samples).min(HIGHEST_COST),
            change.clamp(QUARTERS_RANGE[0], QUARTERS_RANGE[1]),
            along,
            across,
        ]);
        signs.weigh(self.weights().halves[square.log2 - 3])
    }

    fn weights(&self) -> &'static Weights {
        match self.effort.kind {
            Kind::Screenshot => &SCREENSHOTS,
            _ => &PHOTOS,
        }
    }
}

/// The logarithm of a cost for each sample.
fn logarithm(cost: f32) -> f32 {
    log2(cost + 1.0 / 512.0) + 6.0
}

fn number(value: bool) -> f32 {
    f32::from(u8::from(value))
}

/// The lowest and the highest value.
fn range(values: [f32; 4]) -> (f32, f32) {
    values.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lowest, highest), &value| {
        (lowest.min(value), highest.max(value))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLES: [&Weights; 2] = [&PHOTOS, &SCREENSHOTS];

    /// What is known about a usual square if its samples cost this much. The first list is for
    /// `first_signs`, the second one for `Signs::add_block`, and the last one for `rate_halves`.
    fn signs(cost: f32) -> [Vec<f32>; 3] {
        [
            vec![-1.0, 3.0, -0.5, 0.5, cost, cost * cost, 1.5, 0.2, 0.0],
            vec![cost, cost * cost, 1.0],
            vec![1.0, cost, 0.0, 0.0, 0.0],
        ]
    }

    /// What the first lists of signs say.
    fn weigh(lists: &[Vec<f32>], weights: &[f32]) -> f32 {
        let mut signs = Signs::default();
        lists.iter().for_each(|list| signs.add(list));
        signs.weigh(weights)
    }

    #[test]
    fn expensive_squares_are_worth_more() {
        for weights in TABLES {
            let [cheap, expensive] = [-2.0, 3.0].map(signs);
            for list in weights.quarters {
                assert!(weigh(&cheap[..2], list) < weigh(&expensive[..2], list));
            }
            for list in weights.halves {
                assert!(weigh(&cheap, list) < weigh(&expensive, list));
            }
        }
    }

    #[test]
    fn large_blocks_are_next_to_others() {
        for weights in TABLES {
            let [mut small, mut large] = [signs(2.0), signs(2.0)];
            (small[0][2], large[0][2]) = (-2.0, 1.0);
            for list in weights.whole {
                assert!(weigh(&small[..1], list) < weigh(&large[..1], list));
            }
        }
    }

    /// If quarters next to each other look alike, they can become one half.
    #[test]
    fn halves_replace_quarters_that_are_alike() {
        for weights in TABLES {
            let [mut along, mut across] = [signs(2.0), signs(2.0)];
            (along[2][3], across[2][4]) = (2.0, 2.0);
            // Nothing is known about the quarters of the smallest squares.
            for list in &weights.halves[1..] {
                assert!(weigh(&signs(2.0), list) <= weigh(&along, list));
                assert!(weigh(&across, list) < weigh(&along, list));
            }
        }
    }

    #[test]
    fn free_blocks_have_a_cost() {
        assert_eq!(logarithm(0.0), -3.0);
        assert!(logarithm(0.1) < logarithm(0.2));
        assert_eq!(range([3.0, -1.0, 4.0, 1.0]), (-1.0, 4.0));
    }
}
