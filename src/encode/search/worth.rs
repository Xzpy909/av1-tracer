//! Guessing which ways to split a square are worth trying.
//!
//! In frames with reference frames, most of the time goes into splitting squares, and many of them
//! stay whole in the end. After a square has been encoded as a single block, a few signs tell how
//! much its cost will probably sink if it is split. The logarithm of this, compared with the time
//! that it takes, is close to a weighted sum of the signs. The weights come from a search that tried
//! everything, with 16 clips of all kinds and five qualities. It went through 2.8 million squares.

use super::super::plan::{InterMode, PlannedBlock, Square};
use super::Search;
use crate::tile::MotionMode;

/// What tells whether it is worth splitting a square. The costs are logarithms, and for each sample.
/// In this order:
///
/// 1. Always 1
/// 2. The cost as a single block
/// 3. The square of this number
/// 4. Whether it is predicted from other frames
/// 5. How much of what is next to it belongs to blocks without coefficients
/// 6. How much less the errors of the prediction would cost with the best motion for each part
/// 7. What the errors of the prediction would cost then
/// 8. The quantizer of the frame
type Signs = [f32; 8];

/// The weights for splitting squares with 16, 32 and 64 samples on each side into quarters. This is
/// worth trying if the weighted sum of the signs is positive.
const QUARTERS: [Signs; 3] = [
    [-3.37, 2.41, -0.12, 1.34, 0.41, 0.52, -0.54, 1.06],
    [-0.24, 1.69, -0.14, 0.92, 0.24, 0.53, -0.58, 0.95],
    [0.97, 1.17, -0.09, 1.04, 0.03, 0.41, -0.5, 0.82],
];

/// The weights for all other ways to split squares, with 8 to 64 samples on each side.
const OTHERS: [Signs; 4] = [
    [-4.77, 2.04, -0.04, 1.15, 0.69, 0.17, -0.23, 1.14],
    [-2.32, 1.92, -0.32, 2.04, -0.06, 0.37, -0.64, 0.8],
    [-0.94, 0.88, -0.45, 1.93, -0.59, 0.28, -0.65, 0.5],
    [-2.06, 0.07, -0.47, 2.37, -1.35, 0.08, -0.7, 0.36],
];

/// Which ways to split a square are worth trying.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Worth {
    pub quarters: bool,
    pub others: bool,
}

impl Worth {
    fn new(log2: usize, signs: &Signs) -> Self {
        let is_worth = |weights: &Signs| {
            let sum: f32 = weights.iter().zip(signs).map(|(weight, sign)| weight * sign).sum();
            sum > 0.0
        };
        Worth {
            quarters: log2 > 3 && is_worth(&QUARTERS[log2 - 4]),
            others: is_worth(&OTHERS[log2 - 3]),
        }
    }
}

impl Search<'_> {
    /// Guesses which ways to split a square are worth trying, after it has been encoded as a single
    /// block with a certain cost.
    pub(super) fn guess_worth(&mut self, square: Square, block: &PlannedBlock, cost: f32) -> Worth {
        let samples = (block.size.width() * block.size.height()) as f32;
        let logarithm = |cost: f32| (cost / samples + 1.0 / 512.0).log2() + 6.0;
        let [mut saving, mut lowest] = [0.0; 2];
        if let Some(mode) = block.inter {
            let price = self.quality.estimate_prices[0];
            let mode = InterMode { motion_mode: MotionMode::Simple, ..mode };
            lowest = self.inter.memory.lowest((block.row, block.column), block.size) * price;
            saving = (self.difference(block, &mode) * price - lowest).max(0.0);
        }
        let cost = logarithm(cost);
        let signs = [
            1.0,
            cost,
            cost * cost,
            f32::from(u8::from(block.inter.is_some())),
            self.edges.share_of_skips(square),
            logarithm(saving),
            logarithm(lowest),
            f32::from(self.frame.header.quantization.base_index) / 64.0 - 2.0,
        ];
        Worth::new(square.log2, &signs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tells_what_is_worth_trying() {
        let guess = |signs: Signs| [3, 4, 5, 6].map(|log2| Worth::new(log2, &signs));
        // Nearly free, and next to blocks without coefficients
        let nothing = Worth { quarters: false, others: false };
        assert_eq!(guess([1.0, -2.8, 7.84, 1.0, 1.0, -3.0, -2.9, 0.0]), [nothing; 4]);
        // Expensive, and with much better motion for the parts. Large squares are split into
        // quarters.
        let [everything, only_quarters] =
            [true, false].map(|others| Worth { quarters: true, others });
        let expected =
            [Worth { quarters: false, others: true }, everything, everything, only_quarters];
        assert_eq!(guess([1.0, 2.5, 6.25, 1.0, 0.0, 1.5, -0.5, 0.0]), expected);
    }
}
