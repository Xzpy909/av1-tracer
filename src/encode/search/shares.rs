//! Giving up on ways to split a square before all of its parts are encoded.
//!
//! The parts of a square together must cost less than the best way so far. When the first ones are
//! encoded, the others are often of no interest any more, because they will certainly cost more
//! than what is left. So this guesses how the cost of the square is shared between its quarters:
//! from how well each of them can be predicted from other frames, and from the errors that the last
//! try left there. How much both count comes from all squares of some videos that were split into
//! quarters. For still images, this does not pay.

use super::super::logarithm::{exp2, log2};
use super::super::plan::Square;
use super::Search;
use crate::block::BlockSize;
use crate::tile::Partition;

/// How strongly the cost of a quarter rises with the cost of its best prediction, as a power.
const PREDICTION: f32 = 0.55;
/// The same for the errors, in squares with 16, 32 and 64 samples on each side.
const ERRORS: [f32; 3] = [0.28, 0.42, 0.52];

/// This is added to all values, compared with their average, because even a quarter without any
/// errors costs something.
const LEAST: f32 = 0.04;

/// What part of the cost of a square each of its quarters has.
pub(super) type Shares = [f32; 4];

impl Search<'_> {
    /// Guesses how the cost of a square is shared between its quarters. This is for frames with
    /// reference frames. The square must have at least 16 samples on each side, and must have been
    /// encoded in some way before.
    pub(super) fn guess_shares(&self, square: Square) -> Shares {
        let (source, samples) = (&self.frame.source[0], &self.planes[0]);
        let facts = square.quarters().map(|quarter| {
            if !quarter.is_inside(&self.frame.header.size) {
                return None;
            }
            let size = BlockSize::from_log2(quarter.log2, quarter.log2);
            let size = size.expect("all squares have a valid size");
            let prediction = self.inter.memory.lowest((quarter.row, quarter.column), size);
            let place = (quarter.row * 4, quarter.column * 4);
            let area = (1 << quarter.log2, 1 << quarter.log2);
            let source = (source.tail(place.0, place.1), source.stride());
            let samples = (samples.tail(place.0, place.1), samples.stride());
            let error = self.frame.quality.error(0, (0, 0), place, area, source, samples);
            Some([prediction, error])
        });
        find_shares(facts, ERRORS[square.log2 - 4])
    }
}

/// Finds the shares of the quarters of a square from the costs of their predictions and from their
/// errors. Those outside of the frame have none. `power` is how strongly the errors count.
fn find_shares(facts: [Option<[f32; 2]>; 4], power: f32) -> Shares {
    let averages = [0, 1].map(|i| facts.iter().flatten().map(|fact| fact[i]).sum::<f32>() / 4.0);
    let shares = facts.map(|fact| {
        let Some([prediction, error]) = fact else {
            return 0.0;
        };
        let [prediction, error] = [(prediction, averages[0]), (error, averages[1])]
            .map(|(value, average)| log2(value / (average + 1e-3) + LEAST));
        exp2(PREDICTION * prediction + power * error)
    });
    let sum: f32 = shares.iter().sum();
    shares.map(|share| share / sum)
}

/// What part of the cost of a square is left after each of its parts, if this is how the quarters
/// share it.
pub(super) fn shares_after(partition: Partition, quarters: &Shares) -> [f32; 4] {
    let mut after = [0.0; 4];
    let mut rest = 1.0;
    for (after, part) in after.iter_mut().zip(partition.parts()) {
        for row in part.row..part.row + (4 >> part.height) {
            for column in part.column..part.column + (4 >> part.width) {
                rest -= quarters[row / 2 * 2 + column / 2] / 4.0;
            }
        }
        *after = f32::max(rest, 0.0);
    }
    after
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarters_with_more_errors_cost_more() {
        let shares = find_shares([[4.0, 1.0], [1.0, 4.0], [1.0, 1.0], [4.0, 4.0]].map(Some), 0.42);
        assert!((shares.iter().sum::<f32>() - 1.0).abs() < 1e-3, "{shares:?}");
        assert!(shares[3] > shares[0] && shares[0] > shares[1] && shares[1] > shares[2]);
        let shares = find_shares([Some([0.0; 2]); 4], 0.42);
        assert!(shares.iter().all(|share| (share - 0.25).abs() < 1e-3), "{shares:?}");
    }

    #[test]
    fn quarters_outside_have_no_share() {
        let shares = find_shares([Some([3.0, 1.0]), None, Some([3.0, 1.0]), None], 0.28);
        assert!((shares[0] - 0.5).abs() < 1e-3 && shares[1] == 0.0, "{shares:?}");
        assert!((shares[2] - 0.5).abs() < 1e-3 && shares[3] == 0.0, "{shares:?}");
    }

    #[test]
    fn nothing_is_left_after_the_last_part() {
        let quarters = [0.1, 0.2, 0.3, 0.4];
        let left =
            |partition| shares_after(partition, &quarters).map(|share| (share * 100.0).round());
        assert_eq!(left(Partition::Split), [90.0, 70.0, 40.0, 0.0]);
        assert_eq!(left(Partition::Horizontal), [70.0, 0.0, 0.0, 0.0]);
        assert_eq!(left(Partition::Vertical), [60.0, 0.0, 0.0, 0.0]);
        assert_eq!(left(Partition::VerticalA), [90.0, 60.0, 0.0, 0.0]);
        assert_eq!(left(Partition::Horizontal4), [85.0, 70.0, 35.0, 0.0]);
    }
}
