//! Choosing how to predict and transform the luma samples of a block.

use super::palette::PaletteChoice;
use super::{Around, Comparison, Search, LUMA};
use crate::block::{mode, BlockSize, TxSize};
use crate::encode::effort::Rule;
use crate::encode::estimate::estimate;
use crate::encode::palette::Palette;
use crate::encode::plan::PlannedBlock;
use crate::encode::writer::has_angles;
use crate::predict::intra::IntraMode;

/// A mode with an estimate of what it costs.
#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub mode: IntraMode,
    /// The cost of the bits for the mode itself.
    pub bits: f32,
    pub estimate: f32,
}

/// Leaves out the modes that are not worth a closer look. The best one comes first.
///
/// `was_jpeg` tells whether the image was a JPEG file before. Then the average of the samples
/// around a block is most often the best prediction, so this mode always stays.
pub(super) fn keep_best(
    candidates: &mut Vec<Candidate>,
    rule: Rule,
    samples: usize,
    was_jpeg: bool,
) {
    let is_worth = |rank: usize| {
        candidates[rank].estimate <= rule.limit(rank, candidates[0].estimate, samples)
    };
    let count = (1..candidates.len()).find(|&rank| !is_worth(rank)).unwrap_or(candidates.len());
    let is_average = |candidate: &&Candidate| candidate.mode == IntraMode::default();
    let average = candidates[count..].iter().find(is_average).filter(|_| was_jpeg).copied();
    candidates.truncate(count);
    candidates.extend(average);
}

/// Whether a mode changes only a few of the coefficients: the first one, or those in the first row
/// or column. Where the others were zero before, they still are.
fn keeps_zeros(IntraMode { mode, angle_delta, filter }: IntraMode) -> bool {
    matches!(mode, mode::DC | mode::V | mode::H) && angle_delta == 0 && filter.is_none()
}

/// Adds modes whose directions are close to that of a mode, going to where the estimates are lower.
pub(super) fn add_close_directions(
    candidates: &mut Vec<Candidate>,
    mut best: Candidate,
    mut estimate: impl FnMut(IntraMode) -> Candidate,
) {
    for step in [2, 1] {
        let center = best.mode;
        for angle_delta in [center.angle_delta - step, center.angle_delta + step] {
            let candidate = estimate(IntraMode { angle_delta, ..center });
            candidates.push(candidate);
            if candidate.estimate < best.estimate {
                best = candidate;
            }
        }
    }
}

/// The sizes of luma transforms for a block of an image that was a JPEG file before. The first one
/// is that of JPEG, or the closest one that is possible.
pub(super) fn jpeg_sizes(block: BlockSize) -> impl Iterator<Item = TxSize> {
    let largest = block.max_tx_size();
    let splits = if largest.shorter() > 0 { (largest.longer() - 1).min(2) } else { 0 };
    (0..=splits).rev().map(move |splits| (0..splits).fold(largest, |size, _| size.split()))
}

/// The modes without a direction.
const PLAIN_MODES: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];

/// The others, ordered by their angles.
const DIRECTIONS: [u8; 8] =
    [mode::D45, mode::D67, mode::V, mode::D113, mode::D135, mode::D157, mode::H, mode::D203];

impl Search<'_> {
    /// Finds the best mode, transform size and levels for the luma samples of a block, after
    /// `rank_luma_modes`. Returns the cost, or infinity if it is more than the limit.
    pub(super) fn search_luma(&mut self, block: &mut PlannedBlock, limit: f32) -> f32 {
        let mut candidates = std::mem::take(&mut self.candidates);
        // Looks closer at the best ones.
        let samples = block.size.width() * block.size.height();
        let was_jpeg = self.frame.jpeg_share.is_some();
        keep_best(&mut candidates, self.effort.measured_modes, samples, was_jpeg);
        if candidates.len() > 1 {
            let place = (block.row, block.column);
            let around = self.predictor(block, 0, place, block.size.max_tx_size());
            for candidate in candidates.iter_mut() {
                let block = PlannedBlock { luma: candidate.mode, ..*block };
                self.predict_apart(candidate.mode, &around);
                candidate.estimate = candidate.bits + self.measure_transforms(&block);
            }
            candidates.sort_by(|a, b| a.estimate.total_cmp(&b.estimate));
        }

        let palettes = self.find_palettes(block, 0, candidates[0].estimate);
        let mut comparison = self.compare(self.block_area(block, 0..1), LUMA, limit);
        let first = PlannedBlock { luma: candidates[0].mode, ..*block };
        self.try_transform_sizes(&mut comparison, &first, candidates[0].bits, None);
        let lowest = candidates[0].estimate;
        for (rank, candidate) in candidates.iter().enumerate().skip(1) {
            // The best size of the transforms is most often the same for all modes.
            let Some(best) = comparison.best else { break };
            if candidate.estimate > self.effort.tried_modes.limit(rank, lowest, samples) {
                break;
            }
            let block = PlannedBlock { luma: candidate.mode, ..best };
            if candidate.estimate <= self.effort.other_sizes.limit(rank, lowest, samples) {
                self.try_transform_sizes(&mut comparison, &block, candidate.bits, None);
            } else {
                self.try_luma(&mut comparison, block, candidate.bits, None);
            }
        }
        for PaletteChoice { palette, bits } in palettes {
            let block = block.with_palette(0, &palette);
            self.try_transform_sizes(&mut comparison, &block, bits, Some(&palette));
        }
        self.candidates = candidates;
        *block = comparison.best.unwrap_or(*block);
        self.settle(&comparison)
    }

    /// Encodes the luma samples of a block with several sizes of transforms. `mode_bits` is what
    /// the mode costs, with everything about the palette if there is one.
    fn try_transform_sizes(
        &mut self,
        comparison: &mut Comparison<PlannedBlock>,
        block: &PlannedBlock,
        mode_bits: f32,
        palette: Option<&Palette>,
    ) {
        if self.frame.jpeg_share.is_some() {
            // Larger transforms than those of JPEG only help where the image is smooth.
            for tx_size in jpeg_sizes(block.size) {
                let lowest = comparison.cost;
                let block = PlannedBlock { tx_size, ..*block };
                self.try_luma(comparison, block, mode_bits, palette);
                if comparison.cost == lowest {
                    break;
                }
            }
            return;
        }
        let mut tx_size = block.size.max_tx_size();
        let samples = block.size.width() * block.size.height();
        for i in 0..3 {
            if i > 0 {
                let is_worth = self.effort.sizes[i - 1].allows(comparison.cost, samples);
                if tx_size == TxSize::T4x4 || !is_worth {
                    break;
                }
                tx_size = tx_size.split();
            }
            let block = PlannedBlock { tx_size, ..*block };
            self.try_luma(comparison, block, mode_bits, palette);
        }
    }

    /// Encodes the luma samples of a block in a certain way.
    fn try_luma(
        &mut self,
        comparison: &mut Comparison<PlannedBlock>,
        block: PlannedBlock,
        mode_bits: f32,
        palette: Option<&Palette>,
    ) {
        self.attempt(comparison, block, |s, limit| {
            s.plan.palettes.extend(palette.cloned());
            let bits = mode_bits + s.count_bits(|writer| writer.tx_size(&block));
            bits + s.encode_plane(&block, 0, limit - bits)
        });
    }

    /// Estimates the costs of the luma modes, and sorts them with the best one first. Returns the
    /// lowest estimate. It is infinite if all modes seem to cost more than the limit, which can
    /// be known before all of them have been compared.
    pub(super) fn rank_luma_modes(&mut self, block: &PlannedBlock, limit: f32) -> f32 {
        let mut candidates = std::mem::take(&mut self.candidates);
        candidates.clear();
        self.add_luma_modes(block, limit, &mut candidates);
        candidates.sort_by(|a, b| a.estimate.total_cmp(&b.estimate));
        let best = candidates[0].estimate;
        self.candidates = candidates;
        if best < limit {
            best
        } else {
            f32::INFINITY
        }
    }

    fn add_luma_modes(
        &mut self,
        block: &PlannedBlock,
        limit: f32,
        candidates: &mut Vec<Candidate>,
    ) {
        let size = block.size.max_tx_size();
        let around = self.predictor(block, 0, (block.row, block.column), size);
        let add = |s: &mut Self, candidates: &mut Vec<Candidate>, mode: IntraMode| {
            candidates.push(s.estimate_luma_mode(block, mode, &around));
        };
        for mode in PLAIN_MODES {
            add(self, candidates, IntraMode { mode, ..IntraMode::default() });
        }
        // The other modes are rarely that much better.
        if candidates.iter().all(|candidate| candidate.estimate > 1.5 * limit) {
            return;
        }
        if self.effort.filter_intra && self.frame.allows_filter_intra(block.size) {
            for filter in 0..5 {
                let filter = Some(filter);
                add(self, candidates, IntraMode { mode: mode::DC, filter, angle_delta: 0 });
            }
        }
        let first_direction = candidates.len();
        if self.effort.luma_directions == 0 {
            // Every second direction, and then those next to the best one
            for mode in DIRECTIONS.into_iter().step_by(2) {
                add(self, candidates, IntraMode { mode, ..IntraMode::default() });
            }
            let ranks = 0..DIRECTIONS.len() / 2;
            let estimate = |i: &usize| candidates[first_direction + i].estimate;
            let best = ranks.min_by(|a, b| estimate(a).total_cmp(&estimate(b))).unwrap_or(0) * 2;
            for place in [best.checked_sub(1), Some(best + 1)].into_iter().flatten() {
                add(
                    self,
                    candidates,
                    IntraMode { mode: DIRECTIONS[place], ..IntraMode::default() },
                );
            }
            return;
        }
        for mode in mode::V..=mode::D67 {
            add(self, candidates, IntraMode { mode, ..IntraMode::default() });
        }
        if has_angles(block.size) {
            candidates[first_direction..].sort_by(|a, b| a.estimate.total_cmp(&b.estimate));
            for i in 0..self.effort.luma_directions {
                let best = candidates[first_direction + i];
                add_close_directions(candidates, best, |mode| {
                    self.estimate_luma_mode(block, mode, &around)
                });
            }
        }
    }

    fn estimate_luma_mode(
        &mut self,
        block: &PlannedBlock,
        mode: IntraMode,
        around: &Around,
    ) -> Candidate {
        let bits = self.count_bits(|writer| {
            writer.luma_mode(block, mode);
            writer.luma_palette(&PlannedBlock { luma: mode, ..*block }, None);
            writer.filter_intra(block, mode);
        });
        let sum = self.estimate_prediction(0, (block.row, block.column), mode, around);
        let price = self.quality.estimate_prices[0] * self.share_of_mode(mode);
        Candidate { mode, bits, estimate: bits + sum * price }
    }

    /// How much of the estimate for a mode is really needed. This is less than all of it if the
    /// image was a JPEG file before.
    pub(super) fn share_of_mode(&self, mode: IntraMode) -> f32 {
        self.frame.jpeg_share.filter(|_| keeps_zeros(mode)).unwrap_or(1.0)
    }

    /// Predicts an area into `self.prediction`.
    pub(super) fn predict_apart(&mut self, mode: IntraMode, (predictor, filter): &Around) {
        let width = 1 << predictor.width_log2;
        predictor.run(mode, || *filter, &mut self.prediction[..], width);
    }

    /// Predicts an area of a plane, and estimates how many coefficients the rest needs. The
    /// position is in units of 4 samples of the plane.
    pub(super) fn estimate_prediction(
        &mut self,
        plane: usize,
        (row, column): (usize, usize),
        mode: IntraMode,
        around: &Around,
    ) -> f32 {
        self.predict_apart(mode, around);
        let (width, height) = (1 << around.0.width_log2, 1 << around.0.height_log2);
        let source = &self.frame.source[plane];
        let samples = (source.tail(row * 4, column * 4), source.stride());
        let predicted = (&self.prediction[..], width);
        estimate(samples, predicted, (width, height), self.frame.sequence.info.bit_depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_of_jpeg_come_first() {
        use BlockSize::*;
        let sizes = |block| jpeg_sizes(block).collect::<Vec<_>>();
        assert_eq!(sizes(B8x8), [TxSize::T8x8]);
        assert_eq!(sizes(B8x16), [TxSize::T8x8, TxSize::T8x16]);
        assert_eq!(sizes(B32x32), [TxSize::T8x8, TxSize::T16x16, TxSize::T32x32]);
        // Transforms can only be split twice.
        assert_eq!(sizes(B64x64), [TxSize::T16x16, TxSize::T32x32, TxSize::T64x64]);
        assert_eq!(sizes(B4x16), [TxSize::T4x16]);
    }

    #[test]
    fn close_directions_lead_to_the_best_one() {
        for best in -3..=3i8 {
            let estimate = |mode: IntraMode| {
                let estimate = f32::from(mode.angle_delta.abs_diff(best));
                Candidate { mode, bits: 0.0, estimate }
            };
            let first = estimate(IntraMode { mode: mode::D67, ..IntraMode::default() });
            let mut candidates = vec![first];
            add_close_directions(&mut candidates, first, estimate);
            assert_eq!(candidates.len(), 5);
            let found = candidates.iter().find(|candidate| candidate.estimate == 0.0);
            assert_eq!(found.expect("one is the best").mode.mode, mode::D67);
            // Other values than these do not exist.
            assert!(candidates.iter().all(|candidate| candidate.mode.angle_delta.abs() <= 3));
        }
    }
}
