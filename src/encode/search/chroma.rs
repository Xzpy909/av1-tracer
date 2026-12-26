//! Choosing how to predict the color samples of a block.

use super::luma::keep_best;
use super::palette::PaletteChoice;
use super::{Around, Candidate, Comparison, Search, CHROMA};
use crate::block::mode;
use crate::encode::palette::Palette;
use crate::encode::plan::PlannedBlock;
use crate::encode::writer::allows_cfl;
use crate::predict::intra::IntraMode;

impl Search<'_> {
    /// Finds the best mode and levels for the color samples of a block. The luma samples must
    /// have been encoded before. Returns the cost, or infinity if it is more than the limit.
    pub(super) fn search_chroma(&mut self, block: &mut PlannedBlock, limit: f32) -> f32 {
        let mut candidates = std::mem::take(&mut self.candidates);
        self.rank_chroma_modes(block, &mut candidates);
        let palettes = self.find_palettes(block, 1, candidates[0].estimate);

        let mut comparison = self.compare(self.block_area(block, 1..3), CHROMA, limit);
        if allows_cfl(block.size) {
            if let Some(cfl_alpha) = self.find_cfl_alphas(block) {
                let chroma = IntraMode { mode: mode::CFL, ..IntraMode::default() };
                let block = PlannedBlock { chroma, cfl_alpha, ..*block };
                let bits = self.count_bits(|writer| writer.chroma_mode(&block));
                self.try_chroma(&mut comparison, block, bits, None);
            }
        }
        let samples = block.uv_size.width() * block.uv_size.height();
        keep_best(&mut candidates, self.effort.color_modes, samples);
        for candidate in &candidates {
            let block = PlannedBlock { chroma: candidate.mode, ..*block };
            self.try_chroma(&mut comparison, block, candidate.bits, None);
        }
        for PaletteChoice { palette, bits } in palettes {
            let block = block.with_palette(1, &palette);
            self.try_chroma(&mut comparison, block, bits, Some(&palette));
        }
        self.candidates = candidates;
        *block = comparison.best.unwrap_or(*block);
        self.settle(&comparison)
    }

    /// Encodes the color samples of a block. `bits` is what the mode costs, with everything about
    /// the palette if there is one.
    fn try_chroma(
        &mut self,
        comparison: &mut Comparison<PlannedBlock>,
        block: PlannedBlock,
        bits: f32,
        palette: Option<&Palette>,
    ) {
        self.attempt(comparison, block, |s, limit| {
            s.plan.palettes.extend(palette.cloned());
            let first = bits + s.encode_plane(&block, 1, limit - bits);
            first + s.encode_plane(&block, 2, limit - first)
        });
    }

    /// Estimates the costs of the color modes, and sorts them with the best one first.
    fn rank_chroma_modes(&mut self, block: &PlannedBlock, candidates: &mut Vec<Candidate>) {
        candidates.clear();
        let (shift_x, shift_y) = self.frame.shifts(1);
        let place = (block.row >> shift_y, block.column >> shift_x);
        let size = block.uv_size.max_tx_size();
        let around = [1, 2].map(|plane| self.predictor(block, plane, place, size));
        for mode in mode::DC..=mode::PAETH {
            let mode = IntraMode { mode, ..IntraMode::default() };
            candidates.push(self.estimate_chroma_mode(block, mode, &around));
        }
        if block.luma.angle_delta != 0 {
            candidates.push(self.estimate_chroma_mode(block, block.luma, &around));
        }
        candidates.sort_by(|a, b| a.estimate.total_cmp(&b.estimate));
    }

    fn estimate_chroma_mode(
        &mut self,
        block: &PlannedBlock,
        mode: IntraMode,
        around: &[Around; 2],
    ) -> Candidate {
        let block = PlannedBlock { chroma: mode, ..*block };
        let bits = self.count_bits(|writer| {
            writer.chroma_mode(&block);
            writer.chroma_palette(&block, None);
        });
        let (shift_x, shift_y) = self.frame.shifts(1);
        let place = (block.row >> shift_y, block.column >> shift_x);
        let sum = self.estimate_prediction(1, place, mode, &around[0])
            * self.quality.estimate_prices[1]
            + self.estimate_prediction(2, place, mode, &around[1])
                * self.quality.estimate_prices[2];
        Candidate { mode, bits, estimate: bits + sum }
    }

    /// Finds out how strongly the color planes follow luma, in units of 1/8. Returns nothing if
    /// they do not.
    fn find_cfl_alphas(&mut self, block: &PlannedBlock) -> Option<[i8; 2]> {
        let shifts = self.frame.shifts(1);
        let place = (block.row >> shifts.1, block.column >> shifts.0);
        let size = block.uv_size.uv_tx_size();
        self.update_luma_changes(block, place, size);
        let changes = self.luma_changes.values();
        let squares: i64 = changes.iter().map(|&v| i64::from(v) * i64::from(v)).sum();
        if squares == 0 {
            return None;
        }
        let alphas = [1, 2].map(|plane| {
            // The changes have an average of zero, so the average of the samples does not matter.
            let source = &self.frame.source[plane];
            let mut products = 0;
            for (y, changes) in changes.chunks_exact(size.width()).enumerate() {
                let columns = place.1 * 4..place.1 * 4 + size.width();
                let samples = source.row(place.0 * 4 + y, columns);
                let product = |(&a, &b): (&i16, &u16)| i64::from(a) * i64::from(b);
                products += changes.iter().zip(samples).map(product).sum::<i64>();
            }
            let alpha = 64.0 * products as f64 / squares as f64;
            alpha.round().clamp(-16.0, 16.0) as i8
        });
        (alphas != [0; 2]).then_some(alphas)
    }
}
