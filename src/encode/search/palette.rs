//! Choosing palettes for blocks with few colors.

use super::Search;
use crate::block::TxSize;
use crate::encode::costs::PART_PRICE;
use crate::encode::palette::{Color, Colors, Palette};
use crate::encode::plan::PlannedBlock;
use crate::encode::quality::BIT_PRICE;
use crate::predict::intra::IntraMode;

/// Luma colors become the same as in the blocks around if the difference is not larger than this
/// for samples with 8 bits, because then they need fewer bits.
const MAX_CHANGE: u16 = 2;

/// A palette with the cost of its bits.
pub(super) struct PaletteChoice {
    pub palette: Palette,
    pub bits: f32,
}

impl Search<'_> {
    /// Finds good palettes for luma, or for both color planes if `plane` is 1. The costs of their
    /// bits include that of the mode. There are none if a palette cannot cost less than the limit.
    pub(super) fn find_palettes(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        limit: f32,
    ) -> Vec<PaletteChoice> {
        /// So many bits are always needed for a palette, and for each sample.
        const MIN_BITS: (f32, f32) = (20.0, 0.1);
        let size = block.plane_size(plane);
        let is_small = block.size.width().min(block.size.height()) < 8;
        let count = size.width() * size.height();
        let min_bits = MIN_BITS.0 + MIN_BITS.1 * count as f32;
        let allows_palettes = self.frame.allows_palettes(block.size) && !is_small;
        if !allows_palettes || min_bits * BIT_PRICE > limit {
            return Vec::new();
        }

        let (shift_x, shift_y) = self.frame.shifts(plane);
        let place = ((block.row >> shift_y) * 4, (block.column >> shift_x) * 4);
        let columns = place.1..place.1 + size.width();
        let rows = || place.0..place.0 + size.height();
        let line = |plane: usize, y: usize| self.frame.source[plane].row(y, columns.clone());
        let found = if plane == 0 {
            Colors::new(rows().flat_map(|y| line(0, y)).map(|&sample| [sample, 0]), count)
        } else {
            let pairs = rows().flat_map(|y| line(1, y).iter().zip(line(2, y)));
            Colors::new(pairs.map(|(&u, &v)| [u, v]), count)
        };
        let Some(found) = found else { return Vec::new() };

        let visible = block.visible_size(plane, (shift_x, shift_y), &self.frame.header.size);
        let mut choices = Vec::new();
        for mut colors in found.palettes(&mut self.part_errors) {
            if plane == 0 {
                self.use_known_colors(block, &mut colors);
            }
            if colors.len() < 2 {
                continue;
            }
            let (mut palette, errors) = found.apply(colors, size.width());
            palette.repeat_edges(visible);
            let bits = self.count_palette_bits(block, plane, &palette) as f32 * PART_PRICE;
            // Luma has no second error.
            let weights = &self.quality.weights;
            let error = errors[0] * weights[plane] + errors[1] * weights[2 * plane];
            choices.push((bits + error, PaletteChoice { palette, bits }));
        }
        choices.sort_by(|a, b| a.0.total_cmp(&b.0));
        choices.into_iter().take(self.effort.tried_palettes).map(|(_, choice)| choice).collect()
    }

    /// Replaces luma colors by similar ones from the blocks above and to the left.
    fn use_known_colors(&self, block: &PlannedBlock, colors: &mut Vec<Color>) {
        let (known, count) = self.edges.known_colors((block.row, block.column), 0);
        let max_change = MAX_CHANGE << (self.frame.sequence.info.bit_depth - 8);
        for color in colors.iter_mut() {
            let closest = known[..count].iter().min_by_key(|known| known.abs_diff(color[0]));
            if let Some(&known) = closest.filter(|known| known.abs_diff(color[0]) <= max_change) {
                color[0] = known;
            }
        }
        colors.sort_unstable();
        colors.dedup();
    }

    /// Fills the area of a transform with the colors of the last palette in the plan, which is that
    /// of the block.
    pub(super) fn draw_palette(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) {
        let (shift_x, shift_y) = self.frame.shifts(plane);
        let place = ((row - (block.row >> shift_y)) * 4, (column - (block.column >> shift_x)) * 4);
        let palette = self.plan.palettes.last().expect("the palette is a part of the plan");
        let samples = &mut self.planes[plane];
        let stride = samples.stride();
        let output = samples.tail_mut(row * 4, column * 4);
        palette.draw(plane.max(1) - 1, place, (size.width(), size.height()), output, stride);
    }

    /// Everything about a palette and the mode that goes with it, in units of 1/1024 bits.
    pub(super) fn count_palette_bits(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        palette: &Palette,
    ) -> u32 {
        let block = block.with_palette(plane, palette);
        self.count_parts(|writer| {
            if plane == 0 {
                writer.luma_mode(&block, IntraMode::default());
                writer.luma_palette(&block, Some(palette));
            } else {
                writer.chroma_mode(&block);
                writer.chroma_palette(&block, Some(palette));
            }
            writer.palette_indices(&block, plane, palette);
        })
    }
}
