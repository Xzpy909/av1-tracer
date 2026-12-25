//! Writing palettes: the colors of a block, and the color of each sample.

use super::BlockWriter;
use crate::block::{mode, BlockSize};
use crate::encode::palette::Palette;
use crate::encode::plan::PlannedBlock;
use crate::encode::symbol::SymbolSink;
use crate::tile::palette::{ceil_log2, color_order};

/// Selects probabilities by the number of samples in a block.
fn size_context(size: BlockSize) -> usize {
    size.width_log2() + size.height_log2() - 6
}

impl<S: SymbolSink> BlockWriter<'_, S> {
    /// Writes whether a block has a palette for luma, and its colors.
    pub fn luma_palette(&mut self, block: &PlannedBlock, palette: Option<&Palette>) {
        if block.luma.mode != mode::DC || !self.frame.allows_palettes(block.size) {
            return;
        }
        let context = self.edges.palette_context((block.row, block.column));
        let modes = &mut self.cdfs.modes;
        let size = size_context(block.size);
        self.symbols.flag(palette.is_some(), &mut modes.palette_y_mode[size][context]);
        if let Some(palette) = palette {
            self.symbols.symbol(palette.colors.len() - 2, &mut modes.palette_y_size[size]);
            self.first_colors(block, 0, palette);
        }
    }

    /// Writes whether a block has a palette for the color planes, and its colors.
    pub fn chroma_palette(&mut self, block: &PlannedBlock, palette: Option<&Palette>) {
        let allows_palettes = self.frame.allows_palettes(block.size);
        if !block.has_chroma || block.chroma.mode != mode::DC || !allows_palettes {
            return;
        }
        let context = usize::from(block.palette_sizes[0] > 0);
        let modes = &mut self.cdfs.modes;
        let size = size_context(block.size);
        self.symbols.flag(palette.is_some(), &mut modes.palette_uv_mode[context]);
        if let Some(palette) = palette {
            self.symbols.symbol(palette.colors.len() - 2, &mut modes.palette_uv_size[size]);
            self.first_colors(block, 1, palette);
            self.second_colors(palette);
        }
    }

    /// Writes the colors in luma or in the first color plane, which are in ascending order. For
    /// those that the blocks above and to the left have too, a bit is enough.
    fn first_colors(&mut self, block: &PlannedBlock, plane: usize, palette: &Palette) {
        let mut colors: Vec<u32> = palette.colors.iter().map(|color| color[0].into()).collect();
        let (known, count) = self.edges.known_colors((block.row, block.column), plane);
        for &known in &known[..count] {
            if colors.is_empty() {
                break;
            }
            let found = colors.iter().position(|&color| color == u32::from(known));
            self.symbols.bit(found.is_some());
            found.map(|i| colors.remove(i));
        }

        let bit_depth = u32::from(self.frame.sequence.info.bit_depth);
        if let Some(&first) = colors.first() {
            self.symbols.bits(first, bit_depth);
        }
        // Luma colors are all different.
        let min_step = u32::from(plane == 0);
        let steps = || colors.windows(2).map(|pair| (pair[1] - pair[0] - min_step, pair[1]));
        let Some((largest, _)) = steps().max() else { return };
        let min_bits = bit_depth - 3;
        let mut bits = ceil_log2(largest + 1).max(min_bits);
        self.symbols.bits(bits - min_bits, 2);
        for (step, color) in steps() {
            self.symbols.bits(step, bits);
            bits = bits.min(ceil_log2((1 << bit_depth) - color - min_step));
        }
    }

    /// Writes the colors in the second color plane, either as they are or as differences.
    fn second_colors(&mut self, palette: &Palette) {
        let bit_depth = u32::from(self.frame.sequence.info.bit_depth);
        let colors = || palette.colors.iter().map(|color| i32::from(color[1]));
        let half = 1 << (bit_depth - 1);
        // Values wrap around.
        let steps = colors().zip(colors().skip(1)).map(|(a, b)| (b - a + 3 * half) % (2 * half));
        let steps: Vec<i32> = steps.map(|step| step - half).collect();
        let largest = steps.iter().map(|step| step.unsigned_abs()).max().unwrap_or(0);
        let min_bits = bit_depth - 4;
        let bits = ceil_log2(largest + 1).max(min_bits);
        let signs = steps.iter().filter(|&&step| step != 0).count() as u32;
        let count = steps.len() as u32;
        let has_differences = bits < bit_depth && 2 + count * bits + signs < count * bit_depth;
        self.symbols.bit(has_differences);
        if !has_differences {
            colors().for_each(|color| self.symbols.bits(color as u32, bit_depth));
            return;
        }
        self.symbols.bits(bits - min_bits, 2);
        self.symbols.bits(u32::from(palette.colors[0][1]), bit_depth);
        for step in steps {
            self.symbols.bits(step.unsigned_abs(), bits);
            if step != 0 {
                self.symbols.bit(step < 0);
            }
        }
    }

    /// Writes the color of each sample that is inside of the frame. This goes by diagonals, each
    /// from the upper right to the lower left.
    pub fn palette_indices(&mut self, block: &PlannedBlock, plane: usize, palette: &Palette) {
        let shifts = self.frame.shifts(plane);
        let (width, height) = block.visible_size(plane, shifts, &self.frame.header.size);
        let count = palette.colors.len();
        let modes = &mut self.cdfs.modes;
        let cdfs = match plane {
            0 => &mut modes.palette_y_color[count - 2],
            _ => &mut modes.palette_uv_color[count - 2],
        };
        self.symbols.below(palette.indices[0].into(), count as u32);
        for diagonal in 1..width + height - 1 {
            let first = diagonal.min(width - 1);
            let last = (diagonal + 1).saturating_sub(height);
            for x in (last..=first).rev() {
                let y = diagonal - x;
                let (order, context) = color_order(&palette.indices, palette.width, x, y);
                let index = palette.indices[y * palette.width + x];
                let symbol = order.iter().position(|&other| other == index);
                let symbol = symbol.expect("the order has all colors");
                self.symbols.symbol_of(count, symbol, &mut cdfs[context]);
            }
        }
    }
}
