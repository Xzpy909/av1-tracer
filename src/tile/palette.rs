//! Palettes: blocks with a few colors, and an index for each sample.

use super::{Block, Tile};
use crate::block::{mode, BlockInfo};

/// The palettes of a block, and the index of each sample.
pub(super) struct Palettes {
    /// Up to eight colors for each plane.
    pub colors: [[u16; 8]; 3],
    /// Indices for luma and for both color planes, in rows of 64.
    pub indices: [[u8; 64 * 64]; 2],
}

impl Default for Palettes {
    fn default() -> Self {
        Palettes { colors: [[0; 8]; 3], indices: [[0; 64 * 64]; 2] }
    }
}

impl Tile<'_> {
    /// Reads whether a block has palettes, and their colors.
    pub(super) fn read_palettes(&mut self, block: &mut Block) {
        let size = block.info.size;
        let size_context = size.width_log2() + size.height_log2() - 6;
        if block.info.mode == mode::DC {
            let has =
                |b: Option<BlockInfo>| usize::from(b.is_some_and(|b| b.palette_sizes()[0] > 0));
            let context = has(block.neighbors.above) + has(block.neighbors.left);
            let modes = &mut self.cdfs.modes;
            if self.symbols.flag(&mut modes.palette_y_mode[size_context][context]) {
                let size = self.symbols.symbol(&mut modes.palette_y_size[size_context]) + 2;
                block.info.set_palette_sizes([size as u8, 0]);
                self.palettes.colors[0] = self.read_sorted_palette(block, 0, size);
            }
        }
        if block.has_chroma && block.info.uv_mode() == mode::DC {
            let context = usize::from(block.info.palette_sizes()[0] > 0);
            let modes = &mut self.cdfs.modes;
            if self.symbols.flag(&mut modes.palette_uv_mode[context]) {
                let size = self.symbols.symbol(&mut modes.palette_uv_size[size_context]) + 2;
                let luma = block.info.palette_sizes()[0];
                block.info.set_palette_sizes([luma, size as u8]);
                self.palettes.colors[1] = self.read_sorted_palette(block, 1, size);
                self.palettes.colors[2] = self.read_second_color_palette(size);
            }
        }
        // Keep the colors for the blocks below and to the right.
        for plane in 0..2 {
            if block.info.palette_sizes()[plane] > 0 {
                let colors = self.palettes.colors[plane];
                let start = self.above.index(0, block.column);
                self.above.palettes[plane][start..][..size.width4()].fill(colors);
                let start = self.left.index(0, block.row);
                self.left.palettes[plane][start..][..size.height4()].fill(colors);
            }
        }
    }

    /// Reads the palette for luma or the first color plane, whose colors are in ascending order.
    fn read_sorted_palette(&mut self, block: &Block, plane: usize, size: usize) -> [u16; 8] {
        let bit_depth = u32::from(self.frame.sequence.info.bit_depth);
        let mut colors = [0; 8];
        let mut count = 0;

        // Some colors may be the same as in the blocks around.
        let (known, known_count) = self.known_colors(block, plane);
        for &color in &known[..known_count] {
            if count == size {
                break;
            }
            if self.symbols.bit() {
                colors[count] = color;
                count += 1;
            }
        }
        // The first new color is written as it is, and the others as differences.
        if count < size {
            colors[count] = self.symbols.bits(bit_depth) as u16;
            count += 1;
        }
        if count < size {
            let mut bits = bit_depth - 3 + self.symbols.bits(2);
            // Luma colors are all different.
            let min_step = if plane == 0 { 1 } else { 0 };
            while count < size {
                let step = self.symbols.bits(bits) + min_step;
                let max = (1 << bit_depth) - 1;
                let color = (u32::from(colors[count - 1]) + step).min(max);
                colors[count] = color as u16;
                count += 1;
                // No more bits than needed for the largest possible difference
                let range = max + 1 - color - min_step;
                bits = bits.min(ceil_log2(range));
            }
        }
        colors[..size].sort_unstable();
        colors
    }

    /// Collects the colors of the blocks above and to the left, in ascending order.
    fn known_colors(&self, block: &Block, plane: usize) -> ([u16; 16], usize) {
        let above = match block.neighbors.above {
            // The row above is not used across superblocks, nor across half of a large one.
            Some(b) if block.row % 16 != 0 => usize::from(b.palette_sizes()[plane]),
            _ => 0,
        };
        let left = block.neighbors.left.map_or(0, |b| usize::from(b.palette_sizes()[plane]));
        let above_colors = &self.above.palettes[plane][self.above.index(0, block.column)];
        let left_colors = &self.left.palettes[plane][self.left.index(0, block.row)];
        merge_colors(&above_colors[..above], &left_colors[..left])
    }

    /// Reads the palette for the last plane, which may be in any order.
    fn read_second_color_palette(&mut self, size: usize) -> [u16; 8] {
        let bit_depth = u32::from(self.frame.sequence.info.bit_depth);
        let mut colors = [0; 8];
        if !self.symbols.bit() {
            for color in &mut colors[..size] {
                *color = self.symbols.bits(bit_depth) as u16;
            }
            return colors;
        }
        let bits = bit_depth - 4 + self.symbols.bits(2);
        let mut value = self.symbols.bits(bit_depth) as i32;
        colors[0] = value as u16;
        for color in &mut colors[1..size] {
            let step = self.symbols.bits(bits) as i32;
            let negative = step != 0 && self.symbols.bit();
            // Values wrap around.
            value = (value + if negative { -step } else { step }) & ((1 << bit_depth) - 1);
            *color = value as u16;
        }
        colors
    }

    /// Reads the index of each sample.
    pub(super) fn read_palette_colors(&mut self, block: &Block) {
        let size = block.info.size;
        let frame_size = &self.frame.header.size;
        let width = size.width();
        let height = size.height();
        let visible_width = width.min((frame_size.mi_cols - block.column) * 4);
        let visible_height = height.min((frame_size.mi_rows - block.row) * 4);
        for (plane, colors) in block.info.palette_sizes().into_iter().enumerate() {
            let colors = usize::from(colors);
            if colors == 0 {
                continue;
            }
            let (shift_x, shift_y) = self.shifts(plane);
            let mut area = [
                (width >> shift_x, visible_width >> shift_x),
                (height >> shift_y, visible_height >> shift_y),
            ];
            for (all, visible) in &mut area {
                // This block has the samples of its neighbor too.
                if *all < 4 {
                    *all += 2;
                    *visible += 2;
                }
            }
            self.read_indices(plane, colors, area[0], area[1]);
        }
    }

    /// Reads the indices of a plane by diagonals, each from the upper right to the lower left.
    /// Sizes are given with the part of them that is inside the frame.
    fn read_indices(
        &mut self,
        plane: usize,
        colors: usize,
        (width, visible_width): (usize, usize),
        (height, visible_height): (usize, usize),
    ) {
        let map = &mut self.palettes.indices[plane];
        let modes = &mut self.cdfs.modes;
        let cdfs = match plane {
            0 => &mut modes.palette_y_color[colors - 2],
            _ => &mut modes.palette_uv_color[colors - 2],
        };
        map[0] = self.symbols.below(colors as u32) as u8;
        for diagonal in 1..visible_width + visible_height - 1 {
            let first = diagonal.min(visible_width - 1);
            let last = (diagonal + 1).saturating_sub(visible_height);
            for x in (last..=first).rev() {
                let y = diagonal - x;
                let near = NearColors::new(&map[..], 64, x, y);
                let place = self.symbols.symbol_of(colors, &mut cdfs[near.context]);
                map[y * 64 + x] = near.color_at(place);
            }
        }
        // Samples behind the edge of the frame repeat the last ones.
        for row in map.chunks_exact_mut(64).take(visible_height) {
            let last = row[visible_width - 1];
            row[visible_width..width].fill(last);
        }
        for y in visible_height..height {
            let last = (visible_height - 1) * 64;
            map.copy_within(last..last + width, y * 64);
        }
    }
}

/// Puts the colors of two blocks together, in ascending order. The second result is the number of
/// colors.
pub(crate) fn merge_colors(above: &[u16], left: &[u16]) -> ([u16; 16], usize) {
    let mut all = [0; 16];
    let total = above.len() + left.len();
    all[..above.len()].copy_from_slice(above);
    all[above.len()..total].copy_from_slice(left);
    all[..total].sort_unstable();
    let mut count = 0;
    for i in 0..total {
        if count == 0 || all[i] != all[count - 1] {
            all[count] = all[i];
            count += 1;
        }
    }
    (all, count)
}

/// The colors of the samples around one, by their numbers.
///
/// The color of a sample is stored as its place in a list of all colors. This list starts with the
/// ones here, and the others follow in the order of their numbers.
#[derive(Clone, Copy)]
pub(crate) struct NearColors {
    /// Up to three different colors, with the most likely ones first.
    colors: [u8; 3],
    count: usize,
    /// This depends on how many of the samples have the same color.
    pub context: usize,
}

impl NearColors {
    /// Looks at the samples to the left, above, and between them. At least one of these must exist.
    /// `map` has the colors of all samples in rows of `stride`.
    #[inline(always)]
    pub fn new(map: &[u8], stride: usize, x: usize, y: usize) -> Self {
        let at = y * stride + x;
        if x == 0 || y == 0 {
            let only = map[if x == 0 { at - stride } else { at - 1 }];
            return NearColors { colors: [only; 3], count: 1, context: 0 };
        }
        let (corner, above, left) = (map[at - stride - 1], map[at - stride], map[at - 1]);
        // The one in the corner says less than the others.
        let (colors, count, context) = if left == above {
            match corner == left {
                true => ([left; 3], 1, 4),
                false => ([left, corner, corner], 2, 3),
            }
        } else if corner == left {
            ([left, above, above], 2, 2)
        } else if corner == above {
            ([above, left, left], 2, 2)
        } else {
            ([left.min(above), left.max(above), corner], 3, 1)
        };
        NearColors { colors, count, context }
    }

    /// The place of a color in the list.
    #[inline(always)]
    pub fn place_of(&self, color: u8) -> usize {
        let near = &self.colors[..self.count];
        if let Some(place) = near.iter().position(|&near| near == color) {
            return place;
        }
        // Every larger number that comes first moves it back.
        usize::from(color) + near.iter().filter(|&&near| near > color).count()
    }

    /// The color at a place in the list.
    #[inline(always)]
    pub fn color_at(&self, place: usize) -> u8 {
        let mut near = self.colors;
        let near = &mut near[..self.count];
        if place < near.len() {
            return near[place];
        }
        near.sort_unstable();
        let first = (place - near.len()) as u8;
        near.iter().fold(first, |color, &near| color + u8::from(near <= color))
    }
}

/// How many bits are needed for numbers below `value`.
pub(crate) fn ceil_log2(value: u32) -> u32 {
    match value {
        0 | 1 => 0,
        _ => 32 - (value - 1).leading_zeros(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All colors in their order, like in the specification: the colors around get points, and
    /// those with the most points come first.
    fn sort_colors(map: &[u8; 4], x: usize, y: usize) -> ([u8; 8], usize) {
        let mut points = [0; 8];
        let mut add = |i: usize, value: usize| points[usize::from(map[i])] += value;
        if x > 0 {
            add(y * 2, 2);
        }
        if y > 0 {
            add(x, 2);
        }
        if x > 0 && y > 0 {
            add(0, 1);
        }
        let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
        order.sort_by_key(|&color| std::cmp::Reverse(points[usize::from(color)]));
        points.sort_unstable();
        let context = match points[5..] {
            [0, 0, 2] => 0,
            [1, 2, 2] => 1,
            [0, 2, 3] => 2,
            [0, 1, 4] => 3,
            [0, 0, 5] => 4,
            _ => unreachable!("there are no other sums"),
        };
        (order, context)
    }

    #[test]
    fn near_colors_come_first() {
        for i in 0..512 {
            let map = [i % 8, i / 8 % 8, i / 64, 0].map(|color| color as u8);
            for (x, y) in [(1, 0), (0, 1), (1, 1)] {
                let (order, context) = sort_colors(&map, x, y);
                let near = NearColors::new(&map, 2, x, y);
                assert_eq!(near.context, context, "{map:?} {x} {y}");
                assert_eq!([0, 1, 2, 3, 4, 5, 6, 7].map(|i| near.color_at(i)), order);
                for (place, color) in order.into_iter().enumerate() {
                    assert_eq!(near.place_of(color), place, "{map:?} {x} {y} {color}");
                }
            }
        }
    }
}
