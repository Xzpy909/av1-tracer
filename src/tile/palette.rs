//! Palettes: blocks with a few colors, and an index for each sample.

use super::{Block, Reader};
use crate::block::{mode, BlockInfo};
use crate::symbol::SymbolDecoder;

/// The number of samples in the largest blocks with palettes
const AREA: usize = 64 * 64;

/// The palettes of a block, and the index of each sample.
pub(super) struct Palettes {
    /// Up to eight colors for each plane.
    pub colors: [[u16; 8]; 3],
    /// Indices for luma and for both color planes, in rows of 64.
    pub indices: [[u8; AREA]; 2],
}

impl Default for Palettes {
    fn default() -> Self {
        Palettes { colors: [[0; 8]; 3], indices: [[0; AREA]; 2] }
    }
}

impl Reader<'_> {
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
            let map = &mut self.palettes.indices[plane];
            let modes = &mut self.cdfs.modes;
            let cdfs = match plane {
                0 => &mut modes.palette_y_color[colors - 2],
                _ => &mut modes.palette_uv_color[colors - 2],
            };
            let read = match colors {
                2 => read_indices::<2>,
                3 => read_indices::<3>,
                4 => read_indices::<4>,
                5 => read_indices::<5>,
                6 => read_indices::<6>,
                7 => read_indices::<7>,
                _ => read_indices::<8>,
            };
            read(&mut self.symbols, cdfs, area.map(|(_, visible)| visible), map);
            repeat_last(map, area);
        }
    }
}

/// Reads the color of each sample in an area, by diagonals from the upper right to the lower left.
/// There are `N` colors, and a row in `cdfs` for each context.
fn read_indices<const N: usize>(
    symbols: &mut SymbolDecoder,
    cdfs: &mut [[u16; 9]; 5],
    [width, height]: [usize; 2],
    map: &mut [u8; AREA],
) {
    // The compiler keeps a copy in registers.
    let mut reader = symbols.clone();
    map[0] = reader.below(N as u32) as u8;
    for diagonal in 1..width + height - 1 {
        let rows = (diagonal + 1).saturating_sub(width)..(diagonal + 1).min(height);
        // The samples in the first row and in the first column have only one other around them.
        if rows.start == 0 {
            let order = order_after(map[diagonal - 1]);
            map[diagonal] = read_color::<N>(&mut reader, cdfs, order);
        }
        let (first, end) = (rows.start.max(1), rows.end.min(diagonal));
        // The sample to the left is the one above the next sample.
        let mut above = usize::from(map[(first * 63 + diagonal - 64) % AREA]);
        for row in first..end {
            let place = row * 63 + diagonal;
            let left = usize::from(map[(place - 1) % AREA]);
            let corner = usize::from(map[(place - 65) % AREA]);
            let order = ORDERS[(left | above << 3 | corner << 6) % ORDERS.len()];
            above = left;
            map[place % AREA] = if order >> 24 == 4 && reader.is_first::<N>(&mut cdfs[4]) {
                left as u8
            } else {
                read_color::<N>(&mut reader, cdfs, order)
            };
        }
        if rows.end > diagonal {
            let order = order_after(map[(diagonal - 1) * 64]);
            map[diagonal * 64] = read_color::<N>(&mut reader, cdfs, order);
        }
    }
    *symbols = reader;
}

/// Reads the color of a sample, which is stored as its place in a list of all colors.
#[inline(always)]
fn read_color<const N: usize>(
    symbols: &mut SymbolDecoder,
    cdfs: &mut [[u16; 9]; 5],
    order: u32,
) -> u8 {
    let place = symbols.of_some::<N>(&mut cdfs[(order >> 24) as usize]);
    (order >> (3 * place)) as u8 % 8
}

/// Samples behind the edge of the frame repeat the last ones. The area has a width and a height, each
/// with the part that is inside the frame.
fn repeat_last(map: &mut [u8; AREA], area: [(usize, usize); 2]) {
    let [(width, visible_width), (height, visible_height)] = area;
    if visible_width < width {
        for row in map.chunks_exact_mut(64).take(visible_height) {
            let last = row[visible_width - 1];
            row[visible_width..width].fill(last);
        }
    }
    for y in visible_height..height {
        let last = (visible_height - 1) * 64;
        map.copy_within(last..last + width, y * 64);
    }
}

/// The lists of all colors for each combination of the samples to the left, above, and between them,
/// see [`order_of`]. The index has 3 bits for each of these samples.
static ORDERS: [u32; 512] = {
    let mut orders = [0; 512];
    let mut i = 0;
    while i < 512 {
        orders[i] = order_of(i as u32 % 8, i as u32 / 8 % 8, i as u32 / 64);
        i += 1;
    }
    orders
};

/// The list for a sample that has only one other around it, which has this color
#[inline(always)]
fn order_after(color: u8) -> u32 {
    // It is the same as if all of them have this color, but the context is 0.
    ORDERS[usize::from(color % 8) * (1 + 8 + 64)] % (1 << 24)
}

/// A list of all colors by their numbers, with 3 bits for each one. It starts with those of the samples
/// around, as in [`NearColors`], and the others follow in the order of their numbers. The bits after
/// the list have the context.
const fn order_of(left: u32, above: u32, corner: u32) -> u32 {
    let (near, count, context) = if left == above {
        if corner == left {
            ([left, left, left], 1, 4)
        } else {
            ([left, corner, corner], 2, 3)
        }
    } else if corner == left {
        ([left, above, above], 2, 2)
    } else if corner == above {
        ([above, left, left], 2, 2)
    } else if left < above {
        ([left, above, corner], 3, 1)
    } else {
        ([above, left, corner], 3, 1)
    };
    let (mut order, mut place) = (0, 0);
    while place < count {
        order |= near[place] << (3 * place);
        place += 1;
    }
    let mut color = 0;
    while color < 8 {
        if color != near[0] && color != near[1] && color != near[2] {
            order |= color << (3 * place);
            place += 1;
        }
        color += 1;
    }
    order | context << 24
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
                let list = match (x, y) {
                    (1, 1) => ORDERS[usize::from(map[2] | map[1] << 3) | usize::from(map[0]) << 6],
                    _ => order_after(map[x + 2 * y - 1 - usize::from(y > 0)]),
                };
                assert_eq!([0, 1, 2, 3, 4, 5, 6, 7].map(|i| (list >> (3 * i)) as u8 % 8), order);
                assert_eq!((list >> 24) as usize, context);
                for (place, color) in order.into_iter().enumerate() {
                    assert_eq!(near.place_of(color), place, "{map:?} {x} {y} {color}");
                }
            }
        }
    }
}
