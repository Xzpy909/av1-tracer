//! Where the edges between transforms are, and how strongly each of them is smoothed.

use crate::block::{BlockSize, TxSize};
use crate::simd::{dispatch, Bytes, RowsMut, Simd};
use std::ops::Range;

/// What is known about a place, in a line of its own for each row.
#[derive(Clone, Copy)]
pub(super) enum Line {
    /// The sizes of the transforms, as numbers that [`sides`] makes.
    Widths,
    Heights,
    /// The levels: those for vertical and for horizontal edges of luma, or those of U and V.
    FirstLevels,
    SecondLevels,
}

/// The number of lines for each row.
const LINES: usize = 4;
/// So many numbers in front of a line can be read, and [`Layout::fill`] can change as many behind it.
const MARGIN: usize = 32;

/// How some rows of a plane are divided into transforms, and how strongly their edges are smoothed.
/// There are numbers for each 4x4 samples, and only one byte for each, so that a vector has many of
/// them. Positions are in units of 4 samples.
#[derive(Default)]
pub(super) struct Layout {
    numbers: Vec<u8>,
    /// The distance between two lines.
    stride: usize,
    first_row: usize,
}

/// Numbers for the width and height of a transform. The lower 5 bits are those that are zero in the
/// positions of its edges. Above them, a bit is set for at least 8 samples, and another one for at
/// least 16.
pub(super) fn sides(size: TxSize) -> [u8; 2] {
    const SIDES: [[u8; 2]; 19] = {
        const KINDS: [u8; 5] = [0, LONG, LONG | LONGEST, LONG | LONGEST, LONG | LONGEST];
        let mut sides = [[0; 2]; 19];
        let mut i = 0;
        while i < 25 {
            let size = TxSize::from_log2(i / 5 + 2, i % 5 + 2);
            let (x, y) = (size.width4(), size.height4());
            sides[size as usize] = [
                KINDS[x.ilog2() as usize] | (x - 1) as u8,
                KINDS[y.ilog2() as usize] | (y - 1) as u8,
            ];
            i += 1;
        }
        sides
    };
    SIDES[size as usize]
}

/// The bits to add to the numbers for the transforms of a block if only its own edges are smoothed.
pub(super) fn sides_of_block(size: BlockSize) -> [u8; 2] {
    [size.width4() as u8 - 1, size.height4() as u8 - 1]
}

/// An edge between two transforms is a byte: the level from 0 to 63, and bits for the shorter one of
/// them. Without a level there is nothing to do.
pub(super) const LEVEL: u8 = 63;
/// Both have at least 8 samples on their side of the edge.
pub(super) const LONG: u8 = 64;
/// Both have at least 16 samples.
pub(super) const LONGEST: u8 = 128;

impl Layout {
    /// Prepares the memory for some rows. The first one can be a wrapped negative number.
    pub fn start(&mut self, first_row: usize, rows: usize, columns: usize) {
        self.first_row = first_row;
        // The vectors for finding edges have up to 64 bytes.
        self.stride = columns.next_multiple_of(64) + 2 * MARGIN;
        self.numbers.resize(rows * LINES * self.stride, 0);
    }

    #[inline(always)]
    fn place(&self, row: usize, line: Line, column: usize) -> usize {
        let row = row.wrapping_sub(self.first_row);
        (row * LINES + line as usize) * self.stride + MARGIN + column
    }

    /// Sets the four numbers for the places of a block or transform, which is up to 32 of them wide.
    /// More places to the right change as well, so those must come later.
    #[inline(always)]
    pub fn fill(&mut self, rows: Range<usize>, column: usize, width: usize, values: [u8; LINES]) {
        const WIDTH: usize = 16;
        let values = values.map(|value| [value; WIDTH]);
        let start = self.place(rows.start, Line::Widths, column);
        let count = rows.len() * LINES;
        for start in [start, start + WIDTH].into_iter().take(width.div_ceil(WIDTH)) {
            let lines = (&mut self.numbers[start..], self.stride);
            let mut lines = RowsMut::<_, WIDTH>::new(lines, count);
            for y in (0..count).step_by(LINES) {
                for (i, value) in values.iter().enumerate() {
                    *lines.row(y + i) = *value;
                }
            }
        }
    }

    /// The same for the sizes alone, in one row and for up to 16 places.
    #[inline(always)]
    pub fn fill_sizes(&mut self, row: usize, column: usize, sizes: [u8; 2]) {
        for (line, size) in [Line::Widths, Line::Heights].into_iter().zip(sizes) {
            let start = self.place(row, line, column);
            self.numbers[start..start + 16].copy_from_slice(&[size; 16]);
        }
    }

    /// Everything about the last row.
    pub fn last_row(&self) -> &[u8] {
        &self.numbers[self.numbers.len() - LINES * self.stride..]
    }

    /// The same for the first row, to replace it.
    pub fn first_row_mut(&mut self) -> &mut [u8] {
        &mut self.numbers[..LINES * self.stride]
    }

    fn line(&self, row: usize, line: Line, columns: usize) -> &[u8] {
        let start = self.place(row, line, 0);
        &self.numbers[start..start + columns.next_multiple_of(64)]
    }

    /// Finds the vertical edges in a row, one for each column. There is never one at the start.
    pub fn find_vertical(&self, row: usize, levels: Line, edges: &mut [u8]) {
        const PLACES: [u8; 64] = {
            let mut places = [0; 64];
            let mut i = 0;
            while i < 64 {
                places[i] = i as u8 % 32;
                i += 1;
            }
            places
        };
        let lines = [Line::Widths, levels].map(|line| {
            let start = self.place(row, line, 0);
            let end = start + edges.len().next_multiple_of(64);
            [&self.numbers[start..end], &self.numbers[start - 1..end - 1]]
        });
        find(lines, &PLACES, edges);
        edges[0] = 0;
    }

    /// Finds the edges above a row, one for each column.
    pub fn find_horizontal(&self, row: usize, levels: Line, edges: &mut [u8]) {
        let lines = [Line::Heights, levels]
            .map(|line| [row, row - 1].map(|row| self.line(row, line, edges.len())));
        find(lines, &[row as u8 % 32; 64], edges);
    }
}

dispatch! {
    /// Finds edges from the sizes and the levels, both at each place and on the other side of the
    /// edge. `places` are the positions, and repeat after 64 of them.
    fn find(lines: [[&[u8]; 2]; 2], places: &[u8; 64], edges: &mut [u8]) = find_with_vectors;
}

#[inline(always)]
fn find_with_vectors<S: Simd>(
    simd: S,
    [sizes, levels]: [[&[u8]; 2]; 2],
    places: &[u8; 64],
    edges: &mut [u8],
) {
    let (none, kinds) = (simd.bytes(0), simd.bytes(LONG | LONGEST));
    for (i, edges) in edges.chunks_mut(4 * S::LANES).enumerate() {
        let x = i * 4 * S::LANES;
        let places = simd.load_bytes(&places[x % 64..]);
        let size = simd.load_bytes(&sizes[0][x..]);
        let other_size = simd.load_bytes(&sizes[1][x..]);
        let level = simd.load_bytes(&levels[0][x..]);
        let other_level = simd.load_bytes(&levels[1][x..]);
        // The other side only matters if there is no level on this one.
        let level = level + other_level.and(level.is_equal(none));
        let kind = size.and(kinds).min_unsigned(other_size.and(kinds));
        let is_edge = size.and(places).is_equal(none);
        let found = (level + kind).and(is_edge);
        if edges.len() == 4 * S::LANES {
            found.store_start(edges);
        } else {
            let mut all = [0u8; 64];
            found.store_start(&mut all[..4 * S::LANES]);
            edges.copy_from_slice(&all[..edges.len()]);
        }
    }
}
