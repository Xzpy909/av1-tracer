//! Remembering how good predictions from other frames are.
//!
//! Blocks of many sizes are tried for each part of a superblock, and often with the same motion.
//! Then the predicted samples are the same too, and the result can be put together from before.

use super::SUPERBLOCK;
use crate::block::{BlockSize, Mv};

/// The base 2 logarithm of the largest width and height of blocks that this is for.
const SIZE_LOG2: usize = 5;
/// The size in units of 4 samples.
const SIZE: usize = 1 << (SIZE_LOG2 - 2);
/// The number of squares of 8x8 samples next to each other in that size.
const COLUMNS: usize = SIZE / 2;

/// Reference frames, vectors and filters.
pub(super) type Motion = ([i8; 2], [Mv; 2], [u8; 2]);

/// How much the luma samples of a superblock are off, for all kinds of motion that have been tried.
pub(super) struct Memory {
    /// All results, with new ones at the end. Most searches are for one of the last ones, so it
    /// helps that they are close together.
    results: Vec<Results>,
    /// Lists of results whose keys lead to the same place: the number of the newest one, or
    /// `NOTHING`.
    places: Box<[u32; PLACES]>,
    /// The lowest result of all for each square of 8x8 samples, row by row.
    lowest: [f32; 64],
}

/// The number of lists. Most superblocks have 1000 to 2000 results.
const PLACES: usize = 4096;
/// The end of a list.
const NOTHING: u32 = u32::MAX;

/// The results for one kind of motion and a quarter of a superblock.
struct Results {
    key: u128,
    /// The next one in the same list, or `NOTHING`.
    next: u32,
    /// One bit for each square of 8x8 samples that is known.
    known: u16,
    squares: [f32; COLUMNS * COLUMNS],
}

/// Makes a number from a key that depends on all of its bits.
#[inline]
pub(super) fn mix(key: u128) -> u64 {
    // Both halves of a product depend on all bits of its factors.
    let multiply = |a: u64, b: u64| {
        let product = u128::from(a) * u128::from(b);
        product as u64 ^ (product >> 64) as u64
    };
    let half = multiply(key as u64 ^ 0x9E37_79B9_7F4A_7C15, 0xD6E8_FEB8_6659_FD93);
    multiply(half ^ (key >> 64) as u64, 0xA076_1D64_78BD_642F)
}

impl Default for Memory {
    fn default() -> Self {
        Memory {
            results: Vec::new(),
            places: Box::new([NOTHING; PLACES]),
            lowest: [f32::INFINITY; 64],
        }
    }
}

impl Memory {
    /// Prepares for the next superblock.
    pub fn clear(&mut self) {
        self.results.clear();
        self.places.fill(NOTHING);
        self.lowest.fill(f32::INFINITY);
    }

    /// Finds the results for a kind of motion and the quarter of the superblock with this place.
    /// If there are none, this makes room for them. They keep their number until `clear`.
    pub fn find(&mut self, place: (usize, usize), motion: Motion) -> usize {
        let key = key(place, motion);
        let first = &mut self.places[mix(key) as usize % PLACES];
        let mut number = *first;
        while let Some(results) = self.results.get(number as usize) {
            if results.key == key {
                return number as usize;
            }
            number = results.next;
        }
        let results = Results { key, next: *first, known: 0, squares: [0.0; COLUMNS * COLUMNS] };
        *first = self.results.len() as u32;
        self.results.push(results);
        self.results.len() - 1
    }

    /// Adds up the results for a block, if all of them are known. `number` comes from `find`.
    pub fn sum(&self, number: usize, place: (usize, usize), size: BlockSize) -> Option<f32> {
        let results = &self.results[number];
        let start = place.0 % SIZE / 2 * COLUMNS + place.1 % SIZE / 2;
        let (width, height) = (size.width() / 8, size.height() / 8);
        let mut sum = 0.0;
        for y in 0..height {
            let row = start + y * COLUMNS;
            let needed = (1 << width) - 1;
            if results.known >> row & needed != needed {
                return None;
            }
            for square in &results.squares[row..row + width] {
                sum += square;
            }
        }
        Some(sum)
    }

    /// Keeps the results for a block, which come row by row. `number` comes from `find`.
    pub fn add(
        &mut self,
        number: usize,
        place: (usize, usize),
        size: BlockSize,
        differences: &[f32],
    ) {
        let results = &mut self.results[number];
        let start = place.0 % SIZE / 2 * COLUMNS + place.1 % SIZE / 2;
        let first = place.0 % SUPERBLOCK / 2 * 8 + place.1 % SUPERBLOCK / 2;
        let width = size.width() / 8;
        for (y, differences) in differences.chunks_exact(width).enumerate() {
            let row = start + y * COLUMNS;
            results.known |= ((1 << width) - 1) << row;
            results.squares[row..row + width].copy_from_slice(differences);
            let lowest = &mut self.lowest[first + y * 8..][..width];
            for (lowest, &difference) in lowest.iter_mut().zip(differences) {
                *lowest = lowest.min(difference);
            }
        }
    }

    /// Adds up the lowest results for each part of a block, whatever their motion.
    pub fn lowest(&self, place: (usize, usize), size: BlockSize) -> f32 {
        let first = place.0 % SUPERBLOCK / 2 * 8 + place.1 % SUPERBLOCK / 2;
        let rows =
            (0..size.height() / 8).map(|y| &self.lowest[first + y * 8..][..size.width() / 8]);
        rows.flatten().sum()
    }
}

/// Splits a block into parts that are small enough. Returns how many of them are below and next to
/// each other, and their size.
pub(super) fn parts(size: BlockSize) -> ((usize, usize), BlockSize) {
    let [width, height] = [size.width_log2(), size.height_log2()].map(|side| side.min(SIZE_LOG2));
    let part = BlockSize::from_log2(width, height).expect("the parts of blocks have valid sizes");
    ((size.height() / part.height(), size.width() / part.width()), part)
}

/// Puts the motion and the number of the quarter into a single number. This is much faster than
/// using all of them to find a place in the memory.
fn key((row, column): (usize, usize), (references, mv, filters): Motion) -> u128 {
    let quarter = row % SUPERBLOCK / SIZE * 2 + column % SUPERBLOCK / SIZE;
    let [first, second] = references.map(|name| name as u8);
    let bytes = [first, second, filters[0], filters[1], quarter as u8, 0, 0, 0];
    let [a, b] = mv.map(|mv| [mv.row.to_ne_bytes(), mv.col.to_ne_bytes()]);
    let vectors = [a[0], a[1], b[0], b[1]].as_flattened().try_into().expect("there are 8 bytes");
    u128::from(u64::from_ne_bytes(bytes)) << 64 | u128::from(u64::from_ne_bytes(vectors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use BlockSize::*;

    /// Adds up what is known about a block.
    fn sum(
        memory: &mut Memory,
        place: (usize, usize),
        size: BlockSize,
        motion: Motion,
    ) -> Option<f32> {
        let number = memory.find(place, motion);
        memory.sum(number, place, size)
    }

    fn add(
        memory: &mut Memory,
        place: (usize, usize),
        size: BlockSize,
        motion: Motion,
        differences: &[f32],
    ) {
        let number = memory.find(place, motion);
        memory.add(number, place, size, differences);
    }

    #[test]
    fn adds_up_parts() {
        let motion = ([1, 4], [Mv::new(-8, 20), Mv::new(3, 0)], [0, 1]);
        let memory = &mut Memory::default();
        add(memory, (20, 24), B16x8, motion, &[1.0, 2.0]);
        assert_eq!(sum(memory, (20, 24), B16x16, motion), None);
        add(memory, (22, 24), B16x8, motion, &[4.0, 8.0]);
        assert_eq!(sum(memory, (20, 24), B16x16, motion), Some(15.0));
        assert_eq!(sum(memory, (20, 26), B8x16, motion), Some(10.0));

        let other = ([1, 4], motion.1, [1, 0]);
        assert_eq!(sum(memory, (20, 24), B16x16, other), None);
        assert_eq!(sum(memory, (28, 24), B16x16, motion), None);
        assert_eq!(sum(memory, (20, 16), B16x16, motion), None);
        assert_eq!(sum(memory, (20, 24), B16x16, motion), Some(15.0));
        memory.clear();
        assert_eq!(sum(memory, (20, 24), B16x16, motion), None);
    }

    /// Many results share a list with others.
    #[test]
    fn finds_results_in_lists() {
        let memory = &mut Memory::default();
        let motion = |i: i32| ([1, -1], [Mv::new(i % 100, i / 100), Mv::ZERO], [0, 0]);
        for i in 0..10_000 {
            add(memory, (16, 0), B8x8, motion(i), &[i as f32]);
        }
        for i in 0..10_000 {
            assert_eq!(sum(memory, (16, 0), B8x8, motion(i)), Some(i as f32));
        }
    }

    #[test]
    fn keeps_the_lowest_results() {
        let motion = |row| ([1, -1], [Mv::new(row, 0), Mv::ZERO], [0, 0]);
        let memory = &mut Memory::default();
        add(memory, (20, 24), B16x8, motion(0), &[5.0, 2.0]);
        add(memory, (20, 24), B16x8, motion(8), &[3.0, 4.0]);
        add(memory, (22, 24), B16x8, motion(8), &[1.0, 1.0]);
        assert_eq!(memory.lowest((20, 24), B16x8), 5.0);
        assert_eq!(memory.lowest((20, 24), B16x16), 7.0);
        assert_eq!(memory.lowest((20, 26), B8x16), 3.0);
        memory.clear();
        assert_eq!(memory.lowest((20, 24), B16x8), f32::INFINITY);
    }

    #[test]
    fn splits_large_blocks() {
        for (size, counts, part) in
            [(B64x64, (2, 2), B32x32), (B16x64, (2, 1), B16x32), (B32x8, (1, 1), B32x8)]
        {
            assert_eq!(parts(size), (counts, part));
        }
    }
}
