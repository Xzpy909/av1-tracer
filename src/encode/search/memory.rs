//! Remembering how good predictions from other frames are.
//!
//! Blocks of many sizes are tried for each part of a superblock, and often with the same motion.
//! Then the predicted samples are the same too, and the result can be put together from before.

use super::SUPERBLOCK;
use crate::block::{BlockSize, Mv};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The base 2 logarithm of the largest width and height of blocks that this is for.
const SIZE_LOG2: usize = 5;
/// The size in units of 4 samples.
const SIZE: usize = 1 << (SIZE_LOG2 - 2);

/// Reference frames, vectors and filters.
pub(super) type Motion = ([i8; 2], [Mv; 2], [u8; 2]);

/// How much the luma samples of a superblock are off, for all kinds of motion that have been tried.
pub(super) struct Memory {
    results: HashMap<u128, Results, BuildHasherDefault<KeyHasher>>,
    /// The lowest result of all for each square of 8x8 samples, row by row.
    lowest: [f32; 64],
}

/// The results for one kind of motion and a quarter of a superblock.
#[derive(Default)]
struct Results {
    /// One bit for each square of 8x8 samples that is known.
    known: u16,
    squares: [f32; SIZE * SIZE / 4],
}

/// Mixes the bits of a key. The usual way is made for keys that come from others, and is slower.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("keys are numbers");
    }

    #[inline]
    fn write_u128(&mut self, key: u128) {
        self.0 = mix(key);
    }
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
        Memory { results: HashMap::default(), lowest: [f32::INFINITY; 64] }
    }
}

impl Memory {
    /// Prepares for the next superblock.
    pub fn clear(&mut self) {
        self.results.clear();
        self.lowest.fill(f32::INFINITY);
    }

    /// Adds up the results for a block, if all of them are known.
    pub fn find(&self, place: (usize, usize), size: BlockSize, motion: Motion) -> Option<f32> {
        let results = self.results.get(&key(place, motion))?;
        let mut sum = 0.0;
        for y in 0..size.height() / 8 {
            for x in 0..size.width() / 8 {
                let i = (place.0 % SIZE / 2 + y) * SIZE / 2 + place.1 % SIZE / 2 + x;
                if results.known >> i & 1 == 0 {
                    return None;
                }
                sum += results.squares[i];
            }
        }
        Some(sum)
    }

    /// Keeps the results for a block, which come row by row.
    pub fn add(
        &mut self,
        place: (usize, usize),
        size: BlockSize,
        motion: Motion,
        differences: &[f32],
    ) {
        let results = self.results.entry(key(place, motion)).or_default();
        for (i, &difference) in squares(place, size, SIZE).zip(differences) {
            results.known |= 1 << i;
            results.squares[i] = difference;
        }
        for (i, &difference) in squares(place, size, SUPERBLOCK).zip(differences) {
            self.lowest[i] = self.lowest[i].min(difference);
        }
    }

    /// Adds up the lowest results for each part of a block, whatever their motion.
    pub fn lowest(&self, place: (usize, usize), size: BlockSize) -> f32 {
        squares(place, size, SUPERBLOCK).map(|i| self.lowest[i]).sum()
    }
}

/// Splits a block into parts that are small enough. Returns their places and their size.
pub(super) fn parts(
    (row, column): (usize, usize),
    size: BlockSize,
) -> (impl Iterator<Item = (usize, usize)>, BlockSize) {
    let rows = (row..row + size.height4()).step_by(SIZE);
    let columns = (column..column + size.width4()).step_by(SIZE);
    let places = rows.flat_map(move |row| columns.clone().map(move |column| (row, column)));
    let [width, height] = [size.width_log2(), size.height_log2()].map(|side| side.min(SIZE_LOG2));
    (places, BlockSize::from_log2(width, height).expect("the parts of blocks have valid sizes"))
}

/// Puts the motion and the number of the quarter into a single number. This is much faster than
/// using all of them to find a place in the map.
fn key((row, column): (usize, usize), (references, mv, filters): Motion) -> u128 {
    let quarter = row % SUPERBLOCK / SIZE * 2 + column % SUPERBLOCK / SIZE;
    let [first, second] = references.map(|name| name as u8);
    let bytes = [first, second, filters[0], filters[1], quarter as u8];
    let key = bytes.into_iter().fold(0, |key, byte| key << 8 | u128::from(byte));
    let numbers = mv.into_iter().flat_map(|mv| [mv.row, mv.col]);
    numbers.fold(key, |key, number| key << 16 | u128::from(number as u16))
}

/// The squares of 8x8 samples in a block, row by row. They are counted from the start of an area
/// with `length` units of 4 samples on each side. This is a superblock or a quarter of it.
fn squares(
    (row, column): (usize, usize),
    size: BlockSize,
    length: usize,
) -> impl Iterator<Item = usize> {
    let (row, column) = (row % length / 2, column % length / 2);
    let (width, height) = (size.width() / 8, size.height() / 8);
    let columns = length / 2;
    (row..row + height).flat_map(move |y| (column..column + width).map(move |x| y * columns + x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use BlockSize::*;

    #[test]
    fn adds_up_parts() {
        let motion = ([1, 4], [Mv::new(-8, 20), Mv::new(3, 0)], [0, 1]);
        let mut memory = Memory::default();
        memory.add((20, 24), B16x8, motion, &[1.0, 2.0]);
        assert_eq!(memory.find((20, 24), B16x16, motion), None);
        memory.add((22, 24), B16x8, motion, &[4.0, 8.0]);
        assert_eq!(memory.find((20, 24), B16x16, motion), Some(15.0));
        assert_eq!(memory.find((20, 26), B8x16, motion), Some(10.0));

        let other = ([1, 4], motion.1, [1, 0]);
        assert_eq!(memory.find((20, 24), B16x16, other), None);
        assert_eq!(memory.find((28, 24), B16x16, motion), None);
        assert_eq!(memory.find((20, 16), B16x16, motion), None);
        memory.clear();
        assert_eq!(memory.find((20, 24), B16x16, motion), None);
    }

    #[test]
    fn keeps_the_lowest_results() {
        let motion = |row| ([1, -1], [Mv::new(row, 0), Mv::ZERO], [0, 0]);
        let mut memory = Memory::default();
        memory.add((20, 24), B16x8, motion(0), &[5.0, 2.0]);
        memory.add((20, 24), B16x8, motion(8), &[3.0, 4.0]);
        memory.add((22, 24), B16x8, motion(8), &[1.0, 1.0]);
        assert_eq!(memory.lowest((20, 24), B16x8), 5.0);
        assert_eq!(memory.lowest((20, 24), B16x16), 7.0);
        assert_eq!(memory.lowest((20, 26), B8x16), 3.0);
        memory.clear();
        assert_eq!(memory.lowest((20, 24), B16x8), f32::INFINITY);
    }

    #[test]
    fn splits_large_blocks() {
        for (size, places, part) in [
            (B64x64, vec![(16, 32), (16, 40), (24, 32), (24, 40)], B32x32),
            (B16x64, vec![(16, 32), (24, 32)], B16x32),
            (B32x8, vec![(16, 32)], B32x8),
        ] {
            let (all, size) = parts((16, 32), size);
            assert_eq!((all.collect(), size), (places, part));
        }
    }
}
