//! How much contrast there is in the parts of a superblock.

use super::super::differences::Samples;
use super::super::plan::Square;
use super::SUPERBLOCK;
use crate::block::BlockSize;
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd};

/// The sums for squares of all sizes from 4x4 to 32x32 samples in a superblock.
pub(super) struct Contrasts {
    /// Those with 4x4 samples come first, row by row, and then larger and larger ones.
    sums: [Sums; STARTS[4]],
    /// For each square of 8x8, the sum of the standard deviations in its four squares of 4x4.
    deviations: [f32; 64],
}

/// Where the squares of each size start, and the end.
const STARTS: [usize; 5] = [0, 256, 320, 336, 340];

/// The sum of the samples in a square, and the sum of their squares.
#[derive(Clone, Copy, Default)]
struct Sums {
    samples: u32,
    squares: u64,
}

impl Default for Contrasts {
    fn default() -> Self {
        Contrasts { sums: [Sums::default(); STARTS[4]], deviations: [0.0; 64] }
    }
}

impl Contrasts {
    /// Goes through the samples of the next superblock.
    pub fn start(&mut self, samples: Samples) {
        let mut smallest = [[[0; 2]; SUPERBLOCK]; SUPERBLOCK];
        add_up(samples, &mut smallest);
        for (sums, &[samples, squares]) in self.sums.iter_mut().zip(smallest.as_flattened()) {
            *sums = Sums { samples: samples as u32, squares: squares as u64 };
        }
        for size in 1..4 {
            let (known, sums) =
                self.sums[STARTS[size - 1]..].split_at_mut(STARTS[size] - STARTS[size - 1]);
            let width = SUPERBLOCK >> size;
            for (y, x) in (0..width).flat_map(|y| (0..width).map(move |x| (y, x))) {
                let first = (y * 2 * width + x) * 2;
                let parts = [first, first + 1, first + 2 * width, first + 2 * width + 1];
                sums[y * width + x] = Sums {
                    samples: parts.iter().map(|&part| known[part].samples).sum(),
                    squares: parts.iter().map(|&part| known[part].squares).sum(),
                };
            }
        }
    }

    /// Prepares everything for `deviation`.
    pub fn find_deviations(&mut self) {
        self.deviations = [0.0; 64];
        for (i, sums) in self.sums[..STARTS[1]].iter().enumerate() {
            let (row, column) = (i / SUPERBLOCK, i % SUPERBLOCK);
            let (samples, squares) = (sums.samples as f32, sums.squares as f32);
            let variance = (squares - samples * samples / 16.0) / 16.0;
            self.deviations[row / 2 * 8 + column / 2] += variance.max(0.0).sqrt();
        }
    }

    /// The average of the standard deviations in the squares of 4x4 samples in a block. For smaller
    /// blocks than 8x8, this includes those next to it.
    pub fn deviation(&self, (row, column): (usize, usize), size: BlockSize) -> f32 {
        let (row, column) = (row % SUPERBLOCK / 2, column % SUPERBLOCK / 2);
        let (rows, columns) = (size.height4().div_ceil(2), size.width4().div_ceil(2));
        let lines = self.deviations.chunks_exact(8).skip(row).take(rows);
        let sum: f32 = lines.flat_map(|line| &line[column..column + columns]).sum();
        sum / (4 * rows * columns) as f32
    }

    /// The variances of the samples in the quarters of a square.
    pub fn of_quarters(&self, square: Square) -> [f32; 4] {
        square.quarters().map(|quarter| {
            // Quarters of the smallest squares have 4x4 samples.
            let size = square.log2 - 3;
            let [row, column] =
                [quarter.row, quarter.column].map(|place| (place % SUPERBLOCK) >> size);
            let place = STARTS[size] + row * (SUPERBLOCK >> size) + column;
            self.sums[place].variance(16 << (2 * size))
        })
    }
}

impl Sums {
    /// The variance of so many samples.
    fn variance(&self, count: usize) -> f32 {
        let average = f64::from(self.samples) / count as f64;
        (self.squares as f64 / count as f64 - average.powi(2)) as f32
    }
}

dispatch! {
    /// Adds up the samples and their squares for each square of 4x4 in a superblock.
    fn add_up(
        samples: Samples,
        sums: &mut [[[i32; 2]; SUPERBLOCK]; SUPERBLOCK],
    ) = add_up_with_vectors;
}

#[inline(always)]
fn add_up_with_vectors<S: Simd>(
    simd: S,
    samples: Samples,
    sums: &mut [[[i32; 2]; SUPERBLOCK]; SUPERBLOCK],
) {
    let simd = simd.eight();
    let ones = simd.shorts(1);
    let rows = Rows::<_, { 4 * SUPERBLOCK }>::new(samples, 4 * SUPERBLOCK);
    for (y, sums) in sums.iter_mut().enumerate() {
        for (x, sums) in sums.chunks_exact_mut(4).enumerate() {
            let mut totals = [simd.ints(0); 2];
            for i in 0..4 {
                let samples = simd.load_shorts::<_, 16>(&rows.row(y * 4 + i)[x * 16..]);
                totals[0] = totals[0] + samples.multiply_pairs(ones);
                totals[1] = totals[1] + samples.multiply_pairs(samples);
            }
            // Two sums of samples, then two of squares, and the same again
            let mut both = [0; 8];
            totals[0].add_neighbors(totals[1]).store(&mut both);
            for (i, sums) in sums.iter_mut().enumerate() {
                let first = i / 2 * 4 + i % 2;
                *sums = [both[first], both[first + 2]];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::with_all_vectors;

    #[test]
    fn variances_of_quarters() {
        // One quarter has the largest number with 12 bits everywhere, except for four samples in the
        // last 4x4 of it, which are a bit lower.
        let sample = |i: usize| match (i / 70, i % 70) {
            (60 | 62, 61 | 63) => 4091,
            (32.., 32..64) => 4095,
            _ => 7,
        };
        let samples: Vec<u16> = (0..64 * 70).map(sample).collect();
        let mut contrasts = Contrasts::default();
        contrasts.start((&samples, 70));
        for (log2, expected) in [(3, 3.0), (4, 0.9375), (5, 0.246094), (6, 0.062256)] {
            // The squares that end with these samples, in the second superblock of the second row
            let start = 32 - (1 << (log2 - 2));
            let square = Square { row: start, column: start, log2 };
            let [first @ .., last] = contrasts.of_quarters(square);
            assert_eq!(first, [0.0; 3]);
            assert!((last - expected).abs() < 1e-6, "{last} instead of {expected}");
        }
    }

    #[test]
    fn sums_are_exact() {
        let samples: Vec<u16> = (0..64 * 64).map(|i| (i * i % 4096) as u16).collect();
        let mut expected = [[[0; 2]; SUPERBLOCK]; SUPERBLOCK];
        for (i, &sample) in samples.iter().enumerate() {
            let sums = &mut expected[i / 256][i % 64 / 4];
            *sums = [sums[0] + i32::from(sample), sums[1] + i32::from(sample).pow(2)];
        }
        fn check<S: Simd>(
            simd: S,
            samples: Samples,
            expected: &[[[i32; 2]; SUPERBLOCK]; SUPERBLOCK],
        ) {
            let mut sums = [[[0; 2]; SUPERBLOCK]; SUPERBLOCK];
            add_up_with_vectors(simd, samples, &mut sums);
            assert_eq!(&sums, expected);
        }
        with_all_vectors!(check((&samples, 64), &expected));
    }
}
