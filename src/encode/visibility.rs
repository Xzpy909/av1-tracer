//! How well people see errors in the parts of a frame. Texture hides them, and a bright area does a
//! bit too.

use super::frame::Original;
use super::logarithm::{exp2, log2};
use super::quality::WEIGHT_SIZE;
use crate::grid::Grid;
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd};
use crate::threads::Threads;

/// What hides errors in a kind of pictures.
#[derive(Clone, Copy)]
pub(super) struct Masking {
    /// How strongly texture does it, as a power of its variance.
    texture: f32,
    /// How much less errors count in white than in middle gray, and there than in black, as a power
    /// of 2.
    light: f32,
}

pub(super) const VIDEO: Masking = Masking { texture: 0.33, light: 0.3 };
/// For photos and drawings.
pub(super) const PHOTO: Masking = Masking { texture: 0.35, light: 0.3 };
/// For images with letters and symbols.
pub(super) const TEXT: Masking = Masking { texture: 0.3, light: 0.0 };

/// How much errors matter in each 8x8 luma samples, compared with those in gray blocks with a usual
/// amount of texture.
pub(super) fn weights(original: &Original, masking: Masking, threads: &Threads) -> Grid<f32> {
    let size = &original.picture.size;
    let plane = &original.luma.planes[0];
    let (rows, columns) = (size.height.div_ceil(WEIGHT_SIZE), size.width.div_ceil(WEIGHT_SIZE));
    let mut output = Grid::new(0..rows, 0..columns, 0.0);
    threads.fill_rows(output.data_mut(), columns, 8, |row, weights| {
        let samples = plane.tail((row * WEIGHT_SIZE) as isize, 0);
        weigh_row((samples, plane.stride), masking, weights);
    });
    output
}

/// So many blocks next to each other are weighed at once.
const COUNT: usize = 16;

/// Something about the four quarters of these blocks.
type Quarters<T> = [[T; COUNT]; 4];

dispatch! {
    /// Weighs the blocks of a row. The samples of the last blocks may lie behind the end of the
    /// frame.
    fn weigh_row(samples: (&[u8], usize), masking: Masking, weights: &mut [f32]) = weigh_blocks;
}

/// The compiler turns most of this into vector instructions.
#[inline(always)]
fn weigh_blocks<S: Simd>(
    simd: S,
    (samples, stride): (&[u8], usize),
    masking: Masking,
    weights: &mut [f32],
) {
    // The base 2 logarithm of the visibility of errors in texture with a certain variance
    let visibility = |variance: f32| -masking.texture * log2((variance + 12.0) / 112.0);
    for (i, weights) in weights.chunks_mut(COUNT).enumerate() {
        let samples = Rows::new((&samples[i * COUNT * WEIGHT_SIZE..], stride), WEIGHT_SIZE);
        let [sums, squares] = add_up_quarters(simd, samples);
        // Blocks with an edge have a smooth part too, where errors are easier to see.
        let mut parts = [0.0; COUNT];
        for (sums, squares) in sums.iter().zip(&squares) {
            for x in 0..COUNT {
                parts[x] += exp2(visibility(variance(sums[x], squares[x], 16.0)));
            }
        }
        let mut results = [0.0; COUNT];
        for x in 0..COUNT {
            let sum = sums[0][x] + sums[1][x] + sums[2][x] + sums[3][x];
            let squares = squares[0][x] + squares[1][x] + squares[2][x] + squares[3][x];
            let in_all = 0.5 * visibility(variance(sum, squares, 64.0));
            let light = masking.light * (1.0 - sum as f32 / (64.0 * 128.0));
            results[x] = (parts[x] / 4.0).sqrt() * exp2(in_all + light);
        }
        weights.copy_from_slice(&results[..weights.len()]);
    }
}

/// Adds up the samples in the quarters of some blocks, and their squares.
#[inline(always)]
fn add_up_quarters<S: Simd>(
    simd: S,
    samples: Rows<u8, { COUNT * WEIGHT_SIZE }>,
) -> [Quarters<i32>; 2] {
    let simd = simd.eight();
    let ones = simd.shorts(1);
    let mut sums = [Quarters::default(); 2];
    for (y, x) in (0..2).flat_map(|y| (0..COUNT / 2).map(move |x| (y, x))) {
        let mut totals = [simd.ints(0); 2];
        for i in 0..4 {
            // The samples of two blocks
            let (row, mut line) = (samples.row(y * 4 + i), [0u16; 16]);
            for k in 0..16 {
                line[k] = u16::from(row[x * 16 + k]);
            }
            let samples = simd.load_shorts::<_, 16>(&line);
            totals[0] = totals[0] + samples.multiply_pairs(ones);
            totals[1] = totals[1] + samples.multiply_pairs(samples);
        }
        // Two sums of samples for the first block, then two of squares, and the same for the other
        let mut both = [0; 8];
        totals[0].add_neighbors(totals[1]).store(&mut both);
        for (i, &sum) in both.iter().enumerate() {
            sums[i / 2 % 2][y * 2 + i % 2][x * 2 + i / 4] = sum;
        }
    }
    sums
}

/// The variance of some samples, from their sum and that of their squares.
#[inline(always)]
fn variance(sum: i32, squares: i32, count: f32) -> f32 {
    squares as f32 / count - (sum as f32 / count).powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::part;

    #[test]
    fn errors_are_hidden_by_texture() {
        let mut picture = Grid::new(0..64, 0..64, 100);
        for (row, column) in (0..64).flat_map(|row| (0..64).map(move |column| (row, column))) {
            picture[(row, column)] = match (row / 8, column / 8) {
                // Weak texture, strong texture, and strong texture only in a corner
                (1, 1) => 100 + (row + column) as u16 % 2 * 10,
                (1, 3) => (row + column) as u16 % 2 * 200,
                (1, 5) if row % 8 < 4 && column % 8 < 4 => (row + column) as u16 % 2 * 200,
                _ => 100,
            };
        }
        let weights = weights(&part(&picture, 0, 0, 60), VIDEO, &Threads::new(2));
        assert_eq!((weights.rows(), weights.columns()), (0..8, 0..8));
        let row: Vec<f32> = weights.row(1, 0..8).to_vec();
        assert!(row[0] > 1.5 && row[0] == row[2] && row[0] == row[4] && row[0] == row[7]);
        assert!(row[1] < row[0] && row[1] > row[5]);
        assert!(row[3] < 0.5 && row[5] > 1.5 * row[3]);
    }

    #[test]
    fn errors_are_easier_to_see_in_dark_parts() {
        let mut picture = Grid::new(0..64, 0..64, 0);
        picture.fill(0..64, 16..32, 128);
        picture.fill(0..64, 32..48, 255);
        let original = part(&picture, 0, 0, 60);
        let row = |masking| {
            let weights = weights(&original, masking, &Threads::new(1));
            [0, 2, 4].map(|column| weights[(1, column)])
        };
        let [black, gray, white] = row(VIDEO);
        assert!(black > 1.2 * gray && gray > 1.2 * white);
        assert!((black / gray - 0.3f32.exp2()).abs() < 0.001);
        let [black, gray, white] = row(TEXT);
        assert!(black == gray && gray == white);
    }
}
