//! How well people see errors in the parts of a frame. Texture hides them, and a bright area does a
//! bit too, but not in HDR.

use super::frame::Original;
use super::logarithm::{exp2, log2};
use super::quality::WEIGHT_SIZE;
use crate::grid::Grid;
use crate::header::{HLG, PQ};
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd};
use crate::threads::Threads;

/// What hides errors in a kind of pictures.
#[derive(Clone, Copy)]
pub(super) struct Masking {
    /// How strongly texture does it, as a power of its variance.
    texture: f32,
    /// This is added to each variance. Texture that is much weaker hides nothing.
    weakest: f32,
    /// The shares of this that belong to the quarters of a block and to the texture around it. The
    /// rest is for the block as a whole.
    quarters: f32,
    surroundings: f32,
    /// How much more errors count in smooth blocks and in those with strong texture than the power
    /// says. It goes with the square of the logarithm.
    extremes: f32,
    /// How much more errors count in weak texture, as a power of 2. They are not just added to it
    /// there: most of it disappears.
    weak: f32,
    /// This is added to it in black, and less in brighter areas. Half of it is left in dark gray, and
    /// nothing in middle gray.
    weak_in_dark: f32,
    /// How much less errors count in white than in middle gray, and there than in black, as a power
    /// of 2.
    light: f32,
    /// Darker areas count as if they were as bright as this. It is a sample with 8 bits.
    darkest: f32,
    /// How much more errors count everywhere, as a power of 2. This only makes up for the other
    /// values, so that a quality means about the same size for all kinds.
    everywhere: f32,
}

pub(super) const VIDEO: Masking = Masking {
    texture: 0.33,
    weakest: 12.0,
    quarters: 0.5,
    surroundings: 0.0,
    extremes: 0.0,
    weak: 0.0,
    weak_in_dark: 0.5,
    light: 0.3,
    darkest: 0.0,
    everywhere: 0.0,
};
/// For photos and drawings.
pub(super) const PHOTO: Masking = Masking {
    texture: 0.39,
    weakest: 8.5,
    surroundings: 0.2,
    weak: 0.2,
    weak_in_dark: 1.0,
    light: 0.265,
    everywhere: -0.12,
    ..VIDEO
};
/// For photos that were a JPEG file before. The weak texture that it had is gone, so what is smooth
/// now has to stay smooth.
pub(super) const FORMER_JPEG: Masking =
    Masking { weakest: 4.5, quarters: 0.8, extremes: 0.0225, ..PHOTO };
/// For images with letters and symbols.
pub(super) const TEXT: Masking = Masking {
    texture: 0.35,
    weakest: 30.0,
    quarters: 0.2,
    surroundings: 0.15,
    weak_in_dark: 0.0,
    light: 0.33,
    ..VIDEO
};

impl Masking {
    /// The same for samples with a certain transfer function.
    ///
    /// For the brighter half of its light, SDR has 5 times as many levels as from 1 to 2 nits. That
    /// is about how well people see errors. PQ has only twice as many from 500 to 1000 nits, so
    /// errors are easier to see in bright areas. The same goes for the bright half of HLG, but the
    /// dark half is like SDR. In both, texture is a smaller difference between samples than in SDR.
    /// What the others say about weak texture was only measured for SDR.
    fn adapted_to(self, transfer: u8) -> Self {
        let darkest = match transfer {
            PQ => 0.0,
            HLG => 128.0,
            _ => return self,
        };
        Masking {
            texture: self.texture.min(0.35),
            weakest: 0.2 * self.weakest.max(12.0),
            quarters: (self.quarters + 0.2).min(1.0 - self.surroundings),
            extremes: self.extremes + 0.02,
            weak: 0.0,
            weak_in_dark: 0.0,
            light: -1.6,
            darkest,
            everywhere: 0.0,
            ..self
        }
    }

    /// The base 2 logarithm of how strong texture is, compared with a usual amount.
    #[inline(always)]
    fn strength(&self, variance: f32) -> f32 {
        log2((variance + self.weakest) / (100.0 + self.weakest))
    }

    /// The base 2 logarithm of how well errors are seen in texture with a certain variance.
    #[inline(always)]
    fn visibility(&self, variance: f32) -> f32 {
        -self.texture * self.strength(variance)
    }

    /// How close a variance is to that of weak texture: from 0 for smooth areas and strong texture to
    /// 1 where the samples are about 3 levels away from their average.
    #[inline(always)]
    fn weakness(variance: f32) -> f32 {
        /// The base 2 logarithm of that variance, and how far away from it half of the effect is
        /// left.
        const CENTER: f32 = 3.5;
        const WIDTH: f32 = 1.5;
        exp2(-((log2(variance + 1.0) - CENTER) / WIDTH).powi(2))
    }
}

/// What is known about 8x8 luma samples.
#[derive(Clone, Copy, Default)]
struct Block {
    /// How much errors matter without what is around the block.
    weight: f32,
    variance: f32,
}

/// The area around a block has so many other blocks to each side.
const REACH: usize = 2;

/// Edges can have a much higher variance than any texture. They hide no more than this.
const MAX_VARIANCE: f32 = 4000.0;

/// How much errors matter in each 8x8 luma samples, compared with those in gray blocks with a usual
/// amount of texture.
pub(super) fn weights(original: &Original, masking: Masking, threads: &Threads) -> Grid<f32> {
    let masking = masking.adapted_to(original.picture.color.transfer);
    let size = &original.picture.size;
    let plane = &original.luma.planes[0];
    let (rows, columns) = (size.height.div_ceil(WEIGHT_SIZE), size.width.div_ceil(WEIGHT_SIZE));
    let mut blocks = Grid::new(0..rows, 0..columns, Block::default());
    threads.fill_rows(blocks.data_mut(), columns, 8, |row, blocks| {
        let samples = plane.tail((row * WEIGHT_SIZE) as isize, 0);
        weigh_row((samples, plane.stride), masking, blocks);
    });
    let mut output = Grid::new(0..rows, 0..columns, 0.0);
    threads.fill_rows(output.data_mut(), columns, 8, |row, weights| {
        let blocks_of = |row| blocks.row(row, 0..columns);
        for (weight, block) in weights.iter_mut().zip(blocks_of(row)) {
            *weight = block.weight;
        }
        if masking.surroundings == 0.0 {
            return;
        }
        let near = row.saturating_sub(REACH)..(row + REACH + 1).min(rows);
        let mut sums = vec![0.0; columns];
        for row in near.clone() {
            for (sum, block) in sums.iter_mut().zip(blocks_of(row)) {
                *sum += block.variance.min(MAX_VARIANCE);
            }
        }
        for (column, weight) in weights.iter_mut().enumerate() {
            let sums = &sums[column.saturating_sub(REACH)..(column + REACH + 1).min(columns)];
            let variance = sums.iter().sum::<f32>() / (near.len() * sums.len()) as f32;
            *weight *= exp2(masking.surroundings * masking.visibility(variance));
        }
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
    fn weigh_row(samples: (&[u8], usize), masking: Masking, blocks: &mut [Block]) = weigh_blocks;
}

/// The compiler turns most of this into vector instructions.
#[inline(always)]
fn weigh_blocks<S: Simd>(
    simd: S,
    (samples, stride): (&[u8], usize),
    masking: Masking,
    blocks: &mut [Block],
) {
    for (i, blocks) in blocks.chunks_mut(COUNT).enumerate() {
        let samples = Rows::new((&samples[i * COUNT * WEIGHT_SIZE..], stride), WEIGHT_SIZE);
        let [sums, squares] = add_up_quarters(simd, samples);
        // Blocks with an edge have a smooth part too, where errors are easier to see.
        let mut parts = [0.0; COUNT];
        for (sums, squares) in sums.iter().zip(&squares) {
            for x in 0..COUNT {
                parts[x] += exp2(masking.visibility(variance(sums[x], squares[x], 16.0)));
            }
        }
        let mut results = [Block::default(); COUNT];
        for x in 0..COUNT {
            let sum = sums[0][x] + sums[1][x] + sums[2][x] + sums[3][x];
            let squares = squares[0][x] + squares[1][x] + squares[2][x] + squares[3][x];
            let variance = variance(sum, squares, 64.0);
            let in_quarters = masking.quarters * log2(parts[x] / 4.0);
            let share = 1.0 - masking.quarters - masking.surroundings;
            let in_all = share * masking.visibility(variance);
            let extreme = masking.extremes * masking.strength(variance).powi(2);
            let average = (sum as f32 / 64.0).max(masking.darkest);
            let darkness = 1.0 - average / 128.0;
            let light = masking.light * darkness;
            let weak = masking.weak + masking.weak_in_dark * darkness.max(0.0);
            let weak = weak * Masking::weakness(variance);
            let weight = exp2(in_quarters + in_all + extreme + light + weak + masking.everywhere);
            results[x] = Block { weight, variance };
        }
        blocks.copy_from_slice(&results[..blocks.len()]);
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
    fn texture_hides_errors_around_it() {
        let mut picture = Grid::new(0..64, 0..64, 100);
        for (row, column) in (0..64).flat_map(|row| (0..16).map(move |column| (row, column))) {
            picture[(row, column)] = (row + column) as u16 % 2 * 200;
        }
        let original = part(&picture, 0, 0, 60);
        let row = |masking| {
            let weights = weights(&original, masking, &Threads::new(2));
            [0, 1, 2, 3, 4, 7].map(|column| weights[(4, column)])
        };
        // The closer it is, the better errors are hidden, and the texture itself hides them best.
        let [first, second, next, near, far, last] = row(PHOTO);
        assert!(first < second && second < next && next < near && near < far && far == last);
        let [first, second, next, near, far, last] = row(VIDEO);
        assert!(first == second && second < next && next == near && near == far && far == last);
    }

    /// Compares the weights of smooth parts and of those where the samples change by a certain amount
    /// with a usual one.
    fn row(masking: Masking, change: u16) -> [f32; 2] {
        let mut picture = Grid::new(0..192, 0..192, 100);
        for (row, column) in (0..192).flat_map(|row| (64..192).map(move |column| (row, column))) {
            let change = if column < 128 { 20 } else { change };
            picture[(row, column)] = 100 - change / 2 + (row + column) as u16 % 2 * change;
        }
        let weights = weights(&part(&picture, 0, 0, 192), masking, &Threads::new(1));
        [3, 20].map(|column| weights[(4, column)] / weights[(4, 12)])
    }

    #[test]
    fn weights_go_with_the_kind_of_image() {
        let [smooth, weak] = row(VIDEO, 4);
        let [_, strong] = row(VIDEO, 100);
        assert!(smooth > weak && weak > 1.0 && strong < 1.0);
        // In text, weak texture hides nearly nothing. In photos, it should not disappear.
        let text = row(TEXT, 4);
        assert!(text[0] < 1.05 * text[1]);
        let [smooth, weak] = row(PHOTO, 4);
        let [_, strong] = row(PHOTO, 100);
        assert!(smooth < 1.1 * weak && weak > 1.0 && strong < 1.0);
        // Smooth parts of former JPEG files count more, and edges do not hide much more than
        // texture.
        assert!(row(FORMER_JPEG, 4)[0] > 1.1 * smooth);
        assert!(row(FORMER_JPEG, 100)[1] > 1.1 * strong);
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
        for masking in [VIDEO, PHOTO, FORMER_JPEG, TEXT] {
            let [black, gray, white] = row(masking);
            assert!(black > gray && gray > white);
            let weak = masking.weak_in_dark * Masking::weakness(0.0);
            assert!((black / gray - (masking.light + weak).exp2()).abs() < 0.001);
        }
    }

    #[test]
    fn weak_texture_stays_in_dark_parts() {
        // How much more errors count in texture than in a smooth area with the same brightness
        let ratio = |masking: Masking, brightness: u16, change: u16| {
            let mut picture = Grid::new(0..128, 0..128, brightness);
            for (row, column) in (0..128).flat_map(|row| (64..128).map(move |x| (row, x))) {
                picture[(row, column)] =
                    brightness + change * ((row + column) as u16 % 2 * 2) - change;
            }
            let weights = weights(&part(&picture, 0, 0, 128), masking, &Threads::new(1));
            weights[(4, 12)] / weights[(4, 3)]
        };
        assert!(ratio(PHOTO, 30, 3) > 1.2 && ratio(VIDEO, 30, 3) > 0.95);
        for (masking, difference) in [(PHOTO, 1.3), (VIDEO, 1.1), (TEXT, 0.99)] {
            assert!(ratio(masking, 30, 3) > difference * ratio(masking, 140, 3));
            assert!((0.7..1.0).contains(&ratio(masking, 140, 3)));
            assert!(ratio(masking, 30, 25) < 0.65 && ratio(masking, 140, 25) < 0.65);
        }
    }

    #[test]
    fn errors_are_easier_to_see_in_bright_parts_of_hdr() {
        let mut picture = Grid::new(0..64, 0..64, 20);
        for (part, sample) in [60, 100, 140, 180, 220].into_iter().enumerate() {
            picture.fill(0..64, 8 + part * 8..64, sample);
        }
        let mut original = part(&picture, 0, 0, 64);
        for transfer in [PQ, HLG] {
            original.picture.color.transfer = transfer;
            for masking in [VIDEO, PHOTO, FORMER_JPEG, TEXT] {
                let weights = weights(&original, masking, &Threads::new(1));
                let weights = [0, 1, 2, 3, 4, 5].map(|column| weights[(1, column)]);
                let (dark, bright) = weights.split_at(3);
                assert!(bright.windows(2).all(|pair| pair[1] > 1.1 * pair[0]), "{weights:?}");
                // The dark half of HLG has about as many levels as SDR.
                match transfer {
                    PQ => assert!(dark.windows(2).all(|pair| pair[1] > 1.1 * pair[0])),
                    _ => assert!(dark[0] == dark[1] && dark[1] == dark[2]),
                }
                assert!(bright[0] > dark[2], "{weights:?}");
            }
        }
    }
}
