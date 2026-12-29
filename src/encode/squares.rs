//! Looks at squares of 8x8 luma samples to find out what kind of image it is.

use super::differences::subtract;
use super::quality::WEIGHT_SIZE;
use super::quantizer::{Quantizer, SCALE};
use super::transform::ForwardTransform;
use crate::block::TxSize;
use crate::grid::Grid;
use crate::threads::Threads;
use crate::transform::TxType;

/// The length of the squares.
const SIZE: usize = 8;

/// Each thread looks at so many rows of squares at once.
const BAND: usize = 8;

/// Transforms squares of an image.
struct Squares<'a> {
    luma: &'a Grid<u16>,
    transform: ForwardTransform,
}

impl<'a> Squares<'a> {
    fn new(luma: &'a Grid<u16>) -> Self {
        let mut transform = ForwardTransform::default();
        transform.start(TxSize::T8x8);
        Squares { luma, transform }
    }

    /// Gives the average of the samples in a square, and the coefficients of the differences to it.
    fn transform(&mut self, row: usize, column: usize) -> (u16, &[f32]) {
        let samples = (self.luma.tail(row, column), self.luma.stride());
        let rows = samples.0.chunks(samples.1).take(SIZE);
        let sum: u32 = rows.flat_map(|row| &row[..SIZE]).map(|&sample| u32::from(sample)).sum();
        let average = (sum / (SIZE * SIZE) as u32) as u16;
        let mut differences = [0; SIZE * SIZE];
        subtract(samples, (&[average; SIZE * SIZE], SIZE), (SIZE, SIZE), &mut differences);
        (average, self.transform.run(TxType::DctDct, &differences, 0))
    }
}

/// Recognizes images that were a JPEG file before, like most photos.
///
/// JPEG transforms such squares, and makes most of the coefficients zero. After the same transform
/// in the same places, these are still close to zero, which saves a lot of bits. But most
/// predictions add a bit to all of the coefficients, so that nothing of this is left.
///
/// This compares what the squares cost with others that are between them. It gives the share of the
/// costs if this is low enough to make use of it. It depends on the quantizer, because all small
/// coefficients are lost if the steps are large.
pub(super) fn jpeg_share(
    luma: &Grid<u16>,
    quantizer: &Quantizer,
    threads: &Threads,
) -> Option<f32> {
    /// Above this it is better to encode an image in the usual way. The original images have a
    /// share of nearly 1.
    const LARGEST: f32 = 0.82;
    let costs = threads.in_parts(luma.rows(), BAND * SIZE, |rows| {
        let mut squares = Squares::new(luma);
        let mut cost =
            |row, column| i64::from(quantizer.estimate(squares.transform(row, column).1));
        let mut costs = [0; 2];
        // A quarter of them is enough.
        for row in rows.step_by(2 * SIZE) {
            for column in luma.columns().step_by(2 * SIZE) {
                costs[0] += cost(row, column);
                costs[1] += cost(row + SIZE / 2, column + SIZE / 2);
            }
        }
        costs
    });
    let [own, others] = [0, 1].map(|i| costs.iter().map(|costs| costs[i]).sum::<i64>());
    let share = own as f32 / others as f32;
    (share < LARGEST).then_some(share)
}

/// How strong the high frequencies in an image are, on average for each coefficient. They count
/// less in dark squares and in those with a low weight, because people do not see much of them
/// there.
pub(super) fn fine_texture(
    luma: &Grid<u16>,
    weights: &Grid<f32>,
    bit_depth: u8,
    threads: &Threads,
) -> f32 {
    /// High frequencies are those where the sum of the squares of both coordinates is above this.
    const LOW: usize = 20;
    const _: () = assert!(SIZE == WEIGHT_SIZE);
    let is_high = |index: &usize| (index / SIZE).pow(2) + (index % SIZE).pow(2) > LOW;
    let high: Vec<usize> = (0..SIZE * SIZE).filter(is_high).collect();
    let strengths = threads.in_parts(weights.rows(), BAND, |rows| {
        let mut squares = Squares::new(luma);
        let (mut sum, mut count) = (0.0, 0);
        // A quarter of them is enough.
        for row in rows.step_by(2) {
            for column in weights.columns().step_by(2) {
                let (average, coefficients) = squares.transform(row * SIZE, column * SIZE);
                let strength: f32 = high.iter().map(|&index| coefficients[index].abs()).sum();
                sum += strength * f32::from(average) * weights[(row, column)];
                count += high.len();
            }
        }
        (sum, count)
    });
    let sum: f32 = strengths.iter().map(|strength| strength.0).sum();
    let count: usize = strengths.iter().map(|strength| strength.1).sum();
    // The size of coefficients, and that of the average, which is compared with middle gray
    let unit = f32::from(1u16 << (bit_depth - 8));
    sum / count as f32 / (SCALE.sqrt() * unit * 128.0 * unit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::frame::Original;
    use crate::encode::tests::{jpeg_frame, part, Random};
    use crate::header::{ChromaLayout, Quantization};

    fn share(image: &Grid<u16>, base_index: u8) -> Option<f32> {
        let quantization =
            Quantization { base_index, dc_delta: [0; 3], ac_delta: [0; 3], matrix_levels: None };
        jpeg_share(image, &Quantizer::new(&quantization, 0, 8), &Threads::new(2))
    }

    #[test]
    fn finds_the_squares_of_jpeg_files() {
        let frame = jpeg_frame((136, 136), 8, ChromaLayout::Monochrome);
        let original = Original::new(&frame, &Threads::new(1));
        let share = |start, base_index| {
            let part = part(&original.planes()[0], start, start, 128);
            share(&part.planes()[0], base_index)
        };
        // With larger steps, more coefficients become zero in all other squares too.
        let shares = [20, 120, 255].map(|base_index| share(0, base_index));
        assert!(matches!(shares, [Some(low), Some(high), None] if low < 0.4 && low < high));
        // If the edges of the image have been cut off, the squares start in other places.
        assert_eq!([1, 4, 7].map(|start| share(start, 20)), [None; 3]);
    }

    #[test]
    fn other_images_have_no_squares() {
        let mut random = Random::new(1);
        let samples = (0..64 * 64).map(|_| random.below(256) as u16).collect();
        assert_eq!(share(&Grid::from_data(0..64, 0..64, samples), 20), None);
        // This costs nothing at all.
        assert_eq!(share(&Grid::new(0..64, 0..64, 100), 20), None);
    }

    #[test]
    fn measures_visible_texture() {
        let mut random = Random::new(1);
        let mut texture = |darkest: usize, strength: usize, bit_depth: u8| {
            let sample = |_| ((darkest + random.below(strength)) << (bit_depth - 8)) as u16;
            let image = Grid::from_data(0..64, 0..64, (0..64 * 64).map(sample).collect());
            fine_texture(&image, &Grid::new(0..8, 0..8, 1.0), bit_depth, &Threads::new(2))
        };
        let usual = texture(100, 20, 8);
        assert!((texture(100, 20, 12) / usual - 1.0).abs() < 0.1);
        assert!((texture(90, 40, 8) / usual - 2.0).abs() < 0.2);
        assert!(texture(20, 20, 8) < 0.4 * usual);
        // Smooth images have nearly none.
        let samples = (0..64 * 64).map(|i| (i % 64 + i / 64) as u16).collect();
        let smooth = Grid::from_data(0..64, 0..64, samples);
        assert!(
            fine_texture(&smooth, &Grid::new(0..8, 0..8, 1.0), 8, &Threads::new(2)) < 0.02 * usual
        );
    }
}
