//! Recognizing images that were a JPEG file before, like most photos.
//!
//! JPEG transforms squares of 8x8 samples, and makes most of the coefficients zero. After the same
//! transform in the same places, these are still close to zero, which saves a lot of bits. But most
//! predictions add a bit to all of the coefficients, so that nothing of this is left.

use super::differences::subtract;
use super::quantizer::Quantizer;
use super::transform::ForwardTransform;
use crate::block::TxSize;
use crate::grid::Grid;
use crate::transform::TxType;

/// The length of the squares.
const SIZE: usize = 8;

/// Above this share it is better to encode an image in the usual way. The original images have a
/// share of nearly 1.
const LARGEST_SHARE: f32 = 0.82;

/// Compares what the squares of JPEG cost with others that are between them. Gives the share of the
/// costs if this is low enough to make use of it. It depends on the quantizer, because all small
/// coefficients are lost if the steps are large.
pub(super) fn find_squares(luma: &Grid<u16>, quantizer: &Quantizer) -> Option<f32> {
    let mut transform = ForwardTransform::default();
    transform.start(TxSize::T8x8);
    let mut cost = |row: usize, column: usize| {
        let rows = luma.tail(row, column).chunks(luma.stride()).take(SIZE);
        let sum: u32 = rows.flat_map(|row| &row[..SIZE]).map(|&sample| u32::from(sample)).sum();
        let average = [(sum / (SIZE * SIZE) as u32) as u16; SIZE * SIZE];
        let mut differences = [0; SIZE * SIZE];
        let samples = (luma.tail(row, column), luma.stride());
        subtract(samples, (&average, SIZE), (SIZE, SIZE), &mut differences);
        i64::from(quantizer.estimate(transform.run(TxType::DctDct, &differences, 0)))
    };
    let (mut own, mut others) = (0, 0);
    // A quarter of them is enough.
    for row in luma.rows().step_by(2 * SIZE) {
        for column in luma.columns().step_by(2 * SIZE) {
            own += cost(row, column);
            others += cost(row + SIZE / 2, column + SIZE / 2);
        }
    }
    let share = own as f32 / others as f32;
    (share < LARGEST_SHARE).then_some(share)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::frame::Original;
    use crate::encode::tests::{jpeg_frame, part, Random};
    use crate::header::{ChromaLayout, Quantization};
    use crate::threads::Threads;

    fn share(image: &Grid<u16>, base_index: u8) -> Option<f32> {
        let quantization =
            Quantization { base_index, dc_delta: [0; 3], ac_delta: [0; 3], matrix_levels: None };
        find_squares(image, &Quantizer::new(&quantization, 0, 8))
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
}
