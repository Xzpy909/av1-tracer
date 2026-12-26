//! How well people see errors in the parts of a frame. Texture hides them.

use super::frame::Original;
use super::quality::WEIGHT_SIZE;
use crate::grid::Grid;
use crate::threads::Threads;

/// How strongly texture hides errors in videos, as a power of its variance.
pub(super) const VIDEO: f32 = 0.33;
/// The same for photos and drawings.
pub(super) const PHOTO: f32 = 0.35;
/// The same for images with letters and symbols.
pub(super) const TEXT: f32 = 0.3;

/// How much errors matter in each 8x8 luma samples, compared with those in blocks with a usual
/// amount of texture.
pub(super) fn weights(original: &Original, masking: f32, threads: &Threads) -> Grid<f32> {
    let size = &original.picture.size;
    let plane = &original.luma.planes[0];
    let (rows, columns) = (size.height.div_ceil(WEIGHT_SIZE), size.width.div_ceil(WEIGHT_SIZE));
    let mut output = Grid::new(0..rows, 0..columns, 0.0);
    threads.fill_rows(output.data_mut(), columns, 8, |row, weights| {
        for (column, weight) in weights.iter_mut().enumerate() {
            let place = [row, column].map(|index| (index * WEIGHT_SIZE) as isize);
            let samples = plane.tail(place[0], place[1]);
            // Blocks with an edge have a smooth part too, where errors are easier to see.
            let half = WEIGHT_SIZE / 2;
            let parts = [0, half, half * plane.stride, half * plane.stride + half];
            let visibility = |variance: f32| ((variance + 12.0) / 112.0).powf(-masking);
            let parts =
                parts.map(|start| visibility(variance(&samples[start..], plane.stride, half)));
            let whole = visibility(variance(samples, plane.stride, WEIGHT_SIZE));
            *weight = (whole * parts.iter().sum::<f32>() / 4.0).sqrt();
        }
    });
    output
}

/// The variance of the samples in a square.
fn variance(samples: &[u8], stride: usize, side: usize) -> f32 {
    let (mut sum, mut squares) = (0, 0);
    for row in samples.chunks(stride).take(side) {
        for &sample in &row[..side] {
            sum += u32::from(sample);
            squares += u32::from(sample).pow(2);
        }
    }
    let area = (side * side) as f32;
    squares as f32 / area - (sum as f32 / area).powi(2)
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
}
