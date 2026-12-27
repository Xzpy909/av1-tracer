//! How well people see errors in the parts of a frame. Texture hides them, and a bright area does a
//! bit too.

use super::frame::Original;
use super::quality::WEIGHT_SIZE;
use crate::grid::Grid;
use crate::simd::Rows;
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
        for (column, weight) in weights.iter_mut().enumerate() {
            let place = [row, column].map(|index| (index * WEIGHT_SIZE) as isize);
            let quarters = add_up_quarters(plane.tail(place[0], place[1]), plane.stride);
            // Blocks with an edge have a smooth part too, where errors are easier to see.
            let visibility = |variance: f32| ((variance + 12.0) / 112.0).powf(-masking.texture);
            let area = WEIGHT_SIZE * WEIGHT_SIZE;
            let parts = quarters.map(|sums| visibility(average_and_variance(sums, area / 4).1));
            let sums = [0, 1].map(|i| quarters.iter().map(|sums| sums[i]).sum());
            let (average, variance) = average_and_variance(sums, area);
            let in_texture = (visibility(variance) * parts.iter().sum::<f32>() / 4.0).sqrt();
            *weight = in_texture * (masking.light * (1.0 - average / 128.0)).exp2();
        }
    });
    output
}

/// Adds up the samples in each quarter of a block, and their squares.
fn add_up_quarters(samples: &[u8], stride: usize) -> [[u32; 2]; 4] {
    const HALF: usize = WEIGHT_SIZE / 2;
    let rows = Rows::<_, WEIGHT_SIZE>::new((samples, stride), WEIGHT_SIZE);
    let mut quarters = [[0; 2]; 4];
    for y in 0..WEIGHT_SIZE {
        for (x, samples) in rows.row(y).as_chunks::<HALF>().0.iter().enumerate() {
            let samples = samples.map(u32::from);
            let [sum, squares] = &mut quarters[y / HALF * 2 + x];
            *sum += samples.iter().sum::<u32>();
            *squares += samples.iter().map(|sample| sample * sample).sum::<u32>();
        }
    }
    quarters
}

/// The average and the variance of some samples, from their sum and that of their squares.
fn average_and_variance([sum, squares]: [u32; 2], count: usize) -> (f32, f32) {
    let average = sum as f32 / count as f32;
    (average, squares as f32 / count as f32 - average.powi(2))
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
