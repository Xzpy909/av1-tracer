//! Finds the frames where a new scene starts.

use super::motion::guess_motion;
use super::pyramid::{difference, Pyramid};

/// Blocks with so many samples on each side are compared, in copies with half of the size.
const SIZE: usize = 8;

/// Whether a frame shows something else than another one. Then it is of no use to predict it from
/// there.
pub(super) fn is_new_scene(before: &Pyramid, frame: &Pyramid) -> bool {
    let guesses = guess_motion(frame, before);
    let (plane, other) = (&frame.planes[1], &before.planes[1]);
    // How much the blocks differ from those in the other frame, and from simple predictions with
    // the samples around them
    let (mut moved, mut apart) = (0, 0);
    for (row, column) in guesses.rows().flat_map(|row| guesses.columns().map(move |c| (row, c))) {
        let (y, x) = ((row * SIZE) as isize, (column * SIZE) as isize);
        let samples = (plane.tail(y, x), plane.stride);
        let offset = guesses[(row, column)];
        let place = other.tail(y + (offset.0 / 2) as isize, x + (offset.1 / 2) as isize);
        let above = &plane.tail(y - 1, x)[..SIZE];
        let mut from_above = [0; SIZE * SIZE];
        from_above.chunks_exact_mut(SIZE).for_each(|row| row.copy_from_slice(above));
        let mut from_left = [0; SIZE * SIZE];
        for (i, row) in from_left.chunks_exact_mut(SIZE).enumerate() {
            row.fill(plane.tail(y + i as isize, x - 1)[0]);
        }
        let sum = |samples: &[u8]| samples.iter().map(|&s| u32::from(s)).sum::<u32>();
        let left: u32 = (0..SIZE).map(|i| u32::from(from_left[i * SIZE])).sum();
        let average = [((sum(above) + left + SIZE as u32) / (2 * SIZE as u32)) as u8; SIZE * SIZE];
        let size = (SIZE, SIZE);
        let best = [from_above, from_left, average]
            .iter()
            .map(|predicted| difference(samples, (predicted, SIZE), size))
            .min()
            .unwrap_or(0);
        moved += difference(samples, (place, other.stride), size).min(best);
        apart += best;
    }
    let count = (guesses.data().len() * SIZE * SIZE) as f32;
    moved as f32 > 0.86 * apart as f32 && moved as f32 > 2.0 * count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    #[test]
    fn moving_pictures_are_the_same_scene() {
        let mut random = Random::new(1);
        let [first, second] = [0; 2].map(|_| {
            let mut picture = rectangles(400, &mut random);
            picture.data_mut().iter_mut().for_each(|sample| *sample += random.below(50) as u16);
            picture
        });
        let frame = part(&first, 50, 50, 256);
        for (row, column) in [(50, 50), (53, 48), (41, 70)] {
            assert!(!is_new_scene(&frame.luma, &part(&first, row, column, 256).luma));
        }
        assert!(is_new_scene(&frame.luma, &part(&second, 50, 50, 256).luma));
    }
}
