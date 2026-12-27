//! Finds the frames where a new scene starts.

use super::motion::Guesses;
use super::pyramid::Pyramid;

/// Blocks with so many samples on each side are compared, in copies with half of the size.
const SIZE: usize = 8;

/// Whether a frame shows something else than another one, given how things seem to have moved. Then
/// it is of no use to predict it from there.
pub(super) fn is_new_scene(before: &Pyramid, frame: &Pyramid, guesses: &Guesses) -> bool {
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
        let best = [from_above, from_left, average]
            .iter()
            .map(|predicted| difference(samples, (predicted, SIZE)))
            .min()
            .unwrap_or(0);
        let still = other.tail(y, x);
        let places = [place, still].map(|place| difference(samples, (place, other.stride)));
        moved += places[0].min(places[1]).min(best);
        apart += best;
    }
    let count = (guesses.data().len() * SIZE * SIZE) as f32;
    moved as f32 > 0.855 * apart as f32 && moved as f32 > 1.5 * count
}

/// How much two blocks differ. Another average counts only a bit, because the light can change
/// within a scene.
fn difference(a: (&[u8], usize), b: (&[u8], usize)) -> u32 {
    const COUNT: usize = SIZE * SIZE;
    let mut differences = [0; COUNT];
    for (y, row) in differences.chunks_exact_mut(SIZE).enumerate() {
        let (a, b) = (&a.0[y * a.1..][..SIZE], &b.0[y * b.1..][..SIZE]);
        for (difference, (&a, &b)) in row.iter_mut().zip(a.iter().zip(b)) {
            *difference = i32::from(a) - i32::from(b);
        }
    }
    let average = differences.iter().sum::<i32>() / COUNT as i32;
    let rest: u32 = differences.iter().map(|d| (d - average).unsigned_abs()).sum();
    rest + (8 * average.unsigned_abs()).min(COUNT as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::frame::Original;
    use crate::encode::motion::guess_motion;
    use crate::encode::tests::{part, rectangles, Random};

    fn is_new(before: &Original, frame: &Original) -> bool {
        is_new_scene(&before.luma, &frame.luma, &guess_motion(&frame.luma, &before.luma))
    }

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
            assert!(!is_new(&frame, &part(&first, row, column, 256)));
        }
        assert!(is_new(&frame, &part(&second, 50, 50, 256)));
    }

    #[test]
    fn light_can_change_within_a_scene() {
        let mut random = Random::new(2);
        let mut picture = rectangles(400, &mut random);
        picture.data_mut().iter_mut().for_each(|sample| *sample += random.below(50) as u16);
        let bright = part(&picture, 50, 50, 256);
        picture.data_mut().iter_mut().for_each(|sample| *sample = sample.saturating_sub(40));
        let dark = part(&picture, 50, 50, 256);
        assert!(!is_new(&bright, &dark) && !is_new(&dark, &bright));
    }
}
