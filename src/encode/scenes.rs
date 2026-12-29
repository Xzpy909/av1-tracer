//! Finds the frames where a new scene starts.

use super::motion::{Guesses, Offset};
use super::pyramid::{Pyramid, SmallPlane};
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd};

/// Blocks with so many samples on each side are compared, in copies with half of the size.
const SIZE: usize = 8;

/// Whether a frame shows something else than another one, given how things seem to have moved. Then
/// it is of no use to predict it from there.
pub(super) fn is_new_scene(before: &Pyramid, frame: &Pyramid, guesses: &Guesses) -> bool {
    let planes = [&frame.planes[1], &before.planes[1]];
    let (mut moved, mut apart) = (0, 0);
    for row in guesses.rows() {
        let sums = compare_row(planes, row, guesses.row(row, guesses.columns()));
        (moved, apart) = (moved + sums.0, apart + sums.1);
    }
    let count = (guesses.data().len() * SIZE * SIZE) as f32;
    moved as f32 > 0.855 * apart as f32 && moved as f32 > 1.5 * count
}

dispatch! {
    /// Adds up how much the blocks in a row of the first plane differ from those in the second one,
    /// and from simple predictions with the samples around them. The first sum only has the latter
    /// where they are better. It is known roughly how far the blocks have moved.
    fn compare_row(planes: [&SmallPlane; 2], row: usize, offsets: &[Offset]) -> (u32, u32)
        = compare_row_with;
}

#[inline(always)]
fn compare_row_with(
    simd: impl Simd,
    [plane, other]: [&SmallPlane; 2],
    row: usize,
    offsets: &[Offset],
) -> (u32, u32) {
    let (mut moved, mut apart) = (0, 0);
    for (column, &offset) in offsets.iter().enumerate() {
        let (y, x) = ((row * SIZE) as isize, (column * SIZE) as isize);
        let samples = Rows::new((plane.tail(y, x), plane.stride), SIZE);
        // Predictions from above, from the left, and with the average of both
        let above = &plane.tail(y - 1, x)[..SIZE];
        let left: [u8; SIZE] = std::array::from_fn(|i| plane.tail(y + i as isize, x - 1)[0]);
        let from_left = left.map(|sample| [sample; SIZE]);
        let sum: u32 = above.iter().chain(&left).map(|&sample| u32::from(sample)).sum();
        let average = [((sum + SIZE as u32) / (2 * SIZE as u32)) as u8; SIZE];
        let mut best = u32::MAX;
        // The rows of some are all the same.
        for predicted in [(above, 0), (from_left.as_flattened(), SIZE), (&average, 0)] {
            best = best.min(difference(simd, samples, Rows::new(predicted, SIZE)));
        }
        apart += best;
        for offset in [(0, 0), offset] {
            let place = other.tail(y + (offset.0 / 2) as isize, x + (offset.1 / 2) as isize);
            best = best.min(difference(simd, samples, Rows::new((place, other.stride), SIZE)));
        }
        moved += best;
    }
    (moved, apart)
}

/// How much two blocks differ. Another average counts only a bit, because the light can change
/// within a scene.
#[inline(always)]
fn difference<S: Simd>(simd: S, a: Rows<u8, SIZE>, b: Rows<u8, SIZE>) -> u32 {
    let (one, count) = (simd.shorts(1), 2 * S::LANES / SIZE);
    // Each vector has several rows.
    let mut differences = [simd.shorts(0); SIZE];
    let differences = &mut differences[..SIZE / count];
    let mut sum = simd.shorts(0);
    for (i, difference) in differences.iter_mut().enumerate() {
        *difference = simd.load_rows(a, i * count) - simd.load_rows(b, i * count);
        sum = sum + *difference;
    }
    let average = sum.multiply_pairs(one).sum() / (SIZE * SIZE) as i32;
    let mut rest = simd.shorts(0);
    for difference in differences {
        rest = rest + (*difference - simd.shorts(average as i16)).abs();
    }
    let rest = rest.multiply_pairs(one).sum() as u32;
    rest + (8 * average.unsigned_abs()).min((SIZE * SIZE) as u32)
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
