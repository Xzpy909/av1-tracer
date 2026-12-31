//! Finds the frames where a new scene starts.

use super::motion::{Guesses, Offset};
use super::pyramid::{Pyramid, SmallPlane};
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd};

/// Blocks with so many samples on each side are compared, in small copies of the frames.
const SIZE: usize = 8;

/// Whether a frame shows something else than another one, given how things seem to have moved. Then
/// it is of no use to predict it from there.
pub(super) fn is_new_scene(before: &Pyramid, frame: &Pyramid, guesses: &Guesses) -> bool {
    novelty(before, frame, guesses) > 1.0
}

/// How little of a frame can be predicted from another one. More than 1 means that it shows
/// something else.
///
/// In dark or blurred scenes, all differences are small, and could also be noise. But most noise
/// cancels out in a very small copy, so this looks at one of them too.
pub(super) fn novelty(before: &Pyramid, frame: &Pyramid, guesses: &Guesses) -> f32 {
    let [large, small] = [1, 3].map(|level| compare([before, frame], guesses, level));
    // Even without noise, rounding makes a small difference.
    if small[0] <= 0.5 * large[0].max(1.2) {
        return 0.0;
    }
    // The error without the other frame is never smaller.
    (large[0] / (0.855 * large[1])).min(small[0] / (0.86 * small[1]))
}

/// How much the samples of a copy of a frame differ on average from the best predictions with the
/// frame before or with the samples around them, and from those with the latter alone.
fn compare([before, frame]: [&Pyramid; 2], guesses: &Guesses, level: usize) -> [f32; 2] {
    let planes = [&frame.planes[level], &before.planes[level]];
    let [rows, columns] = [planes[0].height, planes[0].width].map(|size| size.div_ceil(SIZE));
    // There is a guess for each block in the copy with half of the size.
    let step = 1 << (level - 1);
    let place = |i: usize, end: usize| (i * step + step / 2).min(end - 1);
    let (mut moved, mut apart) = (0, 0);
    let mut offsets = Vec::with_capacity(columns);
    for row in 0..rows {
        let known = guesses.row(place(row, guesses.rows().end), guesses.columns());
        let guess = |column| known[place(column, known.len())];
        offsets.clear();
        offsets.extend((0..columns).map(guess).map(|(y, x)| (y / (1 << level), x / (1 << level))));
        let sums = compare_row(planes, row, &offsets);
        (moved, apart) = (moved + sums.0, apart + sums.1);
    }
    [moved, apart].map(|sum| sum as f32 / (rows * columns * SIZE * SIZE) as f32)
}

dispatch! {
    /// Adds up how much the blocks in a row of the first plane differ from those in the second one,
    /// and from simple predictions with the samples around them. The first sum only has the latter
    /// where they are better. The offsets say roughly how far the blocks have moved.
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
            let place = other.tail(y + offset.0 as isize, x + offset.1 as isize);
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
    use crate::encode::motion::guess_near_motion;
    use crate::encode::tests::{part, rectangles, Random};
    use crate::grid::Grid;

    fn is_new(before: &Original, frame: &Original) -> bool {
        is_new_scene(&before.luma, &frame.luma, &guess_near_motion(&frame.luma, &before.luma).0)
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

    /// Pictures with details whose contrast is so many percent of the usual one.
    fn faint_pictures<const N: usize>(percent: u16, random: &mut Random) -> [Original; N] {
        [0; N].map(|_| {
            let mut picture = rectangles(256, random);
            picture.data_mut().iter_mut().for_each(|sample| *sample = 20 + *sample * percent / 100);
            part(&picture, 0, 0, 256)
        })
    }

    #[test]
    fn dark_scenes_are_told_apart() {
        let mut random = Random::new(3);
        for percent in [8, 20, 60] {
            let [first, second] = faint_pictures(percent, &mut random);
            assert!(is_new(&first, &second) && is_new(&second, &first), "{percent} %");
            assert!(!is_new(&first, &first));
        }
    }

    #[test]
    fn noise_alone_is_no_new_scene() {
        let mut random = Random::new(4);
        for strength in [2, 10, 30, 100] {
            let [first, second] = [0; 2].map(|_| {
                let mut noise = Grid::new(0..256, 0..256, 100);
                noise.data_mut().iter_mut().for_each(|s| *s += random.below(strength) as u16);
                part(&noise, 0, 0, 256)
            });
            assert!(!is_new(&first, &second), "{strength}");
        }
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
