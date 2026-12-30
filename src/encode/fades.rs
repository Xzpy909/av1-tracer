//! Finds where fades start and end.
//!
//! Each frame in the middle of a fade is about the average of the frames around it, so it needs
//! hardly any data. But this is only true if its group of frames does not reach beyond the fade.

use super::group::GROUP_SIZE;
use super::importance::LOOK_AHEAD;
use super::pyramid::{Pyramid, SmallPlane};
use crate::simd::{dispatch, Simd};

/// This looks at so many frames of the scene. At least as many are always known.
const REACH: usize = GROUP_SIZE + LOOK_AHEAD;

/// What a group of frames has to do with a fade.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Turn {
    /// The group should end after so many frames, because a fade starts or ends there.
    pub count: Option<usize>,
    /// The place in the group of the first frame that shows a picture which then gets brighter. The
    /// frame before the group has the place 0.
    pub first_visible: Option<usize>,
}

/// Looks for the next place where a fade starts or ends. `before` is the frame before the group, and
/// `frames` are those after it that belong to the same scene.
pub(super) fn find_turn<'a>(
    before: &'a Pyramid,
    frames: impl Iterator<Item = &'a Pyramid>,
) -> Turn {
    /// Fades have at least so many changes in a row that are similar to the one before.
    const SHORTEST: usize = 3;
    // In the smallest copies there is hardly any noise. The first one has the place 0.
    let frames = std::iter::once(before).chain(frames.take(REACH));
    let planes: Vec<&SmallPlane> = frames.map(|frame| &frame.planes[3]).collect();
    // How much changes from the frame before to the one at each place, and whether this goes on in
    // the same way as the change before
    let mut changes = vec![(0.0, false)];
    for place in 1..planes.len() {
        let [square, product] = compare([place, place - 1, place.max(2) - 2].map(|i| planes[i]));
        let (size, last) = (square.sqrt(), changes[place - 1].0);
        changes.push((size, product > 0.6 * size * last));
    }
    let mut next = 1;
    while next < planes.len().min(GROUP_SIZE + 1) {
        let count = changes[next + 1..].iter().take_while(|(_, goes_on)| *goes_on).count();
        let (first, last) = (next, next + count);
        next = last + 1;
        if count < SHORTEST || !is_fade(planes[first - 1], planes[last], &changes[first..next]) {
            continue;
        }
        // Something else can happen right before and after a fade.
        let is_part = |place: usize, inner: usize| changes[place].0 <= 2.0 * changes[inner].0;
        let start = if is_part(first, first + 1) { first - 1 } else { first };
        let end = if is_part(last, last - 1) { last } else { last - 1 };
        let gets_brighter = brightness(planes[last]) > brightness(planes[start]);
        let count = match end - start {
            _ if start > 0 => Some(start),
            length @ ..=GROUP_SIZE => Some(length),
            // The brightest frames need the most data, so there should be few groups at that end.
            length if last < REACH && gets_brighter => {
                Some(length % GROUP_SIZE).filter(|&count| count > 0)
            }
            _ => None,
        };
        // The frame before a fade often shows something else, or nothing at all.
        let is_visible = start == first || start == 0;
        let first_visible = (gets_brighter && is_visible).then_some(start);
        return Turn { count, first_visible };
    }
    Turn::default()
}

/// Whether changes that are similar to each other turn a picture into another one, without going back
/// and forth, and are easy to see.
fn is_fade(before: &SmallPlane, after: &SmallPlane, changes: &[(f32, bool)]) -> bool {
    let [square, _] = compare([after, before, before]);
    let way: f32 = changes.iter().map(|(size, _)| size).sum();
    let brightness = brightness(before).max(brightness(after));
    square.sqrt() >= 0.8 * way && square.sqrt() >= 0.25 * brightness
}

/// How much brighter than black a picture is, as the root of the average square.
fn brightness(plane: &SmallPlane) -> f32 {
    let rows = (0..plane.height).map(|y| &plane.tail(y as isize, 0)[..plane.width]);
    let squares = rows.flatten().map(|&sample| u64::from(sample.abs_diff(16)).pow(2));
    (squares.sum::<u64>() as f32 / (plane.width * plane.height) as f32).sqrt()
}

/// The average of the squared changes from the second plane to the first one, and that of the products
/// with the changes from the third one to the second one.
fn compare(planes: [&SmallPlane; 3]) -> [f32; 2] {
    let (width, height) = (planes[0].width, planes[0].height);
    let mut sums = [0; 2];
    for y in 0..height {
        let row = compare_rows(planes.map(|plane| &plane.tail(y as isize, 0)[..width]));
        sums = [0, 1].map(|i| sums[i] + i64::from(row[i]));
    }
    sums.map(|sum| sum as f32 / (width * height) as f32)
}

dispatch! {
    /// The same for a row of each plane, but with the sums.
    fn compare_rows(rows: [&[u8]; 3]) -> [i32; 2] = compare_rows_with;
}

/// The compiler turns this into vector instructions.
#[inline(always)]
fn compare_rows_with(_: impl Simd, [new, middle, old]: [&[u8]; 3]) -> [i32; 2] {
    let mut sums = [0; 2];
    for ((&new, &middle), &old) in new.iter().zip(middle).zip(old) {
        let [change, last] =
            [[new, middle], [middle, old]].map(|[a, b]| i16::from(a) - i16::from(b));
        sums[0] += i32::from(change) * i32::from(change);
        sums[1] += i32::from(change) * i32::from(last);
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::frame::Original;
    use crate::encode::tests::{part, rectangles, Random};
    use crate::grid::Grid;
    use std::iter::repeat_n;

    fn find(frames: &[Original]) -> Turn {
        find_turn(&frames[0].luma, frames[1..].iter().map(|frame| &*frame.luma))
    }

    fn turn(frames: &[Original]) -> Option<usize> {
        find(frames).count
    }

    /// Two pictures that are mixed with these shares.
    fn mix(pictures: [&Grid<u16>; 2], shares: impl IntoIterator<Item = f32>) -> Vec<Original> {
        let mix = |share: f32| {
            let mut mixed = pictures[0].clone();
            for (sample, &other) in mixed.data_mut().iter_mut().zip(pictures[1].data()) {
                *sample = (f32::from(*sample) * (1.0 - share) + f32::from(other) * share) as u16;
            }
            part(&mixed, 0, 0, 128)
        };
        shares.into_iter().map(mix).collect()
    }

    /// Shares that stay at 0 for some frames, grow to 1 within others, and stay there.
    fn fade(before: usize, length: usize, after: usize) -> impl Iterator<Item = f32> {
        let growing = (1..=length).map(move |i| i as f32 / length as f32);
        repeat_n(0.0, before).chain(growing).chain(repeat_n(1.0, after))
    }

    #[test]
    fn groups_end_where_fades_do() {
        let mut random = Random::new(1);
        let black = Grid::new(0..128, 0..128, 16);
        let [first, second] = [0; 2].map(|_| rectangles(128, &mut random));
        for pictures in [[&black, &first], [&first, &black], [&first, &second]] {
            for length in [5, 10, 16] {
                assert_eq!(turn(&mix(pictures, fade(6, length, 20))), Some(5));
                assert_eq!(turn(&mix(pictures, fade(1, length, 20))), Some(length));
                assert_eq!(turn(&mix(pictures, fade(1, length, 0))), Some(length));
                assert_eq!(turn(&mix(pictures, fade(17, length, 20))), None);
            }
        }
        // A long one gets a short group at the dark end.
        assert_eq!(turn(&mix([&black, &first], fade(1, 25, 20))), Some(9));
        assert_eq!(turn(&mix([&black, &first], fade(1, 25, 20).skip(9))), Some(16));
        assert_eq!(turn(&mix([&first, &black], fade(1, 25, 20))), None);
        assert_eq!(turn(&mix([&black, &first], fade(1, 60, 0))), None);
    }

    /// The first visible frame can already be brighter than one step of the fade.
    #[test]
    fn the_first_visible_frame_is_found() {
        let mut random = Random::new(3);
        let picture = rectangles(128, &mut random);
        let black = Grid::new(0..128, 0..128, 16);
        let growing = (0..=10).map(|i| 0.3 + 0.07 * i as f32);
        let shares: Vec<f32> = repeat_n(0.0, 6).chain(growing).chain(repeat_n(1.0, 20)).collect();
        let first_visible = |pictures, skipped| {
            let turn = find(&mix(pictures, shares[skipped..].iter().copied()));
            (turn.count, turn.first_visible)
        };
        let pictures = [&black, &picture];
        // It ends its group.
        assert_eq!(first_visible(pictures, 0), (Some(6), Some(6)));
        assert_eq!(first_visible(pictures, 5), (Some(1), Some(1)));
        // It is before the group.
        assert_eq!(first_visible(pictures, 6), (Some(10), Some(0)));
        // Everything was visible before.
        assert_eq!(first_visible([&picture, &black], 0), (Some(6), None));
        assert_eq!(find(&mix(pictures, fade(6, 10, 20))).first_visible, None);
    }

    #[test]
    fn other_changes_are_no_fades() {
        let mut random = Random::new(2);
        let picture = rectangles(256, &mut random);
        for speed in 0..4 {
            let moving = (0..40).map(|i| part(&picture, i * speed, i * speed / 2, 128));
            assert_eq!(turn(&moving.collect::<Vec<_>>()), None, "{speed}");
        }
        let black = Grid::new(0..256, 0..256, 16);
        let pictures = [&picture, &black];
        assert_eq!(turn(&mix(pictures, (0..40).map(|i| (i % 2) as f32))), None);
        assert_eq!(turn(&mix(pictures, (0..40).map(|i| 0.3 + 0.3 * (i as f32).sin()))), None);
        // Hardly anything changes.
        assert_eq!(turn(&mix(pictures, fade(3, 10, 20).map(|share| 0.1 * share))), None);
    }
}
