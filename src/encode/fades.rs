//! Finds where fades start and end.
//!
//! Each frame in the middle of a fade is about the average of the frames around it, so it needs
//! hardly any data. But this is only true if its group of frames does not reach beyond the fade.

use super::group::GROUP_SIZE;
use super::pyramid::{Pyramid, SmallPlane};
use crate::simd::{dispatch, Simd};

/// A fade where nothing moves can be one group with so many frames.
const LONGEST_GROUP: usize = 2 * GROUP_SIZE;

/// This looks at so many frames of the scene, if they are known.
const REACH: usize = 3 * GROUP_SIZE;

/// What a group of frames has to do with a fade.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Turn {
    /// The group should have so many frames.
    pub count: Option<usize>,
    /// The place in the group of the first frame that shows a picture which then gets brighter. The
    /// frame before the group has the place 0.
    pub first_visible: Option<usize>,
    /// If a fade has started before the group, this tells how much of its brighter picture is in the
    /// frame before the group, and in each of those after it until the fade ends.
    pub shares: Vec<f32>,
    /// Whether the fade may go on after that, because more frames are not known yet.
    pub is_open: bool,
}

/// Looks for the next place where a fade starts or ends. `before` is the frame before the group, and
/// `frames` are those after it that belong to the same scene.
pub(super) fn find_turn<'a>(
    before: &'a Pyramid,
    frames: impl Iterator<Item = &'a Pyramid>,
) -> Turn {
    // In the smallest copies there is hardly any noise. The first one has the place 0.
    let frames = std::iter::once(before).chain(frames.take(REACH));
    let planes: Vec<&SmallPlane> = frames.map(|frame| &frame.planes[4]).collect();
    let products = Products::new(&planes);
    let Some(fade) = find_fade(&products) else { return Turn::default() };
    let [start, end] = fade;
    let gets_brighter = products.brightness(end) > products.brightness(start);
    // The frame before a fade often shows something else, or nothing at all.
    let is_visible = start == 0 || products.speed([start - 1, start], fade) >= JUMP;
    let first_visible = (gets_brighter && is_visible).then_some(start);
    if start > 0 {
        let count = Some(start.min(GROUP_SIZE));
        return Turn { count, first_visible, ..Turn::default() };
    }
    // More frames may show that it goes on.
    let is_open = end + 1 == planes.len();
    let count = match end {
        ..=GROUP_SIZE => end,
        _ if !is_still(&planes, &products, fade) => GROUP_SIZE,
        _ if is_open => LONGEST_GROUP,
        _ => end.min(LONGEST_GROUP),
    };
    let from_dark = if gets_brighter { fade } else { [end, start] };
    let shares = (0..=end).map(|place| products.share(place, from_dark) as f32).collect();
    Turn { count: Some(count), first_visible, shares, is_open }
}

/// Something else happens if a frame changes so many times as much as those of a fade do.
const JUMP: f64 = 3.0;

/// Nothing happens if it is less than this.
const STILL: f64 = 0.1;

/// Finds the most even fade of those that start soon. Gives the places of the last frame before it,
/// and of its last frame.
fn find_fade(products: &Products) -> Option<[usize; 2]> {
    /// Fades have at least so many frames.
    const SHORTEST: usize = 4;
    let last = products.count - 1;
    // It should not end the group right before a better one.
    let starts = 0..(last + 1).saturating_sub(SHORTEST).min(GROUP_SIZE + 5);
    let fades = starts.flat_map(|start| (start + SHORTEST..=last).map(move |end| [start, end]));
    let fades = fades.filter_map(|fade| Some((products.unevenness(fade)?, fade)));
    let (_, [mut start, mut end]) = fades.min_by(|a, b| a.0.total_cmp(&b.0))?;
    // If it is faster at one end, it can look more even with some of the frames that are the same
    // as the first or the last one.
    while end - start > SHORTEST && products.speed([start, start + 1], [start, end]) < STILL {
        start += 1;
    }
    while end - start > SHORTEST && products.speed([end - 1, end], [start, end]) < STILL {
        end -= 1;
    }
    Some([start, end])
}

/// The products of all samples in two planes, where black is 0. These are averages, and they tell
/// how much planes and the changes between them have in common.
struct Products {
    /// The number of planes.
    count: usize,
    data: Vec<f64>,
}

impl Products {
    fn new(planes: &[&SmallPlane]) -> Self {
        let count = planes.len();
        let mut data = vec![0.0; count * count];
        for (i, plane) in planes.iter().enumerate() {
            for (j, other) in planes[..=i].iter().enumerate() {
                let product = multiply([plane, other]);
                data[i * count + j] = product;
                data[j * count + i] = product;
            }
        }
        Products { count, data }
    }

    /// The product of two changes. Each goes from one plane to another.
    fn of(&self, [a, b]: [usize; 2], [c, d]: [usize; 2]) -> f64 {
        let product = |i: usize, j: usize| self.data[i * self.count + j];
        product(b, d) - product(b, c) - product(a, d) + product(a, c)
    }

    /// The square of the brightness of a plane.
    fn brightness(&self, place: usize) -> f64 {
        self.data[place * (self.count + 1)]
    }

    /// How much of a fade has happened in a frame. This goes from 0 to 1.
    fn share(&self, place: usize, fade: [usize; 2]) -> f64 {
        self.of([fade[0], place], fade) / self.of(fade, fade)
    }

    /// How fast something changes in the same way as in a fade. This is 1 for the average of the
    /// fade.
    fn speed(&self, [from, to]: [usize; 2], fade: [usize; 2]) -> f64 {
        let share = self.of([from, to], fade) / self.of(fade, fade);
        share.abs() * (fade[1] - fade[0]) as f64 / (to - from) as f64
    }

    /// How uneven a fade is, which is 0 if each frame gets the same share of the whole change. There
    /// is no result if this is no fade.
    fn unevenness(&self, fade: [usize; 2]) -> Option<f64> {
        let [start, end] = fade;
        let (length, size) = (end - start, self.of(fade, fade));
        let brightness = self.brightness(start).max(self.brightness(end));
        if size < (0.25_f64.powi(2) * brightness).max(4.0) {
            return None;
        }
        // What the frames may have besides their shares of the change. The less of the change is in
        // each frame, the less it looks like a motion.
        let limit = 0.25 * (length as f64 / 16.0).min(1.0);
        let (mut before, mut squares) = (0.0, 0.0);
        for place in start + 1..=end {
            let (own, share) = ([start, place], self.share(place, fade));
            let rest = self.of(own, own) / size - share * share;
            if share < before - 0.02 || rest > limit * limit {
                return None;
            }
            squares += (share - (place - start) as f64 / length as f64).powi(2);
            before = share;
        }
        let unevenness = (squares / (length + 1) as f64).sqrt();
        // Before and after it, the picture stays as it is, or something else happens right away.
        let outside = |near: [usize; 2], all: [usize; 2]| match self.speed(near, fade) {
            JUMP.. => 0.0,
            _ => self.speed(all, fade),
        };
        let mut most = 0.0_f64;
        if start > 0 {
            most = outside([start - 1, start], [start.saturating_sub(3), start]);
        }
        if end + 1 < self.count {
            most = most.max(outside([end, end + 1], [end, (end + 3).min(self.count - 1)]));
        }
        (unevenness < 0.2 && most < 0.35).then_some(unevenness + 0.1 * most)
    }
}

/// Whether nothing moves in a fade. Then the frame in the middle has hardly any detail that is not in
/// the frames at both ends.
fn is_still(planes: &[&SmallPlane], products: &Products, [start, end]: [usize; 2]) -> bool {
    const SIZE: usize = 4;
    let middle = (start + end) / 2;
    let share = products.share(middle, [start, end]) as f32;
    let (width, height) = (planes[0].width, planes[0].height);
    // The differences from the averages of small blocks
    let (mut change, mut rest) = (0.0, 0.0);
    for (y, x) in
        (0..height).step_by(SIZE).flat_map(|y| (0..width).step_by(SIZE).map(move |x| (y, x)))
    {
        let samples = |place: usize| {
            let rows = (y..height.min(y + SIZE)).map(move |y| planes[place].tail(y as isize, 0));
            rows.flat_map(move |row| row[x..width.min(x + SIZE)].iter().map(|&s| f32::from(s)))
        };
        let changes = [middle, end].map(|place| {
            let changes = samples(place).zip(samples(start)).map(|(new, old)| new - old);
            changes.collect::<Vec<f32>>()
        });
        let rests = changes[0].iter().zip(&changes[1]).map(|(own, all)| own - share * all);
        change += deviation(&changes[1]);
        rest += deviation(&rests.collect::<Vec<f32>>());
    }
    rest < 0.15 * change
}

/// The sum of the differences from the average.
fn deviation(values: &[f32]) -> f32 {
    let average = values.iter().sum::<f32>() / values.len() as f32;
    values.iter().map(|value| (value - average).abs()).sum()
}

/// Whether a frame goes on with the change that happened between the two before it. Then it is part of
/// a fade, and not the start of a new scene. The last frame comes first.
pub(super) fn goes_on(frames: [&Pyramid; 3]) -> bool {
    let [new, middle, old] = frames.map(|frame| &frame.planes[3]);
    let (last, _) = change([middle, old, old], 0.0);
    let (size, is_similar) = change([new, middle, old], last);
    is_similar && size <= 2.0 * last
}

/// How much a picture changes from the second plane to the first one, and whether that is similar to
/// the change from the third one to the second one, given how large that is.
fn change(planes: [&SmallPlane; 3], last: f32) -> (f32, bool) {
    let [square, product] = compare(planes);
    let size = square.sqrt();
    (size, product > 0.6 * size * last)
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

/// The average product of the samples in two planes.
fn multiply(planes: [&SmallPlane; 2]) -> f64 {
    let (width, height) = (planes[0].width, planes[0].height);
    let rows = (0..height).map(|y| planes.map(|plane| &plane.tail(y as isize, 0)[..width]));
    rows.map(|rows| i64::from(multiply_rows(rows))).sum::<i64>() as f64 / (width * height) as f64
}

dispatch! {
    /// The sum of the products in two rows.
    fn multiply_rows(rows: [&[u8]; 2]) -> i32 = multiply_rows_with;
}

/// The same here
#[inline(always)]
fn multiply_rows_with(_: impl Simd, [a, b]: [&[u8]; 2]) -> i32 {
    let products = a.iter().zip(b).map(|(&a, &b)| {
        let [a, b] = [a, b].map(|sample| i32::from(i16::from(sample) - 16));
        a * b
    });
    products.sum()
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
        mix_moving(pictures, shares, 0)
    }

    /// The same for pictures that move by so many samples in each frame.
    fn mix_moving(
        pictures: [&Grid<u16>; 2],
        shares: impl IntoIterator<Item = f32>,
        speed: usize,
    ) -> Vec<Original> {
        let mix = |(i, share): (usize, f32)| {
            let mut mixed = pictures[0].clone();
            for (sample, &other) in mixed.data_mut().iter_mut().zip(pictures[1].data()) {
                *sample = (f32::from(*sample) * (1.0 - share) + f32::from(other) * share) as u16;
            }
            part(&mixed, i * speed, i * speed / 2, 128)
        };
        shares.into_iter().enumerate().map(mix).collect()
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
                assert_eq!(turn(&mix(pictures, fade(17, length, 20))), Some(GROUP_SIZE));
            }
        }
    }

    /// Long fades are one group if nothing moves. Others start with a full one.
    #[test]
    fn long_fades_have_long_groups() {
        let mut random = Random::new(5);
        let black = Grid::new(0..256, 0..256, 16);
        let [first, second] = [0; 2].map(|_| rectangles(256, &mut random));
        for pictures in [[&black, &first], [&first, &black], [&first, &second]] {
            let check = |length, after| {
                let turn = find(&mix(pictures, fade(1, length, after)));
                (turn.count, turn.shares.len() - 1, turn.is_open)
            };
            assert_eq!(check(25, 20), (Some(25), 25, false));
            assert_eq!(check(40, 5), (Some(LONGEST_GROUP), 40, false));
            // The end is not known yet.
            assert_eq!(check(60, 0), (Some(LONGEST_GROUP), REACH, true));
        }
        for pictures in [[&black, &first], [&first, &black]] {
            let turn = find(&mix_moving(pictures, fade(1, 25, 20), 1));
            assert_eq!(turn.count, Some(GROUP_SIZE));
            assert!(turn.shares.len().abs_diff(26) < 2, "{}", turn.shares.len());
        }
    }

    /// Fades can be faster at the start or at the end.
    #[test]
    fn shares_are_found() {
        let mut random = Random::new(6);
        let black = Grid::new(0..128, 0..128, 16);
        let [first, second] = [0; 2].map(|_| rectangles(128, &mut random));
        let brightness = |picture: &Grid<u16>| {
            picture.data().iter().map(|&sample| (i64::from(sample) - 16).pow(2)).sum::<i64>()
        };
        for pictures in [[&black, &first], [&first, &black], [&first, &second]] {
            let gets_darker = brightness(pictures[1]) < brightness(pictures[0]);
            for power in [0.7, 1.0, 1.5] {
                let uneven: Vec<f32> = fade(1, 12, 20).map(|share| share.powf(power)).collect();
                let turn = find(&mix(pictures, uneven.iter().copied()));
                assert_eq!(turn.count, Some(12), "{turn:?}");
                for (share, expected) in turn.shares.iter().zip(&uneven) {
                    let expected = if gets_darker { 1.0 - expected } else { *expected };
                    assert!((share - expected).abs() < 0.03, "{share} instead of {expected}");
                }
            }
            assert_eq!(find(&mix(pictures, fade(6, 12, 20))).shares, []);
        }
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

    /// In the dark, each frame of a fade can look like the start of another scene.
    #[test]
    fn fades_are_no_new_scenes() {
        let mut random = Random::new(4);
        let black = Grid::new(0..128, 0..128, 16);
        let [first, second] = [0; 2].map(|_| rectangles(128, &mut random));
        let check = |frames: &[Original]| goes_on([2, 1, 0].map(|i| &*frames[i].luma));
        for pictures in [[&black, &first], [&first, &black], [&first, &second]] {
            assert!(check(&mix(pictures, [0.0, 0.05, 0.1])));
            assert!(check(&mix(pictures, [0.5, 0.55, 0.6])));
            // The start of a fade, and cuts
            assert!(!check(&mix(pictures, [0.0, 0.0, 0.05])));
            assert!(!check(&mix(pictures, [0.0, 0.0, 1.0])));
            assert!(!check(&mix(pictures, [0.0, 0.05, 1.0])));
        }
        let cuts = [&first, &second, &first].map(|picture| part(picture, 0, 0, 128));
        assert!(!check(&cuts));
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
