//! Finds frames that look the same as another one.
//!
//! Drawings often move only with every second or third frame. The others repeat the one before. If
//! the video has been encoded before, there are small differences.

use super::differences::Samples;
use super::frame::Original;
use crate::simd::{dispatch, Rows, Simd};

/// Whether two frames look the same in each part of 8x8 luma samples. `limit` is the largest average
/// of the squared differences between samples with 8 bits. It counts four times more if a part
/// becomes brighter or darker, because this is seldom an accident. Colors change more easily: often
/// a whole part is only rounded to another level.
pub(super) fn looks_same(a: &Original, b: &Original, limit: f32) -> bool {
    let unit = (1u32 << (2 * (a.picture.bit_depth - 8))) as f32;
    a.planes().iter().zip(b.planes()).enumerate().all(|(plane, (a_samples, b_samples))| {
        let (shift_x, shift_y) = a.picture.shifts(plane);
        let (width, height) = (8 >> shift_x, 8 >> shift_y);
        let area = (width * height) as f32;
        let share = if plane == 0 { 0.25 } else { 0.55 };
        let limits = [limit * unit * area, (share * limit * unit).sqrt() * area];
        let limits = limits.map(|limit| limit as u32);
        // The rest of the planes only repeats the samples at the edges.
        let (columns, rows) = a.picture.size.plane_size(shift_x, shift_y);
        (0..rows).step_by(height).all(|row| {
            let [a, b] = [a_samples, b_samples].map(|plane| (plane.tail(row, 0), plane.stride()));
            parts_are_same(a, b, columns, (width, height), limits)
        })
    })
}

/// How similar the changes between two pairs of frames are. If all of the picture goes on to change in
/// the same direction, this is 1, and 0 if the changes have nothing to do with each other. This looks
/// at averages of 4x4 luma samples, because most noise is smaller. Differences of more than two levels
/// (with 8 bits) count like those, or a few blocks would decide.
pub(super) fn similarity(change: [&Original; 2], other_change: [&Original; 2]) -> f32 {
    let frames = [change[0], change[1], other_change[0], other_change[1]];
    let planes = frames.map(|frame| &frame.planes()[0]);
    let (columns, rows) = frames[0].picture.size.plane_size(0, 0);
    let limit = 32 << (frames[0].picture.bit_depth - 8);
    let mut sums = [0.0; 3];
    for row in (0..rows).step_by(4) {
        let rows = planes.map(|plane| (plane.tail(row, 0), plane.stride()));
        let row = multiply_changes(rows, columns, limit);
        sums.iter_mut().zip(row).for_each(|(sum, value)| *sum += value);
    }
    let [product, square, other_square] = sums;
    (product / (square * other_square).sqrt().max(1.0)) as f32
}

dispatch! {
    /// Compares a row of parts. `size` is that of a part. The limits are for the sum of the squared
    /// differences in a part, and for the sum of the differences.
    fn parts_are_same(
        a: Samples,
        b: Samples,
        columns: usize,
        size: (usize, usize),
        limits: [u32; 2],
    ) -> bool = parts_are_same_with;

    /// Adds up the differences of the first two frames and those of the last two in each 4x4 samples
    /// of some rows. These sums of differences are not larger than the limit. The results are the sum
    /// of the products of both, and those of their squares.
    fn multiply_changes(
        frames: [Samples; 4],
        columns: usize,
        limit: i32,
    ) -> [f64; 3] = multiply_changes_with;
}

#[inline(always)]
fn parts_are_same_with(
    _: impl Simd,
    a: Samples,
    b: Samples,
    columns: usize,
    (width, height): (usize, usize),
    limits: [u32; 2],
) -> bool {
    match width {
        4 => compare_parts::<4>(a, b, columns, height, limits),
        _ => compare_parts::<8>(a, b, columns, height, limits),
    }
}

/// Does the work for parts that are `W` samples wide.
#[inline(always)]
fn compare_parts<const W: usize>(
    a: Samples,
    b: Samples,
    columns: usize,
    height: usize,
    [most, most_change]: [u32; 2],
) -> bool {
    for column in (0..columns).step_by(W) {
        let a = Rows::<_, W>::new((&a.0[column..], a.1), height);
        let b = Rows::<_, W>::new((&b.0[column..], b.1), height);
        let (mut squares, mut change) = (0, 0);
        for y in 0..height {
            let (a, b) = (a.row(y), b.row(y));
            for x in 0..W {
                let difference = i32::from(a[x]) - i32::from(b[x]);
                squares += (difference * difference) as u32;
                change += difference;
            }
        }
        if squares > most || change.unsigned_abs() > most_change {
            return false;
        }
    }
    true
}

#[inline(always)]
fn multiply_changes_with(
    _: impl Simd,
    frames: [Samples; 4],
    columns: usize,
    limit: i32,
) -> [f64; 3] {
    let mut sums = [0; 3];
    for column in (0..columns).step_by(4) {
        let mut parts = [0i32; 4];
        for i in 0..4 {
            let rows = Rows::<_, 4>::new((&frames[i].0[column..], frames[i].1), 4);
            for y in 0..4 {
                for sample in rows.row(y) {
                    parts[i] += i32::from(*sample);
                }
            }
        }
        let change = i64::from((parts[0] - parts[1]).clamp(-limit, limit));
        let other = i64::from((parts[2] - parts[3]).clamp(-limit, limit));
        sums[0] += change * other;
        sums[1] += change * change;
        sums[2] += other * other;
    }
    [sums[0] as f64, sums[1] as f64, sums[2] as f64]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};
    use crate::frame::Frame;
    use crate::grid::Grid;
    use crate::header::{ChromaLayout, ColorInfo};
    use crate::threads::Threads;

    #[test]
    fn small_differences_do_not_matter() {
        let mut random = Random::new(1);
        let frame = part(&rectangles(128, &mut random), 0, 0, 128);
        let change = |change: &mut dyn FnMut(usize, usize) -> u16| {
            let mut planes = frame.planes().to_vec();
            for row in planes[0].rows() {
                let columns = planes[0].columns();
                for (column, sample) in planes[0].row_mut(row, columns).iter_mut().enumerate() {
                    *sample += change(row, column);
                }
            }
            frame.with_planes(planes, &Threads::new(1))
        };
        let noise = change(&mut |_, _| random.below(2) as u16);
        assert!(looks_same(&frame, &noise, 3.0) && !looks_same(&frame, &noise, 0.1));
        // A mouth that opens, and a picture that becomes brighter
        let mouth = change(&mut |y, x| if y == 70 && (30..35).contains(&x) { 20 } else { 0 });
        let brighter = change(&mut |_, _| 1);
        assert!(!looks_same(&frame, &mouth, 3.0) && !looks_same(&brighter, &frame, 3.0));
        assert!(looks_same(&frame, &frame, 0.0));
    }

    #[test]
    fn colors_can_differ_by_a_level() {
        let frame = |levels: [u16; 3]| {
            let [y, u, v] = levels;
            let planes: [&[u16]; 3] = [&[y; 64 * 64], &[u; 32 * 32], &[v; 32 * 32]];
            let color = ColorInfo::default();
            let frame = Frame::new(64, 64, 8, ChromaLayout::Yuv420, color, &planes).unwrap();
            Original::new(&frame, &Threads::new(1))
        };
        let first = frame([100; 3]);
        let is_same = |levels: [u16; 3]| looks_same(&first, &frame(levels), 3.0);
        assert!(is_same([100, 101, 99]));
        assert!(!is_same([101, 100, 100]) && !is_same([100, 102, 100]));
    }

    /// Something that moves slowly goes on in the same direction, even if there is more noise.
    #[test]
    fn slow_movement_is_found() {
        let mut random = Random::new(1);
        let picture = rectangles(136, &mut random);
        let mut frame = |place: usize| {
            // The picture has little contrast, and moves by an eighth of a sample.
            let mut plane = Grid::new(0..128, 0..128, 0);
            for row in 0..128 {
                let samples = picture.row(row, 0..136);
                for (column, sample) in plane.row_mut(row, 0..128).iter_mut().enumerate() {
                    let (left, right) =
                        (samples[column + place / 8], samples[column + place / 8 + 1]);
                    let part = place % 8;
                    let mixed = usize::from(left) * (8 - part) + usize::from(right) * part;
                    *sample = 100 + (mixed / 64) as u16 + random.below(3) as u16;
                }
            }
            part(&plane, 0, 0, 128)
        };
        let [a, b, c, d, still] = [16, 17, 8, 25, 16].map(&mut frame);
        assert!(similarity([&b, &a], [&d, &c]) > 0.3);
        assert!(similarity([&b, &a], [&c, &d]) < -0.3);
        assert!(similarity([&still, &a], [&d, &c]).abs() < 0.1);
        assert_eq!(similarity([&a, &a], [&d, &c]), 0.0);
    }
}
