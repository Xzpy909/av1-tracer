//! Gives a frame back what was more than noise when it was cleaned.
//!
//! There is not much noise in the average of an area. So if cleaning has changed such an average a
//! lot, it was something else: the light, a color, or something that has moved in another way than it
//! seemed. Small changes do not matter, because they get lost with the steps between levels anyway.
//! Everything that is much larger than these steps would be visible, so it comes back.
//!
//! Videos that have been encoded before can have noise in large blotches, which also changes the
//! averages. But it does so all over the frame, and in each area in another way. So the changes have
//! to be larger than the usual ones between an area and those around it.

use super::importance::SIZE;
use crate::grid::Grid;
use crate::simd::{dispatch, Rows, Simd};
use crate::threads::Threads;

/// Cleaned samples are so many times as large, so that they are only rounded at the end.
pub(super) const PRECISION: u16 = 16;

/// The smallest areas have so many samples on each side.
const CELL: usize = 4;

/// The areas have so many sizes, each twice as large as the one before.
const SIZES: usize = 4;

/// So many samples next to each other are changed at once. All planes are filled up to a multiple
/// of this.
const WIDTH: usize = 32;

/// The number of areas next to each other in these samples.
const COUNT: usize = WIDTH / CELL;

/// Without noise, half of a difference comes back if it is as large as so many steps in a transform
/// of the area. Large areas may change a bit more, but small ones can have thin lines and lights.
const STEPS: [f32; SIZES] = [1.0, 2.0, 2.0, 2.0];

/// Without steps, half of a difference comes back if its square is so many times as large as the usual
/// one. In noise, this is three times the standard deviation.
const ABOVE_NOISE: f32 = 25.0;

/// Noise changes at least so many of the areas. What changes fewer of them is something else.
const NOISY_PART: f32 = 0.6;

/// Changes a plane that has been cleaned, and gives the samples their usual size. `shares` tells how
/// much of the noise should go in each 16x16 luma samples, and the plane is smaller than luma by
/// `shifts`. `cleaned_part` is the part of its blocks that have been cleaned. `step` is the size of
/// the steps between levels, and `largest` is the largest sample.
pub(super) fn finish(
    original: &Grid<u16>,
    cleaned: &mut Grid<u16>,
    (shares, shifts): (&Grid<f32>, (usize, usize)),
    cleaned_part: f32,
    (step, largest): (f32, u16),
    threads: &Threads,
) {
    let stride = original.stride();
    let [rows, columns] = [original.rows(), original.columns()].map(|range| range.end / CELL);
    let mut differences = Grid::new(0..rows, 0..columns, 0.0);
    threads.fill_rows(differences.data_mut(), columns, 8, |row, differences| {
        let [original, cleaned] = [original, &*cleaned].map(|plane| plane.tail(row * CELL, 0));
        compare(original, cleaned, stride, differences);
    });
    let changes = choose(differences, step, cleaned_part);
    let shares = enlarge(shares, (rows, columns), shifts);
    threads.fill_rows(cleaned.data_mut(), stride, 32, |y, samples| {
        // The closest rows of areas, and how much the second one counts
        let (row, place) = (y / CELL, y % CELL);
        let next = if place < CELL / 2 { row.saturating_sub(1) } else { (row + 1).min(rows - 1) };
        let rows = [row, next].map(|row| changes.row(row, 0..columns));
        let (original, shares) = (original.row(y, 0..stride), shares.row(row, 0..columns));
        change(original, rows, SHARES[place], shares, f32::from(largest), samples);
    });
}

/// Gives each of the smallest areas in a plane its share. Between the middles of two blocks, the
/// shares change slowly.
fn enlarge(
    shares: &Grid<f32>,
    (rows, columns): (usize, usize),
    (shift_x, shift_y): (usize, usize),
) -> Grid<f32> {
    let places = |count: usize, shift: usize, blocks: usize| -> Vec<(usize, usize, f32)> {
        let place = |i: usize| {
            let place = ((i as f32 + 0.5) * (CELL << shift) as f32 / SIZE as f32 - 0.5).max(0.0);
            let first = (place as usize).min(blocks - 1);
            (first, (first + 1).min(blocks - 1), place - first as f32)
        };
        (0..count).map(place).collect()
    };
    let places =
        [places(rows, shift_y, shares.rows().end), places(columns, shift_x, shares.columns().end)];
    let mut output = Grid::new(0..rows, 0..columns, 0.0);
    for (row, &(above, below, down)) in places[0].iter().enumerate() {
        let mix = |a: f32, b: f32, part: f32| a + part.min(1.0) * (b - a);
        let column = |i: usize| mix(shares[(above, i)], shares[(below, i)], down);
        for (share, &(left, right, across)) in
            output.row_mut(row, 0..columns).iter_mut().zip(&places[1])
        {
            *share = mix(column(left), column(right), across);
        }
    }
    output
}

/// How much the area next to it counts for each sample of an area.
const SHARES: [f32; CELL] = [0.375, 0.125, 0.125, 0.375];

/// Decides what comes back in each of the smallest areas, from the average differences there.
fn choose(differences: Grid<f32>, step: f32, cleaned_part: f32) -> Grid<f32> {
    let mut sizes = vec![differences];
    for i in 1..SIZES {
        sizes.push(halve(&sizes[i - 1]));
    }
    let mut chosen: Option<Grid<f32>> = None;
    let mut usual = 0.0_f32;
    for (i, mut differences) in sizes.into_iter().enumerate().rev() {
        let known = match &chosen {
            Some(larger) => double(larger),
            None => Grid::new(differences.rows(), differences.columns(), 0.0),
        };
        // Large blotches of noise are also there in smaller areas, where they look the same all around.
        usual = usual.max(usual_square(&differences, cleaned_part));
        let limit = (STEPS[i] * step / (CELL << i) as f32).powi(2) + ABOVE_NOISE * usual;
        for (value, known) in differences.data_mut().iter_mut().zip(known.data()) {
            let rest = *value - known;
            let square = (rest.powi(2) / limit).powi(2);
            *value = known + rest * (square / (1.0 + square));
        }
        chosen = Some(differences);
    }
    chosen.expect("there are several sizes")
}

/// The median of the squared differences between each area and those around it. Areas that have not
/// changed at all do not count, like the black bars of films.
fn usual_square(values: &Grid<f32>, cleaned_part: f32) -> f32 {
    let around = double(&halve(values));
    let (rows, columns) = (around.rows(), around.columns());
    let mut squares = Vec::with_capacity(around.data().len());
    for row in rows {
        let pairs = values.row(row, columns.clone()).iter().zip(around.row(row, columns.clone()));
        let changed = pairs.filter(|(&value, _)| value != 0.0);
        squares.extend(changed.map(|(value, around)| (value - around).powi(2)));
    }
    if squares.len() as f32 <= NOISY_PART * cleaned_part * around.data().len() as f32 {
        return 0.0;
    }
    let middle = squares.len() / 2;
    *squares.select_nth_unstable_by(middle, f32::total_cmp).1
}

/// The averages of areas that are twice as large.
fn halve(values: &Grid<f32>) -> Grid<f32> {
    let [rows, columns] = [values.rows(), values.columns()].map(|range| 0..range.end / 2);
    let mut output = Grid::new(rows.clone(), columns.clone(), 0.0);
    for row in rows {
        let [above, below] = [0, 1].map(|y| values.row(2 * row + y, 0..2 * columns.end));
        let pairs = above.chunks_exact(2).zip(below.chunks_exact(2));
        for (value, (above, below)) in output.row_mut(row, columns.clone()).iter_mut().zip(pairs) {
            *value = 0.25 * (above[0] + above[1] + below[0] + below[1]);
        }
    }
    output
}

/// Splits each area into four. Each of these is closer to some of the areas around it, so it gets a
/// part of their values.
fn double(values: &Grid<f32>) -> Grid<f32> {
    let [rows, columns] = [values.rows(), values.columns()].map(|range| range.end);
    // The area itself, and the one next to it
    let near = |place: usize, count: usize| {
        let next = if place % 2 == 0 { (place / 2).saturating_sub(1) } else { place / 2 + 1 };
        [place / 2, next.min(count - 1)]
    };
    let mut output = Grid::new(0..2 * rows, 0..2 * columns, 0.0);
    for row in output.rows() {
        let lines = near(row, rows).map(|row| values.row(row, 0..columns));
        for (column, value) in output.row_mut(row, 0..2 * columns).iter_mut().enumerate() {
            let [own, next] = near(column, columns);
            let [line, other] = lines.map(|line| 0.75 * line[own] + 0.25 * line[next]);
            *value = 0.75 * line + 0.25 * other;
        }
    }
    output
}

dispatch! {
    /// Finds out how much larger the original samples are on average, for a row of areas.
    fn compare(original: &[u16], cleaned: &[u16], stride: usize, output: &mut [f32]) = compare_with;

    /// Adds values to a row of cleaned samples, mixes them with the original ones, and rounds them.
    /// The values are for areas, from the row where the samples are and from the one next to it,
    /// which counts by `share`. `shares` tells for each area how much the cleaned samples count.
    fn change(
        original: &[u16],
        values: [&[f32]; 2],
        share: f32,
        shares: &[f32],
        largest: f32,
        samples: &mut [u16],
    ) = change_with;
}

#[inline(always)]
fn compare_with(
    _: impl Simd,
    original: &[u16],
    cleaned: &[u16],
    stride: usize,
    output: &mut [f32],
) {
    for (i, output) in output.chunks_exact_mut(COUNT).enumerate() {
        let original = Rows::<_, WIDTH>::new((&original[i * WIDTH..], stride), CELL);
        let cleaned = Rows::<_, WIDTH>::new((&cleaned[i * WIDTH..], stride), CELL);
        let mut sums = [0; WIDTH];
        for y in 0..CELL {
            let (original, cleaned) = (original.row(y), cleaned.row(y));
            for x in 0..WIDTH {
                sums[x] += i32::from(PRECISION) * i32::from(original[x]) - i32::from(cleaned[x]);
            }
        }
        for (output, sums) in output.iter_mut().zip(sums.chunks_exact(CELL)) {
            let sum = sums[0] + sums[1] + sums[2] + sums[3];
            *output = sum as f32 / (usize::from(PRECISION) * CELL * CELL) as f32;
        }
    }
}

#[inline(always)]
fn change_with(
    _: impl Simd,
    original: &[u16],
    [own, next]: [&[f32]; 2],
    share: f32,
    shares: &[f32],
    largest: f32,
    samples: &mut [u16],
) {
    let last = own.len() - 1;
    let samples = samples.chunks_exact_mut(WIDTH).zip(original.chunks_exact(WIDTH));
    for (i, (samples, original)) in samples.enumerate() {
        // The areas next to these are also needed.
        let mut values = [0.0; COUNT + 2];
        for (j, value) in values.iter_mut().enumerate() {
            let column = (i * COUNT + j).saturating_sub(1).min(last);
            *value = own[column] + share * (next[column] - own[column]);
        }
        let (mut changes, mut parts) = ([0.0; WIDTH], [0.0; WIDTH]);
        for j in 0..COUNT {
            for x in 0..CELL {
                let next = values[if x < CELL / 2 { j } else { j + 2 }];
                changes[j * CELL + x] = values[j + 1] + SHARES[x] * (next - values[j + 1]);
                parts[j * CELL + x] = shares[i * COUNT + j];
            }
        }
        for x in 0..WIDTH {
            let original = f32::from(original[x]);
            let value = f32::from(samples[x]) / f32::from(PRECISION) + changes[x];
            let value = original + parts[x] * (value - original);
            samples[x] = (value.clamp(0.0, largest) + 0.5) as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    const SIDE: usize = 128;

    /// Makes a plane from its samples, and gives it back with those that were changed.
    fn clean(original: &Grid<u16>, cleaned: impl Fn(usize, usize) -> f32, step: f32) -> Grid<u16> {
        let mut plane = original.clone();
        for row in 0..SIDE {
            for (column, sample) in plane.row_mut(row, 0..SIDE).iter_mut().enumerate() {
                *sample = (f32::from(PRECISION) * cleaned(row, column) + 0.5) as u16;
            }
        }
        let shares = Grid::new(0..SIDE / SIZE, 0..SIDE / SIZE, 1.0);
        let (shares, threads) = ((&shares, (0, 0)), &Threads::new(2));
        finish(original, &mut plane, shares, 1.0, (step, 255), threads);
        plane
    }

    /// The largest difference to a value in the middle of an area.
    fn largest_error(plane: &Grid<u16>, area: [usize; 2], value: u16) -> u16 {
        let middle = area[0] + 6..area[1] - 6;
        let samples = middle.clone().flat_map(|row| plane.row(row, middle.clone()));
        samples.map(|sample| sample.abs_diff(value)).max().expect("the area is not empty")
    }

    #[test]
    fn noise_does_not_come_back() {
        let mut random = Random::new(1);
        let mut noisy = Grid::new(0..SIDE, 0..SIDE, 0);
        noisy.data_mut().iter_mut().for_each(|sample| *sample = 96 + random.below(9) as u16);
        assert!(largest_error(&noisy, [0, SIDE], 100) == 4);
        assert!(largest_error(&clean(&noisy, |_, _| 100.0, 10.0), [0, SIDE], 100) <= 1);
        // Without a change, it stays.
        let same = clean(&noisy, |row, column| f32::from(noisy[(row, column)]), 10.0);
        assert!(same.data() == noisy.data());
    }

    /// Areas with 8x8 samples that are brighter or darker by up to 4, all over the frame.
    #[test]
    fn blotches_do_not_come_back() {
        let mut random = Random::new(2);
        let blotches: Vec<u16> = (0..16 * 16).map(|_| 96 + random.below(9) as u16).collect();
        let mut noisy = Grid::new(0..SIDE, 0..SIDE, 0);
        for row in 0..SIDE {
            for (column, sample) in noisy.row_mut(row, 0..SIDE).iter_mut().enumerate() {
                *sample = blotches[row / 8 * 16 + column / 8];
            }
        }
        assert!(largest_error(&noisy, [0, SIDE], 100) == 4);
        assert!(largest_error(&clean(&noisy, |_, _| 100.0, 10.0), [0, SIDE], 100) <= 1);
    }

    /// The light can also change all over the frame, but not in each area in another way.
    #[test]
    fn light_comes_back() {
        let original = Grid::new(0..SIDE, 0..SIDE, 100);
        let darker = |_, column| 98.0 - column as f32 / 64.0;
        assert!(largest_error(&clean(&original, darker, 10.0), [0, SIDE], 100) <= 1);
    }

    /// An area that has become darker, like a thing that was mixed with something else.
    #[test]
    fn visible_changes_come_back() {
        let original = Grid::new(0..SIDE, 0..SIDE, 100);
        let is_inside = |place: usize| (40..80).contains(&place);
        for (change, step, error) in
            [(8.0, 10.0, 1), (3.0, 10.0, 1), (3.0, 60.0, 3), (90.0, 60.0, 6)]
        {
            let darker = |row, column| {
                100.0 - if is_inside(row) && is_inside(column) { change } else { 0.0 }
            };
            let found = largest_error(&clean(&original, darker, step), [40, 80], 100);
            assert!(found <= error, "{found} after a change by {change} with steps of {step}");
        }
        // Samples next to such an area cannot become too large.
        let white = Grid::new(0..SIDE, 0..SIDE, 255);
        let darker = |row, _| if row < 60 { 255.0 } else { 200.0 };
        assert!(clean(&white, darker, 10.0).data().iter().all(|&sample| sample <= 255));
    }
}
