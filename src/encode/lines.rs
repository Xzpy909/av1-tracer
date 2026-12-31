//! Finds weak lines, like those in the dark parts of drawings.
//!
//! What is around them is smooth, so nothing hides it when they get lost. But they are hardly
//! stronger than noise, and the filters in decoders take them for the traces of blocks. Each frame
//! that comes from another one would lose a bit more of them.

use super::pyramid::SmallPlane;
use super::quality::WEIGHT_SIZE;
use crate::grid::Grid;
use crate::simd::{dispatch, Ints, Shorts, Simd};
use crate::threads::Threads;

/// What is known about the changes from sample to sample in a block: the averages of those to the
/// right, of those downwards, of their squares, and of their products.
const FACTS: usize = 5;

/// So many blocks next to each other are judged at once.
const COUNT: usize = 16;

/// The share of the blocks above, below and on both sides in the facts about a block.
const SHARE: f32 = 0.25;

/// This is how many blocks to each side should be calm, or have lines too.
const REACH: usize = 2;

/// How clearly there is a weak line in each 8x8 luma samples, from 0 to 1.
pub(super) fn find_lines(plane: &SmallPlane, threads: &Threads) -> Grid<f32> {
    let [rows, columns] = [plane.height, plane.width].map(|size| size.div_ceil(WEIGHT_SIZE));
    // The blocks at the sides are there twice.
    let width = columns.next_multiple_of(COUNT) + 2;
    let mut facts = Grid::new(0..rows, 0..FACTS * width, 0.0);
    threads.fill_rows(facts.data_mut(), FACTS * width, 8, |row, facts| {
        let top = (row * WEIGHT_SIZE) as isize - 2;
        add_up_changes((plane.tail(top, -2), plane.stride), facts);
        for facts in facts.chunks_mut(width) {
            facts[0] = facts[1];
            facts[columns + 1] = facts[columns];
        }
    });
    let mut judged = Grid::new(0..rows, 0..columns, [0.0; 2]);
    threads.fill_rows(judged.data_mut(), columns, 8, |row, judged| {
        let rows = [row.saturating_sub(1), row, (row + 1).min(rows - 1)];
        judge(rows.map(|row| facts.row(row, 0..FACTS * width)), judged);
    });
    let mut output = Grid::new(0..rows, 0..columns, 0.0);
    threads.fill_rows(output.data_mut(), columns, 8, |row, output| {
        let near = row.saturating_sub(REACH)..(row + REACH + 1).min(rows);
        let mut sums = vec![0.0; columns];
        for row in near.clone() {
            for (sum, [_, calm]) in sums.iter_mut().zip(judged.row(row, 0..columns)) {
                *sum += calm;
            }
        }
        for (column, output) in output.iter_mut().enumerate() {
            let sums = &sums[column.saturating_sub(REACH)..(column + REACH + 1).min(columns)];
            let calm = sums.iter().sum::<f32>() / (near.len() * sums.len()) as f32;
            *output = judged[(row, column)][0] * ramp(calm, 0.3, 0.6);
        }
    });
    output
}

/// Whether there are enough lines in each area of 64x64 luma samples that smoothing across them would
/// do more harm than good.
pub(super) fn areas_with_lines(lines: &Grid<f32>) -> Grid<bool> {
    const SIZE: usize = 64 / WEIGHT_SIZE;
    let (rows, columns) = (lines.rows().end, lines.columns().end);
    let (area_rows, area_columns) = (rows.div_ceil(SIZE), columns.div_ceil(SIZE));
    let mut areas = Grid::new(0..area_rows, 0..area_columns, false);
    for row in 0..area_rows {
        for column in 0..area_columns {
            let columns = column * SIZE..((column + 1) * SIZE).min(columns);
            let rows = row * SIZE..((row + 1) * SIZE).min(rows);
            let sum: f32 = rows.flat_map(|row| lines.row(row, columns.clone())).sum();
            areas[(row, column)] = sum >= 1.5;
        }
    }
    areas
}

/// Goes from 0 to 1 between two numbers.
#[inline(always)]
fn ramp(value: f32, start: f32, end: f32) -> f32 {
    ((value - start) / (end - start)).clamp(0.0, 1.0)
}

dispatch! {
    /// Finds the facts about the blocks of a row. They come one after the other, and the first block
    /// has the second place in each. The samples start two rows above the blocks and two columns to
    /// the left.
    fn add_up_changes(samples: (&[u8], usize), facts: &mut [f32]) = add_up_changes_with;

    /// Judges the blocks of a row by the facts about them and those above and below. The first number
    /// is how clearly there is a weak line, and the second one is 1 for calm blocks and the same as
    /// the first one for others.
    fn judge(facts: [&[f32]; 3], output: &mut [[f32; 2]]) = judge_with;
}

#[inline(always)]
fn add_up_changes_with<S: Simd>(simd: S, (samples, stride): (&[u8], usize), facts: &mut [f32]) {
    /// The samples of a row in the blocks that are done at once, and in those around them that have an
    /// influence.
    const INSIDE: usize = COUNT * WEIGHT_SIZE;
    const AROUND: usize = INSIDE + 4;
    /// The changes are so many times as large as those from one sample to the next.
    const SCALE: f32 = 32.0;
    let simd = simd.eight();
    let ones = simd.shorts(1);
    let width = facts.len() / FACTS;
    for start in (0..width - 2).step_by(COUNT) {
        // The direction of a line is clearer without the noise of single samples.
        let mut smooth = [[0i16; INSIDE + 2]; WEIGHT_SIZE + 2];
        for (y, smooth) in smooth.iter_mut().enumerate() {
            let rows = [y, y + 1, y + 2].map(|y| -> &[u8; AROUND] {
                let row = samples[y * stride + start * WEIGHT_SIZE..].first_chunk();
                row.expect("there is a border behind the last block")
            });
            let sums: [i16; AROUND] = std::array::from_fn(|x| {
                i16::from(rows[0][x]) + 2 * i16::from(rows[1][x]) + i16::from(rows[2][x])
            });
            for (x, smooth) in smooth.iter_mut().enumerate() {
                *smooth = sums[x] + 2 * sums[x + 1] + sums[x + 2];
            }
        }
        let mut totals = [[0; COUNT]; FACTS];
        for column in (0..COUNT).step_by(2) {
            let mut sums = [simd.ints(0); FACTS];
            for y in 1..=WEIGHT_SIZE {
                let load = |y: usize, x: usize| {
                    simd.load_shorts::<_, 16>(&smooth[y][column * WEIGHT_SIZE + x..])
                };
                let (right, down) = (load(y, 2) - load(y, 0), load(y + 1, 1) - load(y - 1, 1));
                let changes =
                    [(right, ones), (down, ones), (right, right), (down, down), (right, down)];
                for (sum, (a, b)) in sums.iter_mut().zip(changes) {
                    *sum = *sum + a.multiply_pairs(b);
                }
            }
            // The first four sums of one block, then those of the other, and the same for the last
            let [first, second] = [sums[0].add_neighbors(sums[1]), sums[2].add_neighbors(sums[3])];
            let last = sums[4].add_neighbors(sums[4]);
            let (mut most, mut rest) = ([0; 8], [0; 8]);
            first.add_neighbors(second).store(&mut most);
            last.add_neighbors(last).store(&mut rest);
            for (i, total) in totals.iter_mut().enumerate() {
                let list = if i < 4 { &most[i..] } else { &rest };
                (total[column], total[column + 1]) = (list[0], list[4]);
            }
        }
        for (i, (totals, facts)) in totals.iter().zip(facts.chunks_mut(width)).enumerate() {
            let scale = if i < 2 { SCALE } else { SCALE * SCALE };
            let factor = 1.0 / (scale * (WEIGHT_SIZE * WEIGHT_SIZE) as f32);
            for (fact, &total) in facts[start + 1..].iter_mut().zip(totals) {
                *fact = total as f32 * factor;
            }
        }
    }
}

/// The compiler turns this into vector instructions.
#[inline(always)]
fn judge_with(_: impl Simd, facts: [&[f32]; 3], output: &mut [[f32; 2]]) {
    let width = facts[0].len() / FACTS;
    for (i, output) in output.chunks_mut(COUNT).enumerate() {
        // The first ones are for the block alone.
        let mut own = [[0.0; COUNT]; FACTS];
        let mut mixed = [[0.0; COUNT]; FACTS];
        for (fact, (own, mixed)) in own.iter_mut().zip(&mut mixed).enumerate() {
            let [above, same, below] = facts.map(|facts| {
                let facts = facts[fact * width + i * COUNT..].first_chunk::<{ COUNT + 2 }>();
                facts.expect("the rows have room for all blocks")
            });
            let sums: [f32; COUNT + 2] =
                std::array::from_fn(|x| same[x] + SHARE * (above[x] + below[x]));
            for x in 0..COUNT {
                own[x] = same[x + 1];
                let sum = sums[x + 1] + SHARE * (sums[x] + sums[x + 2]);
                mixed[x] = sum / ((1.0 + 2.0 * SHARE) * (1.0 + 2.0 * SHARE));
            }
        }
        let mut results = [[0.0; 2]; COUNT];
        for x in 0..COUNT {
            // How much the changes differ from their average
            let spread = |facts: &[[f32; COUNT]; FACTS]| {
                let [right, down] = [facts[0][x], facts[1][x]];
                [facts[2][x] - right * right, facts[3][x] - down * down, facts[4][x] - right * down]
            };
            let ([a, b, _], [right, down, product]) = (spread(&own), spread(&mixed));
            let (own, strength) = (a + b, right + down);
            // Next to a line, the changes only go in one direction and back.
            let difference = right - down;
            let straight = (difference * difference + 4.0 * product * product).sqrt();
            let line = ramp(strength, 0.036, 0.07)
                * (1.0 - ramp(strength, 1.5, 3.0))
                * ramp(straight / (strength + 0.01), 0.45, 0.65)
                * ramp(own / (strength + 1e-6), 0.25, 0.7);
            results[x] = [line, if own < 0.03 { 1.0 } else { line }];
        }
        output.copy_from_slice(&results[..output.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, Random};
    use crate::simd::with_all_vectors;

    /// Finds the lines in a dark area that slowly gets brighter, with something added to it.
    fn find(add: impl Fn(usize, usize) -> i32) -> Grid<f32> {
        const SIDE: usize = 200;
        let mut picture = Grid::new(0..SIDE, 0..SIDE, 0);
        for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
            picture[(y, x)] = (30 + (x + y) as i32 / 20 + add(y, x)) as u16;
        }
        find_lines(&part(&picture, 0, 0, SIDE).luma.planes[0], &Threads::new(2))
    }

    #[test]
    fn weak_lines_are_found() {
        // They go through the middle in all directions, and are two samples wide.
        let directions: [fn(usize, usize) -> usize; 5] = [
            |y, _| y,
            |_, x| x,
            |y, x| (y + x) / 2,
            |y, x| 100 + y / 2 - x / 2,
            |y, x| (3 * y + x) / 4,
        ];
        for (i, direction) in directions.into_iter().enumerate() {
            for contrast in [2, 3, 5] {
                let lines = find(|y, x| if direction(y, x) / 2 == 50 { -contrast } else { 0 });
                for (row, column) in
                    (1..24).flat_map(|row| (1..24).map(move |column| (row, column)))
                {
                    let distance = direction(row * 8 + 4, column * 8 + 4).abs_diff(101);
                    let line = lines[(row, column)];
                    assert!(
                        distance > 2 || line > 0.5,
                        "{i}, {contrast}: {line} at {row}, {column}"
                    );
                    assert!(
                        distance < 24 || line == 0.0,
                        "{i}, {contrast}: {line} at {row}, {column}"
                    );
                }
            }
        }
    }

    #[test]
    fn other_things_are_no_lines() {
        let most = |add: &dyn Fn(usize, usize) -> i32| {
            find(add).data().iter().fold(0.0f32, |a, &b| a.max(b))
        };
        assert_eq!(most(&|_, _| 0), 0.0);
        // Strong lines and edges
        assert_eq!(most(&|_, x| if x / 2 == 50 { 100 } else { 0 }), 0.0);
        assert_eq!(most(&|y, _| if y < 100 { 0 } else { 100 }), 0.0);
        // A steady change, dots and noise
        assert!(most(&|y, x| (x + 2 * y) as i32 / 4) < 0.1);
        assert_eq!(most(&|y, x| if (y / 4 + x / 4) % 2 == 0 { 3 } else { 0 }), 0.0);
        let mut random = Random::new(1);
        let noise: Vec<i32> = (0..200 * 200).map(|_| random.below(7) as i32).collect();
        let lines = find(|y, x| noise[y * 200 + x]);
        assert!(lines.data().iter().sum::<f32>() < 0.01 * lines.data().len() as f32);
        assert!(areas_with_lines(&lines).data().iter().all(|has_lines| !has_lines));
    }

    #[test]
    fn areas_need_some_lines() {
        let mut lines = Grid::new(0..10, 0..17, 0.0);
        lines.fill(0..1, 8..10, 0.7);
        lines.fill(7..10, 16..17, 0.8);
        let areas = areas_with_lines(&lines);
        assert_eq!((areas.rows(), areas.columns()), (0..2, 0..3));
        assert_eq!(areas.data(), [false, false, false, false, false, true]);
    }

    #[test]
    fn adds_up_all_changes() {
        fn check(simd: impl Simd, samples: &[u8], stride: usize, expected: &[f32]) {
            let mut facts = vec![0.0; expected.len()];
            add_up_changes_with(simd, (samples, stride), &mut facts);
            for (i, (fact, expected)) in facts.iter().zip(expected).enumerate() {
                assert!((fact - expected).abs() < 1e-3 * expected.abs().max(1.0), "{i}");
            }
        }

        const WIDTH: usize = 2 * COUNT + 2;
        let mut random = Random::new(1);
        let stride = 2 * COUNT * WEIGHT_SIZE + 7;
        let samples: Vec<u8> = (0..12 * stride).map(|_| random.below(256) as u8).collect();
        let mut expected = vec![0.0; FACTS * WIDTH];
        for (y, x) in (0..8).flat_map(|y| (0..2 * COUNT * WEIGHT_SIZE).map(move |x| (y, x))) {
            // The samples around, where the ones closer to the middle count more
            let smooth = |y: usize, x: usize| -> f32 {
                let around = (0..3).flat_map(|i| (0..3).map(move |j| (i, j)));
                let weigh = |(i, j): (usize, usize)| {
                    f32::from(samples[(y + i) * stride + x + j])
                        * [1.0, 2.0, 1.0][i]
                        * [1.0, 2.0, 1.0][j]
                };
                around.map(weigh).sum::<f32>() / 16.0
            };
            let right = (smooth(y + 1, x + 2) - smooth(y + 1, x)) / 2.0;
            let down = (smooth(y + 2, x + 1) - smooth(y, x + 1)) / 2.0;
            let facts = [right, down, right * right, down * down, right * down];
            for (i, fact) in facts.into_iter().enumerate() {
                expected[i * WIDTH + 1 + x / WEIGHT_SIZE] += fact / 64.0;
            }
        }
        with_all_vectors!(check(&samples, stride, &expected));
    }
}
