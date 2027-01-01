//! The search for the direction of the lines in a block.

use super::{Block, CLARITIES};
use crate::grid::Grid;
use crate::sample::Sample;
use crate::simd::{dispatch, Bytes, Floats, Ints, Rows, Shorts, Simd};
use std::hint::black_box;
use std::ops::Add;

dispatch! {
    /// Finds the direction of lines in blocks.
    ///
    /// The samples along all lines in a direction are added up. The more these sums differ from the
    /// gray in the middle, the more similar the samples on each line are. So the best direction is the
    /// one with the highest sum of their squares, each multiplied by 840 divided by the number of
    /// samples on the line.
    pub(crate) fn find_directions[T: Sample](
        blocks: &mut [Block],
        luma: &Grid<T>,
        bit_depth: u8,
    ) = find_best_directions;
}

#[inline(always)]
fn find_best_directions<S: Simd, T: Sample>(
    simd: S,
    blocks: &mut [Block],
    luma: &Grid<T>,
    bit_depth: u8,
) {
    let (simd, shift) = (simd.eight(), u32::from(bit_depth - 8));
    if S::IS_PORTABLE {
        // The compiler makes slow code from the steps below.
        for block in blocks {
            let costs = compare_in_memory(block.samples(luma), shift);
            // The first one of the highest costs
            let best = (1..8).fold(0, |best, i| if costs[i] > costs[best] { i } else { best });
            let variance = (costs[best] - costs[(best + 4) % 8]) >> 10;
            let clarity = variance.checked_ilog2().map_or(0, |log2| log2.max(6) as usize - 5);
            (block.direction, block.clarity) = (best, clarity.min(CLARITIES - 1));
        }
        return;
    }
    for blocks in blocks.chunks_mut(8) {
        let (first, last) = blocks.split_at(blocks.len().min(4));
        let first = load_four_blocks(simd, first, luma, shift);
        let last = load_four_blocks(simd, last, luma, shift);
        compare_directions(simd, blocks, &join_blocks(simd, &first, &last));
    }
}

/// Loads up to 4 blocks: first their upper 4 rows, and then those of the blocks turned upside down.
/// The samples are divided by a power of two, so that a byte has room for them. Each number has two.
#[inline(always)]
fn load_four_blocks<S: Simd, T: Sample>(
    simd: S,
    blocks: &[Block],
    luma: &Grid<T>,
    shift: u32,
) -> [[S::Shorts; 4]; 2] {
    let copy;
    let rows: Rows<T, 32> = match blocks {
        // Most blocks are next to each other.
        [first, _, _, last] if (last.row, last.column) == (first.row, first.column + 6) => {
            first.samples(luma)
        }
        _ => {
            let mut samples = [[T::default(); 32]; 8];
            for (i, block) in blocks.iter().enumerate().take(4) {
                let rows: Rows<T, 8> = block.samples(luma);
                for y in 0..8 {
                    samples[y][8 * i..][..8].copy_from_slice(rows.row(y));
                }
            }
            copy = samples;
            Rows::new((copy.as_flattened(), 32), 8)
        }
    };
    let mut results = [[simd.shorts(0); 4]; 2];
    for y in 0..8 {
        let mut bytes = [0u8; 32];
        for (byte, sample) in bytes.iter_mut().zip(rows.row(y)) {
            *byte = (sample.to_u16() >> if T::IS_BYTE { 0 } else { shift }) as u8;
        }
        let pairs = simd.load_bytes(&bytes).to_shorts();
        if y < 4 {
            results[0][y] = pairs;
        } else {
            results[1][7 - y] = pairs.reverse_bytes();
        }
    }
    results
}

/// Where each of 8 blocks is in the vectors that [`join_blocks`] makes.
const PLACES: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

/// Puts the samples of two times 4 blocks in another order. Each vector of the result has the sample
/// at one place of every block, and next to it the one of the block turned upside down.
#[inline(always)]
fn join_blocks<S: Simd>(
    simd: S,
    first: &[[S::Shorts; 4]; 2],
    last: &[[S::Shorts; 4]; 2],
) -> [[S::Shorts; 8]; 4] {
    let zero = simd.shorts(0);
    let mut samples = [[zero; 8]; 4];
    for y in 0..4 {
        let mut halves = [[zero; 2]; 2];
        for turned in 0..2 {
            let [a, b] = first[turned][y].interleave(last[turned][y]);
            halves[turned] = a.interleave(b);
        }
        for i in 0..2 {
            let both = halves[0][i].interleave(halves[1][i]);
            for k in 0..2 {
                let x = 4 * i + 2 * k;
                samples[y][x] = both[k].and(simd.shorts(0xff));
                samples[y][x + 1] = both[k].shift_right_unsigned(8);
            }
        }
    }
    samples
}

/// Finds the direction of lines in up to 8 blocks. A turned block has the other samples of each line:
/// those in the first half of its lines belong to the second half of the lines in the block. Gray is
/// not taken away from the samples, because that would change the sums for all directions by as much.
#[inline(always)]
fn compare_directions<S: Simd>(simd: S, blocks: &mut [Block], samples: &[[S::Shorts; 8]; 4]) {
    // The sums of neighbors in a row, and of those below each other
    let (mut pairs, mut pairs_below) = ([[simd.shorts(0); 4]; 4], [[simd.shorts(0); 8]; 2]);
    for y in 0..4 {
        for x in 0..4 {
            pairs[y][x] = samples[y][2 * x] + samples[y][2 * x + 1];
        }
    }
    for y in 0..2 {
        for x in 0..8 {
            pairs_below[y][x] = samples[2 * y][x] + samples[2 * y + 1][x];
        }
    }
    let (mut rows, mut columns) = (simd.ints(0), simd.ints(0));
    for i in 0..4 {
        let row = pairs[i][0] + pairs[i][1] + pairs[i][2] + pairs[i][3];
        rows = rows + row.multiply_pairs(row);
        let column = pairs_below[0][i] + pairs_below[1][i];
        let column = column + (pairs_below[0][7 - i] + pairs_below[1][7 - i]).swap_neighbors();
        columns = columns + column.multiply_pairs(column);
    }
    // Without gray taken away, numbers above `i32::MAX` are possible, but not such large differences.
    // So the lowest number is added to all of them.
    let mut costs = [simd.ints(i32::MIN); 8];
    costs[2] = costs[2] + rows * 105;
    costs[6] = costs[6] + columns * 105;
    for (direction, is_mirrored) in [(0, false), (4, true)] {
        let squares = squares_of_lines::<S, 8, 4, 8>(simd, samples, is_mirrored);
        let [one, two, three, four, five, six, seven, eight] = squares;
        let powers_of_two = double(double(double(one) + two) + four) + eight;
        let others = (double(three) + six) * 140 + five * 168 + seven * 120;
        costs[direction] = costs[direction] + powers_of_two * 105 + others;
    }
    for (direction, is_mirrored) in [(1, false), (3, true)] {
        let squares = squares_of_lines::<S, 4, 4, 6>(simd, &pairs, is_mirrored);
        costs[direction] = costs[direction] + weigh_even(squares);
    }
    for (direction, is_mirrored) in [(7, false), (5, true)] {
        let squares = squares_of_lines::<S, 8, 2, 6>(simd, &pairs_below, is_mirrored);
        costs[direction] = costs[direction] + weigh_even(squares);
    }

    // The first one of the highest costs, and how much higher it is than that of the lines across.
    let (mut best, mut across, mut direction) = (costs[0], costs[4], simd.ints(0));
    for i in 1..8 {
        let is_better = costs[i].is_above(best);
        best = best.replace(is_better, costs[i]);
        across = across.replace(is_better, costs[(i + 4) % 8]);
        direction = direction.replace(is_better, simd.ints(i as i32));
    }
    let variance = (best - across).shift_right(10);
    // The exponent of a floating point number is its logarithm.
    let log2 = simd.floats_from_ints(variance).to_bits().shift_right(23).offset(-127);
    let clarity = log2.offset(-5).clamp(1, CLARITIES as i32 - 1);
    let clarity = simd.ints(0).replace(variance.is_above(simd.ints(0)), clarity);

    let (mut directions, mut clarities) = ([0; 8], [0; 8]);
    direction.store(&mut directions);
    clarity.store(&mut clarities);
    for (block, place) in blocks.iter_mut().zip(PLACES) {
        block.direction = directions[place] as usize;
        block.clarity = clarities[place] as usize;
    }
}

/// Adds up squares for lines with 2, 4, 6, 8, 8 and 8 samples, multiplied as in [`find_directions`].
#[inline(always)]
fn weigh_even<V: Ints>([two, four, six, a, b, c]: [V; 6]) -> V {
    (double(double(two) + four) + a + b + c) * 105 + six * 140
}

#[inline(always)]
fn double<V: Copy + Add<Output = V>>(value: V) -> V {
    value + value
}

/// Adds up the numbers along diagonal lines, and then the squares of both sums that each pair has: for
/// a line, and for the one as far from the opposite corner. The last result is the square for the line
/// in the middle. The numbers are those of the upper half of blocks, and next to them those of the
/// turned blocks. If `is_mirrored` is set, the lines start at the other end of the first row.
#[inline(always)]
fn squares_of_lines<S: Simd, const W: usize, const H: usize, const LINES: usize>(
    simd: S,
    numbers: &[[S::Shorts; W]; H],
    is_mirrored: bool,
) -> [S::Ints; LINES] {
    let (mut sums, mut squares) = ([simd.shorts(0); 15], [simd.ints(0); LINES]);
    for y in 0..H {
        for x in 0..W {
            let line = y + if is_mirrored { W - 1 - x } else { x };
            sums[line] = sums[line] + numbers[y][x];
        }
    }
    for line in 0..LINES {
        // The other samples of a line are on the opposite one of the turned block.
        let sum = sums[line] + sums[2 * (LINES - 1) - line].swap_neighbors();
        squares[line] = sum.multiply_pairs(sum);
    }
    // The line in the middle is its own opposite, so it was there twice.
    squares[LINES - 1] = squares[LINES - 1].shift_right(1);
    squares
}

/// Returns the cost of each direction for one block. The rows are written between zeros, so that they
/// can be read from other places.
#[inline(always)]
fn compare_in_memory<T: Sample>(samples: Rows<T, 8>, shift: u32) -> [i32; 8] {
    /// 840 divided by the number of samples on each line
    const LONG: [i32; 16] =
        [840, 420, 280, 210, 168, 140, 120, 105, 120, 140, 168, 210, 280, 420, 840, 0];
    const SHORT: [i32; 16] = [420, 210, 140, 105, 105, 105, 105, 105, 140, 210, 420, 0, 0, 0, 0, 0];

    /// Reads each row from another place, so that all samples of a line are below each other. Then
    /// adds them up, and the squares of these sums.
    #[inline(always)]
    fn cost<const N: usize>(
        rows: &[[i16; 24]; N],
        start: impl Fn(usize) -> usize,
        factors: &[i32; 16],
    ) -> i32 {
        let mut sums = [0; 16];
        for (y, row) in rows.iter().enumerate() {
            let row = &row[start(y)..][..16];
            for x in 0..16 {
                sums[x] += row[x];
            }
        }
        let (sums, mut costs) = (black_box(sums), [0; 4]);
        for (i, (&sum, factor)) in sums.iter().zip(factors).enumerate() {
            costs[i % 4] += i32::from(sum) * i32::from(sum) * factor;
        }
        black_box(costs.iter().sum())
    }

    let (mut rows, mut pairs, mut sums_of_rows) = ([[0; 24]; 8], [[0; 24]; 8], [[0; 24]; 4]);
    let (mut lines, mut columns) = ([0; 8], [0; 8]);
    for y in 0..8 {
        let (input, row) = (samples.row(y), &mut rows[y][8..16]);
        for x in 0..8 {
            row[x] = (input[x].to_u16() >> shift) as i16 - 128;
            sums_of_rows[y / 2][8 + x] += row[x];
            columns[x] += row[x];
        }
        let pairs = &mut pairs[y][8..12];
        for x in 0..4 {
            pairs[x] = row[2 * x] + row[2 * x + 1];
        }
        lines[y] = pairs.iter().sum();
    }
    let square = |sums: [i16; 8]| {
        let sums = black_box(sums).map(i32::from);
        black_box(sums.iter().map(|sum| sum * sum).sum::<i32>()) * 105
    };
    // Nothing is known about the numbers behind a black box. Otherwise, the compiler would try to
    // find something better than vectors, which is slower.
    let (rows, pairs, sums_of_rows) = black_box((&rows, &pairs, &sums_of_rows));
    let (long, short) = black_box((&LONG, &SHORT));
    [
        cost(rows, |y| 8 - y, long),
        cost(pairs, |y| 8 - y, short),
        square(lines),
        cost(pairs, |y| 1 + y, short),
        cost(rows, |y| 1 + y, long),
        cost(sums_of_rows, |y| 5 + y, short),
        square(columns),
        cost(sums_of_rows, |y| 8 - y, short),
    ]
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_each_level;

    /// Samples with lines in each area of 8x8, which have more or less contrast and noise.
    pub fn draw_lines(random: &mut Random, width: usize, height: usize, max: usize) -> Vec<u16> {
        let columns = width.div_ceil(8);
        let areas: Vec<_> = (0..columns * height.div_ceil(8))
            .map(|_| {
                let steps = [(); 2].map(|()| random.below(9) as i32 - 4);
                (random.below(max + 1), [0, 1, 9, 60, max][random.below(5)], steps)
            })
            .collect();
        let mut sample = |i: usize| {
            let (y, x) = (i / width, i % width);
            let (start, contrast, steps) = areas[y / 8 * columns + x / 8];
            let line = (steps[0] * y as i32 + steps[1] * x as i32).div_euclid(4).rem_euclid(2);
            let sample = start + line as usize * contrast + random.below(contrast / 2 + 1);
            (sample % (max + 1)) as u16
        };
        (0..width * height).map(&mut sample).collect()
    }

    /// Finds the direction of the lines in a block and its clarity, like the specification.
    pub fn slow_search(luma: &Grid<u16>, place: (usize, usize), bit_depth: u8) -> (usize, usize) {
        let mut lines = [[(0, 0); 15]; 8];
        for (y, x) in (0..8).flat_map(|y| (0..8).map(move |x| (y, x))) {
            let sample = luma[(place.0 + y, place.1 + x)] >> (bit_depth - 8);
            let places =
                [y + x, y + x / 2, y, 3 + y - x / 2, 7 + y - x, 3 - y / 2 + x, x, y / 2 + x];
            for (lines, place) in lines.iter_mut().zip(places) {
                lines[place].0 += i32::from(sample) - 128;
                lines[place].1 += 1;
            }
        }
        // The more samples there are on a line, the less the square of their sum counts.
        let costs = lines.map(|lines| -> i32 {
            lines.iter().map(|&(sum, count)| sum * sum * 840 / count.max(1)).sum()
        });
        let highest = costs.into_iter().max().unwrap();
        let direction = costs.iter().position(|&cost| cost == highest).unwrap();
        let variance = (highest - costs[(direction + 4) % 8]) >> 10;
        let log2 = (variance >> 6).checked_ilog2().unwrap_or(0);
        (direction, if variance == 0 { 0 } else { 1 + log2.min(12) as usize })
    }

    fn check<T: Sample>(blocks: &[Block], samples: &Grid<u16>, bit_depth: u8) {
        let data = samples.data().iter().map(|&sample| T::new(sample.into())).collect();
        let luma = Grid::from_data(samples.rows(), samples.columns(), data);
        with_each_level(|| {
            let blocks_again = blocks.iter().map(|block| Block::new(block.row, block.column, 0));
            let mut found: Vec<_> = blocks_again.collect();
            find_directions(&mut found, &luma, bit_depth);
            for (block, found) in blocks.iter().zip(found) {
                let expected = (block.direction, block.clarity);
                assert_eq!((found.direction, found.clarity), expected, "{:?}", block.place((0, 0)));
            }
        });
    }

    #[test]
    fn directions_match_formula() {
        let mut random = Random::new(2);
        for i in 0..30 {
            let bit_depth = [8, 10, 12][i % 3];
            let (rows, columns) = (3, 21);
            let data = draw_lines(&mut random, 8 * columns, 8 * rows, (1 << bit_depth) - 1);
            let samples = Grid::from_data(0..8 * rows, 0..8 * columns, data);
            // Most blocks are next to each other.
            let numbers = (0..rows * columns).filter(|_| random.below(8) > 0);
            let blocks = numbers.map(|i| {
                let block = Block::new(2 * (i / columns), 2 * (i % columns), 0);
                let (direction, clarity) = slow_search(&samples, block.place((0, 0)), bit_depth);
                Block { direction, clarity, ..block }
            });
            let blocks: Vec<_> = blocks.collect();
            check::<u16>(&blocks, &samples, bit_depth);
            if bit_depth == 8 {
                check::<u8>(&blocks, &samples, bit_depth);
            }
        }
    }
}
