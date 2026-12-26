//! Finds parts of an image that look like others above, such as letters or patterns of dots.

use super::copies::end_of_known;
use super::estimate::estimate;
use super::frame::Original;
use super::motion::Offset;
use super::pyramid::{difference, SmallPlane};
use crate::block::mode;
use crate::grid::Grid;
use crate::predict::intra::{IntraMode, IntraPredictor};
use crate::simd::{dispatch, Shorts, Simd};
use crate::threads::Threads;
use std::ops::RangeInclusive;

/// The size of superblocks in luma samples.
const SUPERBLOCK: usize = 64;

/// The size of the squares that are compared.
const SIZE: usize = 8;

/// How far away similar squares can be: up, and to each side.
const RANGE: (usize, usize) = (64, 128);

/// Vectors have to be shorter than this in each direction.
const MAX_OFFSET: usize = 2048;

/// Copies are only worth it if they save a certain share of the data. To find this out, it is enough
/// to look at one of so many rows and columns of squares. Most images fail already with a few.
const MIN_SHARES: [(usize, f32); 2] = [(8, 0.02), (4, 0.045)];

/// How much the weight of a square depends on how many others are copied from it.
const IMPORTANCE_POWER: f32 = 0.7;

/// The best place to copy each square from, if there is one.
type Places = Grid<Option<Offset>>;

/// Where the parts of an image can be copied from.
pub(super) struct Repeats {
    /// The most similar squares that are not far away.
    similar: Places,
    /// Squares with exactly the same samples.
    equal: Places,
}

impl Repeats {
    /// Looks for repeated parts. Gives nothing if there are only a few, because images with copies
    /// have to go without all filters.
    pub fn find(original: &Original, threads: &Threads) -> Option<Self> {
        let plane = &original.luma.planes[0];
        let equal = find_equal(plane);
        for (step, min_share) in MIN_SHARES {
            let similar = find_similar(plane, step, threads);
            if share_of_repeats(original, [&similar, &equal], step) < min_share {
                return None;
            }
        }
        Some(Repeats { similar: find_similar(plane, 1, threads), equal })
    }

    /// Places that a block could be copied from. Its position and size are in luma samples.
    pub fn offsets(
        &self,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) -> impl Iterator<Item = Offset> + '_ {
        [&self.similar, &self.equal].into_iter().flat_map(move |places| {
            let range = |start: usize, length: usize, end: usize| {
                start / SIZE..(start / SIZE + length.div_ceil(SIZE)).min(end)
            };
            let rows = range(row, height, places.rows().end);
            let columns = range(column, width, places.columns().end);
            let places = rows.flat_map(move |row| columns.clone().map(move |c| places[(row, c)]));
            places.flatten()
        })
    }

    /// Makes errors count more in the squares that others will be copied from.
    pub fn raise_weights(&self, original: &Original, weights: &mut Grid<f32>, threads: &Threads) {
        let importance = self.importance(original, threads);
        for (weight, importance) in weights.data_mut().iter_mut().zip(importance.data()) {
            *weight *= importance.powf(IMPORTANCE_POWER);
        }
    }

    /// How much each square counts for itself and for those that will be copied from it. This is 1
    /// if there are none.
    fn importance(&self, original: &Original, threads: &Threads) -> Grid<f32> {
        let (rows, columns) = (self.equal.rows(), self.equal.columns());
        let place = |square: (usize, usize)| self.equal[square].or(self.similar[square]);
        let shares = threads.in_parallel(rows.clone().collect(), |row| {
            let share = |column: usize| {
                let (all, saved) = compare(original, (row, column), place((row, column)));
                saved / all.max(1.0)
            };
            columns.clone().map(share).collect::<Vec<_>>()
        });
        let mut output = Grid::new(rows.clone(), columns.clone(), 1.0);
        for square in rows.rev().flat_map(|row| columns.clone().rev().map(move |c| (row, c))) {
            // Errors stay in the copy, as far as it does not need new details.
            let amount = output[square] * shares[square.0][square.1];
            if let (Some(offset), true) = (place(square), amount > 0.0) {
                spread(&mut output, square, offset, amount);
            }
        }
        output
    }
}

/// Adds an amount to the squares that a copy comes from.
fn spread(output: &mut Grid<f32>, (row, column): (usize, usize), offset: Offset, amount: f32) {
    let parts = |place: usize, offset: i32, end: usize| {
        let place = (place * SIZE).wrapping_add_signed(offset as isize);
        let part = (place % SIZE) as f32 / SIZE as f32;
        [(place / SIZE, 1.0 - part), ((place / SIZE + 1).min(end - 1), part)]
    };
    for (row, height) in parts(row, offset.0, output.rows().end) {
        for (column, width) in parts(column, offset.1, output.columns().end) {
            output[(row, column)] += amount * height * width;
        }
    }
}

/// How much of the data of an image is not needed with copies, if only those squares count where
/// they save a lot. `similar` has the places for one of `step` rows and columns.
fn share_of_repeats(original: &Original, [similar, equal]: [&Places; 2], step: usize) -> f32 {
    let min_saved = f32::from(200u16 << (original.picture.bit_depth - 8));
    let (mut all, mut copied) = (0.0, 0.0);
    for (row, column) in similar.rows().flat_map(|row| similar.columns().map(move |c| (row, c))) {
        let square = (row * step, column * step);
        let place = equal[square].or(similar[(row, column)]);
        let (usual, saved) = compare(original, square, place);
        all += usual;
        copied += (saved - min_saved).max(0.0);
    }
    copied / all.max(1.0)
}

/// Estimates how much data a square needs without a copy, and how much of this a copy saves.
fn compare(
    original: &Original,
    (row, column): (usize, usize),
    offset: Option<Offset>,
) -> (f32, f32) {
    let luma = &original.planes()[0];
    let bit_depth = original.picture.bit_depth;
    let (y, x) = (row * SIZE, column * SIZE);
    let estimate = |other: &[u16], stride: usize| {
        let samples = (luma.tail(y, x), luma.stride());
        estimate(samples, (other, stride), (SIZE, SIZE), bit_depth)
    };
    let mut predictor =
        IntraPredictor::new(SIZE.ilog2() as usize, SIZE.ilog2() as usize, bit_depth);
    let above = if row > 0 { (luma.columns().end - x).min(2 * SIZE) } else { 0 };
    predictor.load_edges(luma, (y, x), above, if column > 0 { SIZE } else { 0 });
    let modes = (mode::DC..=mode::PAETH).map(|mode| {
        let mut output = [0; SIZE * SIZE];
        predictor.run(IntraMode { mode, ..IntraMode::default() }, || None, &mut output, SIZE);
        estimate(&output, SIZE)
    });
    let lines = (y..y + SIZE).map(|y| luma.row(y, x..x + SIZE).iter().map(|&s| u32::from(s)));
    let average = lines.flatten().sum::<u32>() / (SIZE * SIZE) as u32;
    let usual = modes.fold(estimate(&[average as u16; SIZE * SIZE], SIZE), f32::min);
    let rest = offset.map_or(usual, |(down, right)| {
        let place = (y.wrapping_add_signed(down as isize), x.wrapping_add_signed(right as isize));
        estimate(luma.tail(place.0, place.1), luma.stride())
    });
    // The encoder has more ways to do without copies than those above.
    (usual, (usual - 2.0 * rest).max(0.0))
}

/// Finds the most similar place that is not far away, for one of `step` squares in each direction.
fn find_similar(plane: &SmallPlane, step: usize, threads: &Threads) -> Places {
    let size = SIZE * step;
    let (rows, columns) = (plane.height.div_ceil(size), plane.width.div_ceil(size));
    let found = threads.in_parallel((0..rows).collect(), |row| {
        let Some(area) = SearchArea::new(plane, row * size) else { return vec![None; columns] };
        let find = |column: usize| Square::new(plane, row * size, column * size).look_around(&area);
        (0..columns).map(find).collect()
    });
    Grid::from_data(0..rows, 0..columns, found.concat())
}

/// The samples that can be similar to those of the squares in a row.
struct SearchArea {
    /// The first rows of the squares to compare.
    rows: RangeInclusive<usize>,
    samples: Vec<i16>,
    stride: usize,
}

/// So many places are compared at once.
const PLACES: usize = 16;

impl SearchArea {
    /// Everything that is not too far above the squares in a row, if there is anything.
    fn new(plane: &SmallPlane, row: usize) -> Option<Self> {
        let last = (row / SUPERBLOCK * SUPERBLOCK).checked_sub(SIZE)?;
        let rows = last.saturating_sub(RANGE.0)..=last;
        // Places behind the last one are never used, but they are compared too.
        let stride = plane.width + SIZE + PLACES;
        let mut samples = vec![0; (last + SIZE - rows.start()) * stride];
        for (line, row) in samples.chunks_exact_mut(stride).zip(*rows.start()..) {
            let input = &plane.tail(row as isize, 0)[..plane.width];
            line.iter_mut().zip(input).for_each(|(output, &input)| *output = input.into());
        }
        Some(SearchArea { rows, samples, stride })
    }

    /// The lines of a square.
    fn lines(&self, row: usize, column: usize) -> [&[i16]; SIZE] {
        let first = (row - self.rows.start()) * self.stride + column;
        std::array::from_fn(|i| &self.samples[first + i * self.stride..])
    }
}

dispatch! {
    /// Adds up the absolute differences between a square and those that start at each of the
    /// following places. Where all of them are over the limit, the sums are not complete.
    fn compare_places(
        square: &[[i16; SIZE]; SIZE],
        lines: [&[i16]; SIZE],
        limit: i16,
        sums: &mut [[i16; PLACES]],
    ) = compare_with_vectors;
}

#[inline(always)]
fn compare_with_vectors<S: Simd>(
    simd: S,
    square: &[[i16; SIZE]; SIZE],
    lines: [&[i16]; SIZE],
    limit: i16,
    sums: &mut [[i16; PLACES]],
) {
    let simd = simd.eight();
    let limit = simd.shorts(limit);
    for (i, sums) in sums.iter_mut().enumerate() {
        let mut sum = simd.shorts(0);
        for (count, line) in [0, 4, 2, 6, 1, 3, 5, 7].into_iter().enumerate() {
            // Most often, two lines are enough to see that these are no good places.
            if count % 2 == 0 && count > 0 && limit.is_above(sum).is_zero() {
                break;
            }
            for (x, &own) in square[line].iter().enumerate() {
                let other = simd.load_shorts::<_, PLACES>(&lines[line][i * PLACES + x..]);
                sum = sum + (other - simd.shorts(own)).abs();
            }
        }
        sum.store::<_, PLACES>(sums);
    }
}

/// A square of 8x8 samples in an image.
struct Square<'a> {
    plane: &'a SmallPlane,
    row: usize,
    column: usize,
    pairs: [[u8; 2 * SIZE]; SIZE / 2],
}

impl<'a> Square<'a> {
    fn new(plane: &'a SmallPlane, row: usize, column: usize) -> Self {
        let samples = plane.tail(row as isize, column as isize);
        let pairs = std::array::from_fn(|i| line_pair(&samples[i * plane.stride..], plane.stride));
        Square { plane, row, column, pairs }
    }

    /// The end of the columns that the square can be copied from, if the first row there is `y`.
    fn end(&self, y: usize) -> usize {
        let place = (self.row / SUPERBLOCK, self.column / SUPERBLOCK);
        let per_row = self.plane.width.div_ceil(SUPERBLOCK);
        let end = end_of_known(place, (y + SIZE - 1) / SUPERBLOCK, per_row) * SUPERBLOCK;
        end.min(self.plane.width)
    }

    /// Finds the most similar place that is not far away.
    fn look_around(&self, area: &SearchArea) -> Option<Offset> {
        let lines = |i: usize| self.plane.tail((self.row + i) as isize, self.column as isize);
        let square = std::array::from_fn(|i| std::array::from_fn(|x| lines(i)[x].into()));
        let mut sums = [[0; PLACES]; (2 * RANGE.1 + 1).div_ceil(PLACES)];
        let first = self.column.saturating_sub(RANGE.1);
        let mut best = None;
        // A copy is of no use if a line next to the square predicts it just as well.
        let mut lowest = self.difference_to_lines(&square);
        for y in area.rows.clone() {
            if lowest == 0 {
                break;
            }
            let end = (self.end(y) + 1).saturating_sub(SIZE).min(self.column + RANGE.1 + 1);
            let count = end.saturating_sub(first);
            let sums = &mut sums[..count.div_ceil(PLACES)];
            compare_places(&square, area.lines(y, first), lowest, sums);
            let sums = &sums.as_flattened()[..count];
            let sum = sums.iter().fold(lowest, |a, &b| a.min(b));
            if sum < lowest {
                lowest = sum;
                let place = sums.iter().position(|&sum| sum == lowest);
                best = place.map(|x| self.offset(y, first + x));
            }
        }
        best
    }

    /// The sum of the absolute differences between the samples and the line above the square, or the
    /// one to its left if this is lower.
    fn difference_to_lines(&self, square: &[[i16; SIZE]; SIZE]) -> i16 {
        let (row, column) = (self.row as isize, self.column as isize);
        let above = self.plane.tail(row - 1, column);
        let mut sums = [0; 2];
        for (y, line) in square.iter().enumerate() {
            let left = self.plane.tail(row + y as isize, column - 1)[0];
            for (&sample, &above) in line.iter().zip(above) {
                sums[0] += (sample - i16::from(above)).abs();
                sums[1] += (sample - i16::from(left)).abs();
            }
        }
        sums[0].min(sums[1])
    }

    /// The way to another place.
    fn offset(&self, y: usize, x: usize) -> Offset {
        (y as i32 - self.row as i32, x as i32 - self.column as i32)
    }

    /// Adds up the absolute differences to another square. Gives nothing if they are not below the
    /// limit.
    #[inline(always)]
    fn compare(&self, y: usize, x: usize, limit: u32) -> Option<u32> {
        let stride = self.plane.stride;
        let samples = &self.plane.tail(y as isize, x as isize)[..(SIZE - 1) * stride + SIZE];
        let difference = |i: usize| {
            let (own, other) = (&self.pairs[i], line_pair(&samples[i * stride..], stride));
            own.iter().zip(other).map(|(own, other)| u32::from(own.abs_diff(other))).sum::<u32>()
        };
        // Most often, two lines are enough to see that this is not a good place.
        let mut sum = difference(0);
        if sum >= limit {
            return None;
        }
        sum += difference(1) + difference(2) + difference(3);
        (sum < limit).then_some(sum)
    }
}

/// The first line of a square, and the one that is half of the square further down. There are fast
/// instructions for so many samples.
#[inline(always)]
fn line_pair(samples: &[u8], stride: usize) -> [u8; 2 * SIZE] {
    let mut pair = [0; 2 * SIZE];
    pair[..SIZE].copy_from_slice(&samples[..SIZE]);
    pair[SIZE..].copy_from_slice(&samples[SIZE / 2 * stride..][..SIZE]);
    pair
}

/// Finds squares with exactly the same samples.
fn find_equal(plane: &SmallPlane) -> Places {
    let (rows, columns) = (plane.height.div_ceil(SIZE), plane.width.div_ceil(SIZE));
    let mut found = Grid::new(0..rows, 0..columns, None);
    if plane.width < SIZE || plane.height < SIZE {
        return found;
    }
    let mut squares = KnownSquares::new(plane);
    for row in 0..plane.height / SIZE {
        // Everything down to the end of this row of superblocks
        squares.add_rows((row * SIZE / SUPERBLOCK + 1) * SUPERBLOCK);
        for column in 0..plane.width / SIZE {
            found[(row, column)] = squares.find(&Square::new(plane, row * SIZE, column * SIZE));
        }
    }
    found
}

/// The base 2 logarithm of how many lists of places there are.
const LISTS_LOG2: u32 = 17;
/// Stands for no place.
const NOWHERE: u32 = u32::MAX;
/// So many places are compared with a square.
const MAX_PLACES: usize = 64;
/// The factor between the lines of a square, for `hash`.
const LINE_FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;

/// The squares at all places of a plane, so that equal ones can be found quickly.
struct KnownSquares<'a> {
    plane: &'a SmallPlane,
    /// The number of places in a row.
    width: usize,
    /// The next row, and the hashes of the squares there and in the row before.
    row: usize,
    hashes: Vec<u64>,
    hashes_above: Vec<u64>,
    /// The last place in each list. Places are counted row after row.
    last: Vec<u32>,
    /// For each place, the one before it in the same list. Those that are too far away are
    /// replaced by later ones.
    before: Vec<u32>,
}

impl<'a> KnownSquares<'a> {
    /// Starts without any squares. There must be space for at least one in the plane.
    fn new(plane: &'a SmallPlane) -> Self {
        let width = plane.width - SIZE + 1;
        let rows = (plane.height - SIZE + 1).min(MAX_OFFSET + SUPERBLOCK);
        KnownSquares {
            plane,
            width,
            row: 0,
            hashes: (0..width).map(|x| hash(plane, 0, x)).collect(),
            hashes_above: vec![0; width],
            last: vec![NOWHERE; 1 << LISTS_LOG2],
            before: vec![NOWHERE; width * rows],
        }
    }

    /// Adds all squares that end before a row.
    fn add_rows(&mut self, end: usize) {
        while self.row + SIZE <= end.min(self.plane.height) {
            for (x, &hash) in self.hashes.iter().enumerate() {
                // It is easy to predict straight lines from the samples next to them.
                if hash == self.hashes_above[x] || x > 0 && hash == self.hashes[x - 1] {
                    continue;
                }
                let place = self.row * self.width + x;
                let last = &mut self.last[list_of(hash)];
                let count = self.before.len();
                self.before[place % count] = *last;
                *last = place as u32;
            }
            self.hashes_above.copy_from_slice(&self.hashes);
            self.row += 1;
            if self.row + SIZE <= self.plane.height {
                self.move_down();
            }
        }
    }

    /// Finds the hashes for the next row. Those of the row above have all lines but one.
    fn move_down(&mut self) {
        let removed = self.plane.tail(self.row as isize - 1, 0);
        let added = self.plane.tail((self.row + SIZE - 1) as isize, 0);
        let factor = LINE_FACTOR.wrapping_pow(SIZE as u32);
        for (x, hash) in self.hashes.iter_mut().enumerate() {
            let removed = hash_line(&removed[x..]).wrapping_mul(factor);
            let added = hash_line(&added[x..]);
            *hash = hash.wrapping_mul(LINE_FACTOR).wrapping_sub(removed).wrapping_add(added);
        }
    }

    /// Finds an equal square. If there are several, it takes the one whose surroundings are the
    /// most similar.
    fn find(&self, square: &Square) -> Option<Offset> {
        let (row, column) = (square.row, square.column);
        let value = hash(self.plane, row, column);
        let is_line = row > 0 && value == hash(self.plane, row - 1, column)
            || column > 0 && value == hash(self.plane, row, column - 1);
        if is_line {
            return None;
        }
        let surroundings = |y: usize, x: usize| {
            let more = SIZE as isize / 2;
            (self.plane.tail(y as isize - more, x as isize - more), self.plane.stride)
        };
        let oldest = (self.row * self.width).saturating_sub(self.before.len());
        let mut best = None;
        let mut lowest = u32::MAX;
        let mut place = self.last[list_of(value)];
        for _ in 0..MAX_PLACES {
            if place == NOWHERE || (place as usize) < oldest {
                break;
            }
            let (y, x) = (place as usize / self.width, place as usize % self.width);
            place = self.before[place as usize % self.before.len()];
            let is_near = row.abs_diff(y).max(column.abs_diff(x)) < MAX_OFFSET;
            if !is_near || x + SIZE > square.end(y) || square.compare(y, x, 1).is_none() {
                continue;
            }
            let size = (2 * SIZE, 2 * SIZE);
            let difference = difference(surroundings(row, column), surroundings(y, x), size);
            if difference < lowest {
                (lowest, best) = (difference, Some(square.offset(y, x)));
            }
        }
        best
    }
}

/// A number for the samples of a square. Different squares can have the same one, but this is rare.
fn hash(plane: &SmallPlane, row: usize, column: usize) -> u64 {
    let lines = (row..row + SIZE).map(|row| hash_line(plane.tail(row as isize, column as isize)));
    lines.fold(0, |sum, line| sum.wrapping_mul(LINE_FACTOR).wrapping_add(line))
}

/// A number for the first samples of a line.
fn hash_line(samples: &[u8]) -> u64 {
    let samples: [u8; SIZE] = *samples.first_chunk().expect("there are enough samples");
    let value = u64::from_le_bytes(samples);
    (value ^ value >> 29).wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

/// The list that a square belongs to, by its hash.
fn list_of(hash: u64) -> usize {
    (hash >> (u64::BITS - LISTS_LOG2)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::frame::Frame;
    use crate::header::{ChromaLayout, ColorInfo};

    /// Makes an image without color, whose samples depend on their row and column.
    fn image(
        width: usize,
        height: usize,
        mut sample: impl FnMut(usize, usize) -> usize,
    ) -> Original {
        let samples: Vec<u16> =
            (0..width * height).map(|i| sample(i / width, i % width) as u16).collect();
        let (layout, color) = (ChromaLayout::Monochrome, ColorInfo::default());
        Original::new(&Frame::new(width, height, 8, layout, color, &[&samples]).unwrap())
    }

    fn noise(count: usize) -> Vec<usize> {
        let mut random = Random::new(1);
        (0..count).map(|_| random.below(200)).collect()
    }

    /// Some rows of superblocks have the same pattern, the others are gray.
    #[test]
    fn importance_adds_up() {
        let noise = noise(256 * 64);
        let has_noise = [true, false, true, false, false, true];
        let original = image(256, 6 * 64, |row, column| match has_noise[row / 64] {
            true => noise[row % 64 * 256 + column],
            false => 100,
        });
        let repeats = Repeats::find(&original, &Threads::new(2)).unwrap();
        let place = |row: usize, column: usize| repeats.offsets((row, column), (8, 8)).last();
        assert_eq!(place(0, 64), None);
        assert_eq!(place(2 * 64, 64), Some((-2 * 64, 0)));
        assert_eq!(place(5 * 64 + 56, 0), Some((-3 * 64, 0)));
        let importance = repeats.importance(&original, &Threads::new(2));
        for (row, expected) in [3.0, 1.0, 2.0, 1.0, 1.0, 1.0].into_iter().enumerate() {
            let squares = (row * 8..row * 8 + 8).flat_map(|row| (0..32).map(move |c| (row, c)));
            for square in squares {
                assert_eq!(importance[square], expected, "{square:?}");
            }
        }
    }

    /// The second row of superblocks is like the first, but at another place and with some noise.
    #[test]
    fn similar_places_are_found() {
        let noise = noise(400 * 64);
        let original = image(384, 128, |row, column| match row / 64 {
            0 => noise[row * 400 + column + 5],
            _ => noise[(row - 64) * 400 + column] + (row + column) % 3,
        });
        let plane = &original.luma.planes[0];
        assert!(find_equal(plane).data().iter().all(Option::is_none));
        let places = find_similar(plane, 1, &Threads::new(2));
        for (row, column) in (0..16).flat_map(|row| (1..48).map(move |column| (row, column))) {
            let expected = (row >= 8).then_some((-64, -5));
            assert_eq!(places[(row, column)], expected, "{row}, {column}");
        }
    }

    /// Of several equal places, the one with the same surroundings is the best, even if others are
    /// closer.
    #[test]
    fn surroundings_decide_between_equal_places() {
        let noise = noise(3 * 64 * 64);
        let original = image(512, 6 * 64, |row, column| {
            // All superblocks have the same 8x8 samples in the middle.
            let kind = [0, 1, 1, 2, 2, 0][row / 64];
            let (row, column) = (row % 64, column % 64);
            let is_middle = (24..32).contains(&row) && (24..32).contains(&column);
            let start = if is_middle { 0 } else { kind * 64 * 64 };
            noise[start + row * 64 + column]
        });
        let places = find_equal(&original.luma.planes[0]);
        let offset = |row: usize| places[(row * 8 + 3, 4 * 8 + 3)].map(|offset| offset.0);
        assert_eq!([1, 2, 4, 5].map(offset), [Some(-64), Some(-64), Some(-64), Some(-5 * 64)]);
    }

    /// Images without repeated parts are better off with filters.
    #[test]
    fn most_images_have_no_repeats() {
        let noise = noise(400 * 300);
        let waves = |row: usize, column: usize| {
            let (y, x) = (row as f32 / 30.0, column as f32 / 40.0);
            100.0 + 50.0 * (x + (y * 1.3).sin()).sin() + 40.0 * (y - (x * 0.7).cos()).sin()
        };
        let images = [
            image(400, 300, |row, column| noise[row * 400 + column]),
            image(400, 300, |row, column| waves(row, column) as usize),
            image(400, 300, |row, column| {
                waves(row, column) as usize + noise[row * 400 + column] / 20
            }),
            image(400, 300, |_, _| 77),
            image(7, 5, |row, column| 9 * row + column),
        ];
        for (i, original) in images.iter().enumerate() {
            assert!(Repeats::find(original, &Threads::new(2)).is_none(), "image {i}");
        }
    }
}
