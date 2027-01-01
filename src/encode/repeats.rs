//! Finds parts of an image that look like others above, such as letters or patterns of dots.

use super::cells::Cells;
use super::copies::end_of_known;
use super::estimate::estimate;
use super::frame::Original;
use super::motion::Offset;
use super::pyramid::{difference, SmallPlane};
use crate::block::mode;
use crate::grid::Grid;
use crate::pool::lock;
use crate::predict::intra::{IntraMode, IntraPredictor};
use crate::simd::{dispatch, Shorts, Simd};
use crate::threads::Threads;
use std::ops::RangeInclusive;
use std::sync::Mutex;

/// The size of superblocks in luma samples.
pub(super) const SUPERBLOCK: usize = 64;

/// The size of the squares that are compared.
const SIZE: usize = 8;

/// How far away similar squares can be: up, and to each side.
type Range = (usize, usize);
const RANGE: Range = (64, 128);

/// The same for each speed if nothing gets lost.
fn lossless_range(speed: u8) -> Range {
    match speed {
        0..2 => (448, 512),
        2..5 => (192, 256),
        _ => RANGE,
    }
}

/// Vectors have to be shorter than this in each direction.
pub(super) const MAX_OFFSET: usize = 2048;

/// Copies are only worth it if they save a certain share of the data. To find this out, it is enough
/// to look at one of so many rows and columns of squares. Most images fail already with a few.
const MIN_SHARES: [(usize, f32); 2] = [(8, 0.02), (4, 0.045)];
/// Without any loss there are no filters to go without, so that copies only cost time.
const MIN_SHARES_LOSSLESS: [(usize, f32); 2] = [(8, 0.001), (4, 0.001)];
/// There can be even fewer in large images, but not less than so many squares.
const MIN_COUNT: usize = 500;
/// How much a copy has to save in a square to count for this, in images with 8 bits.
const MIN_SAVED: u16 = 200;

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
    /// Small areas with exactly the same samples in all planes. There are none if the image is not
    /// stored without any loss.
    cells: Cells,
}

impl Repeats {
    /// Looks for repeated parts. Gives nothing if there are only a few, because images with copies
    /// have to go without all filters.
    /// Superblocks can have 64 or 128 luma samples in each direction.
    pub fn find(original: &Original, superblock: usize, threads: &Threads) -> Option<Self> {
        Self::find_enough(original, superblock, RANGE, &MIN_SHARES, threads)
    }

    /// Looks for repeated parts of an image that is stored without any loss. Even a few are enough.
    /// With a speed, it looks at small areas too, and farther away. That is a waste of time for
    /// photos.
    pub fn find_lossless(
        original: &Original,
        speed: Option<u8>,
        threads: &Threads,
    ) -> Option<Self> {
        let range = speed.map_or(RANGE, lossless_range);
        let repeats =
            Self::find_enough(original, SUPERBLOCK, range, &MIN_SHARES_LOSSLESS, threads)?;
        let cells = match speed {
            Some(_) => Cells::new(original.planes(), &original.picture.size, threads),
            None => Cells::default(),
        };
        Some(Repeats { cells, ..repeats })
    }

    fn find_enough(
        original: &Original,
        superblock: usize,
        range: Range,
        min_shares: &[(usize, f32); 2],
        threads: &Threads,
    ) -> Option<Self> {
        let plane = &original.luma.planes[0];
        let count =
            (plane.width / SIZE / MIN_SHARES[0].0) * (plane.height / SIZE / MIN_SHARES[0].0);
        let factor = 1 << ((count / MIN_COUNT).max(1).ilog2() / 2);
        for (step, min_share) in min_shares.iter().map(|&(step, share)| (step * factor, share)) {
            let costs = usual_costs(original, step, threads);
            let limit = |square| most_difference(costs[square], original.picture.bit_depth);
            let similar = find_similar(plane, superblock, range, step, limit, threads);
            let equal = find_equal(plane, superblock, step, threads);
            if share_of_repeats(original, &costs, [&similar, &equal], step) < min_share {
                return None;
            }
        }
        let similar = find_similar(plane, superblock, range, 1, |_| i16::MAX, threads);
        let equal = find_equal(plane, superblock, 1, threads);
        Some(Repeats { similar, equal, cells: Cells::default() })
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

    /// The same for places where only a few samples have to match.
    pub fn small_offsets(
        &self,
        place: (usize, usize),
        size: (usize, usize),
    ) -> impl Iterator<Item = Offset> + '_ {
        self.cells.offsets(place, size)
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
                let cost = usual_cost(original, (row, column));
                saved_by_copy(original, (row, column), place((row, column)), cost) / cost.max(1.0)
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
/// they save a lot. The costs and places are for one of `step` rows and columns.
fn share_of_repeats(
    original: &Original,
    costs: &Grid<f32>,
    [similar, equal]: [&Places; 2],
    step: usize,
) -> f32 {
    let min_saved = f32::from(MIN_SAVED << (original.picture.bit_depth - 8));
    let mut copied = 0.0;
    for (row, column) in similar.rows().flat_map(|row| similar.columns().map(move |c| (row, c))) {
        let place = equal[(row, column)].or(similar[(row, column)]);
        let cost = costs[(row, column)];
        let saved = saved_by_copy(original, (row * step, column * step), place, cost);
        copied += (saved - min_saved).max(0.0);
    }
    copied / costs.data().iter().sum::<f32>().max(1.0)
}

/// The most that the samples of a square can differ from others in an image with 8 bits, so that a
/// copy is likely to save enough.
fn most_difference(usual_cost: f32, bit_depth: u8) -> i16 {
    let usual_cost = usual_cost / f32::from(1u16 << (bit_depth - 8));
    ((usual_cost - f32::from(MIN_SAVED)) * 0.75) as i16
}

/// Estimates how much data squares need without copies, for one of `step` rows and columns.
fn usual_costs(original: &Original, step: usize, threads: &Threads) -> Grid<f32> {
    let plane = &original.luma.planes[0];
    let [rows, columns] = [plane.height, plane.width].map(|size| size.div_ceil(SIZE * step));
    let costs = threads.in_parallel((0..rows).collect(), |row| {
        let cost = |column: usize| usual_cost(original, (row * step, column * step));
        (0..columns).map(cost).collect::<Vec<_>>()
    });
    Grid::from_data(0..rows, 0..columns, costs.concat())
}

/// Estimates how much data a square needs without a copy.
fn usual_cost(original: &Original, (row, column): (usize, usize)) -> f32 {
    let luma = &original.planes()[0];
    let bit_depth = original.picture.bit_depth;
    let (y, x) = (row * SIZE, column * SIZE);
    let samples = (luma.tail(y, x), luma.stride());
    let estimate =
        |predicted: &[u16]| estimate(samples, (predicted, SIZE), (SIZE, SIZE), bit_depth);
    let mut predictor =
        IntraPredictor::new(SIZE.ilog2() as usize, SIZE.ilog2() as usize, bit_depth);
    let above = if row > 0 { (luma.columns().end - x).min(2 * SIZE) } else { 0 };
    predictor.load_edges(luma, (y, x), above, if column > 0 { SIZE } else { 0 });
    let modes = (mode::DC..=mode::PAETH).map(|mode| {
        let mut output = [0; SIZE * SIZE];
        predictor.run(IntraMode { mode, ..IntraMode::default() }, || None, &mut output, SIZE);
        estimate(&output)
    });
    let lines = (y..y + SIZE).map(|y| luma.row(y, x..x + SIZE).iter().map(|&s| u32::from(s)));
    let average = lines.flatten().sum::<u32>() / (SIZE * SIZE) as u32;
    modes.fold(estimate(&[average as u16; SIZE * SIZE]), f32::min)
}

/// Estimates how much of the usual cost of a square a copy saves.
fn saved_by_copy(
    original: &Original,
    (row, column): (usize, usize),
    offset: Option<Offset>,
    usual_cost: f32,
) -> f32 {
    let Some((down, right)) = offset else { return 0.0 };
    let luma = &original.planes()[0];
    let (y, x) = (row * SIZE, column * SIZE);
    let place = (y.wrapping_add_signed(down as isize), x.wrapping_add_signed(right as isize));
    let [samples, copy] =
        [(y, x), place].map(|(row, column)| (luma.tail(row, column), luma.stride()));
    let rest = estimate(samples, copy, (SIZE, SIZE), original.picture.bit_depth);
    // The encoder has more ways to do without copies than those for the usual cost.
    (usual_cost - 2.0 * rest).max(0.0)
}

/// Finds the most similar place that is not far away, for one of `step` squares in each direction.
/// Their samples have to differ by less than the limit for the square.
fn find_similar(
    plane: &SmallPlane,
    superblock: usize,
    range: Range,
    step: usize,
    limit: impl Fn((usize, usize)) -> i16 + Sync,
    threads: &Threads,
) -> Places {
    let size = SIZE * step;
    let (rows, columns) = (plane.height.div_ceil(size), plane.width.div_ceil(size));
    // The memory of areas is used again, because it takes long to get new one.
    let used: Mutex<Vec<AreaRoom>> = Mutex::default();
    let found = threads.in_parallel((0..rows).collect(), |row| {
        let room = lock(&used).pop().unwrap_or_default();
        let Some(area) = SearchArea::new(plane, superblock, range, row * size, room) else {
            return vec![None; columns];
        };
        let find = |column: usize| {
            let square = Square::new(plane, superblock, row * size, column * size);
            square.look_around(&area, limit((row, column)))
        };
        let places = (0..columns).map(find).collect();
        lock(&used).push(area.room);
        places
    });
    Grid::from_data(0..rows, 0..columns, found.concat())
}

/// The samples that can be similar to those of the squares in a row.
struct SearchArea {
    /// The first rows of the squares to compare.
    rows: RangeInclusive<usize>,
    /// How far away the squares can be to each side.
    reach: usize,
    room: AreaRoom,
    stride: usize,
}

/// What an area needs so much memory for.
#[derive(Default)]
struct AreaRoom {
    samples: Vec<i16>,
    /// The sums of the samples in each quarter of a square that starts at a place.
    quarters: Vec<i16>,
}

/// So many places are compared at once.
const PLACES: usize = 16;
/// The length of a quarter of a square.
const HALF: usize = SIZE / 2;

impl SearchArea {
    /// Everything that is not too far above the squares in a row, if there is anything.
    fn new(
        plane: &SmallPlane,
        superblock: usize,
        (up, reach): Range,
        row: usize,
        mut room: AreaRoom,
    ) -> Option<Self> {
        let last = (row / superblock * superblock).checked_sub(SIZE)?;
        let rows = last.saturating_sub(up)..=last;
        // Places behind the last one are never used, but they are compared too.
        let stride = plane.width + SIZE + PLACES;
        let AreaRoom { samples, quarters } = &mut room;
        for list in [&mut *samples, quarters] {
            list.clear();
            list.resize((last + SIZE - rows.start()) * stride, 0);
        }
        for (line, row) in samples.chunks_exact_mut(stride).zip(*rows.start()..) {
            let input = &plane.tail(row as isize, 0)[..plane.width];
            line.iter_mut().zip(input).for_each(|(output, &input)| *output = input.into());
        }
        add_up_quarters(samples, stride, quarters);
        Some(SearchArea { rows, reach, room, stride })
    }

    /// The lines of a square, and the sums of its quarters.
    fn square(&self, row: usize, column: usize) -> ([&[i16]; SIZE], [&[i16]; 4]) {
        let first = (row - self.rows.start()) * self.stride + column;
        let quarter = |i: usize| first + i / 2 * HALF * self.stride + i % 2 * HALF;
        (
            std::array::from_fn(|i| &self.room.samples[first + i * self.stride..]),
            std::array::from_fn(|i| &self.room.quarters[quarter(i)..]),
        )
    }
}

dispatch! {
    /// Adds up the 4x4 samples that start at each place, except for the last rows and columns.
    fn add_up_quarters(samples: &[i16], stride: usize, sums: &mut [i16]) = add_up_with_vectors;

    /// Adds up the absolute differences between a square and those that start at each of the
    /// following places. Where all of them are over the limit, the sums are not complete.
    fn compare_places(
        square: &[[i16; SIZE]; SIZE],
        places: ([&[i16]; SIZE], [&[i16]; 4]),
        limit: i16,
        sums: &mut [[i16; PLACES]],
    ) = compare_with_vectors;
}

/// The compiler turns these loops into vector instructions.
#[inline(always)]
fn add_up_with_vectors<S: Simd>(_: S, samples: &[i16], stride: usize, sums: &mut [i16]) {
    let mut columns = vec![0; stride];
    let lines = samples.windows(HALF * stride).step_by(stride);
    for (output, lines) in sums.chunks_exact_mut(stride).zip(lines) {
        let (a, b) = lines.split_at(2 * stride);
        let ((a, b), (c, d)) = (a.split_at(stride), b.split_at(stride));
        for ((((sum, a), b), c), d) in columns.iter_mut().zip(a).zip(b).zip(c).zip(d) {
            *sum = a + b + c + d;
        }
        for (output, sums) in output.iter_mut().zip(columns.windows(HALF)) {
            *output = sums[0] + sums[1] + sums[2] + sums[3];
        }
    }
}

#[inline(always)]
fn compare_with_vectors<S: Simd>(
    simd: S,
    square: &[[i16; SIZE]; SIZE],
    (lines, quarters): ([&[i16]; SIZE], [&[i16]; 4]),
    limit: i16,
    sums: &mut [[i16; PLACES]],
) {
    let simd = simd.eight();
    let limit = simd.shorts(limit);
    let mut own_quarters = [simd.shorts(0); 4];
    for (i, sum) in own_quarters.iter_mut().enumerate() {
        let lines = &square[i / 2 * HALF..][..HALF];
        let line = |line: &[i16; SIZE]| line[i % 2 * HALF..][..HALF].iter().sum::<i16>();
        *sum = simd.shorts(lines.iter().map(line).sum());
    }
    for (i, sums) in sums.iter_mut().enumerate() {
        // The differences between the sums are never larger than those between the samples. Most
        // often, they are enough to see that these are no good places.
        let mut sum = simd.shorts(0);
        for (own, others) in own_quarters.iter().zip(quarters) {
            let other = simd.load_shorts::<_, PLACES>(&others[i * PLACES..]);
            sum = sum + (other - *own).abs();
        }
        if limit.is_above(sum).is_zero() {
            sum.store::<_, PLACES>(sums);
            continue;
        }
        let mut sum = simd.shorts(0);
        for (count, line) in [0, 4, 2, 6, 1, 3, 5, 7].into_iter().enumerate() {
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
    /// The size of superblocks.
    superblock: usize,
    row: usize,
    column: usize,
    pairs: [[u8; 2 * SIZE]; SIZE / 2],
}

impl<'a> Square<'a> {
    fn new(plane: &'a SmallPlane, superblock: usize, row: usize, column: usize) -> Self {
        let samples = plane.tail(row as isize, column as isize);
        let pairs = std::array::from_fn(|i| line_pair(&samples[i * plane.stride..], plane.stride));
        Square { plane, superblock, row, column, pairs }
    }

    /// The end of the columns that the square can be copied from, if the first row there is `y`.
    fn end(&self, y: usize) -> usize {
        let place = (self.row / SUPERBLOCK, self.column / SUPERBLOCK);
        let per_row = self.plane.width.div_ceil(SUPERBLOCK);
        let source_row = (y + SIZE - 1) / SUPERBLOCK;
        let size = self.superblock / SUPERBLOCK;
        let end = end_of_known(place, source_row, per_row, size) * SUPERBLOCK;
        end.min(self.plane.width)
    }

    /// Finds the most similar place that is not far away. The samples there have to differ by less
    /// than the limit.
    fn look_around(&self, area: &SearchArea, limit: i16) -> Option<Offset> {
        if limit <= 0 {
            return None;
        }
        let lines = |i: usize| self.plane.tail((self.row + i) as isize, self.column as isize);
        let square = std::array::from_fn(|i| std::array::from_fn(|x| lines(i)[x].into()));
        let mut sums = vec![[0; PLACES]; (2 * area.reach + 1).div_ceil(PLACES)];
        let first = self.column.saturating_sub(area.reach);
        let mut best = None;
        // A copy is of no use if a line next to the square predicts it just as well.
        let mut lowest = self.difference_to_lines(&square).min(limit);
        for y in area.rows.clone() {
            if lowest == 0 {
                break;
            }
            let end = (self.end(y) + 1).saturating_sub(SIZE).min(self.column + area.reach + 1);
            let count = end.saturating_sub(first);
            let sums = &mut sums[..count.div_ceil(PLACES)];
            compare_places(&square, area.square(y, first), lowest, sums);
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

/// Finds a place with exactly the same samples, for one of `step` squares in each direction.
fn find_equal(plane: &SmallPlane, superblock: usize, step: usize, threads: &Threads) -> Places {
    let size = SIZE * step;
    let (rows, columns) = (plane.height.div_ceil(size), plane.width.div_ceil(size));
    let mut found = Grid::new(0..rows, 0..columns, None);
    if plane.width < SIZE || plane.height < SIZE {
        return found;
    }
    let rows = (0..=plane.height - SIZE).step_by(size);
    let columns = (0..=plane.width - SIZE).step_by(size);
    let mut lists = NeededLists::default();
    for (row, column) in rows.clone().flat_map(|row| columns.clone().map(move |c| (row, c))) {
        lists.add(hash(plane, row, column));
    }
    let bands = (0..plane.height.div_ceil(SUPERBLOCK)).collect();
    let candidates = threads.in_parallel(bands, |band| find_candidates(plane, band, &lists));
    let mut known = KnownSquares::new(plane);
    for (band, candidates) in candidates.iter().enumerate() {
        known.add(candidates);
        for row in rows.clone().filter(|row| row / SUPERBLOCK == band) {
            for column in columns.clone() {
                found[(row / size, column / size)] =
                    known.find(&Square::new(plane, superblock, row, column));
            }
        }
    }
    found
}

/// The base 2 logarithm of how many lists of places there are.
const LISTS_LOG2: u32 = 17;
/// So many places are compared with a square.
const MAX_PLACES: usize = 64;

/// The lists of places that someone will look at. All others stay empty.
struct NeededLists(Vec<u64>);

impl Default for NeededLists {
    fn default() -> Self {
        NeededLists(vec![0; (1 << LISTS_LOG2) / u64::BITS as usize])
    }
}

impl NeededLists {
    /// Adds the list for squares with a hash.
    fn add(&mut self, hash: i32) {
        let list = list_of(hash);
        self.0[list / u64::BITS as usize] |= 1 << (list % u64::BITS as usize);
    }

    #[inline(always)]
    fn has(&self, list: usize) -> bool {
        self.0[list / u64::BITS as usize] >> (list % u64::BITS as usize) & 1 == 1
    }
}

/// A square that others could be copied from.
struct Candidate {
    row: u16,
    column: u16,
    list: u32,
}

/// Looks for the squares that end in a row of superblocks and belong into one of the lists.
fn find_candidates(plane: &SmallPlane, band: usize, lists: &NeededLists) -> Vec<Candidate> {
    let first = (band * SUPERBLOCK).saturating_sub(SIZE - 1);
    let end = ((band + 1) * SUPERBLOCK).min(plane.height) - (SIZE - 1);
    let line = |row: usize| &plane.tail(row as isize, 0)[..plane.width];
    // Room for `move_down`, and the hashes of the squares in a row and in the one above
    let mut room = [(); 2].map(|_| vec![0; plane.width]);
    let [mut hashes, mut above] = [(); 2].map(|_| vec![0; plane.width - SIZE + 1]);
    let start = first.saturating_sub(1);
    let nothing = vec![0; plane.width];
    for row in start..start + SIZE {
        std::mem::swap(&mut hashes, &mut above);
        move_down(&above, [&nothing, line(row)], &mut room, &mut hashes);
    }
    if first == 0 {
        above.fill(0);
    }
    let mut candidates = Vec::new();
    for row in start..end {
        if row > start {
            std::mem::swap(&mut hashes, &mut above);
            move_down(&above, [line(row - 1), line(row + SIZE - 1)], &mut room, &mut hashes);
        }
        if row < first {
            continue;
        }
        for (x, &hash) in hashes.iter().enumerate() {
            let list = list_of(hash);
            // It is easy to predict straight lines from the samples next to them.
            if lists.has(list) && hash != above[x] && (x == 0 || hash != hashes[x - 1]) {
                candidates.push(Candidate { row: row as u16, column: x as u16, list: list as u32 });
            }
        }
    }
    candidates
}

/// Squares at different places of a plane, so that equal ones can be found quickly.
struct KnownSquares<'a> {
    plane: &'a SmallPlane,
    /// The number of places after the last one of each list was added, or zero.
    last: Vec<u32>,
    /// The row and column of each place, and what was in `last` before.
    places: Vec<([u16; 2], u32)>,
}

impl<'a> KnownSquares<'a> {
    fn new(plane: &'a SmallPlane) -> Self {
        KnownSquares { plane, last: vec![0; 1 << LISTS_LOG2], places: Vec::new() }
    }

    fn add(&mut self, candidates: &[Candidate]) {
        for &Candidate { row, column, list } in candidates {
            let last = &mut self.last[list as usize];
            self.places.push(([row, column], *last));
            *last = self.places.len() as u32;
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
        let mut best = None;
        let mut lowest = u32::MAX;
        let mut next = self.last[list_of(value)];
        for _ in 0..MAX_PLACES {
            let Some(index) = next.checked_sub(1) else { break };
            let (place, before) = self.places[index as usize];
            let [y, x] = place.map(usize::from);
            next = before;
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

/// The factors between the lines of a square and between the samples of a line, for `hash`.
const LINE_FACTOR: i32 = 0x9e37_79b1_u32 as i32;
const SAMPLE_FACTOR: i32 = 0x85eb_ca77_u32 as i32;

/// A number for the samples of a square. Different squares can have the same one, but this is rare.
fn hash(plane: &SmallPlane, row: usize, column: usize) -> i32 {
    let add = |sum: i32, factor: i32, value: i32| sum.wrapping_mul(factor).wrapping_add(value);
    let lines = (row..row + SIZE).map(|row| &plane.tail(row as isize, column as isize)[..SIZE]);
    let lines = lines.map(|line| line.iter().fold(0, |sum, &s| add(sum, SAMPLE_FACTOR, s.into())));
    lines.fold(0, |sum, line| add(sum, LINE_FACTOR, line))
}

/// The list that a square belongs to, by its hash. All samples have an influence on the upper bits
/// of the product, even the last ones.
fn list_of(hash: i32) -> usize {
    (hash.wrapping_mul(LINE_FACTOR) as u32 >> (u32::BITS - LISTS_LOG2)) as usize
}

dispatch! {
    /// Finds the hashes of all squares in a row from those in the row above. `changes` are the line
    /// that they do not have any more, and the one that is new.
    fn move_down(
        above: &[i32],
        changes: [&[u8]; 2],
        lines: &mut [Vec<i32>; 2],
        hashes: &mut [i32],
    ) = move_down_with_vectors;
}

/// The compiler turns these loops into vector instructions.
#[inline(always)]
fn move_down_with_vectors<S: Simd>(
    _: S,
    above: &[i32],
    [removed, added]: [&[u8]; 2],
    [first, second]: &mut [Vec<i32>; 2],
    hashes: &mut [i32],
) {
    const REMOVED: i32 = LINE_FACTOR.wrapping_pow(SIZE as u32);
    const TWO: i32 = SAMPLE_FACTOR.wrapping_pow(2);
    const FOUR: i32 = SAMPLE_FACTOR.wrapping_pow(4);
    for ((output, &added), &removed) in first.iter_mut().zip(added).zip(removed) {
        *output = i32::from(added).wrapping_sub(i32::from(removed).wrapping_mul(REMOVED));
    }
    // The sums for 2, 4 and 8 samples
    for ((output, &a), &b) in second.iter_mut().zip(&*first).zip(&first[1..]) {
        *output = a.wrapping_mul(SAMPLE_FACTOR).wrapping_add(b);
    }
    for ((output, &a), &b) in first.iter_mut().zip(&*second).zip(&second[2..]) {
        *output = a.wrapping_mul(TWO).wrapping_add(b);
    }
    for (((hash, &above), &a), &b) in hashes.iter_mut().zip(above).zip(&*first).zip(&first[4..]) {
        let change = a.wrapping_mul(FOUR).wrapping_add(b);
        *hash = above.wrapping_mul(LINE_FACTOR).wrapping_add(change);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::frame::Frame;
    use crate::header::{ChromaLayout, ColorInfo};
    use crate::simd::with_all_vectors;

    /// Makes an image without color, whose samples depend on their row and column.
    fn image(
        width: usize,
        height: usize,
        mut sample: impl FnMut(usize, usize) -> usize,
    ) -> Original {
        let samples: Vec<u16> =
            (0..width * height).map(|i| sample(i / width, i % width) as u16).collect();
        let (layout, color) = (ChromaLayout::Monochrome, ColorInfo::default());
        let frame = Frame::new(width, height, 8, layout, color, &[&samples]).unwrap();
        Original::new(&frame, &Threads::new(2))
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
        let repeats = Repeats::find(&original, 64, &Threads::new(2)).unwrap();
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
        assert!(find_equal(plane, 64, 1, &Threads::new(2)).data().iter().all(Option::is_none));
        let places = find_similar(plane, 64, RANGE, 1, |_| i16::MAX, &Threads::new(2));
        for (row, column) in (0..16).flat_map(|row| (1..48).map(move |column| (row, column))) {
            let expected = (row >= 8).then_some((-64, -5));
            assert_eq!(places[(row, column)], expected, "{row}, {column}");
        }
    }

    /// Sums below the limit are exact, and all others are not below it.
    #[test]
    fn places_are_compared() {
        fn check<S: Simd>(
            simd: S,
            square: &[[i16; SIZE]; SIZE],
            places: ([&[i16]; SIZE], [&[i16]; 4]),
            limit: i16,
        ) {
            let mut sums = [[0; PLACES]; 3];
            compare_with_vectors(simd, square, places, limit, &mut sums);
            for (x, &sum) in sums.as_flattened().iter().enumerate() {
                let lines = square.iter().zip(places.0).map(|(own, other)| {
                    let pairs = own.iter().zip(&other[x..]);
                    pairs.map(|(own, other)| (own - other).abs()).sum::<i16>()
                });
                let expected = lines.sum::<i16>();
                assert_eq!(sum < limit, expected < limit);
                assert!(sum == expected || sum >= limit, "{sum}, not {expected}");
            }
        }
        let noise = noise(100 * 128);
        // Some parts of the image have less contrast.
        let original =
            image(100, 128, |row, column| 20 + noise[row * 100 + column] / (1 + column / 20));
        let plane = &original.luma.planes[0];
        let area = SearchArea::new(plane, 64, RANGE, 120, AreaRoom::default()).unwrap();
        for (row, column) in [(0, 0), (0, 30), (17, 5), (56, 44)] {
            let line = |i: usize| plane.tail((64 + i) as isize, column as isize);
            let square = std::array::from_fn(|i| std::array::from_fn(|x| line(i)[x].into()));
            for limit in [1, 900, 2000, 3500, i16::MAX] {
                with_all_vectors!(check(&square, area.square(row, column), limit));
            }
        }
    }

    /// Squares that end in a row of superblocks are candidates, except for those that only continue
    /// a line.
    #[test]
    fn candidates_are_complete() {
        for (width, height) in [(8, 8), (9, 20), (31, 64), (100, 135)] {
            let noise = noise(width * height);
            let original = image(width, height, |row, column| match column / 20 {
                0 | 4 => noise[row * width + column],
                1 => 100 + column,
                2 => 100 + row,
                _ => 100 + (row + column) % 4,
            });
            let plane = &original.luma.planes[0];
            let hash = |(row, column): (usize, usize)| hash(plane, row, column);
            let all: Vec<(usize, usize)> = (0..=height - SIZE)
                .flat_map(|row| (0..=width - SIZE).map(move |column| (row, column)))
                .collect();
            let mut lists = NeededLists::default();
            all.iter().step_by(3).for_each(|&place| lists.add(hash(place)));
            let is_candidate = |&&(row, column): &&(usize, usize)| {
                let own = hash((row, column));
                lists.has(list_of(own))
                    && (row == 0 || own != hash((row - 1, column)))
                    && (column == 0 || own != hash((row, column - 1)))
            };
            let expected: Vec<(usize, usize)> = all.iter().filter(is_candidate).copied().collect();
            let mut found = Vec::new();
            for band in 0..height.div_ceil(SUPERBLOCK) {
                for candidate in find_candidates(plane, band, &lists) {
                    let place = (candidate.row.into(), candidate.column.into());
                    assert_eq!((place.0 + SIZE - 1) / SUPERBLOCK, band);
                    assert_eq!(candidate.list as usize, list_of(hash(place)));
                    found.push(place);
                }
            }
            assert!(found == expected && !found.is_empty(), "{width}x{height}");
            assert!(width < 40 || found.len() < all.len() / 2, "there are lines");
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
        let places = find_equal(&original.luma.planes[0], 64, 1, &Threads::new(2));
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
            assert!(Repeats::find(original, 64, &Threads::new(2)).is_none(), "image {i}");
        }
    }
}
