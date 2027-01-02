//! Finds parts of an image that look like others above, such as letters or patterns of dots.

use super::cells::Cells;
use super::copies::end_of_known;
use super::estimate::estimate;
use super::frame::Original;
use super::motion::Offset;
use super::pyramid::{difference, Samples, SmallPlane};
use crate::block::mode;
use crate::grid::Grid;
use crate::pool::lock;
use crate::predict::intra::{IntraMode, IntraPredictor};
use crate::simd::{dispatch, first, Rows, Shorts, Simd};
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
                let Some(offset) = place((row, column)) else { return 0.0 };
                let cost = usual_cost(original, (row, column));
                saved_by_copy(original, (row, column), offset, cost) / cost.max(1.0)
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
        let Some(offset) = equal[(row, column)].or(similar[(row, column)]) else { continue };
        let cost = costs[(row, column)];
        let saved = saved_by_copy(original, (row * step, column * step), offset, cost);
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
    (down, right): Offset,
    usual_cost: f32,
) -> f32 {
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
    let used: Mutex<Vec<Vec<i16>>> = Mutex::default();
    // All squares in a row of superblocks have the same area.
    let found = threads.in_parts(0..rows, (superblock / size).max(1), |rows| {
        let room = lock(&used).pop().unwrap_or_default();
        let Some(area) = SearchArea::new(plane, superblock, range, rows.start * size, room) else {
            return vec![None; rows.len() * columns];
        };
        let mut places = Vec::with_capacity(rows.len() * columns);
        for (row, column) in rows.flat_map(|row| (0..columns).map(move |column| (row, column))) {
            let square = Square { plane, superblock, row: row * size, column: column * size };
            let left = if column > 0 { places[places.len() - 1] } else { None };
            let above = places.len().checked_sub(columns).and_then(|i| places[i]);
            places.push(square.look_around(&area, limit((row, column)), [left, above]));
        }
        lock(&used).push(area.quarters);
        places
    });
    Grid::from_data(0..rows, 0..columns, found.concat())
}

/// The places that can be similar to the squares in a row of superblocks.
struct SearchArea<'a> {
    plane: &'a SmallPlane,
    /// The first rows of the squares to compare.
    rows: RangeInclusive<usize>,
    /// How far away the squares can be to each side.
    reach: usize,
    /// The sums of the samples in each quarter of a square that starts at a place. There are only
    /// those that the rows need.
    quarters: Vec<i16>,
    stride: usize,
}

/// The length of a quarter of a square.
const HALF: usize = SIZE / 2;
/// Not more places than this are compared at once.
const MAX_PLACES_AT_ONCE: usize = 32;

impl<'a> SearchArea<'a> {
    /// Everything that is not too far above the row of superblocks with a certain row of samples,
    /// if there is anything. `quarters` can have any size and content.
    fn new(
        plane: &'a SmallPlane,
        superblock: usize,
        (up, reach): Range,
        row: usize,
        mut quarters: Vec<i16>,
    ) -> Option<Self> {
        let last = (row / superblock * superblock).checked_sub(SIZE)?;
        let rows = last.saturating_sub(up)..=last;
        // Places behind the last one are never used, but they are compared too.
        let stride = plane.width + HALF + MAX_PLACES_AT_ONCE;
        quarters.resize((rows.clone().count() + HALF) * stride, 0);
        let mut columns = vec![0; plane.width];
        for (y, sums) in (*rows.start()..).zip(quarters.chunks_exact_mut(stride)) {
            let line = |i: usize| &plane.tail((y + i) as isize, 0)[..plane.width];
            add_up_quarters(std::array::from_fn(line), &mut columns, sums);
        }
        Some(SearchArea { plane, rows, reach, quarters, stride })
    }
}

dispatch! {
    /// Adds up the 4x4 samples that start at each place of a row. It has room for the sums of the
    /// columns.
    fn add_up_quarters(
        lines: [&[u8]; HALF],
        columns: &mut [i16],
        sums: &mut [i16],
    ) = add_up_with_vectors;

    /// Finds the place in some rows and columns of an area that is the most similar to a square.
    /// The sum of the absolute differences has to be below the limit. If several places are equally
    /// good, this gives the first one. The sum comes last.
    fn find_most_similar(
        square: Samples,
        area: &SearchArea,
        places: [std::ops::Range<usize>; 2],
        limit: i16,
    ) -> Option<(usize, usize, i16)> = find_with_vectors;
}

/// The compiler turns these loops into vector instructions.
#[inline(always)]
fn add_up_with_vectors<S: Simd>(
    _: S,
    [a, b, c, d]: [&[u8]; HALF],
    columns: &mut [i16],
    sums: &mut [i16],
) {
    for ((((sum, &a), &b), &c), &d) in columns.iter_mut().zip(a).zip(b).zip(c).zip(d) {
        *sum = i16::from(a) + i16::from(b) + i16::from(c) + i16::from(d);
    }
    for (output, sums) in sums.iter_mut().zip(columns.windows(HALF)) {
        *output = sums[0] + sums[1] + sums[2] + sums[3];
    }
}

#[inline(always)]
fn find_with_vectors<S: Simd>(
    simd: S,
    square: Samples,
    area: &SearchArea,
    [rows, columns]: [std::ops::Range<usize>; 2],
    mut limit: i16,
) -> Option<(usize, usize, i16)> {
    /// A price that makes sure that a place is not used.
    const NEVER: u16 = i16::MAX as u16;
    let count = 2 * S::LANES;
    let square = Rows::<_, SIZE>::new(square, SIZE);
    let block = simd.load_block(square);
    let mut own = [simd.shorts(0); 4];
    for (i, quarter) in own.iter_mut().enumerate() {
        let mut sum = 0;
        for y in 0..HALF {
            for x in 0..HALF {
                sum += i16::from(square.row(i / 2 * HALF + y)[i % 2 * HALF + x]);
            }
        }
        *quarter = simd.shorts(sum);
    }
    let mut limits = simd.shorts(limit);
    let mut best = None;
    for y in rows {
        let quarters = &area.quarters[(y - area.rows.start()) * area.stride..];
        let (above, below) = (&quarters[..area.stride], &quarters[HALF * area.stride..]);
        for first in columns.clone().step_by(count) {
            // The differences between the sums are never larger than those between the samples. Most
            // often, they are enough to see that these are no good places.
            let sum = simd.load_line(&above[first..]).distance(own[0])
                + simd.load_line(&above[first + HALF..]).distance(own[1])
                + simd.load_line(&below[first..]).distance(own[2])
                + simd.load_line(&below[first + HALF..]).distance(own[3]);
            let is_good = limits.is_above(sum);
            if is_good.is_zero() {
                continue;
            }
            let mut are_good = [0i16; MAX_PLACES_AT_ONCE];
            is_good.store_line(&mut are_good);
            for (i, are_good) in are_good[..count].chunks_exact(8).enumerate() {
                let x = first + 8 * i;
                let mut is_any_good = 0;
                let mut prices = [0; 8];
                for (i, (is_good, price)) in are_good.iter().zip(&mut prices).enumerate() {
                    is_any_good |= is_good;
                    if x + i >= columns.end {
                        *price = NEVER;
                    }
                }
                if is_any_good == 0 {
                    continue;
                }
                let others = (area.plane.tail(y as isize, x as isize), area.plane.stride);
                let (sum, i) = simd.find_closest(block, Rows::new(others, SIZE), &prices);
                if sum < limit as u16 {
                    limit = sum as i16;
                    limits = simd.shorts(limit);
                    best = Some((y, x + i, limit));
                }
            }
            if limit == 0 {
                return best;
            }
        }
    }
    best
}

/// A square of 8x8 samples in an image.
struct Square<'a> {
    plane: &'a SmallPlane,
    /// The size of superblocks.
    superblock: usize,
    row: usize,
    column: usize,
}

impl Square<'_> {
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
    /// than the limit. This is faster if some of the guesses are good, but the result is the same.
    fn look_around(
        &self,
        area: &SearchArea,
        limit: i16,
        guesses: [Option<Offset>; 2],
    ) -> Option<Offset> {
        if limit <= 0 {
            return None;
        }
        // A copy is of no use if a line next to the square predicts it just as well.
        let mut lowest = self.difference_to_lines().min(limit);
        if lowest == 0 {
            return None;
        }
        let own = self.samples(self.row, self.column);
        let first = self.column.saturating_sub(area.reach);
        let end =
            |y: usize| (self.end(y) + 1).saturating_sub(SIZE).min(self.column + area.reach + 1);
        for (down, right) in guesses.into_iter().flatten() {
            let y = self.row.wrapping_add_signed(down as isize);
            let x = self.column.wrapping_add_signed(right as isize);
            if area.rows.contains(&y) && (first..end(y)).contains(&x) {
                let sum = difference(own, self.samples(y, x), (SIZE, SIZE));
                // Others can be just as good, and the first one of them counts.
                lowest = lowest.min(sum as i16 + 1);
            }
        }
        let mut best = None;
        let mut y = *area.rows.start();
        while y <= *area.rows.end() && lowest > 0 {
            // The columns are the same for all squares that end in the same row of superblocks.
            let next = ((y + SIZE - 1) / SUPERBLOCK + 1) * SUPERBLOCK - (SIZE - 1);
            let places = [y..next.min(area.rows.end() + 1), first..end(y)];
            if let Some((y, x, sum)) = find_most_similar(own, area, places, lowest) {
                (lowest, best) = (sum, Some(self.offset(y, x)));
            }
            y = next;
        }
        best
    }

    /// The sum of the absolute differences between the samples and the line above the square, or the
    /// one to its left if this is lower.
    fn difference_to_lines(&self) -> i16 {
        let (row, column) = (self.row as isize, self.column as isize);
        let above = self.plane.tail(row - 1, column);
        let mut sums = [0; 2];
        for y in row..row + SIZE as isize {
            let (left, line) = self.plane.tail(y, column - 1)[..1 + SIZE].split_at(1);
            for (&sample, &above) in line.iter().zip(above) {
                sums[0] += sample.abs_diff(above) as i16;
                sums[1] += sample.abs_diff(left[0]) as i16;
            }
        }
        sums[0].min(sums[1])
    }

    /// The way to another place.
    fn offset(&self, y: usize, x: usize) -> Offset {
        (y as i32 - self.row as i32, x as i32 - self.column as i32)
    }

    /// The samples of the plane from a position on.
    fn samples(&self, y: usize, x: usize) -> Samples<'_> {
        (self.plane.tail(y as isize, x as isize), self.plane.stride)
    }

    /// Whether another square has the same samples.
    fn is_equal(&self, y: usize, x: usize) -> bool {
        let line = |y: usize, x: usize| first::<_, SIZE>(self.plane.tail(y as isize, x as isize));
        (0..SIZE).all(|i| line(self.row + i, self.column) == line(y + i, x))
    }
}

/// So many rows of superblocks are searched for candidates at once. More would need more memory.
const BANDS: usize = 16;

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
    let places = rows.clone().flat_map(|row| columns.clone().map(move |column| (row, column)));
    let hashes: Vec<i32> = places.map(|(row, column)| hash(plane, row, column)).collect();
    let mut known = KnownSquares::new(plane, &hashes);
    let count = plane.height.div_ceil(SUPERBLOCK);
    for bands in (0..count).step_by(BANDS).map(|start| start..(start + BANDS).min(count)) {
        let find = |band: usize| find_candidates(plane, band, &known.needed);
        let candidates = threads.in_parallel(bands.clone().collect(), find);
        for (band, candidates) in bands.zip(&candidates) {
            known.add(candidates);
            for row in rows.clone().filter(|row| row / SUPERBLOCK == band) {
                for column in columns.clone() {
                    found[(row / size, column / size)] =
                        known.find(&Square { plane, superblock, row, column });
                }
            }
        }
    }
    found
}

/// The base 2 logarithm of how many lists of places there are.
const LISTS_LOG2: u32 = 17;
/// Only so many of the last squares in a list are compared with another one.
const MAX_PLACES: u32 = 64;

/// The lists of squares that someone will look at. All others stay empty.
struct NeededLists {
    /// A bit for each list.
    bits: Vec<u64>,
    /// How many needed lists come before those of each number in `bits`.
    before: Vec<u32>,
    count: usize,
}

impl NeededLists {
    /// The lists for squares with certain hashes.
    fn new(hashes: &[i32]) -> Self {
        let mut bits = vec![0u64; (1 << LISTS_LOG2) / u64::BITS as usize];
        for &hash in hashes {
            let (list, _) = list_of(hash);
            bits[list / u64::BITS as usize] |= 1 << (list % u64::BITS as usize);
        }
        let mut before = Vec::with_capacity(bits.len());
        let mut count = 0;
        for bits in &bits {
            before.push(count);
            count += bits.count_ones();
        }
        NeededLists { bits, before, count: count as usize }
    }

    #[inline(always)]
    fn has(&self, list: usize) -> bool {
        self.bits[list / u64::BITS as usize] >> (list % u64::BITS as usize) & 1 == 1
    }

    /// The number of needed lists before this one.
    #[inline(always)]
    fn place(&self, list: usize) -> usize {
        let bits = self.bits[list / u64::BITS as usize] & ((1 << (list % u64::BITS as usize)) - 1);
        (self.before[list / u64::BITS as usize] + bits.count_ones()) as usize
    }
}

/// A square that others could be copied from.
struct Candidate {
    row: u16,
    column: u16,
    hash: i32,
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
            let (list, _) = list_of(hash);
            // It is easy to predict straight lines from the samples next to them.
            if lists.has(list) && hash != above[x] && (x == 0 || hash != hashes[x - 1]) {
                candidates.push(Candidate { row: row as u16, column: x as u16, hash });
            }
        }
    }
    candidates
}

/// Squares at different places of a plane, so that equal ones can be found quickly.
struct KnownSquares<'a> {
    plane: &'a SmallPlane,
    needed: NeededLists,
    lists: Vec<List>,
    squares: Vec<KnownSquare>,
}

/// What is known about the squares in one of the needed lists.
#[derive(Clone, Default)]
struct List {
    /// The kinds of squares that someone will look for, with a bit for each kind. All others are
    /// only counted. In large images these are nearly all, and it would take long to look at them.
    kinds: u64,
    count: u32,
    /// The number of `squares` after the last one was added, or zero.
    last: u32,
}

struct KnownSquare {
    row: u16,
    column: u16,
    hash: i32,
    /// The `count` of its list after this one was added.
    count: u32,
    /// The `last` of its list before.
    before: u32,
}

impl<'a> KnownSquares<'a> {
    /// Gets ready to find squares with certain hashes.
    fn new(plane: &'a SmallPlane, hashes: &[i32]) -> Self {
        let needed = NeededLists::new(hashes);
        let mut lists = vec![List::default(); needed.count];
        for (list, kind) in hashes.iter().map(|&hash| list_of(hash)) {
            lists[needed.place(list)].kinds |= 1 << kind;
        }
        KnownSquares { plane, needed, lists, squares: Vec::new() }
    }

    fn add(&mut self, candidates: &[Candidate]) {
        for &Candidate { row, column, hash } in candidates {
            let (list, kind) = list_of(hash);
            let list = &mut self.lists[self.needed.place(list)];
            list.count += 1;
            if list.kinds >> kind & 1 == 1 {
                let (count, before) = (list.count, list.last);
                self.squares.push(KnownSquare { row, column, hash, count, before });
                list.last = self.squares.len() as u32;
            }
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
        let list = &self.lists[self.needed.place(list_of(value).0)];
        let mut best = None;
        let mut lowest = u32::MAX;
        let mut next = list.last;
        while let Some(index) = next.checked_sub(1) {
            let known = &self.squares[index as usize];
            if list.count - known.count >= MAX_PLACES || lowest == 0 {
                break;
            }
            next = known.before;
            let (y, x) = (usize::from(known.row), usize::from(known.column));
            let is_near = row.abs_diff(y).max(column.abs_diff(x)) < MAX_OFFSET;
            let is_usable = known.hash == value && is_near && x + SIZE <= square.end(y);
            if !is_usable || !square.is_equal(y, x) {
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

/// The list that a square belongs to, by its hash, and one of 64 kinds of squares in this list. All
/// samples have an influence on the upper bits of the product, even the last ones.
#[inline(always)]
fn list_of(hash: i32) -> (usize, u32) {
    let product = hash.wrapping_mul(LINE_FACTOR) as u32;
    let list = product >> (u32::BITS - LISTS_LOG2);
    (list as usize, product >> (u32::BITS - LISTS_LOG2 - 6) & 63)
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

    /// Dots that get larger to the right, a bit different each time.
    fn dots(width: usize, height: usize) -> Original {
        let noise = noise(width * height);
        image(width, height, |row, column| {
            let (y, x) = ((row as f32 * 0.9).sin(), (column as f32 * 0.9).sin());
            let is_dot = y * x + column as f32 / width as f32 > 0.5;
            usize::from(is_dot) * 200 + noise[row * width + column] / 50
        })
    }

    /// This gives the first one of the best places, and only if it is below the limit.
    #[test]
    fn best_place_is_found() {
        fn check<S: Simd>(
            simd: S,
            square: Samples,
            area: &SearchArea,
            places: &[std::ops::Range<usize>; 2],
            limit: i16,
        ) {
            let [rows, columns] = places.clone();
            let all = rows.flat_map(|y| columns.clone().map(move |x| (y, x))).map(|(y, x)| {
                let other = (area.plane.tail(y as isize, x as isize), area.plane.stride);
                (y, x, difference(square, other, (SIZE, SIZE)) as i16)
            });
            let expected = all.filter(|place| place.2 < limit).min_by_key(|place| place.2);
            assert_eq!(find_with_vectors(simd, square, area, places.clone(), limit), expected);
        }
        let noise = noise(100 * 128);
        let images = [
            // Some parts have less contrast.
            image(100, 128, |row, column| 20 + noise[row * 100 + column] / (1 + column / 20)),
            // Many places are equally good.
            image(100, 128, |row, column| (row * 3 + column * 5) % 7 * 30),
            dots(100, 128),
        ];
        for original in &images {
            let plane = &original.luma.planes[0];
            let area = SearchArea::new(plane, 64, RANGE, 120, vec![7; 50]).unwrap();
            for (row, column) in [(64, 0), (64, 30), (81, 5), (120, 92)] {
                let square = (plane.tail(row, column), plane.stride);
                for places in [[0..57, 0..93], [0..57, 3..40], [5..20, 60..93], [9..9, 0..5]] {
                    for limit in [1, 500, 2000, 3500, i16::MAX] {
                        with_all_vectors!(check(square, &area, &places, limit));
                    }
                }
            }
        }
    }

    #[test]
    fn guesses_do_not_change_the_result() {
        let original = dots(300, 192);
        let plane = &original.luma.planes[0];
        let area = SearchArea::new(plane, 64, RANGE, 128, Vec::new()).unwrap();
        let mut random = Random::new(3);
        for (row, column) in
            (128..192).step_by(8).flat_map(|y| (0..300).step_by(8).map(move |x| (y, x)))
        {
            let square = Square { plane, superblock: 64, row, column };
            let expected = square.look_around(&area, i16::MAX, [None; 2]);
            assert!(expected.is_some() || column > 290, "{row}, {column}");
            // Many of these are too far away, or not even in the image.
            let mut guess = || Some((-(random.below(200) as i32), random.below(400) as i32 - 200));
            for guesses in [[expected, None], [guess(), expected], [guess(), guess()]] {
                assert_eq!(square.look_around(&area, i16::MAX, guesses), expected, "{guesses:?}");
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
            let hashes: Vec<i32> = all.iter().step_by(3).map(|&place| hash(place)).collect();
            let lists = NeededLists::new(&hashes);
            let is_candidate = |&&(row, column): &&(usize, usize)| {
                let own = hash((row, column));
                lists.has(list_of(own).0)
                    && (row == 0 || own != hash((row - 1, column)))
                    && (column == 0 || own != hash((row, column - 1)))
            };
            let expected: Vec<(usize, usize)> = all.iter().filter(is_candidate).copied().collect();
            let mut found = Vec::new();
            for band in 0..height.div_ceil(SUPERBLOCK) {
                for candidate in find_candidates(plane, band, &lists) {
                    let place = (candidate.row.into(), candidate.column.into());
                    assert_eq!((place.0 + SIZE - 1) / SUPERBLOCK, band);
                    assert_eq!(candidate.hash, hash(place));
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

    /// Compares with a search that looks at each place, one after the other.
    #[test]
    fn equal_places_are_found() {
        let (width, height) = (200, 300);
        let noise = noise(width * height);
        // There are only a few different squares, so each of them is there many times.
        let original = image(width, height, |row, column| {
            let kind = noise[row / 11 * width + column / 9] % 3;
            noise[(kind * 11 + row % 11) * 9 + column % 9] / 40
        });
        let plane = &original.luma.planes[0];
        let hash = |(row, column): (usize, usize)| hash(plane, row, column);
        let is_line = |(row, column): (usize, usize)| {
            row > 0 && hash((row, column)) == hash((row - 1, column))
                || column > 0 && hash((row, column)) == hash((row, column - 1))
        };
        let all = |end: usize| {
            (0..end - SIZE + 1).flat_map(|row| (0..width - SIZE + 1).map(move |c| (row, c)))
        };
        let candidates: Vec<_> = all(height).filter(|&place| !is_line(place)).collect();
        let found = find_equal(plane, 64, 1, &Threads::new(2));
        let mut count = 0;
        for (row, column) in found.rows().flat_map(|row| found.columns().map(move |c| (row, c))) {
            let place = (row * SIZE, column * SIZE);
            if place.0 + SIZE > height || is_line(place) {
                assert_eq!(found[(row, column)], None);
                continue;
            }
            let square = Square { plane, superblock: 64, row: place.0, column: place.1 };
            let end = (place.0 / 64 + 1) * 64;
            let list = candidates.iter().rev().filter(|other| {
                other.0 + SIZE <= end && list_of(hash(**other)) == list_of(hash(place))
            });
            let surroundings =
                |(y, x): (usize, usize)| (plane.tail(y as isize - 4, x as isize - 4), plane.stride);
            let usable =
                list.take(64).filter(|&&(y, x)| x + SIZE <= square.end(y) && square.is_equal(y, x));
            let best = usable.min_by_key(|&&other| {
                difference(surroundings(place), surroundings(other), (16, 16))
            });
            count += usize::from(best.is_some());
            assert_eq!(found[(row, column)], best.map(|&(y, x)| square.offset(y, x)), "{place:?}");
        }
        assert!(count > 200, "{count}");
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
