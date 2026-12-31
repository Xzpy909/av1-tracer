//! A rough idea of how things move from one frame to another. It is found in small copies of the
//! frames, so that long distances are no problem.

use super::pyramid::{
    difference_of_any_width, differences_of_any_width, Pyramid, Samples, SmallPlane,
};
use crate::block::Mv;
use crate::grid::Grid;
use crate::simd::{dispatch, Rows, Simd};

/// How far something moves down and to the right, in whole samples.
pub(super) type Offset = (i32, i32);

/// The motion of each 16x16 luma samples.
pub(super) type Guesses = Grid<Offset>;

/// Blocks with so many samples on each side are compared, in copies of all sizes.
const SIZE: usize = 8;

/// How far the first search goes in each direction, in samples of the copy that is 8 times smaller:
/// first not very far, and then further if this has not found a good place.
const RANGES: [i32; 2] = [4, 16];

/// A good place costs at most this much.
const GOOD_COST: u16 = 256;

/// How far the search goes for the blocks that are still missing then, in samples of the smallest
/// copy. If the camera moves fast, things cross half of the frame in a few frames.
const FAR_RANGE: i32 = 32;

/// So far away, there is often something that looks a bit more similar by chance. A place there has
/// to cost so many times less than the best one nearby, and than a block with only one color.
const FAR_ADVANTAGES: [f32; 2] = [1.5, 2.0];

/// Finds out where the parts of a frame are in another one.
pub(super) fn guess_motion(current: &Pyramid, reference: &Pyramid) -> Guesses {
    let [_, half, quarter, eighth, sixteenth] =
        std::array::from_fn(|i| [&current.planes[i], &reference.planes[i]]);
    let (mut guesses, missing) = look_nearby(eighth[0], eighth[1], true);
    if !missing.is_empty() {
        look_far(eighth, sixteenth, &missing, &mut guesses);
    }
    enlarge(guesses, [quarter, half])
}

/// The same, but this only looks nearby, and also tells whether all parts have been found there. If
/// another scene has started, there would be something similar further away for many of them.
pub(super) fn guess_near_motion(current: &Pyramid, reference: &Pyramid) -> (Guesses, bool) {
    let [_, half, quarter, eighth, _] =
        std::array::from_fn(|i| [&current.planes[i], &reference.planes[i]]);
    let (guesses, missing) = look_nearby(eighth[0], eighth[1], false);
    (enlarge(guesses, [quarter, half]), missing.is_empty())
}

/// Turns the motion in the copy that is 8 times smaller into that of the frame. `copies` are the
/// larger ones of both frames.
fn enlarge(mut guesses: Guesses, copies: [[&SmallPlane; 2]; 2]) -> Guesses {
    // The largest copy is as large as the frame, and too large for this.
    for [current, reference] in copies {
        guesses = compare_copies(current, reference, &guesses);
    }
    for (y, x) in guesses.data_mut() {
        (*y, *x) = (2 * *y, 2 * *x);
    }
    guesses
}

/// A block that has not been found nearby.
struct Missing {
    row: usize,
    column: usize,
    /// What the best place nearby costs.
    cost: f32,
    /// What a place with only one color would cost.
    contrast: f32,
}

dispatch! {
    /// Finds the motion in a small copy, as far as things have not moved far. Also lists the blocks
    /// that are not there. If this is `careful`, the first place that looks a bit similar is not
    /// enough.
    fn look_nearby(
        current: &SmallPlane,
        reference: &SmallPlane,
        careful: bool,
    ) -> (Guesses, Vec<Missing>) = look_nearby_with;

    /// Looks further away for the blocks that are missing. This starts in the smaller ones of the
    /// `copies` of both frames.
    fn look_far(
        planes: [&SmallPlane; 2],
        copies: [&SmallPlane; 2],
        missing: &[Missing],
        found: &mut Guesses,
    ) = look_far_with;

    /// Finds the motion in a copy, starting with what is known from the one with half of the size.
    fn compare_copies(
        current: &SmallPlane,
        reference: &SmallPlane,
        smaller: &Guesses,
    ) -> Guesses = compare_copies_with;
}

/// Motion for all blocks of a plane.
fn no_motion(plane: &SmallPlane) -> Guesses {
    Grid::new(0..plane.height.div_ceil(SIZE), 0..plane.width.div_ceil(SIZE), (0, 0))
}

#[inline(always)]
fn look_nearby_with(
    simd: impl Simd,
    current: &SmallPlane,
    reference: &SmallPlane,
    careful: bool,
) -> (Guesses, Vec<Missing>) {
    let (mut found, mut missing) = (no_motion(current), Vec::new());
    for row in found.rows() {
        for column in found.columns() {
            let contrast = contrast(current, row, column);
            let good = good_cost(contrast);
            let enough = if careful { good } else { GOOD_COST };
            let mut block = Block::new(simd, current, reference, row, column);
            for range in RANGES {
                block.look_around(simd, [(-range, range); 2]);
                if block.cost <= enough {
                    break;
                }
            }
            if block.cost > good {
                missing.push(Missing { row, column, cost: f32::from(block.cost), contrast });
            }
            found[(row, column)] = block.offset;
        }
    }
    (found, missing)
}

#[inline(always)]
fn look_far_with(
    simd: impl Simd,
    [current, reference]: [&SmallPlane; 2],
    [small, small_reference]: [&SmallPlane; 2],
    missing: &[Missing],
    found: &mut Guesses,
) {
    let mut smaller = no_motion(small);
    // Only those blocks of the smaller copy that are needed are looked for.
    let mut is_known = Grid::new(smaller.rows(), smaller.columns(), false);
    for &Missing { row, column, cost, contrast } in missing {
        for place in blocks_around(row, column, &smaller) {
            if !std::mem::replace(&mut is_known[place], true) {
                let mut block = Block::new(simd, small, small_reference, place.0, place.1);
                let ranges = [far_range(place.0, small.height), far_range(place.1, small.width)];
                block.look_around(simd, ranges);
                smaller[place] = block.offset;
            }
        }
        let mut block = Block::new(simd, current, reference, row, column);
        block.start_with(simd, &smaller, found);
        let is_better = |(other, factor)| f32::from(block.cost) * factor <= other;
        if [cost, contrast].into_iter().zip(FAR_ADVANTAGES).all(is_better) {
            found[(row, column)] = block.offset;
        }
    }
}

/// How far to look for a block of the smallest copy in one direction. At least half of it has to be
/// inside of the frame, which has this `length`.
fn far_range(place: usize, length: usize) -> (i32, i32) {
    let (place, half) = ((place * SIZE) as i32, SIZE as i32 / 2);
    ((-FAR_RANGE).max(-place - half), FAR_RANGE.min(length as i32 - place - half))
}

/// What a good place for a block with this contrast costs at most. In dark areas, all places are
/// similar, so even a wrong one does not cost much.
fn good_cost(contrast: f32) -> u16 {
    GOOD_COST.min(32 + (contrast / 4.0) as u16)
}

/// How much the samples of a block differ from their average.
#[inline(always)]
fn contrast(plane: &SmallPlane, row: usize, column: usize) -> f32 {
    let samples = plane.tail((row * SIZE) as isize, (column * SIZE) as isize);
    let samples = samples.chunks(plane.stride).take(SIZE).flat_map(|row| &row[..SIZE]);
    let sum: u32 = samples.clone().map(|&sample| u32::from(sample)).sum();
    let average = (sum + (SIZE * SIZE / 2) as u32) / (SIZE * SIZE) as u32;
    samples.map(|&sample| u32::from(sample).abs_diff(average)).sum::<u32>() as f32
}

/// The block in the copy with half of the size that has the samples of a block, and those that are
/// next to it on the same sides.
#[inline(always)]
fn blocks_around(row: usize, column: usize, smaller: &Guesses) -> [(usize, usize); 4] {
    let both = |i: usize, end: usize| {
        [i / 2, if i % 2 > 0 { (i / 2 + 1).min(end - 1) } else { (i / 2).saturating_sub(1) }]
    };
    let [rows, columns] = [both(row, smaller.rows().end), both(column, smaller.columns().end)];
    std::array::from_fn(|i| (rows[i / 2], columns[i % 2]))
}

#[inline(always)]
fn compare_copies_with(
    simd: impl Simd,
    current: &SmallPlane,
    reference: &SmallPlane,
    smaller: &Guesses,
) -> Guesses {
    let mut found = no_motion(current);
    for row in found.rows() {
        for column in found.columns() {
            let mut block = Block::new(simd, current, reference, row, column);
            block.start_with(simd, smaller, &found);
            found[(row, column)] = block.offset;
        }
    }
    found
}

/// The largest number of steps with whole samples.
const MAX_STEPS: usize = 24;

/// A block in a frame, and another frame where it could be.
pub(super) struct MovedBlock<'a> {
    /// The position and the size of the block in samples.
    pub place: (isize, isize),
    pub size: (usize, usize),
    pub current: &'a SmallPlane,
    pub reference: &'a SmallPlane,
    /// New vectors are written as differences from this one.
    pub predicted: Mv,
    /// The cost of a difference between samples, and of a bit.
    pub prices: (f32, f32),
}

/// The best place of a block in another frame, by whole samples.
#[derive(Clone, Copy)]
pub(super) struct FoundPlace {
    pub offset: Offset,
    pub cost: f32,
    /// What it costs if the block does not move.
    pub cost_at_rest: f32,
    /// The costs of the places around it: above and below, and to the left and to the right.
    pub around: [[f32; 2]; 2],
}

/// How many different places a search can start with. Many of them are often the same.
const MOST_STARTS: usize = 12;

dispatch! {
    /// Finds the best place of a block. The search starts at the best one of some places, and where
    /// the block itself is. Then it goes step by step to better ones nearby.
    pub(super) fn find_place(block: &MovedBlock, starts: &[Offset]) -> FoundPlace = find_place_with;
}

#[inline(always)]
fn find_place_with(simd: impl Simd, block: &MovedBlock, starts: &[Offset]) -> FoundPlace {
    // The first place is where the block itself is. No vector is longer than 16 bits, so a place is
    // a single number. The compiler turns the comparisons into vector instructions, because they
    // always look at all places.
    let (mut places, mut count) = ([0; MOST_STARTS], 1);
    for start in starts {
        let start = start.0 << 16 | start.1 & 0xffff;
        let mut is_known = count == MOST_STARTS;
        for place in places {
            is_known |= place == start;
        }
        if !is_known {
            places[count] = start;
            count += 1;
        }
    }
    let mut steps = Steps { simd, block, offset: (0, 0), cost: f32::INFINITY };
    let mut costs = [0.0; MOST_STARTS];
    for (cost, place) in costs.iter_mut().zip(&places[..count]) {
        *cost = steps.attempt((place >> 16, i32::from(*place as i16)));
    }
    let mut around = [f32::INFINITY; 4];
    for _ in 0..MAX_STEPS {
        let offset = steps.offset;
        around = steps.look_around(offset);
        if steps.offset == offset {
            break;
        }
    }
    let [above, left, right, below] = around;
    let around = [[above, below], [left, right]];
    FoundPlace { offset: steps.offset, cost: steps.cost, cost_at_rest: costs[0], around }
}

/// A search for the best place of a block.
struct Steps<'a, S: Simd> {
    simd: S,
    block: &'a MovedBlock<'a>,
    /// The best place so far.
    offset: Offset,
    cost: f32,
}

impl<S: Simd> Steps<'_, S> {
    /// Looks at a place, and keeps it if it is better. Returns its cost, which is infinite if the
    /// place is too far out of the frame.
    #[inline(always)]
    fn attempt(&mut self, offset: Offset) -> f32 {
        let block = self.block;
        let mut cost = f32::INFINITY;
        if block.is_inside(offset, 0) {
            let (samples, other) = (block.samples(), block.samples_at(offset));
            let difference = difference_of_any_width(self.simd, samples, other, block.size);
            cost = block.price(difference, offset);
        }
        self.keep(offset, cost);
        cost
    }

    /// The same for the four places around another one: above, to the left, to the right and below.
    #[inline(always)]
    fn look_around(&mut self, (y, x): Offset) -> [f32; 4] {
        let block = self.block;
        let offsets = [(y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x)];
        let mut costs = [0.0; 4];
        if block.is_inside((y, x), 1) {
            let others = offsets.map(|offset| block.samples_at(offset));
            let differences =
                differences_of_any_width(self.simd, block.samples(), others, block.size);
            for i in 0..4 {
                costs[i] = block.price(differences[i], offsets[i]);
                self.keep(offsets[i], costs[i]);
            }
        } else {
            for i in 0..4 {
                costs[i] = self.attempt(offsets[i]);
            }
        }
        costs
    }

    #[inline(always)]
    fn keep(&mut self, offset: Offset, cost: f32) {
        if cost < self.cost {
            (self.offset, self.cost) = (offset, cost);
        }
    }
}

impl MovedBlock<'_> {
    /// Whether a place and so many more samples around it are in the other frame, or not too far
    /// out of it.
    #[inline(always)]
    fn is_inside(&self, (y, x): Offset, more: usize) -> bool {
        let place = (self.place.0 + y as isize, self.place.1 + x as isize);
        // The filters between samples need some more on each side.
        self.reference.has_block(place, self.size, 8 + more)
    }

    /// The samples of the block.
    #[inline(always)]
    fn samples(&self) -> Samples<'_> {
        (self.current.tail(self.place.0, self.place.1), self.current.stride)
    }

    /// The samples at a place in the other frame.
    #[inline(always)]
    fn samples_at(&self, (y, x): Offset) -> Samples<'_> {
        let (row, column) = (self.place.0 + y as isize, self.place.1 + x as isize);
        (self.reference.tail(row, column), self.reference.stride)
    }

    /// The cost of a difference between samples, and of the bits for the vector.
    #[inline(always)]
    fn price(&self, difference: u32, offset: Offset) -> f32 {
        let bits = |offset: i32, predicted: i16| {
            let difference = (offset - i32::from(predicted >> 3)).unsigned_abs();
            (1 + 2 * (difference + 1).ilog2()) as f32
        };
        let bits = bits(offset.0, self.predicted.row) + bits(offset.1, self.predicted.col);
        difference as f32 * self.prices.0 + bits * self.prices.1
    }
}

/// Looks for a better vector than two others. For each of the `rings`, it tries the places at this
/// distance from the best one so far: above, below, to the left and to the right. Then it guesses
/// where the best one is. The vectors differ by multiples of `last_step`. `price` gives the cost of
/// a vector.
pub(super) fn refine(
    [start, guess]: [Mv; 2],
    rings: &[i16],
    last_step: i16,
    price: impl FnMut(Mv) -> f32,
) -> Mv {
    let mut search = Refinement { best: (f32::INFINITY, start), price };
    search.attempt(start);
    if guess != start {
        search.attempt(guess);
    }
    for &ring in rings {
        let (cost, center) = search.best;
        let ring = ring.max(last_step);
        let costs = search.attempt_around(center, ring);
        let guess = guess_best(center, cost, ring, costs, last_step);
        if guess != search.best.1 {
            search.attempt(guess);
        }
    }
    search.best.1
}

/// Guesses the best vector from the costs of one, and of those above, below, to the left and to the
/// right, which have a certain distance from it. In both directions, the cost should grow evenly
/// with the distance from the best place.
pub(super) fn guess_best(
    center: Mv,
    cost: f32,
    distance: i16,
    costs: [[f32; 2]; 2],
    last_step: i16,
) -> Mv {
    let distance = f32::from(distance);
    let [row, col] = costs.map(|[before, after]| {
        let growth = before.max(after) - cost;
        let steps = if before == after || !growth.is_finite() {
            // Nothing is known if one of them is out of the frame.
            0.0
        } else if growth > 0.0 {
            (distance * (before - after) / (2.0 * growth)).clamp(-1.5 * distance, 1.5 * distance)
        } else if before < after {
            -distance
        } else {
            distance
        };
        (steps / f32::from(last_step)).round() as i16 * last_step
    });
    Mv { row: center.row + row, col: center.col + col }
}

/// The best vector so far, with its cost.
struct Refinement<F> {
    best: (f32, Mv),
    price: F,
}

impl<F: FnMut(Mv) -> f32> Refinement<F> {
    /// Tries a vector, and keeps it if it is better.
    fn attempt(&mut self, mv: Mv) -> f32 {
        let cost = (self.price)(mv);
        if cost < self.best.0 {
            self.best = (cost, mv);
        }
        cost
    }

    /// Tries the places above and below, and those to the left and to the right.
    fn attempt_around(&mut self, center: Mv, step: i16) -> [[f32; 2]; 2] {
        [(step, 0), (0, step)].map(|(row, col)| {
            [-1, 1].map(|sign| {
                self.attempt(Mv { row: center.row + sign * row, col: center.col + sign * col })
            })
        })
    }
}

/// A block, and the best place in the other frame so far.
struct Block<'a, S: Simd> {
    row: usize,
    column: usize,
    samples: S::Block,
    reference: &'a SmallPlane,
    offset: Offset,
    cost: u16,
}

impl<'a, S: Simd> Block<'a, S> {
    #[inline(always)]
    fn new(
        simd: S,
        current: &SmallPlane,
        reference: &'a SmallPlane,
        row: usize,
        column: usize,
    ) -> Self {
        let samples = current.tail((row * SIZE) as isize, (column * SIZE) as isize);
        let samples = simd.load_block(Rows::new((samples, current.stride), SIZE));
        let mut block = Block { row, column, samples, reference, offset: (0, 0), cost: u16::MAX };
        block.attempt::<1>(simd, (0, 0));
        block
    }

    /// Looks at up to 8 places next to each other, and keeps the best one if it is better. The
    /// offset is that of the first one.
    #[inline(always)]
    fn attempt<const COUNT: usize>(&mut self, simd: S, (y, x): Offset) {
        let row = (self.row * SIZE) as isize + y as isize;
        let column = (self.column * SIZE) as isize + x as isize;
        // The motion of other blocks can lead too far away.
        if !self.reference.has_block((row, column), (2 * SIZE, SIZE), 0) {
            return;
        }
        let mut prices = [u16::MAX; 8];
        for i in 0..COUNT {
            // Without a clear difference, things do not move.
            prices[i] = (y.abs() + (x + i as i32).abs()).min(16) as u16;
        }
        let others = Rows::new((self.reference.tail(row, column), self.reference.stride), SIZE);
        let (cost, i) = simd.find_closest(self.samples, others, &prices);
        if cost < self.cost {
            (self.offset, self.cost) = ((y, x + i as i32), cost);
        }
    }

    /// Looks at all places in some rows and columns, compared with where the block is itself.
    #[inline(always)]
    fn look_around(&mut self, simd: S, [rows, columns]: [(i32, i32); 2]) {
        for y in rows.0..=rows.1 {
            for x in (columns.0..columns.1).step_by(8) {
                self.attempt::<8>(simd, (y, x));
            }
        }
    }

    /// Looks around the best place for the blocks nearby: those in the copy with half of the size,
    /// and those that come before in this one.
    #[inline(always)]
    fn start_with(&mut self, simd: S, smaller: &Guesses, found: &Guesses) {
        // Not to move has been tried before.
        let mut offsets = [(0, 0); 7];
        for (i, place) in blocks_around(self.row, self.column, smaller).into_iter().enumerate() {
            let (y, x) = smaller[place];
            offsets[1 + i] = (2 * y, 2 * x);
        }
        if self.row > 0 {
            offsets[5] = found[(self.row - 1, self.column)];
        }
        if self.column > 0 {
            offsets[6] = found[(self.row, self.column - 1)];
        }
        // Most often, many of them are the same.
        for i in 1..offsets.len() {
            if !offsets[..i].contains(&offsets[i]) {
                self.attempt::<1>(simd, offsets[i]);
            }
        }
        for _ in 0..2 {
            let (y, x) = self.offset;
            for y in y - 1..=y + 1 {
                self.attempt::<3>(simd, (y, x - 1));
            }
            if self.offset == (y, x) {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::pyramid::difference;
    use crate::encode::tests::{part, rectangles, Random};

    /// Guesses that lead too far out of the frame are ignored.
    #[test]
    fn motion_has_limits() {
        let frame = part(&rectangles(64, &mut Random::new(1)), 0, 0, 64);
        let plane = &frame.luma.planes[0];
        for guess in [(80, 0), (-80, 0), (0, 80), (0, -80)] {
            let found = compare_copies(plane, plane, &Grid::new(0..4, 0..4, guess));
            assert!(found.data().iter().all(|&offset| offset == (0, 0)));
        }
    }

    /// Finds blocks in a picture that has moved as a whole. The last guess is one step away.
    #[test]
    fn finds_places() {
        let picture = rectangles(320, &mut Random::new(1));
        let [current, reference] =
            [(100, 100), (95, 107)].map(|(row, column)| part(&picture, row, column, 128));
        for size in [(4, 8), (8, 4), (16, 16), (32, 64), (64, 32)] {
            let block = MovedBlock {
                place: (32, 40),
                size,
                current: &current.luma.planes[0],
                reference: &reference.luma.planes[0],
                predicted: Mv::new(8, -16),
                prices: (1.0, 0.5),
            };
            let cost = |offset| {
                block.price(difference(block.samples(), block.samples_at(offset), size), offset)
            };
            let found = find_place(&block, &[(0, 0), (1000, 0), (2, 9), (5, -8), (2, 9)]);
            assert_eq!(found.offset, (5, -7), "{size:?}");
            assert_eq!((found.cost, found.cost_at_rest), (cost((5, -7)), cost((0, 0))));
            let around = [[cost((4, -7)), cost((6, -7))], [cost((5, -8)), cost((5, -6))]];
            assert_eq!(found.around, around);
        }
    }

    /// A search ends where a block would be too far out of the frame.
    #[test]
    fn places_have_limits() {
        let frame = part(&Grid::new(0..64, 0..64, 100), 0, 0, 64);
        let mut block = MovedBlock {
            place: (0, 0),
            size: (16, 16),
            current: &frame.luma.planes[0],
            reference: &frame.luma.planes[0],
            predicted: Mv::ZERO,
            prices: (1.0, 1.0),
        };
        let last = (-1000..0).find(|&y| block.is_inside((y, 0), 0)).unwrap();
        block.predicted = Mv::new(8 * last, 0);
        let found = find_place(&block, &[(last + 1, 0)]);
        assert_eq!(found.offset, (last, 0));
        let [[above, below], [left, right]] = found.around;
        assert_eq!(above, f32::INFINITY);
        assert!([below, left, right].iter().all(|&cost| cost >= found.cost && cost < 100.0));
    }

    /// The cost of a vector if it grows evenly with the distance from the best one.
    fn even_cost(mv: Mv, best: Mv) -> f32 {
        f32::from((mv.row - best.row).abs() + (mv.col - best.col).abs()) + 7.5
    }

    /// A few attempts are enough if the cost grows evenly.
    #[test]
    fn refines_vectors() {
        let start = Mv { row: 40, col: -24 };
        for (rings, last_step, distance, most) in
            [(&[4, 1][..], 1, 5, 11), (&[4, 1], 2, 6_i16, 11), (&[2, 1], 1, 3, 11), (&[2], 1, 2, 6)]
        {
            for i in 0..121 {
                let [row, col] = [i / 11 - 5, i % 11 - 5].map(|steps: i16| steps * last_step);
                if row.abs().max(col.abs()) > distance {
                    continue;
                }
                let best = Mv { row: start.row + row, col: start.col + col };
                let mut attempts = 0;
                let found = refine([start; 2], rings, last_step, |mv| {
                    attempts += 1;
                    even_cost(mv, best)
                });
                assert_eq!(found, best);
                assert!(attempts <= most, "{attempts} attempts");
            }
        }
    }

    /// The costs of whole samples tell where the best place between them is.
    #[test]
    fn guesses_fractions() {
        let center = Mv { row: 16, col: -8 };
        for (row, col) in (-4..=4).flat_map(|row| (-4..=4).map(move |col| (row, col))) {
            let best = Mv { row: center.row + row, col: center.col + col };
            let cost =
                |row, col| even_cost(Mv { row: center.row + row, col: center.col + col }, best);
            let costs = [[cost(-8, 0), cost(8, 0)], [cost(0, -8), cost(0, 8)]];
            assert_eq!(guess_best(center, cost(0, 0), 8, costs, 1), best);
            let outside = [[f32::INFINITY, cost(8, 0)], costs[1]];
            assert_eq!(guess_best(center, cost(0, 0), 8, outside, 1), Mv { row: 16, ..best });
        }
    }

    /// Finds the motion of a picture that has moved as a whole.
    #[test]
    fn finds_large_motion() {
        let picture = rectangles(1700, &mut Random::new(1));
        for (y, x) in [(0, 0), (3, -2), (-40, 26), (90, -100), (-330, 10), (270, 380)] {
            let current = part(&picture, 400, 400, 960);
            let reference = part(&picture, (400 - y) as usize, (400 - x) as usize, 960);
            // Blocks close to the edges can have moved out of the frame, and some have only one color.
            let count = |guesses: Guesses| {
                let blocks = (26..34).flat_map(|row| (26..34).map(move |column| (row, column)));
                let is_close = |&place: &(usize, usize)| {
                    let guess = guesses[place];
                    (guess.0 - y).abs() <= 2 && (guess.1 - x).abs() <= 2
                };
                blocks.filter(is_close).count()
            };
            let all = count(guess_motion(&current.luma, &reference.luma));
            assert!(all >= 48, "only {all} blocks have moved by {:?}", (y, x));
            let (near, is_complete) = guess_near_motion(&current.luma, &reference.luma);
            let is_near = y.abs().max(x.abs()) <= 100;
            assert_eq!(count(near) >= 48, is_near, "{:?}", (y, x));
            assert_eq!(is_complete, (y, x) == (0, 0), "{:?}", (y, x));
        }
    }

    /// If a frame shows something else, nothing is far away only because it looks a bit similar.
    #[test]
    fn chance_is_no_motion() {
        let mut random = Random::new(1);
        let [current, reference] = [0; 2].map(|_| part(&rectangles(960, &mut random), 0, 0, 960));
        let guesses = guess_motion(&current.luma, &reference.luma);
        let is_far = |guess: &&Offset| guess.0.abs().max(guess.1.abs()) > 160;
        let count = guesses.data().iter().filter(is_far).count();
        assert!(count < guesses.data().len() / 10, "{count} blocks are far away");
    }
}
