//! A rough idea of how things move from one frame to another. It is found in small copies of the
//! frames, so that long distances are no problem.

use super::pyramid::{difference, Pyramid, SmallPlane};
use crate::block::Mv;
use crate::grid::Grid;
use crate::simd::{dispatch, Rows, Simd};

/// How far something moves down and to the right, in whole samples.
pub(super) type Offset = (i32, i32);

/// The motion of each 16x16 luma samples.
pub(super) type Guesses = Grid<Offset>;

/// Blocks with so many samples on each side are compared, in copies of all sizes.
const SIZE: usize = 8;

/// How far the first search goes in each direction, in samples of the smallest copy.
const RANGE: i32 = 16;

/// Finds out where the parts of a frame are in another one.
pub(super) fn guess_motion(current: &Pyramid, reference: &Pyramid) -> Guesses {
    let planes = current.planes.iter().zip(&reference.planes);
    let mut guesses: Option<Guesses> = None;
    // The largest copy is as large as the frame, and too large for this.
    for (current, reference) in planes.skip(1).rev() {
        guesses = Some(compare_copies(current, reference, guesses.as_ref()));
    }
    let mut guesses = guesses.expect("there are small copies");
    for (y, x) in guesses.data_mut() {
        (*y, *x) = (2 * *y, 2 * *x);
    }
    guesses
}

dispatch! {
    /// Finds the motion in a copy, starting with what is known from the one with half of the size.
    fn compare_copies(
        current: &SmallPlane,
        reference: &SmallPlane,
        smaller: Option<&Guesses>,
    ) -> Guesses = compare_copies_with;
}

#[inline(always)]
fn compare_copies_with(
    simd: impl Simd,
    current: &SmallPlane,
    reference: &SmallPlane,
    smaller: Option<&Guesses>,
) -> Guesses {
    let (rows, columns) = (current.height.div_ceil(SIZE), current.width.div_ceil(SIZE));
    let mut found = Grid::new(0..rows, 0..columns, (0, 0));
    for row in 0..rows {
        for column in 0..columns {
            let mut block = Block::new(simd, current, reference, row, column);
            match smaller {
                Some(smaller) => block.start_with(simd, smaller, &found),
                None => block.look_everywhere(simd),
            }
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

/// A search for the best place of a block in another frame, by whole samples.
pub(super) struct WholeSamples<'a> {
    block: MovedBlock<'a>,
    /// The best place so far.
    pub offset: Offset,
    pub cost: f32,
    /// The last places, and the bits of what they cost. Many searches come to the same place more
    /// than once.
    places: [u32; LAST_PLACES],
    costs: [u32; LAST_PLACES],
    /// The number of all places so far.
    count: usize,
}

/// How many places a search remembers. This is enough for all that it starts with.
const LAST_PLACES: usize = 16;

/// Not a real place.
const NOWHERE: u32 = 0x8000_8000;

impl<'a> WholeSamples<'a> {
    pub fn new(block: MovedBlock<'a>) -> Self {
        WholeSamples {
            block,
            offset: (0, 0),
            cost: f32::INFINITY,
            places: [NOWHERE; LAST_PLACES],
            costs: [0; LAST_PLACES],
            count: 0,
        }
    }

    /// Looks at another place, and keeps it if it is better. Returns its cost.
    pub fn attempt(&mut self, offset: Offset) -> f32 {
        // No vector is longer than 16 bits.
        let place = (offset.0 as u32) << 16 | offset.1 as u32 & 0xffff;
        // The compiler turns this into vector instructions, because it always looks at all places.
        let mut known = 0;
        for (&other, &cost) in self.places.iter().zip(&self.costs) {
            known |= if other == place { cost } else { 0 };
        }
        // Everything costs something.
        if known != 0 {
            return f32::from_bits(known);
        }
        let cost = self.block.cost(offset);
        let i = self.count % LAST_PLACES;
        (self.places[i], self.costs[i]) = (place, cost.to_bits());
        self.count += 1;
        if cost < self.cost {
            (self.offset, self.cost) = (offset, cost);
        }
        cost
    }

    /// Goes step by step to better places nearby. Returns the costs of the places around the best one:
    /// above and below, and to the left and to the right.
    pub fn improve(&mut self) -> [[f32; 2]; 2] {
        let mut costs = [[f32::INFINITY; 2]; 2];
        for _ in 0..MAX_STEPS {
            let (y, x) = self.offset;
            let above = self.attempt((y - 1, x));
            let row = [self.attempt((y, x - 1)), self.attempt((y, x + 1))];
            costs = [[above, self.attempt((y + 1, x))], row];
            if self.offset == (y, x) {
                break;
            }
        }
        costs
    }
}

impl MovedBlock<'_> {
    /// The cost of a place, which is infinite if it is too far out of the frame.
    fn cost(&self, offset: Offset) -> f32 {
        let (offset_y, offset_x) = (offset.0 as isize, offset.1 as isize);
        let (y, x) = (self.place.0 + offset_y, self.place.1 + offset_x);
        // The filters between samples need some more on each side.
        if !self.reference.has_block((y, x), self.size, 8) {
            return f32::INFINITY;
        }
        let samples = (self.current.tail(self.place.0, self.place.1), self.current.stride);
        let other = (self.reference.tail(y, x), self.reference.stride);
        let bits = |offset: i32, predicted: i16| {
            let difference = (offset - i32::from(predicted >> 3)).unsigned_abs();
            (1 + 2 * (difference + 1).ilog2()) as f32
        };
        let bits = bits(offset.0, self.predicted.row) + bits(offset.1, self.predicted.col);
        difference(samples, other, self.size) as f32 * self.prices.0 + bits * self.prices.1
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

    #[inline(always)]
    fn look_everywhere(&mut self, simd: S) {
        for y in -RANGE..=RANGE {
            for x in (-RANGE..RANGE).step_by(8) {
                self.attempt::<8>(simd, (y, x));
            }
            self.attempt::<1>(simd, (y, RANGE));
        }
    }

    /// Looks around the best place for the blocks nearby: those in the copy with half of the size,
    /// and those that come before in this one.
    #[inline(always)]
    fn start_with(&mut self, simd: S, smaller: &Guesses, found: &Guesses) {
        let (last_row, last_column) = (smaller.rows().end - 1, smaller.columns().end - 1);
        // The block with the same samples, and the one that is next to it on the same side
        let both = |i: usize, last: usize| {
            [i / 2, if i % 2 > 0 { (i / 2 + 1).min(last) } else { (i / 2).saturating_sub(1) }]
        };
        let (rows, columns) = (both(self.row, last_row), both(self.column, last_column));
        let double = |(y, x)| (2 * y, 2 * x);
        // Not to move has been tried before.
        let mut offsets = [(0, 0); 7];
        for (i, (row, column)) in rows.iter().flat_map(|&r| columns.map(|c| (r, c))).enumerate() {
            offsets[1 + i] = double(smaller[(row, column)]);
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
    use crate::encode::tests::{part, rectangles, Random};

    /// Guesses that lead too far out of the frame are ignored.
    #[test]
    fn motion_has_limits() {
        let frame = part(&rectangles(64, &mut Random::new(1)), 0, 0, 64);
        let plane = &frame.luma.planes[0];
        for guess in [(80, 0), (-80, 0), (0, 80), (0, -80)] {
            let found = compare_copies(plane, plane, Some(&Grid::new(0..4, 0..4, guess)));
            assert!(found.data().iter().all(|&offset| offset == (0, 0)));
        }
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
        let picture = rectangles(640, &mut Random::new(1));
        for (y, x) in [(0, 0), (3, -2), (-40, 26), (90, -100)] {
            let current = part(&picture, 150, 150, 320);
            let reference = part(&picture, (150 - y) as usize, (150 - x) as usize, 320);
            let guesses = guess_motion(&current.luma, &reference.luma);
            // Blocks close to the edges can have moved out of the frame, and some have only one color.
            let blocks = (8..12).flat_map(|row| (8..12).map(move |column| (row, column)));
            let is_close = |&place: &(usize, usize)| {
                let guess = guesses[place];
                (guess.0 - y).abs() <= 2 && (guess.1 - x).abs() <= 2
            };
            let count = blocks.filter(is_close).count();
            assert!(count >= 12, "only {count} blocks have moved by {:?}", (y, x));
        }
    }
}
