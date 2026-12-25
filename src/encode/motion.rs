//! A rough idea of how things move from one frame to another. It is found in small copies of the
//! frames, so that long distances are no problem.

use super::pyramid::{difference, Pyramid, SmallPlane};
use crate::block::Mv;
use crate::grid::Grid;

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

/// Finds the motion in a copy, starting with what is known from the one with half of the size.
fn compare_copies(
    current: &SmallPlane,
    reference: &SmallPlane,
    smaller: Option<&Guesses>,
) -> Guesses {
    let (rows, columns) = (current.height.div_ceil(SIZE), current.width.div_ceil(SIZE));
    let mut found = Grid::new(0..rows, 0..columns, (0, 0));
    for row in 0..rows {
        for column in 0..columns {
            let mut block = Block::new(current, reference, row, column);
            match smaller {
                Some(smaller) => block.start_with(smaller, &found),
                None => block.look_everywhere(),
            }
            found[(row, column)] = block.offset;
        }
    }
    found
}

/// The largest number of steps with whole samples.
const MAX_STEPS: usize = 24;

/// A block, and the best place in another frame so far.
pub(super) struct WholeSamples<'a> {
    /// The position and the size of the block in samples.
    pub place: (isize, isize),
    pub size: (usize, usize),
    pub current: &'a SmallPlane,
    pub reference: &'a SmallPlane,
    /// New vectors are written as differences from this one.
    pub predicted: Mv,
    /// The cost of a difference between samples, and of a bit.
    pub prices: (f32, f32),
    pub offset: Offset,
    pub cost: f32,
}

impl WholeSamples<'_> {
    /// Looks at another place, and keeps it if it is better.
    pub fn attempt(&mut self, offset: Offset) {
        let (offset_y, offset_x) = (offset.0 as isize, offset.1 as isize);
        let (y, x) = (self.place.0 + offset_y, self.place.1 + offset_x);
        // The filters between samples need some more on each side.
        if !self.reference.has_block((y, x), self.size, 8) {
            return;
        }
        let samples = (self.current.tail(self.place.0, self.place.1), self.current.stride);
        let other = (self.reference.tail(y, x), self.reference.stride);
        let bits = |offset: i32, predicted: i16| {
            let difference = (offset - i32::from(predicted >> 3)).unsigned_abs();
            (1 + 2 * (difference + 1).ilog2()) as f32
        };
        let bits = bits(offset.0, self.predicted.row) + bits(offset.1, self.predicted.col);
        let cost =
            difference(samples, other, self.size) as f32 * self.prices.0 + bits * self.prices.1;
        if cost < self.cost {
            (self.offset, self.cost) = (offset, cost);
        }
    }

    /// Goes step by step to better places nearby.
    pub fn improve(&mut self) {
        for _ in 0..MAX_STEPS {
            let (y, x) = self.offset;
            for (step_y, step_x) in [(-1, 0), (0, -1), (0, 1), (1, 0)] {
                self.attempt((y + step_y, x + step_x));
            }
            if self.offset == (y, x) {
                break;
            }
        }
    }
}

/// Looks for a better vector nearby. `price` gives the cost of a vector.
pub(super) fn refine(start: Mv, steps: &[i16], mut price: impl FnMut(Mv) -> f32) -> Mv {
    let mut best = (price(start), start);
    for &step in steps {
        let center = best.1;
        let mut attempt = |row: i16, col: i16| {
            let mv = Mv { row: center.row + row, col: center.col + col };
            let cost = price(mv);
            if cost < best.0 {
                best = (cost, mv);
            }
            cost
        };
        let is_above = attempt(-step, 0) < attempt(step, 0);
        let is_left = attempt(0, -step) < attempt(0, step);
        attempt(if is_above { -step } else { step }, if is_left { -step } else { step });
    }
    best.1
}

/// A block, and the best place in the other frame so far.
struct Block<'a> {
    row: usize,
    column: usize,
    current: &'a SmallPlane,
    reference: &'a SmallPlane,
    offset: Offset,
    cost: u32,
}

impl<'a> Block<'a> {
    fn new(current: &'a SmallPlane, reference: &'a SmallPlane, row: usize, column: usize) -> Self {
        let mut block = Block { row, column, current, reference, offset: (0, 0), cost: u32::MAX };
        block.attempt((0, 0));
        block
    }

    /// Looks at another place, and keeps it if it is better.
    fn attempt(&mut self, offset: Offset) {
        let (y, x) = ((self.row * SIZE) as isize, (self.column * SIZE) as isize);
        let place = (y + offset.0 as isize, x + offset.1 as isize);
        // The motion of other blocks can lead too far away.
        if !self.reference.has_block(place, (SIZE, SIZE), 0) {
            return;
        }
        let samples = (self.current.tail(y, x), self.current.stride);
        let other = (self.reference.tail(place.0, place.1), self.reference.stride);
        let cost = difference(samples, other, (SIZE, SIZE))
            // Without a clear difference, things do not move.
            + (offset.0.unsigned_abs() + offset.1.unsigned_abs()).min(16);
        if cost < self.cost {
            (self.offset, self.cost) = (offset, cost);
        }
    }

    fn look_everywhere(&mut self) {
        for y in -RANGE..=RANGE {
            for x in -RANGE..=RANGE {
                self.attempt((y, x));
            }
        }
    }

    /// Looks around the best place for the blocks nearby: those in the copy with half of the size,
    /// and those that come before in this one.
    fn start_with(&mut self, smaller: &Guesses, found: &Guesses) {
        let (last_row, last_column) = (smaller.rows().end - 1, smaller.columns().end - 1);
        // The block with the same samples, and the one that is next to it on the same side
        let both = |i: usize, last: usize| {
            [i / 2, if i % 2 > 0 { (i / 2 + 1).min(last) } else { (i / 2).saturating_sub(1) }]
        };
        for row in both(self.row, last_row) {
            for column in both(self.column, last_column) {
                let (y, x) = smaller[(row, column)];
                self.attempt((2 * y, 2 * x));
            }
        }
        if self.row > 0 {
            self.attempt(found[(self.row - 1, self.column)]);
        }
        if self.column > 0 {
            self.attempt(found[(self.row, self.column - 1)]);
        }
        for _ in 0..2 {
            let (y, x) = self.offset;
            for i in (0..9).filter(|&i| i != 4) {
                self.attempt((y + i / 3 - 1, x + i % 3 - 1));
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
