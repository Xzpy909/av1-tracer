//! A rough idea of how things move from one frame to another. It is found in small copies of the
//! frames, so that long distances are no problem.

use super::pyramid::{difference, Pyramid, SmallPlane};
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
        let samples = (self.current.tail(y, x), self.current.stride);
        let other = self.reference.tail(y + offset.0 as isize, x + offset.1 as isize);
        let cost = difference(samples, (other, self.reference.stride), (SIZE, SIZE))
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
    use crate::encode::tests::Random;
    use crate::header::FrameSize;

    /// Finds the motion of a picture that has moved as a whole.
    #[test]
    fn finds_large_motion() {
        const SIDE: usize = 320;
        let mut random = Random::new(1);
        // Spots of different sizes
        let mut picture = Grid::new(0..2 * SIDE, 0..2 * SIDE, 100u16);
        for _ in 0..1500 {
            let (row, column) = (random.below(2 * SIDE - 40), random.below(2 * SIDE - 40));
            let (height, width) = (8 + random.below(32), 8 + random.below(32));
            let value = random.below(256) as u16;
            picture.fill(row..row + height, column..column + width, value);
        }
        let part = |row: usize, column: usize| {
            let mut part = Grid::new(0..SIDE, 0..SIDE, 0);
            for y in 0..SIDE {
                part.row_mut(y, 0..SIDE)
                    .copy_from_slice(picture.row(row + y, column..column + SIDE));
            }
            Pyramid::new(&part, &FrameSize::new(SIDE, SIDE), 8)
        };
        for (y, x) in [(0, 0), (3, -2), (-40, 26), (90, -100)] {
            let current = part(150, 150);
            let reference = part((150 - y) as usize, (150 - x) as usize);
            let guesses = guess_motion(&current, &reference);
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
