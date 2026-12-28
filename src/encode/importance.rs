//! Finds out how much later frames depend on each part of a frame.
//!
//! Detail that is lost in a frame is also missing in all frames that are predicted from it, unless
//! they get it with new bits. So bits for things that stay the same for a while bring more than
//! those for things that are only seen once.

use super::frame::Original;
use super::group::{steps, Step, BASE_LEVEL};
use super::logarithm::{exp2, log2};
use super::motion::{guess_motion, Guesses, MovedBlock, Offset, WholeSamples};
use super::pyramid::difference_from_average;
use super::quality::geometric_average;
use crate::block::Mv;
use crate::grid::Grid;
use crate::header::FrameSize;
use crate::threads::Threads;
use std::borrow::Cow;

/// How much each 16x16 luma samples of a frame count. This is 1 if no other frame depends on them.
pub(super) type Importance = Grid<f32>;

/// Blocks with so many luma samples on each side are compared.
pub(super) const SIZE: usize = 16;

/// A frame of a group, and the closest ones before and after it that are encoded earlier. These are
/// all indices, where 0 stands for the frame before the group.
#[derive(Clone, Copy)]
struct Position {
    index: usize,
    others: [Option<usize>; 2],
}

/// How a block depends on the two other frames.
#[derive(Clone, Copy, Default)]
struct Dependence {
    offsets: [Offset; 2],
    /// Which part of the lost detail of each frame is also missing in the block.
    shares: [f32; 2],
}

/// How the frames of a group depend on each other.
pub(super) struct Comparison {
    /// The number of blocks in a column and in a row.
    size: (usize, usize),
    /// All frames after the one before the group, in the order in which they are encoded.
    frames: Vec<(Position, Grid<Dependence>)>,
}

impl Comparison {
    /// Compares the frames of a group. The first one is that before the group. `step` is the size
    /// of the steps between levels, in samples with 8 bits.
    pub fn new(frames: &[&Original], step: f32, threads: &Threads) -> Self {
        let compare = |position: Position| {
            let others = position.others.map(|other| {
                let (frame, other) = (frames[position.index], other?);
                // This has been needed before, to find new scenes.
                let known = frame.motion.as_ref().filter(|_| other + 1 == position.index);
                let find = || Cow::Owned(guess_motion(&frame.luma, &frames[other].luma));
                Some((frames[other], known.map_or_else(find, Cow::Borrowed)))
            });
            (position, compare(frames[position.index], others, step))
        };
        let FrameSize { width, height, .. } = frames[0].picture.size;
        Comparison {
            size: (height.div_ceil(SIZE), width.div_ceil(SIZE)),
            frames: threads.in_parallel(positions(frames.len() - 1), compare),
        }
    }

    /// Finds out how important the parts of the frames are. The first ones are those of the frame
    /// before the group. `goes_on` tells whether the scene has more frames after the group.
    pub fn importance(&self, goes_on: bool) -> Vec<Importance> {
        let (rows, columns) = self.size;
        let mut importance = vec![Grid::new(0..rows, 0..columns, 1.0); self.frames.len() + 1];
        // Frames that are encoded late depend on earlier ones.
        for (i, (position, blocks)) in self.frames.iter().enumerate().rev() {
            let mut own = std::mem::take(&mut importance[position.index]);
            if i == 0 && goes_on {
                look_ahead(&mut own, &importance[0], blocks);
            }
            for place in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
                let block = &blocks[place];
                for (list, other) in position.others.iter().enumerate() {
                    let amount = own[place] * block.shares[list];
                    if let (Some(other), true) = (other, amount > 0.0) {
                        spread(&mut importance[*other], place, block.offsets[list], amount);
                    }
                }
            }
            importance[position.index] = own;
        }
        importance
    }

    /// How things move from other frames to the one with this index. Each of them comes with its
    /// own index. The frame before the group has the index 0.
    pub fn motion(&self, index: usize) -> Vec<(usize, Guesses)> {
        let frame = self.frames.iter().find(|(position, _)| position.index == index);
        let Some((position, blocks)) = frame else { return Vec::new() };
        let find = |(i, other): (usize, &Option<usize>)| {
            let offsets = blocks.data().iter().map(|block| block.offsets[i]).collect();
            Some(((*other)?, Grid::from_data(blocks.rows(), blocks.columns(), offsets)))
        };
        position.others.iter().enumerate().filter_map(find).collect()
    }
}

/// The frames of a group in the order in which they are encoded.
fn positions(count: usize) -> Vec<Position> {
    let mut encoded = vec![0];
    let mut positions = Vec::new();
    for step in steps(count) {
        if let Step::Encode { index, .. } = step {
            let index = index + 1;
            let before = encoded.iter().copied().filter(|&other| other < index).max();
            let after = encoded.iter().copied().filter(|&other| other > index).min();
            positions.push(Position { index, others: [before, after] });
            encoded.push(index);
        }
    }
    positions
}

/// Adds what the next group will take from the last frame of a group. It is not known yet, but it
/// will be similar. `own` is the importance of the frame for its group, and `first` that of the
/// frame before the group.
fn look_ahead(own: &mut Importance, first: &Importance, blocks: &Grid<Dependence>) {
    let places = own.data_mut().iter_mut().zip(first.data()).zip(blocks.data());
    for ((own, first), block) in places {
        *own += (first - 1.0) + block.shares[0] * *own;
    }
}

/// Adds an amount to the blocks that a moved one covers.
fn spread(output: &mut Importance, (row, column): (usize, usize), offset: Offset, amount: f32) {
    let split = |place: usize, offset: i32, end: usize| {
        let place = (place * SIZE) as i32 + offset;
        let first = place.div_euclid(SIZE as i32);
        let part = place.rem_euclid(SIZE as i32) as f32 / SIZE as f32;
        [(first, 1.0 - part), (first + 1, part)]
            .map(|(i, part)| (i.clamp(0, end as i32 - 1) as usize, part))
    };
    for (row, height) in split(row, offset.0, output.rows().end) {
        for (column, width) in split(column, offset.1, output.columns().end) {
            output[(row, column)] += amount * height * width;
        }
    }
}

/// Finds out how the blocks of a frame depend on one or two others. It is known roughly how things
/// have moved since these.
fn compare(
    frame: &Original,
    others: [Option<(&Original, Cow<Guesses>)>; 2],
    step: f32,
) -> Grid<Dependence> {
    let size = &frame.picture.size;
    let (rows, columns) = (size.height.div_ceil(SIZE), size.width.div_ceil(SIZE));
    let mut output = Grid::new(0..rows, 0..columns, Dependence::default());
    for (row, column) in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
        let found = others.each_ref().map(|other| {
            let (other, guesses) = other.as_ref()?;
            Some((*other, find_motion(frame, other, guesses, (row, column))))
        });
        let offsets = found.map(|found| found.map_or((0, 0), |(_, motion)| motion.0));
        let costs = found.map(|found| found.map_or(f32::INFINITY, |(_, motion)| motion.1));
        let mut best = costs[0].min(costs[1]);
        let mut parts = if costs[0] <= costs[1] { [1.0, 0.0] } else { [0.0, 1.0] };
        if let [Some((before, _)), Some((after, _))] = found {
            let cost = compare_average(frame, [before, after], offsets, (row, column));
            if cost < best {
                // The average has less of what is wrong in each of them.
                (best, parts) = (cost, [0.25; 2]);
            }
        }
        // Small differences are lost with the other small details, so everything stays as it is in
        // the other frame. Larger ones are replaced.
        let error = 1.25 * best / (SIZE * SIZE) as f32;
        let share = 1.0 / (1.0 + (error / (0.25 * step)).powi(2));
        output[(row, column)] = Dependence { offsets, shares: parts.map(|part| part * share) };
    }
    output
}

/// Finds out where a block is in another frame, and how large the differences are. These include
/// a bit for the motion.
fn find_motion(
    frame: &Original,
    other: &Original,
    guesses: &Guesses,
    (row, column): (usize, usize),
) -> (Offset, f32) {
    let mut search = WholeSamples::new(MovedBlock {
        place: ((row * SIZE) as isize, (column * SIZE) as isize),
        size: (SIZE, SIZE),
        current: &frame.luma.planes[0],
        reference: &other.luma.planes[0],
        predicted: Mv::ZERO,
        prices: (1.0, 2.0),
    });
    search.attempt((0, 0));
    search.attempt(guesses[(row, column)]);
    search.improve();
    (search.offset, search.cost)
}

/// Compares a block with the average of two others.
fn compare_average(
    frame: &Original,
    others: [&Original; 2],
    offsets: [Offset; 2],
    (row, column): (usize, usize),
) -> f32 {
    let (y, x) = ((row * SIZE) as isize, (column * SIZE) as isize);
    let moved = [0, 1].map(|i| {
        let plane = &others[i].luma.planes[0];
        let (offset_y, offset_x) = (offsets[i].0 as isize, offsets[i].1 as isize);
        (plane.tail(y + offset_y, x + offset_x), plane.stride)
    });
    let plane = &frame.luma.planes[0];
    difference_from_average((plane.tail(y, x), plane.stride), moved) as f32
}

/// How much errors matter in each block of a frame, given how important the blocks are. `level` is
/// that of the frame in its group.
pub(super) fn weights(importance: &Importance, level: usize) -> Grid<f32> {
    /// Parts that are twice as important get smaller errors, but not half of them. This is the power
    /// for the importance of a block itself, and the same for the average of the frame, because
    /// differences inside of a frame bring less than those between frames.
    const POWER: f32 = 0.4;
    // Many more groups can depend on the last frame of a group than only the next one.
    let share = if level == BASE_LEVEL { 1.0 } else { 0.87 };
    let average = geometric_average(importance);
    let mut output = importance.clone();
    for value in output.data_mut() {
        *value = (share * exp2(POWER * log2(*value * average))).max(1.0);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    /// The left half of a video stays the same, and the right half always shows something else.
    #[test]
    fn parts_that_stay_the_same_matter() {
        let mut random = Random::new(1);
        let first = part(&rectangles(128, &mut random), 0, 0, 128);
        let mut change = |_| {
            let mut planes = first.planes().to_vec();
            for row in 0..128 {
                for sample in planes[0].row_mut(row, 64..128) {
                    *sample = random.below(256) as u16;
                }
            }
            first.with_planes(planes, &Threads::new(1))
        };
        let frames: Vec<Original> = (0..9).map(&mut change).collect();
        let frames: Vec<&Original> = frames.iter().collect();
        let comparison = Comparison::new(&frames, 10.0, &Threads::new(2));
        let importance = comparison.importance(false);
        assert_eq!(importance.len(), frames.len());
        // All 8 frames after the first one depend on it, but many also on others.
        let (left, right) = (importance[0][(3, 1)], importance[0][(3, 6)]);
        assert!(left > 4.0 && right < 1.1, "{left} and {right}");
        // Nothing depends on the frames that are encoded last.
        assert!(importance[1].data().iter().all(|&value| value == 1.0));
        // The last frame of the group matters more if there is another group.
        assert!(comparison.importance(true)[8][(3, 1)] > importance[8][(3, 1)] + 3.0);

        let weights = weights(&importance[0], 0);
        assert!(weights[(3, 1)] > 1.6 * weights[(3, 6)] && weights[(3, 6)] > 1.0);
    }

    #[test]
    fn amounts_are_spread() {
        for offset in [(0, 0), (5, -9), (-40, 100)] {
            let mut output = Grid::new(0..4, 0..5, 1.0);
            spread(&mut output, (1, 2), offset, 3.0);
            assert!((output.data().iter().sum::<f32>() - 23.0).abs() < 1e-3);
        }
        let mut output = Grid::new(0..4, 0..5, 0.0);
        spread(&mut output, (1, 2), (8, -4), 1.0);
        assert_eq!(output.row(1, 0..5), [0.0, 0.125, 0.375, 0.0, 0.0]);
        assert_eq!(output.row(2, 0..5), [0.0, 0.125, 0.375, 0.0, 0.0]);
    }
}
