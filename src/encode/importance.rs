//! Finds out how much later frames depend on each part of a frame.
//!
//! Detail that is lost in a frame is also missing in all frames that are predicted from it, unless
//! they get it with new bits. So bits for things that stay the same for a while bring more than
//! those for things that are only seen once.

use super::frame::Original;
use super::group::{steps, Step};
use super::motion::{guess_motion, Guesses, Offset, WholeSamples};
use super::pyramid::difference;
use super::search::SUPERBLOCK_LOG2;
use crate::block::Mv;
use crate::grid::Grid;
use crate::pool::in_parallel;

/// How much each 16x16 luma samples of a frame count. This is 1 if no other frame depends on them.
pub(super) type Importance = Grid<f32>;

/// Blocks with so many luma samples on each side are compared.
const SIZE: usize = 16;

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

/// Finds out how important the parts of the frames in a group are. The first frame is the one
/// before the group. `step` is the size of the steps between levels, in samples with 8 bits.
/// `goes_on` tells whether the scene has more frames after the group.
pub(super) fn find_importance(
    frames: &[&Original],
    step: f32,
    goes_on: bool,
    threads: usize,
) -> Vec<Importance> {
    let positions = positions(frames.len() - 1);
    let compared = in_parallel(threads, positions.clone(), |position| {
        let others = position.others.map(|other| other.map(|other| frames[other]));
        compare(frames[position.index], others, step)
    });

    let size = &frames[0].picture.size;
    let (rows, columns) = (size.height.div_ceil(SIZE), size.width.div_ceil(SIZE));
    let mut importance = vec![Grid::new(0..rows, 0..columns, 1.0); frames.len()];
    // Frames that are encoded late depend on earlier ones.
    for (i, (position, blocks)) in positions.iter().zip(&compared).enumerate().rev() {
        let mut own = std::mem::take(&mut importance[position.index]);
        if i == 0 && goes_on {
            look_ahead(&mut own, &importance[0], blocks);
        }
        for row in 0..rows {
            for column in 0..columns {
                let block = &blocks[(row, column)];
                for (list, other) in position.others.iter().enumerate() {
                    let amount = own[(row, column)] * block.shares[list];
                    if let (Some(other), true) = (other, amount > 0.0) {
                        spread(&mut importance[*other], (row, column), block.offsets[list], amount);
                    }
                }
            }
        }
        importance[position.index] = own;
    }
    importance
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

/// Finds out how the blocks of a frame depend on one or two others.
fn compare(frame: &Original, others: [Option<&Original>; 2], step: f32) -> Grid<Dependence> {
    let others =
        others.map(|other| other.map(|other| (other, guess_motion(&frame.luma, &other.luma))));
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
    let mut search = WholeSamples {
        place: ((row * SIZE) as isize, (column * SIZE) as isize),
        size: (SIZE, SIZE),
        current: &frame.luma.planes[0],
        reference: &other.luma.planes[0],
        predicted: Mv::ZERO,
        prices: (1.0, 2.0),
        offset: (0, 0),
        cost: f32::INFINITY,
    };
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
    let [first, second] = [0, 1].map(|i| {
        let plane = &others[i].luma.planes[0];
        let (offset_y, offset_x) = (offsets[i].0 as isize, offsets[i].1 as isize);
        plane.tail(y + offset_y, x + offset_x).chunks(plane.stride)
    });
    let mut average = [0; SIZE * SIZE];
    for ((output, a), b) in average.chunks_exact_mut(SIZE).zip(first).zip(second) {
        for ((output, &a), &b) in output.iter_mut().zip(a).zip(b) {
            *output = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
        }
    }
    let plane = &frame.luma.planes[0];
    difference((plane.tail(y, x), plane.stride), (&average, SIZE), (SIZE, SIZE)) as f32
}

/// Chooses the size of the steps for each superblock. `step` is the size for an importance of 1.
pub(super) fn choose_steps(importance: &Importance, step: f32) -> Grid<f32> {
    const BLOCKS: usize = (1 << SUPERBLOCK_LOG2) / SIZE;
    let (rows, columns) = (importance.rows().end, importance.columns().end);
    let mut output = Grid::new(0..rows.div_ceil(BLOCKS), 0..columns.div_ceil(BLOCKS), 0.0);
    for row in output.rows() {
        for column in output.columns() {
            let columns = column * BLOCKS..((column + 1) * BLOCKS).min(columns);
            let rows = row * BLOCKS..((row + 1) * BLOCKS).min(rows);
            let count = rows.len() * columns.len();
            let sum: f32 = rows.flat_map(|row| importance.row(row, columns.clone())).sum();
            output[(row, column)] = (sum / count as f32).powf(-0.5);
        }
    }
    // Differences inside of a frame bring less than those between frames.
    let logarithms: f32 = output.data().iter().map(|factor| factor.ln()).sum();
    let average = (logarithms / output.data().len() as f32).exp();
    for factor in output.data_mut() {
        *factor = step * average * (*factor / average).sqrt();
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
            first.with_planes(planes)
        };
        let frames: Vec<Original> = (0..9).map(&mut change).collect();
        let frames: Vec<&Original> = frames.iter().collect();
        let find = |goes_on| find_importance(&frames, 10.0, goes_on, 2);
        let importance = find(false);
        assert_eq!(importance.len(), frames.len());
        // All 8 frames after the first one depend on it, but many also on others.
        let (left, right) = (importance[0][(3, 1)], importance[0][(3, 6)]);
        assert!(left > 4.0 && right < 1.1, "{left} and {right}");
        // Nothing depends on the frames that are encoded last.
        assert!(importance[1].data().iter().all(|&value| value == 1.0));
        // The last frame of the group matters more if there is another group.
        assert!(find(true)[8][(3, 1)] > importance[8][(3, 1)] + 3.0);

        let steps = choose_steps(&importance[0], 10.0);
        assert_eq!((steps.rows(), steps.columns()), (0..2, 0..2));
        assert!(steps[(0, 0)] < 0.75 * steps[(0, 1)] && steps[(0, 1)] < 10.0);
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
