//! Finds out how much later frames depend on each part of a frame.
//!
//! Detail that is lost in a frame is also missing in all frames that are predicted from it, unless
//! they get it with new bits. So bits for things that stay the same for a while bring more than
//! those for things that are only seen once.

use super::frame::Original;
use super::group::{steps, Step, BASE_LEVEL, GROUP_SIZE};
use super::logarithm::{exp2, log2};
use super::motion::{find_place, guess_motion, Guesses, MovedBlock, Offset};
use super::pyramid::difference_from_average;
use super::quality::geometric_average;
use crate::block::Mv;
use crate::grid::Grid;
use crate::header::FrameSize;
use crate::threads::Threads;
use std::borrow::Cow;
use std::sync::Arc;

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
    /// How much the block differs from each of them, see `relative_error`.
    errors: [f32; 2],
}

/// How a block differs from a frame that can be many frames before.
#[derive(Clone, Copy, Default)]
struct Change {
    offset: Offset,
    /// If this is 1, half of the detail that was lost in the other frame is also missing here.
    error: f32,
}

/// So many frames after a group show how long things stay.
pub(super) const LOOK_AHEAD: usize = GROUP_SIZE;

/// The frames that follow after a group in the same scene.
pub(super) struct Later {
    /// How the last frame of the next group differs from that of the group.
    next: Grid<Change>,
    /// How it differs from the frame before the group.
    across: Grid<Change>,
    /// The number of frames of the next group.
    known: usize,
    /// How many frames the next group has, and how many follow after that. A full group is 1.
    parts: [f32; 2],
    /// How the frames of the next group depend on each other. Without this, they are expected to do
    /// the same as those of the group before.
    group: Option<Comparison>,
}

/// How the frames of a group depend on each other.
pub(super) struct Comparison {
    /// The number of blocks in a column and in a row.
    size: (usize, usize),
    /// All frames after the one before the group, in the order in which they are encoded.
    frames: Vec<(Position, Grid<Dependence>)>,
}

impl Comparison {
    /// Compares the frames of a group. The first one is that before the group. `shares` are those of
    /// a fade, see `group::steps`, and `step` is the size of the steps between levels, in samples
    /// with 8 bits.
    pub fn new(frames: &[&Original], shares: &[f32], step: f32, threads: &Threads) -> Self {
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
            frames: threads.in_parallel(positions(frames.len() - 1, shares), compare),
        }
    }

    /// Finds out how important the parts of the frames are. The first ones are those of the frame
    /// before the group. The scene can end with the group, or go on.
    pub fn importance(&self, later: Option<&Later>) -> Vec<Importance> {
        let mut importance = self.unimportant();
        // Frames that are encoded late depend on earlier ones.
        for (i, (position, blocks)) in self.frames.iter().enumerate().rev() {
            let mut own = std::mem::take(&mut importance[position.index]);
            let later = later.filter(|_| i == 0);
            let all = later.map(|later| later.look_ahead(&mut own, &importance[0], blocks));
            self.pass_on(i, all.as_ref().unwrap_or(&own), &mut importance);
            if i > 0 {
                self.ignore_noise(position, blocks, &mut own);
            }
            importance[position.index] = own;
        }
        importance
    }

    /// The importance of the frame before the group, if the last frame of the group has `more` of it
    /// than only for the group.
    fn first_importance(&self, more: Option<&Importance>) -> Importance {
        let mut importance = self.unimportant();
        for (i, (position, _)) in self.frames.iter().enumerate().rev() {
            let mut own = std::mem::take(&mut importance[position.index]);
            if let Some(more) = more.filter(|_| i == 0) {
                own.data_mut().iter_mut().zip(more.data()).for_each(|(own, more)| *own += more);
            }
            self.pass_on(i, &own, &mut importance);
        }
        importance.swap_remove(0)
    }

    /// The importance of all frames, as long as no others depend on them.
    fn unimportant(&self) -> Vec<Importance> {
        let (rows, columns) = self.size;
        vec![Grid::new(0..rows, 0..columns, 1.0); self.frames.len() + 1]
    }

    /// Makes other frames more important, because one is predicted from them. `own` tells how much
    /// that one matters. It is the one with the index `i` in the order in which they are encoded.
    fn pass_on(&self, i: usize, own: &Importance, importance: &mut [Importance]) {
        let (rows, columns) = self.size;
        let (position, blocks) = &self.frames[i];
        for place in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
            let block = &blocks[place];
            for (list, other) in position.others.iter().enumerate() {
                let amount = own[place] * block.shares[list];
                if let (Some(other), true) = (other, amount > 0.0) {
                    spread(&mut importance[*other], place, block.offsets[list], amount);
                }
            }
        }
    }

    /// Lowers the importance of a frame where most of what is new in it is noise. Frames that depend
    /// on it have other noise, so they get nothing from that. And everything else is already in the
    /// frames that this one is predicted from.
    fn ignore_noise(&self, position: &Position, blocks: &Grid<Dependence>, own: &mut Importance) {
        /// With this share of noise, nothing of the importance is left. If there is nothing but noise,
        /// the share is about the same.
        const LIMIT: f32 = 0.5;
        let Some(noise) = self.noise(position.index) else { return };
        for (i, own) in own.data_mut().iter_mut().enumerate() {
            let (errors, noise) = (blocks.data()[i].errors, noise.data()[i]);
            if noise.is_finite() {
                let share = noise / (errors[0].min(errors[1]).powi(2) + 1e-4);
                *own = 1.0 + (*own - 1.0) * (1.0 - (share / LIMIT).powi(2)).max(0.0);
            }
        }
    }

    /// Estimates how much noise is in the blocks of a frame, as the square of an error like those in
    /// `Dependence`. The frames right before and after it have about as much noise, but not the
    /// same, so it causes one half of the squared differences. If something moves or changes on one
    /// side, only the other side counts.
    fn noise(&self, index: usize) -> Option<Grid<f32>> {
        let (rows, columns) = self.size;
        let sides = self.frames.iter().filter_map(|(position, blocks)| {
            let is_next = position.index.abs_diff(index) == 1;
            let list = position.others.iter().position(|&other| is_next && other == Some(index))?;
            let [mut sums, mut counts] = [(); 2].map(|_| Grid::new(0..rows, 0..columns, 0.0));
            for place in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
                let Dependence { offsets, errors, .. } = blocks[place];
                spread(&mut sums, place, offsets[list], errors[list].powi(2));
                spread(&mut counts, place, offsets[list], 1.0);
            }
            for (sum, &count) in sums.data_mut().iter_mut().zip(counts.data()) {
                *sum = if count > 0.1 { 0.5 * *sum / count } else { f32::INFINITY };
            }
            Some(sums)
        });
        sides.reduce(|mut least, side| {
            for (least, &side) in least.data_mut().iter_mut().zip(side.data()) {
                *least = least.min(side);
            }
            least
        })
    }

    /// The frames that are predicted from the one with this index, and where their blocks are in
    /// it. The frame before the group has the index 0.
    pub fn dependents(&self, index: usize) -> Vec<(usize, Guesses)> {
        let find = |(position, blocks): &(Position, Grid<Dependence>)| {
            let list = position.others.iter().position(|&other| other == Some(index))?;
            let offsets = blocks.data().iter().map(|block| block.offsets[list]).collect();
            Some((position.index, Grid::from_data(blocks.rows(), blocks.columns(), offsets)))
        };
        self.frames.iter().filter_map(find).collect()
    }

    /// How much of each block in the frame with this index is new. This is 0 if the block looks the
    /// same as in one of the two frames that it is predicted from, and 1 if it is very different.
    pub fn new_parts(&self, index: usize) -> Grid<f32> {
        let mut frames = self.frames.iter();
        let (_, blocks) = frames.find(|(position, _)| position.index == index).expect("is known");
        let new = |block: &Dependence| 1.0 - share(block.errors[0].min(block.errors[1]));
        let new = blocks.data().iter().map(new).collect();
        Grid::from_data(blocks.rows(), blocks.columns(), new)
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
fn positions(count: usize, shares: &[f32]) -> Vec<Position> {
    let mut encoded = vec![0];
    let mut positions = Vec::new();
    for step in steps(count, shares) {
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

impl Later {
    /// Looks at the frames of the scene that follow after a group. The group ends with `last`, and
    /// `before` is the frame in front of it. There are `count` frames until the scene ends, and
    /// `next` are the first ones. `is_different` tells whether other things happen in them than in
    /// the group.
    pub fn new(
        [before, last]: [&Original; 2],
        next: &[Arc<Original>],
        count: usize,
        is_different: bool,
        step: f32,
        threads: &Threads,
    ) -> Option<Self> {
        let known = count.min(next.len()).min(LOOK_AHEAD);
        let end = &next[known.checked_sub(1)?];
        let group = is_different.then(|| {
            let frames = next[..known].iter().map(|frame| &**frame);
            let frames: Vec<&Original> = std::iter::once(last).chain(frames).collect();
            Comparison::new(&frames, &[], step, threads)
        });
        let part = |count: usize| count.min(GROUP_SIZE) as f32 / GROUP_SIZE as f32;
        let compare = |other: &Original| compare_with(end, other, step);
        let mut changes = threads.in_parallel(vec![last, before], compare).into_iter();
        let (next, across) = (changes.next()?, changes.next()?);
        Some(Later { next, across, known, parts: [part(known), part(count - known)], group })
    }

    /// The frames that will be predicted from the last one of the group, as far as they have been
    /// compared with it. Each one comes with the number of frames until then, and with the places of
    /// its blocks in the last one.
    pub fn dependents(&self) -> Vec<(usize, Guesses)> {
        if let Some(group) = &self.group {
            return group.dependents(0);
        }
        let offsets = self.next.data().iter().map(|change| change.offset).collect();
        vec![(self.known, Grid::from_data(self.next.rows(), self.next.columns(), offsets))]
    }

    /// Changes the importance of the last frame of a group, so that it is not only for the group.
    /// `first` is the importance of the frame before the group, and `blocks` tells how the last frame
    /// depends on that. The result is what all later frames take from the last one. That is what
    /// matters for the frame before the group, because the last frame passes on what it gets from
    /// there.
    ///
    /// The last frame itself only has to be better than others where something is new and stays.
    /// Then the last frame of the next group is closer to this one than to the frame before the
    /// group. If both are as far away, the difference is noise, or it goes away soon. Where nothing
    /// changes, all detail should come from the frame before the group.
    fn look_ahead(
        &self,
        own: &mut Importance,
        first: &Importance,
        blocks: &Grid<Dependence>,
    ) -> Importance {
        let all = match &self.group {
            Some(group) => self.add_group(own, group),
            None => self.add_same_group(own, first),
        };
        for (i, (own, all)) in own.data_mut().iter_mut().zip(all.data()).enumerate() {
            let [next, across] = [&self.next, &self.across].map(|changes| changes.data()[i].error);
            let new = 1.0 - ((next + 0.02) / (across + 0.02)).powi(4);
            *own += new.max(0.0) * (all - *own);
            let Dependence { offsets, shares, .. } = blocks.data()[i];
            if offsets[0] == (0, 0) {
                let changed = 1.0 - shares[0];
                *own = 1.0 + (*own - 1.0) * changed / (changed + 0.1 * shares[0]);
            }
        }
        all
    }

    /// Adds what all later frames take from the last one of a group, where `own` is for those of the
    /// group itself. This looks at how the frames of the next group depend on each other.
    fn add_group(&self, own: &Importance, group: &Comparison) -> Importance {
        // There may be another group after the next one. It is not known, but these two are often
        // similar.
        let mut more = group.first_importance(None);
        more.data_mut().iter_mut().for_each(|value| *value = self.parts[1] * (*value - 1.0));
        let mut all = group.first_importance(Some(&more));
        all.data_mut().iter_mut().zip(own.data()).for_each(|(all, own)| *all += own - 1.0);
        all
    }

    /// The same if all groups are expected to be similar. `first` is the importance of the frame
    /// before the group.
    fn add_same_group(&self, own: &Importance, first: &Importance) -> Importance {
        // What the frames of its own group and those of the next one take from the last frame of a
        // group
        let start = |[this, next]: [f32; 2]| {
            let mut start = own.clone();
            for (value, first) in start.data_mut().iter_mut().zip(first.data()) {
                *value = 1.0 + this * (*value - 1.0) + next * (first - 1.0);
            }
            start
        };
        let mut all = start([1.0, self.parts[0]]);
        let next = start(self.parts);
        for (row, column) in next.rows().flat_map(|row| next.columns().map(move |i| (row, i))) {
            let (place, change) = ((row, column), self.next[(row, column)]);
            let share = share(change.error);
            // There may be another group after the next one.
            let amount = next[place] * (1.0 + self.parts[1] * share);
            spread(&mut all, place, change.offset, share * amount);
        }
        all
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
        let share = share(relative_error(best, step));
        let shares = parts.map(|part| part * share);
        let errors = costs.map(|cost| relative_error(cost, step));
        output[(row, column)] = Dependence { offsets, shares, errors };
    }
    output
}

/// How large the differences in a block are, compared with those that get lost with other small
/// details. `cost` comes from `find_motion`.
fn relative_error(cost: f32, step: f32) -> f32 {
    1.25 * cost / (SIZE * SIZE) as f32 / (0.25 * step)
}

/// Which part of the lost detail of another frame is also missing in a block with such an error.
/// Small differences are lost too, so everything stays as it is in the other frame. Larger ones are
/// replaced.
fn share(error: f32) -> f32 {
    1.0 / (1.0 + error * error)
}

/// Finds out how the blocks of a frame differ from one that can be many frames before.
fn compare_with(frame: &Original, other: &Original, step: f32) -> Grid<Change> {
    let guesses = guess_motion(&frame.luma, &other.luma);
    let size = &frame.picture.size;
    let (rows, columns) = (size.height.div_ceil(SIZE), size.width.div_ceil(SIZE));
    let mut output = Grid::new(0..rows, 0..columns, Change::default());
    for place in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
        let (offset, cost) = find_motion(frame, other, &guesses, place);
        output[place] = Change { offset, error: relative_error(cost, step) };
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
    let block = MovedBlock {
        place: ((row * SIZE) as isize, (column * SIZE) as isize),
        size: (SIZE, SIZE),
        current: &frame.luma.planes[0],
        reference: &other.luma.planes[0],
        predicted: Mv::ZERO,
        prices: (1.0, 2.0),
    };
    let found = find_place(&block, &[guesses[(row, column)]]);
    (found.offset, found.cost)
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
    raise(importance.clone(), level, [POWER; 2])
}

/// The same for the first and the last frame of a group, if it is known how many other frames can
/// use the fine detail of each block.
///
/// The importance only says which part of the other frames comes from this one. That is too much for
/// noise and for things that change slowly, and too little where nothing moves. But it does not miss
/// anything, so both are taken together.
pub(super) fn main_weights(importance: &Importance, counts: &Grid<f32>, level: usize) -> Grid<f32> {
    const POWERS: [f32; 2] = [0.55, 0.25];
    /// On average, the weights are at least this part of those without the counts. People see these
    /// frames too, and they should not be worse than others.
    const LEAST: f32 = 0.9;
    let mut both = importance.clone();
    for (value, count) in both.data_mut().iter_mut().zip(counts.data()) {
        *value = (*value * (1.0 + count)).sqrt();
    }
    let mut output = raise(both, level, POWERS);
    let least = LEAST * geometric_average(&weights(importance, level));
    let factor = (least / geometric_average(&output)).max(1.0);
    output.data_mut().iter_mut().for_each(|weight| *weight *= factor);
    output
}

/// The same for the other frames of a group. `new` tells how much of each block is new.
///
/// If nearly everything stays as it is, people look at the small part that does not, like a mouth
/// that moves. More data for this part costs little, and the whole frame looks better.
pub(super) fn middle_weights(importance: &Importance, new: &Grid<f32>, level: usize) -> Grid<f32> {
    /// Nothing else depends on most of these frames, but errors in them are visible too. So they count
    /// this much more.
    const MORE: f32 = 0.15;
    /// With so much noise, half of that is left. More data would only keep more of the noise, and the
    /// frames that others depend on have less of it anyway.
    const NOISE: f32 = 0.03;
    /// If less of the frame is new than this, the new part counts more.
    const USUAL: f32 = 0.3;
    /// It never counts more than so many times as much.
    const MOST: f32 = 3.0;
    let mut sorted = new.data().to_vec();
    // Most parts have nothing new but noise.
    let quarter = sorted.len() / 4;
    let noise = *sorted.select_nth_unstable_by(quarter, f32::total_cmp).1 / NOISE;
    let is_last = level > BASE_LEVEL + 1;
    let all = 1.0 + if is_last { MORE / (1.0 + noise * noise) } else { 0.0 };
    let part = new.data().iter().sum::<f32>() / new.data().len() as f32;
    let more = (USUAL / (part + 0.002)).sqrt().sqrt().clamp(1.0, MOST) - 1.0;
    let mut output = weights(importance, level);
    for (weight, new) in output.data_mut().iter_mut().zip(new.data()) {
        *weight *= all * (1.0 + more * new);
    }
    output
}

/// Turns the importance of blocks into weights. The powers are those for a block and for the
/// average of the frame.
fn raise(mut importance: Importance, level: usize, [own, all]: [f32; 2]) -> Grid<f32> {
    // Many more groups can depend on the last frame of a group than only the next one.
    let share = if level == BASE_LEVEL { 1.0 } else { 0.87 };
    let factor = share * exp2(all * log2(geometric_average(&importance)));
    for value in importance.data_mut() {
        *value = (factor * exp2(own * log2(*value))).max(1.0);
    }
    importance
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
        let comparison = Comparison::new(&frames, &[], 10.0, &Threads::new(2));
        let importance = comparison.importance(None);
        assert_eq!(importance.len(), frames.len());
        // All 8 frames after the first one depend on it, but many also on others.
        let (left, right) = (importance[0][(3, 1)], importance[0][(3, 6)]);
        assert!(left > 4.0 && right < 1.1, "{left} and {right}");
        // Nothing depends on the frames that are encoded last.
        assert!(importance[1].data().iter().all(|&value| value == 1.0));
        let weights = weights(&importance[0], 0);
        assert!(weights[(3, 1)] > 1.6 * weights[(3, 6)] && weights[(3, 6)] > 1.0);
    }

    /// A video with three parts. The first one always stays the same, the second one changes once in
    /// the first group, and the third one has other noise in each frame.
    #[test]
    fn new_things_that_stay_matter() {
        let mut random = Random::new(1);
        let picture = rectangles(192, &mut random);
        let mut frame = |i: usize| {
            let mut picture = picture.clone();
            for row in 0..192 {
                if i >= 9 {
                    picture.row_mut(row, 64..128).iter_mut().for_each(|sample| *sample ^= 255);
                }
                for sample in picture.row_mut(row, 128..192) {
                    *sample = *sample + 10 + random.below(8) as u16;
                }
            }
            Arc::new(part(&picture, 0, 0, 192))
        };
        let frames: Vec<Arc<Original>> = (0..1 + 2 * GROUP_SIZE).map(&mut frame).collect();
        let (group, next) = frames.split_at(1 + GROUP_SIZE);
        let group: Vec<&Original> = group.iter().map(|frame| &**frame).collect();
        let threads = &Threads::new(2);
        let comparison = Comparison::new(&group, &[], 10.0, threads);
        let look = |count: usize| {
            let later =
                Later::new([group[0], group[GROUP_SIZE]], next, count, false, 10.0, threads);
            let importance = comparison.importance(later.as_ref());
            [0, GROUP_SIZE].map(|i| [1, 6, 10].map(|column| importance[i][(5, column)]))
        };
        let [[same, before, _], [still, new, noise]] = look(GROUP_SIZE);
        // The frame before the group matters for everything that stays. The last frame of the group
        // only has to be better where something new stays.
        assert!(same > 2.0 * before, "{same} and {before}");
        assert!(new > 2.0 * still && new > 2.0 * noise, "{new}, {still} and {noise}");
        // If the scene goes on for longer, all of this matters even more, and less if it ends soon.
        let [[longer, ..], [_, longest, _]] = look(100);
        assert!(longer > 1.2 * same && longest > 1.2 * new, "{longer} and {longest}");
        let [[shorter, ..], [_, shortest, _]] = look(5);
        assert!(shorter < 0.8 * same && shortest < 0.7 * new, "{shorter} and {shortest}");
    }

    /// Each frame has its own noise on the left side. On the right side, most frames of the group show
    /// something else than those around it.
    #[test]
    fn noise_does_not_matter() {
        let mut random = Random::new(1);
        let pictures = [0; 2].map(|_| rectangles(192, &mut random));
        let mut frame = |i: usize| {
            let mut picture = pictures[usize::from((2..15).contains(&i))].clone();
            for row in 0..192 {
                let (noisy, clear) = (picture.row_mut(row, 0..96), pictures[0].row(row, 0..96));
                for (sample, &clear) in noisy.iter_mut().zip(clear) {
                    *sample = 10 + clear / 2 + random.below(9) as u16;
                }
            }
            part(&picture, 0, 0, 192)
        };
        let frames: Vec<Original> = (0..=GROUP_SIZE).map(&mut frame).collect();
        let frames: Vec<&Original> = frames.iter().collect();
        let importance = Comparison::new(&frames, &[], 10.0, &Threads::new(2)).importance(None);
        // Many others depend on the frame in the middle, and some on those in the middle of a half.
        for (index, least) in [(8, 5.0), (4, 1.5), (12, 1.5)] {
            let [noisy, new] = [2, 9].map(|column| importance[index][(5, column)]);
            assert!(new > least && noisy < 1.5 && noisy < 0.7 * new, "{index}: {noisy} and {new}");
        }
    }

    /// A part of the picture is different in each frame, and the rest stays the same, or only has
    /// other noise.
    #[test]
    fn small_new_parts_matter() {
        let mut random = Random::new(1);
        let picture = rectangles(192, &mut random);
        let mut weights = |size: usize, noise: usize| {
            let mut frame = |_| {
                let mut picture = picture.clone();
                for row in 0..192 {
                    for (column, sample) in picture.row_mut(row, 0..192).iter_mut().enumerate() {
                        let is_new = [row, column].iter().all(|i| (64..64 + size).contains(i));
                        let other = random.below(if is_new { 256 } else { noise + 1 }) as u16;
                        *sample = if is_new { other } else { *sample + other };
                    }
                }
                part(&picture, 0, 0, 192)
            };
            let frames: Vec<Original> = (0..=GROUP_SIZE).map(&mut frame).collect();
            let frames: Vec<&Original> = frames.iter().collect();
            let comparison = Comparison::new(&frames, &[], 10.0, &Threads::new(2));
            let (new, importance) = (comparison.new_parts(3), &comparison.importance(None)[3]);
            let weights = middle_weights(importance, &new, 4);
            [(5, 5), (1, 1)].map(|place| (new[place], weights[place]))
        };
        let [new, old] = weights(32, 0);
        assert!(new.0 > 0.9 && old.0 < 0.01, "{new:?} and {old:?}");
        assert!(new.1 > 1.6 * old.1 && old.1 > 1.1, "{new:?} and {old:?}");
        // If much is new, it gets no more than the rest.
        let [new, old] = weights(128, 0);
        assert!(new.1 < 1.01 * old.1 && old.1 > 1.1, "{new:?} and {old:?}");
        // Noise gets hardly more.
        let [new, old] = weights(32, 1);
        assert!(new.1 > 1.2 * old.1 && old.0 > 0.04 && old.1 < 1.08, "{new:?} and {old:?}");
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
