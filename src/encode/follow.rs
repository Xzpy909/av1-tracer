//! Follows the blocks of a frame into others, so that all of them can be mixed.
//!
//! With noise, some places nearby always look a bit more similar by chance, most of all to small
//! parts. A mix with these would blur the frame. So a block moves as a whole, and it is only split
//! where its parts clearly move in other ways.

use super::frame::Original;
use super::motion::{find_place, guess_motion, Guesses, MovedBlock, Offset};
use crate::block::Mv;
use crate::predict::inter::{predict, Area, Buffers, Motion, Scale, Source, ToSamples, SHARP};
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd};
use crate::tables::interpolation::SUBPEL_FILTERS;
use std::borrow::Cow;

/// The smallest parts of a block have so many luma samples on each side.
pub(super) const SIZE: usize = 16;

/// A block has so many of them on each side.
pub(super) const COUNT: usize = 4;

/// The size of a block in luma samples.
pub(super) const WHOLE: usize = COUNT * SIZE;

/// If the mean squared difference between samples with 8 bits is not above this, a block is not
/// split. There would not be much to gain, but something to lose.
const ENOUGH: f32 = 2.0;

/// The parts of a block get their own motion if this makes the error so many times as large.
const SPLIT: f32 = 0.8;

/// A block goes on like before, without a search, if its error gets at most so many times as large.
const GOES_ON: f32 = 1.1;

/// The slopes only tell what happens close to a place, so a step in units of 1/8 sample is not
/// larger than this.
const LONGEST_STEP: f32 = 12.0;

/// So many steps are made at most.
const MAX_STEPS: usize = 2;

/// Vectors are not longer than this in each direction.
const LONGEST: f32 = 16000.0;

/// The samples of a block and those behind them, and the distance between its rows.
pub(super) type Samples<'a> = (&'a [u16], usize);

/// The frames on one side of another one, from the closest one on.
pub(super) struct Side<'a> {
    pub frames: Vec<&'a Original>,
    /// How things seem to move to each of them from the one before it, or the other way round.
    steps: Vec<Option<Cow<'a, Guesses>>>,
    is_reversed: bool,
}

impl<'a> Side<'a> {
    /// The frames before another one.
    pub fn before(original: &'a Original, frames: Vec<&'a Original>) -> Self {
        let others = [original].into_iter().chain(frames.iter().copied()).take(frames.len());
        let steps = others.map(|frame| frame.motion.as_ref().map(Cow::Borrowed)).collect();
        Side { frames, steps, is_reversed: false }.with_first_step(original)
    }

    /// The frames after another one.
    pub fn after(original: &'a Original, frames: Vec<&'a Original>) -> Self {
        let steps = frames.iter().map(|frame| frame.motion.as_ref().map(Cow::Borrowed)).collect();
        Side { frames, steps, is_reversed: true }.with_first_step(original)
    }

    /// Without the first step there is nothing to start with, so this also finds it if things move
    /// too far for a quick look.
    fn with_first_step(mut self, original: &Original) -> Self {
        if let (Some(first), Some(step @ None)) = (self.frames.first(), self.steps.first_mut()) {
            let mut motion = guess_motion(&original.luma, &first.luma);
            if self.is_reversed {
                motion.data_mut().iter_mut().for_each(|(y, x)| (*y, *x) = (-*y, -*x));
            }
            *step = Some(Cow::Owned(motion));
        }
        self
    }

    /// Guesses where the luma sample at a position is in the frame that is `to` frames away, if its
    /// offset in the one that is `from` frames away is known.
    fn guess(&self, position: [usize; 2], mut offset: Offset, [from, to]: [usize; 2]) -> Offset {
        for step in self.steps[from..to].iter().flatten() {
            let block = |position: usize, offset: i32, count: usize| {
                let place = (position as i32 + offset).max(0);
                (place as usize / SIZE).min(count - 1)
            };
            let row = block(position[0], offset.0, step.rows().end);
            let column = block(position[1], offset.1, step.columns().end);
            let (y, x) = step[(row, column)];
            let sign = if self.is_reversed { -1 } else { 1 };
            offset = (offset.0 + sign * y, offset.1 + sign * x);
        }
        offset
    }
}

/// Where a block is in another frame.
#[derive(Clone, Copy)]
pub(super) struct Place {
    /// How each part has moved.
    pub parts: [[Mv; COUNT]; COUNT],
    /// How many frames away the other one is, or 0 if nothing is known yet.
    pub steps: usize,
    /// The lowest squared error in this frame and in those that are closer.
    error: f32,
}

impl Place {
    pub const UNKNOWN: Self =
        Place { parts: [[Mv::ZERO; COUNT]; COUNT], steps: 0, error: f32::INFINITY };

    /// The motion of the block, if it is the same in all parts.
    fn whole(&self) -> Option<Mv> {
        let parts = self.parts.as_flattened();
        parts.iter().all(|&mv| mv == parts[0]).then_some(parts[0])
    }

    /// Where something is so many frames away, if it goes on like this.
    fn go_on(&self, mv: Mv, steps: usize) -> Mv {
        let scale = steps as f32 / self.steps as f32;
        let [row, col] = [mv.row, mv.col]
            .map(|distance| (scale * f32::from(distance)).clamp(-LONGEST, LONGEST).round() as i32);
        Mv::new(row, col)
    }
}

/// A part of a block, or all of it, in luma samples of the frame.
#[derive(Clone, Copy)]
struct Part {
    row: usize,
    column: usize,
    size: usize,
}

/// Finds blocks of a frame in others, and predicts them from there.
pub(super) struct Follower<'a> {
    original: &'a Original,
    buffers: Buffers<u16>,
    /// The luma samples from the last place, and those from the best one so far. The rows of the
    /// latter have `WHOLE` samples.
    attempt: Vec<u16>,
    best: Vec<u16>,
    /// The same for blocks that have moved by whole samples. These are not copied.
    direct_attempt: Option<Samples<'a>>,
    direct_best: Option<Samples<'a>>,
}

/// A search for a block in another frame.
struct Search<'a> {
    other: &'a Original,
    block: (usize, usize),
    /// Places to start from, for each part.
    starts: [[[Offset; 2]; COUNT]; COUNT],
    found: [[Mv; COUNT]; COUNT],
}

impl<'a> Follower<'a> {
    pub fn new(original: &'a Original) -> Self {
        let samples = vec![0; WHOLE * WHOLE];
        Follower {
            original,
            buffers: Buffers::for_size(WHOLE),
            attempt: samples.clone(),
            best: samples,
            direct_attempt: None,
            direct_best: None,
        }
    }

    /// Finds the block with this row and column in the frame that is so many steps away. `closer`
    /// is its place in one that is closer.
    pub fn find(
        &mut self,
        block: (usize, usize),
        side: &Side<'a>,
        steps: usize,
        closer: &Place,
    ) -> Place {
        let other = side.frames[steps - 1];
        if let (1.., Some(mv)) = (closer.steps, closer.whole()) {
            let part = Part { row: block.0 * WHOLE, column: block.1 * WHOLE, size: WHOLE };
            let (mv, error) = self.refine(other, part, [closer.go_on(mv, steps)]);
            if error < GOES_ON * closer.error {
                let error = error.min(closer.error);
                return Place { parts: [[mv; COUNT]; COUNT], steps, error };
            }
        }
        let starts = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let mv = closer.parts[i][j];
                let middle = |block: usize, part: usize| block * WHOLE + part * SIZE + SIZE / 2;
                let position = [middle(block.0, i), middle(block.1, j)];
                let guess = side.guess(position, nearest(mv), [closer.steps, steps]);
                let same = if closer.steps > 0 { nearest(closer.go_on(mv, steps)) } else { guess };
                [guess, same]
            })
        });
        let mut search = Search { other, block, starts, found: closer.parts };
        let error = self.find_part(&mut search, (0, 0), COUNT, None);
        Place { parts: search.found, steps, error: error.min(closer.error) }
    }

    /// Finds the part that starts at a place in the block, and has so many of the smallest ones on
    /// each side. It can belong to a larger one with a known motion. Gives the squared error.
    fn find_part(
        &mut self,
        search: &mut Search<'a>,
        (i, j): (usize, usize),
        count: usize,
        whole: Option<Mv>,
    ) -> f32 {
        let (row, column) = search.block;
        let (row, column) = (row * WHOLE + i * SIZE, column * WHOLE + j * SIZE);
        let part = Part { row, column, size: count * SIZE };
        // The guess for a single small part is often wrong, so it also gets those next to it.
        let more = usize::from(count == 1);
        let around = |first: usize| first.saturating_sub(more)..(first + count + more).min(COUNT);
        let mut starts: Vec<Offset> = whole.map(nearest).into_iter().collect();
        for row in &search.starts[around(i)] {
            starts.extend(row[around(j)].as_flattened());
        }
        let moved = MovedBlock {
            place: (row as isize, column as isize),
            size: (part.size, part.size),
            current: &self.original.luma.planes[0],
            reference: &search.other.luma.planes[0],
            predicted: Mv::ZERO,
            prices: (1.0, 8.0),
        };
        let (y, x) = find_place(&moved, &starts).offset;
        let start = Mv::new(8 * y, 8 * x);
        let (best, error) = self.refine(search.other, part, [start].into_iter().chain(whole));
        let unit = f32::from(1u16 << (self.original.picture.bit_depth - 8)).powi(2);
        if count > 1 && error > ENOUGH * unit * part.size.pow(2) as f32 {
            let samples = (self.best.clone(), self.direct_best);
            let half = count / 2;
            let parts: f32 = [(0, 0), (0, half), (half, 0), (half, half)]
                .map(|(y, x)| self.find_part(search, (i + y, j + x), half, Some(best)))
                .iter()
                .sum();
            if parts < SPLIT * error {
                return parts;
            }
            (self.best, self.direct_best) = samples;
        }
        for row in &mut search.found[i..i + count] {
            row[j..j + count].fill(best);
        }
        error
    }

    /// Finds the best place of a part between the samples, and the squared error there. It starts at
    /// the best one of some places. The slopes in both frames tell how far it is away.
    fn refine(
        &mut self,
        other: &'a Original,
        part: Part,
        starts: impl IntoIterator<Item = Mv>,
    ) -> (Mv, f32) {
        let (mut best, mut lowest, mut step) = (Mv::ZERO, f32::INFINITY, Mv::ZERO);
        for mv in starts {
            let (error, next) = self.look_at(other, part, mv);
            if error < lowest {
                (best, lowest, step) = (mv, error, next);
                self.keep(part);
            }
        }
        for _ in 0..MAX_STEPS {
            if step == Mv::ZERO {
                break;
            }
            let mv = Mv::new((best.row + step.row).into(), (best.col + step.col).into());
            let (error, next) = self.look_at(other, part, mv);
            if error >= lowest {
                break;
            }
            (best, lowest, step) = (mv, error, next);
            self.keep(part);
        }
        (best, lowest)
    }

    /// Predicts the luma samples of a part that moves like this. Gives the squared error, and how
    /// much further the part seems to have moved.
    fn look_at(&mut self, other: &'a Original, part: Part, mv: Mv) -> (f32, Mv) {
        let Part { row, column, size } = part;
        let (width, height) = (size, size);
        let area = Area { plane: 0, row, column, width, height, shift_x: 0, shift_y: 0 };
        self.direct_attempt = samples_at(other, &area, mv);
        let found = self.direct_attempt.unwrap_or_else(|| {
            let (attempt, buffers) = (&mut self.attempt[..size * size], &mut self.buffers);
            predict_samples(other, &area, mv, buffers, attempt, size);
            (attempt, size)
        });
        let samples = &self.original.planes()[0];
        let samples = (samples.tail(row, column), samples.stride());
        let Slopes { down, across, both, down_change, across_change, change } =
            compare(samples, found, size);
        // In flat parts, noise should not lead anywhere.
        let (down, across) = (down + 16.0, across + 16.0);
        let whole = down * across - both * both;
        let y = (across * down_change - both * across_change) / whole;
        let x = (down * across_change - both * down_change) / whole;
        // The slopes are differences over two samples in two frames, and there are 8 units in one.
        let [y, x] =
            [y, x].map(|step| (4.0 * 8.0 * step).clamp(-LONGEST_STEP, LONGEST_STEP).round() as i32);
        // The filters between samples also remove some noise, so the error is smaller there even if
        // nothing fits better.
        (change * 2.0 / (1.0 + noise_left(mv)), Mv::new(y, x))
    }

    /// Keeps the samples from the last place.
    fn keep(&mut self, part: Part) {
        if part.size == WHOLE {
            self.direct_best = self.direct_attempt;
            if self.direct_best.is_none() {
                std::mem::swap(&mut self.best, &mut self.attempt);
            }
            return;
        }
        self.direct_best = None;
        let (samples, stride) = self.direct_attempt.unwrap_or((&self.attempt, part.size));
        let start = part.row % WHOLE * WHOLE + part.column % WHOLE;
        let rows = self.best[start..].chunks_mut(WHOLE).zip(samples.chunks(stride));
        for (best, samples) in rows.take(part.size) {
            best[..part.size].copy_from_slice(&samples[..part.size]);
        }
    }

    /// The luma samples from the place where the last block was found.
    pub fn luma(&self) -> Samples<'_> {
        self.direct_best.unwrap_or((&self.best, WHOLE))
    }

    /// Predicts the samples of a block in a color plane from another frame. `room` is for those that
    /// are not there just like that.
    pub fn color<'b>(
        &mut self,
        block: (usize, usize),
        other: &'a Original,
        place: &Place,
        plane: usize,
        room: &'b mut [u16],
    ) -> Samples<'b>
    where
        'a: 'b,
    {
        let area = area_of(other, plane, block);
        let stride = area.width;
        if let Some(mv) = place.whole() {
            return samples_at(other, &area, mv).unwrap_or_else(|| {
                predict_samples(other, &area, mv, &mut self.buffers, room, stride);
                (room, stride)
            });
        }
        let (width, height) = (area.width / COUNT, area.height / COUNT);
        for (i, parts) in place.parts.iter().enumerate() {
            for (j, &mv) in parts.iter().enumerate() {
                let (row, column) = (area.row + i * height, area.column + j * width);
                let part = Area { row, column, width, height, ..area };
                let room = &mut room[i * height * stride + j * width..];
                predict_samples(other, &part, mv, &mut self.buffers, room, stride);
            }
        }
        (room, stride)
    }

    /// Asks the processor to load what it takes to find a block in a frame, if it goes on like in a
    /// closer one.
    pub fn load_early(&self, block: (usize, usize), side: &Side, steps: usize, closer: &Place) {
        if closer.steps > 0 {
            let other = side.frames[steps - 1];
            let mv = closer.go_on(closer.parts[0][0], steps);
            for plane in 0..other.planes().len() {
                let area = area_of(other, plane, block);
                Source::<u16>::new(&other.picture, plane).load_early(&area, area.height, mv);
            }
        }
    }
}

/// The closest place by whole samples.
fn nearest(mv: Mv) -> Offset {
    ((i32::from(mv.row) + 4) >> 3, (i32::from(mv.col) + 4) >> 3)
}

/// Where a block is in one of the planes of a frame.
pub(super) fn area_of(frame: &Original, plane: usize, (row, column): (usize, usize)) -> Area {
    let (shift_x, shift_y) = frame.picture.shifts(plane);
    let (width, height) = (WHOLE >> shift_x, WHOLE >> shift_y);
    let (row, column) = (row * height, column * width);
    Area { plane, row, column, width, height, shift_x, shift_y }
}

/// The samples of an area that has moved like this, if they are in the other frame just like that.
fn samples_at<'a>(other: &'a Original, area: &Area, mv: Mv) -> Option<Samples<'a>> {
    let samples = &other.planes()[area.plane];
    let start = |position: usize, distance: i16, shift: usize, size: usize, end: usize| {
        let is_whole = distance & ((8 << shift) - 1) == 0;
        let start = position.checked_add_signed(isize::from(distance >> (3 + shift)))?;
        (is_whole && start + size <= end).then_some(start)
    };
    let row = start(area.row, mv.row, area.shift_y, area.height, samples.rows().end)?;
    let column = start(area.column, mv.col, area.shift_x, area.width, samples.stride())?;
    Some((samples.tail(row, column), samples.stride()))
}

/// Predicts the samples of an area from another frame.
fn predict_samples(
    other: &Original,
    area: &Area,
    mv: Mv,
    buffers: &mut Buffers<u16>,
    output: &mut [u16],
    stride: usize,
) {
    let motion = Motion { area, rows: area.height, mv, scale: Scale::NONE, filters: [SHARP; 2] };
    let bit_depth = other.picture.bit_depth;
    let mut source = Source::new(&other.picture, area.plane);
    predict(&mut source, &motion, bit_depth, buffers, ToSamples::new(bit_depth), output, stride);
}

/// Sums over the samples of a part, from both frames. A slope is the difference between the samples
/// on both sides, in both frames together.
struct Slopes {
    /// The squares of the slopes from above to below, and from left to right.
    down: f32,
    across: f32,
    /// The products of both.
    both: f32,
    /// Their products with the differences between the frames.
    down_change: f32,
    across_change: f32,
    /// The squares of these differences.
    change: f32,
}

dispatch! {
    /// Compares a square part of a frame with the samples from another one.
    fn compare(samples: Samples, other: Samples, size: usize) -> Slopes = compare_with;
}

#[inline(always)]
fn compare_with(simd: impl Simd, samples: Samples, other: Samples, size: usize) -> Slopes {
    // Every second row of a large part is enough.
    match size {
        SIZE => compare_rows::<SIZE, 1>(simd, samples, other),
        WHOLE => compare_rows::<WHOLE, 2>(simd, samples, other),
        _ => compare_rows::<{ 2 * SIZE }, 2>(simd, samples, other),
    }
}

/// Compares every `STEP`-th row of a part with `N` samples on each side.
#[inline(always)]
fn compare_rows<const N: usize, const STEP: usize>(
    simd: impl Simd,
    a: Samples,
    b: Samples,
) -> Slopes {
    const WIDTH: usize = 16;
    /// With 12 bits, the sums of more rows would not fit into 32 bits.
    const ROWS: usize = 4;
    let simd = simd.eight();
    let (a, b) = (Rows::<_, N>::new(a, N), Rows::<_, N>::new(b, N));
    let mut sums = [0.0; 6];
    for first in (0..N).step_by(ROWS * STEP) {
        let mut totals = [simd.ints(0); 6];
        for y in (first..first + ROWS * STEP).step_by(STEP) {
            let (above, below) = (y.saturating_sub(1), (y + 1).min(N - 1));
            let (above, below) = ([a.row(above), b.row(above)], [a.row(below), b.row(below)]);
            let (a, b) = (a.row(y), b.row(y));
            let (mut down, mut across, mut change) = ([0; N], [0; N], [0; N]);
            for x in 0..N {
                down[x] = (below[0][x] as i16 - above[0][x] as i16)
                    + (below[1][x] as i16 - above[1][x] as i16);
                change[x] = a[x] as i16 - b[x] as i16;
            }
            for x in 1..N - 1 {
                across[x] =
                    (a[x + 1] as i16 - a[x - 1] as i16) + (b[x + 1] as i16 - b[x - 1] as i16);
            }
            for x in (0..N).step_by(WIDTH) {
                let [down, across, change] = [&down, &across, &change]
                    .map(|values| simd.load_shorts::<i16, WIDTH>(&values[x..]));
                let products = [
                    (down, down),
                    (across, across),
                    (down, across),
                    (down, change),
                    (across, change),
                    (change, change),
                ];
                for (total, (a, b)) in totals.iter_mut().zip(products) {
                    *total = *total + a.multiply_pairs(b);
                }
            }
        }
        for (sum, total) in sums.iter_mut().zip(totals) {
            let mut lanes = [0; WIDTH / 2];
            total.store(&mut lanes);
            *sum += lanes.iter().map(|&lane| lane as f32).sum::<f32>();
        }
    }
    let [down, across, both, down_change, across_change, change] =
        sums.map(|sum| STEP as f32 * sum);
    Slopes { down, across, both, down_change, across_change, change }
}

/// How much of the variance of noise is left after filters have moved samples like this.
pub(super) fn noise_left(mv: Mv) -> f32 {
    let [y, x] = [mv.row, mv.col].map(|distance| {
        let filter = SUBPEL_FILTERS[SHARP as usize][2 * usize::from(distance as u16 & 7)];
        filter.iter().map(|&tap| (f32::from(tap) / 128.0).powi(2)).sum::<f32>()
    });
    y * x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};
    use crate::frame::Frame;
    use crate::grid::Grid;
    use crate::header::{ChromaLayout, ColorInfo};
    use crate::simd::with_all_vectors;
    use crate::threads::Threads;

    const SIDE: usize = 3 * WHOLE;

    /// Adds noise to a picture, which is different each time.
    fn with_noise(picture: &Grid<u16>, random: &mut Random) -> Original {
        let mut picture = picture.clone();
        for sample in picture.data_mut() {
            *sample = 20 + *sample / 2 + random.below(9) as u16;
        }
        part(&picture, 0, 0, SIDE)
    }

    /// Follows all blocks of a frame into those after it, and gives the motion to the last one.
    fn follow(frame: &Original, others: &[Original]) -> Grid<Mv> {
        let side = Side::after(frame, others.iter().collect());
        let mut follower = Follower::new(frame);
        let mut output = Grid::new(0..SIDE / SIZE, 0..SIDE / SIZE, Mv::ZERO);
        for block in (0..9).map(|i| (i / 3, i % 3)) {
            let place = (1..=others.len())
                .fold(Place::UNKNOWN, |closer, steps| follower.find(block, &side, steps, &closer));
            for (i, parts) in place.parts.iter().enumerate() {
                let columns = block.1 * COUNT..(block.1 + 1) * COUNT;
                output.row_mut(block.0 * COUNT + i, columns).copy_from_slice(parts);
            }
        }
        output
    }

    /// Nothing moves, but each frame has its own noise.
    #[test]
    fn noise_does_not_move_things() {
        let mut random = Random::new(1);
        let picture = rectangles(SIDE, &mut random);
        let [frame, others @ ..] = [0; 4].map(|_| with_noise(&picture, &mut random));
        let found = follow(&frame, &others);
        let moving = found.data().iter().filter(|&&mv| mv != Mv::ZERO).count();
        assert!(moving < found.data().len() / 20, "{moving} parts move");
    }

    /// A thing in the picture moves, and everything else stays in its place.
    #[test]
    fn parts_can_move_on_their_own() {
        let mut random = Random::new(2);
        let [picture, thing] = [0; 2].map(|_| rectangles(SIDE, &mut random));
        // This covers only parts of the blocks.
        let (rows, columns) = (48..112, 80..144);
        let [frame, others @ ..] = [(0, 0), (5, 11), (10, 22)].map(|(y, x)| {
            let mut picture = picture.clone();
            for row in rows.clone() {
                let columns = columns.start + x..columns.end + x;
                let samples = thing.row(row, 0..columns.len());
                picture.row_mut(row + y, columns).copy_from_slice(samples);
            }
            with_noise(&picture, &mut random)
        });
        for count in 1..=others.len() {
            let found = follow(&frame, &others[..count]);
            let is_part = |row: usize, column: usize| {
                rows.contains(&(row * SIZE)) && columns.contains(&(column * SIZE))
            };
            // Noise can move the best place by a fraction of a sample.
            let close = |(y, x): (i16, i16), part: bool| {
                let parts = found.rows().flat_map(|row| found.columns().map(move |i| (row, i)));
                let parts = parts.filter(|&(row, column)| is_part(row, column) == part);
                let is_close = |mv: Mv| (mv.row - 8 * y).abs().max((mv.col - 8 * x).abs()) < 4;
                parts.filter(|&place| is_close(found[place])).count()
            };
            let moved = close((5 * count as i16, 11 * count as i16), true);
            assert!(moved > 13, "only {moved} of 16 parts move over {count} frames");
            // In the other frames, some of the parts around it are hidden.
            let still = close((0, 0), false);
            assert!(still > 100, "only {still} of 128 parts stay for {count} frames");
        }
    }

    /// Everything moves with the same speed, so blocks are found far away, and then not copied.
    #[test]
    fn motion_goes_on() {
        let picture = rectangles(2 * SIDE, &mut Random::new(3));
        let [frame, others @ ..] =
            [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|i| part(&picture, 40 + 5 * i, 90 - 7 * i, SIDE));
        let side = Side::after(&frame, others.iter().collect());
        let (mut follower, mut place) = (Follower::new(&frame), Place::UNKNOWN);
        for steps in [1, 2, 5, 8] {
            place = follower.find((1, 1), &side, steps, &place);
            let distance = steps as i32;
            assert_eq!(place.whole(), Some(Mv::new(-40 * distance, 56 * distance)));
            let (samples, stride) = follower.luma();
            assert_eq!(stride, others[0].planes()[0].stride());
            for (i, samples) in samples.chunks(stride).enumerate().take(WHOLE) {
                let columns = WHOLE..2 * WHOLE;
                assert_eq!(samples[..WHOLE], *frame.planes()[0].row(WHOLE + i, columns), "row {i}");
            }
        }
    }

    #[test]
    fn samples_are_only_predicted_if_they_have_to_be() {
        let mut random = Random::new(4);
        let layout = ChromaLayout::Yuv420;
        let planes = [SIDE, SIDE / 2, SIDE / 2]
            .map(|side| (0..side * side).map(|_| random.below(256) as u16).collect::<Vec<u16>>());
        let planes = planes.each_ref().map(|plane| &plane[..]);
        let frame = Frame::new(SIDE, SIDE, 8, layout, ColorInfo::default(), &planes).unwrap();
        let frame = Original::new(&frame, &Threads::new(1));
        let mut buffers = Buffers::for_size(WHOLE);
        for (mv, are_there) in
            [((0, 0), [true; 2]), ((-16, 32), [true; 2]), ((8, 16), [true, false])]
        {
            for plane in 0..3 {
                let (area, mv) = (area_of(&frame, plane, (1, 1)), Mv::new(mv.0, mv.1));
                let found = samples_at(&frame, &area, mv);
                assert_eq!(found.is_some(), are_there[usize::from(plane > 0)], "{mv:?} in {plane}");
                let Some((samples, stride)) = found else { continue };
                let mut predicted = vec![0; WHOLE * WHOLE];
                predict_samples(&frame, &area, mv, &mut buffers, &mut predicted, WHOLE);
                let rows = samples.chunks(stride).zip(predicted.chunks(WHOLE)).take(area.height);
                rows.for_each(|(a, b)| assert_eq!(a[..area.width], b[..area.width]));
            }
        }
        // Outside of the frame, the samples at its edge are repeated.
        let area = area_of(&frame, 0, (0, 2));
        assert!(samples_at(&frame, &area, Mv::new(-8, 0)).is_none());
        assert!(samples_at(&frame, &area, Mv::new(0, 8)).is_none());
    }

    /// Sums like those from `compare`, but without any vectors.
    fn plain_sums(a: &[u16], b: &[u16], size: usize) -> [i64; 6] {
        let step = if size == SIZE { 1 } else { 2 };
        let sample = |samples: &[u16], y: usize, x: usize| i64::from(samples[y * WHOLE + x]);
        let mut sums = [0; 6];
        for y in (0..size).step_by(step) {
            for x in 0..size {
                let difference = |from: (usize, usize), to: (usize, usize)| -> i64 {
                    [a, b]
                        .map(|samples| {
                            sample(samples, to.0, to.1) - sample(samples, from.0, from.1)
                        })
                        .iter()
                        .sum()
                };
                let down = difference((y.saturating_sub(1), x), ((y + 1).min(size - 1), x));
                let is_inside = (1..size - 1).contains(&x);
                let across = if is_inside { difference((y, x - 1), (y, x + 1)) } else { 0 };
                let change = sample(a, y, x) - sample(b, y, x);
                let products = [
                    down * down,
                    across * across,
                    down * across,
                    down * change,
                    across * change,
                    change * change,
                ];
                for (sum, product) in sums.iter_mut().zip(products) {
                    *sum += step as i64 * product;
                }
            }
        }
        sums
    }

    fn check_sums(simd: impl Simd, a: &[u16], b: &[u16], size: usize, expected: &[i64; 6]) {
        let Slopes { down, across, both, down_change, across_change, change } =
            compare_with(simd, (a, WHOLE), (b, WHOLE), size);
        let sums = [down, across, both, down_change, across_change, change];
        let largest =
            expected.iter().fold(1.0, |largest: f32, &sum| largest.max((sum as f32).abs()));
        for (sum, &expected) in sums.iter().zip(expected) {
            assert!((sum - expected as f32).abs() < 1e-5 * largest, "{sums:?} for {size}");
        }
    }

    #[test]
    fn slopes_are_the_same_with_all_vectors() {
        let mut random = Random::new(5);
        let noise = [0; 2].map(|_| -> Vec<u16> {
            (0..WHOLE * WHOLE).map(|_| random.below(4096) as u16).collect()
        });
        // The largest slopes that there can be, from above to below and from left to right
        let [down, across] = [WHOLE, 1].map(|distance| -> Vec<u16> {
            (0..WHOLE * WHOLE).map(|i| (i / distance % WHOLE / 2 % 2) as u16 * 4095).collect()
        });
        for [a, b] in [[&noise[0], &noise[1]], [&down, &down], [&across, &across], [&down, &across]]
        {
            for size in [SIZE, 2 * SIZE, WHOLE] {
                let expected = plain_sums(a, b, size);
                with_all_vectors!(check_sums(a, b, size, &expected));
            }
        }
    }
}
