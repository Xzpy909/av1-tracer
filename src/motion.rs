//! Motion that is taken over from earlier frames.
//!
//! Each frame keeps a motion vector for every 8x8 luma samples. Assuming that things keep moving
//! at the same speed, these vectors show where the blocks of the next frames are likely to go.
//! Positions are in units of 8 luma samples.

use crate::block::{BlockInfo, Mv};
use crate::frame::Reference;
use crate::grid::Grid;
use crate::header::{
    FrameHeader, SequenceHeader, ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME,
    INTRA_FRAME, LAST2_FRAME, LAST_FRAME,
};
use crate::pool::Queue;
use crate::simd::{dispatch, Simd};
use std::hint::select_unpredictable as select;
use std::ops::{Index, Range};
use std::sync::{Arc, OnceLock};

/// The largest number of frames that a motion vector is stretched over.
const MAX_FRAME_DISTANCE: i32 = 31;

/// The number of rows in 64x64 luma samples. Motion never leaves them in the vertical direction.
const BAND: usize = 8;

/// A motion vector, and how many frames it spans. Zero stands for no vector.
///
/// Everything is in one number, because it is copied and compared very often. From the lowest 16 bits
/// on, it has both parts of the vector, the number of frames, and 16384 divided by this number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SavedMotion(u64);

impl SavedMotion {
    /// A span is what `span` gives.
    #[inline(always)]
    fn new(mv: Mv, span: u32) -> Self {
        let [row, col] = [mv.row, mv.col].map(|value| u64::from(value as u16));
        SavedMotion(row | col << 16 | u64::from(span) << 32)
    }

    /// The upper half of the number, which is the same for all vectors to a reference frame.
    fn span(distance: u32) -> u32 {
        distance | 16384u32.checked_div(distance).unwrap_or(0) << 16
    }

    #[inline(always)]
    pub fn mv(self) -> Mv {
        Mv { row: self.0 as i16, col: (self.0 >> 16) as i16 }
    }

    /// Whether there is no vector.
    #[inline(always)]
    pub fn is_none(self) -> bool {
        self.0 >> 32 == 0
    }

    #[inline(always)]
    fn factor(self) -> i32 {
        (self.0 >> 48) as i32
    }

    /// The motion over another number of frames, which is negative for the other direction.
    #[inline]
    pub fn over(self, distance: i32) -> Mv {
        let distance = distance.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE);
        let factor = distance * self.factor();
        let scale = |value: i16| {
            let product = i32::from(value) * factor;
            // Rounded to the nearest number, and away from zero in the middle
            let rounded = (product + (1 << 13) + (product >> 31)) >> 14;
            rounded.clamp(-(1 << 14) + 1, (1 << 14) - 1)
        };
        let Mv { row, col } = self.mv();
        Mv::new(scale(row), scale(col))
    }
}

/// Tells which vectors of a frame later frames can use.
pub(crate) struct SavingRules {
    /// For each reference frame in the past, how far it lies there, as `SavedMotion::span` gives it. At
    /// exactly half of the range of the order hints, a frame is in the past but has no distance. There
    /// is nothing for the other frames.
    spans: [Option<u32>; 8],
}

impl SavingRules {
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader) -> Self {
        let current = header.order_hint;
        let mut spans = header.order_hints.map(|hint| {
            let distance = sequence.relative_distance(current, hint);
            let is_past = sequence.relative_distance(hint, current) < 0;
            let is_usable = (1..=MAX_FRAME_DISTANCE).contains(&distance);
            is_past.then_some(if is_usable { SavedMotion::span(distance as u32) } else { 0 })
        });
        spans[INTRA_FRAME as usize] = None;
        SavingRules { spans }
    }

    /// The motion of a block. Its reference frames are hard to predict, so there is no `if`.
    #[inline]
    pub fn motion(&self, block: &BlockInfo) -> SavedMotion {
        const LIMIT: u16 = (1 << 12) - 1;
        let mut motion = SavedMotion::default();
        for (mv, reference) in block.mv.into_iter().zip(block.references) {
            let is_small = mv.row.unsigned_abs().max(mv.col.unsigned_abs()) <= LIMIT;
            let span = self.spans[reference.max(INTRA_FRAME) as usize % 8];
            let other = SavedMotion::new(mv, span.unwrap_or(0));
            motion.0 = select(is_small & span.is_some(), other.0, motion.0);
        }
        motion
    }
}

/// The motion of a frame that later ones can use, in bands of 64 lines. Other threads can already
/// use the first ones while the rest of the frame is still being read.
pub(crate) struct FrameMotion {
    bands: Vec<OnceLock<Grid<SavedMotion>>>,
    rows: usize,
    columns: usize,
    /// The work that is left. Whoever waits for a band can help.
    queue: Option<Arc<Queue>>,
}

impl FrameMotion {
    /// Makes room for the motion of a frame. There is none after a frame without vectors.
    pub fn new(header: &FrameHeader, queue: Option<Arc<Queue>>) -> Self {
        let (rows, columns) = match header.frame_type.is_intra() {
            true => (0, 0),
            false => (header.size.mi_rows / 2, header.size.mi_cols / 2),
        };
        FrameMotion { queue, ..Self::with_size(rows, columns) }
    }

    fn with_size(rows: usize, columns: usize) -> Self {
        let bands = (0..rows.div_ceil(BAND)).map(|_| OnceLock::new()).collect();
        FrameMotion { bands, rows, columns, queue: None }
    }

    /// Picks the vectors of a decoded frame.
    pub fn of_blocks(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        blocks: &Grid<BlockInfo>,
    ) -> Self {
        let saved = FrameMotion::new(header, None);
        let rules = SavingRules::new(sequence, header);
        let (rows, columns) = (0..saved.rows, 0..saved.columns);
        let mut motion = Grid::new(rows.clone(), columns.clone(), SavedMotion::default());
        for row in rows.clone() {
            for (column, vector) in motion.row_mut(row, columns.clone()).iter_mut().enumerate() {
                *vector = rules.motion(&blocks[(2 * row + 1, 2 * column + 1)]);
            }
        }
        saved.add_rows(&[&motion], rows);
        saved
    }

    /// Lets others use the motion in some rows. They start with a band, and end with one or with the
    /// frame. `parts` are those of the frame from left to right.
    pub fn add_rows(&self, parts: &[&Grid<SavedMotion>], rows: Range<usize>) {
        for (i, band) in self.bands.iter().enumerate().skip(rows.start / BAND) {
            let rows = i * BAND..rows.end.min((i + 1) * BAND).min(self.rows);
            if rows.is_empty() {
                return;
            }
            band.get_or_init(|| {
                let mut vectors = Vec::with_capacity(rows.len() * self.columns);
                for row in rows.clone() {
                    parts.iter().for_each(|p| vectors.extend_from_slice(p.row(row, p.columns())));
                }
                Grid::from_data(rows, 0..self.columns, vectors)
            });
        }
    }

    /// Gives something to those who wait for a part that will never be there, because of an error.
    pub fn give_up(&self) {
        for (i, band) in self.bands.iter().enumerate() {
            let rows = i * BAND..self.rows.min((i + 1) * BAND);
            band.get_or_init(|| Grid::new(rows, 0..self.columns, SavedMotion::default()));
        }
    }

    /// Whether nobody has to wait for a part of it.
    pub fn is_complete(&self) -> bool {
        self.bands.iter().all(|band| band.get().is_some())
    }

    /// The motion in a band. This waits until it is there.
    fn band(&self, band: usize) -> &Grid<SavedMotion> {
        let band = &self.bands[band];
        if let Some(queue) = &self.queue {
            while band.get().is_none() && queue.help_with_drawing() {}
        }
        band.wait()
    }
}

/// The motion that passes through each 8x8 luma samples of a new frame.
pub(crate) struct MotionField {
    /// Later ones replace earlier ones at the same place.
    sources: Vec<Source>,
    /// For each row of 64x64 samples, once it was needed.
    bands: Vec<OnceLock<Grid<SavedMotion>>>,
    rows: usize,
    columns: usize,
}

/// An earlier frame with vectors to follow.
struct Source {
    motion: Arc<FrameMotion>,
    /// How far the new frame is away from it, in the direction of the vectors.
    distance: i32,
    /// 1 if the new frame comes first, and otherwise -1.
    direction: i32,
}

impl MotionField {
    /// Finds the frames whose motion can be used.
    pub fn new(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        references: &[Option<&Reference>; 8],
    ) -> Self {
        let (rows, columns) = (header.size.mi_rows / 2, header.size.mi_cols / 2);
        let distance = |frame: i8| {
            sequence.relative_distance(header.order_hints[frame as usize], header.order_hint)
        };
        let mut sources = Vec::new();
        // Returns false if the frame has no suitable vectors.
        let mut add = |frame: i8, direction: i32| {
            let Some(reference) = references[frame as usize] else { return false };
            let motion = &reference.motion;
            let has_same_size = (motion.rows, motion.columns) == (rows, columns);
            if !has_same_size || reference.header.frame_type.is_intra() {
                return false;
            }
            let distance = distance(frame);
            if distance.abs() <= MAX_FRAME_DISTANCE {
                let distance = distance * direction;
                sources.push(Source { motion: motion.clone(), distance, direction });
            }
            true
        };

        let last = references[LAST_FRAME as usize];
        let last_altref = last.map(|r| r.header.order_hints[ALTREF_FRAME as usize]);
        if last_altref != Some(header.order_hints[GOLDEN_FRAME as usize]) {
            add(LAST_FRAME, -1);
        }
        let mut remaining = 2;
        for frame in [BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME] {
            let is_allowed = remaining > 0 || frame != ALTREF_FRAME;
            if distance(frame) > 0 && is_allowed && add(frame, 1) {
                remaining -= 1;
            }
        }
        if remaining > 0 {
            add(LAST2_FRAME, -1);
        }
        let bands = (0..rows.div_ceil(BAND)).map(|_| OnceLock::new()).collect();
        MotionField { sources, bands, rows, columns }
    }

    /// Whether everything that it needs from other frames is there.
    pub fn is_ready(&self) -> bool {
        self.sources.iter().all(|source| source.motion.is_complete())
    }

    /// Follows all vectors now, instead of when they are needed. Another thread can already use
    /// the field, and most likely starts at the top.
    pub fn complete(&self) {
        for band in (1..self.bands.len()).chain([0]) {
            self.band(band);
        }
    }

    #[inline]
    fn band(&self, band: usize) -> &Grid<SavedMotion> {
        self.bands[band].get_or_init(|| {
            let rows = band * BAND..((band + 1) * BAND).min(self.rows);
            // One more row is for vectors that lead to another place.
            let rows = rows.start..rows.end + 1;
            let mut motion = Grid::new(rows, 0..self.columns, SavedMotion::default());
            self.sources.iter().for_each(|source| source.follow(&mut motion));
            motion
        })
    }
}

impl Index<(usize, usize)> for MotionField {
    type Output = SavedMotion;

    #[inline]
    fn index(&self, (row, column): (usize, usize)) -> &SavedMotion {
        &self.band(row / BAND)[(row, column)]
    }
}

impl Source {
    /// Follows the vectors in some rows to where they meet the new frame. `target` has one more row for
    /// all that do not stay there.
    fn follow(&self, target: &mut Grid<SavedMotion>) {
        let (rows, columns) = (target.rows(), target.columns());
        let rows = rows.start..rows.end - 1;
        let source = self.motion.band(rows.start / BAND);
        let size = [rows.len(), columns.len()].map(|length| length as i32);
        let distance = self.distance * self.direction;
        let mut places = vec![0; columns.len()];
        for (y, row) in rows.enumerate() {
            let motion = source.row(row, columns.clone());
            find_places(motion, y as i32, size, distance, &mut places);
            let target = target.data_mut();
            for (&place, &motion) in places.iter().zip(motion) {
                target[place as usize] = motion;
            }
        }
    }
}

dispatch! {
    /// Finds where the vectors of row `y` lead, in an array with the given number of rows and columns.
    /// Places outside of it become the one behind its end.
    fn find_places(
        motion: &[SavedMotion],
        y: i32,
        size: [i32; 2],
        distance: i32,
        places: &mut [u32],
    ) = find_places_with;
}

#[inline(always)]
fn find_places_with<S: Simd>(
    _: S,
    motion: &[SavedMotion],
    y: i32,
    [rows, columns]: [i32; 2],
    distance: i32,
    places: &mut [u32],
) {
    /// Vectors end at most so many columns outside of their 64x64 samples.
    const MARGIN: i32 = 8;
    for (x, (place, &motion)) in (0..).zip(places.iter_mut().zip(motion)) {
        let mv = motion.mv();
        let factor = motion.factor() * distance;
        let (down, right) = (count_blocks(mv.row, factor), count_blocks(mv.col, factor));
        let (new_y, new_x) = (y + down, x + right);
        let is_near = ((x % BAND as i32 + right + MARGIN) as u32) < BAND as u32 + 2 * MARGIN as u32;
        let is_inside = ((new_y as u32) < rows as u32) & ((new_x as u32) < columns as u32);
        let is_used = is_near & is_inside & !motion.is_none();
        *place = if is_used { new_y * columns + new_x } else { rows * columns } as u32;
    }
}

/// How many blocks of 8x8 samples a vector crosses. This is the result of [`SavedMotion::over`] divided
/// by 64, without the rest.
#[inline(always)]
fn count_blocks(value: i16, factor: i32) -> i32 {
    let product = i32::from(value) * factor;
    // Negative numbers are rounded as if they were positive.
    let change = product >> 31 & ((1 << 20) - 1 - (1 << 14));
    (product + (1 << 13) + change) >> 20
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    /// The vectors arrive at the same places as if they are followed one after the other.
    #[test]
    fn field_matches_simple_way() {
        let mut random = Random::new(1);
        for i in 0..60 {
            let (rows, columns) = (1 + random.below(30), 1 + random.below(60));
            // The last one is the longest that is saved.
            let limit = [100, 1000, 4095][i % 3];
            let mut motion = || {
                let mut motion = Grid::new(0..rows, 0..columns, SavedMotion::default());
                for _ in 0..rows * columns / 8 {
                    let mut part = || random.below(2 * limit + 1) as i32 - limit as i32;
                    let mv = Mv::new(part(), part());
                    let distance = random.below(MAX_FRAME_DISTANCE as usize + 1) as u32;
                    let (row, column) = (random.below(rows), random.below(columns));
                    let end = columns.min(column + 1 + random.below(20));
                    let height = 1 + random.below(3);
                    let area = row..rows.min(row + height);
                    let saved = SavedMotion::new(mv, SavedMotion::span(distance));
                    motion.fill(area, column..end, saved);
                }
                let direction = [1, -1][random.below(2)];
                let distance = random.below(2 * MAX_FRAME_DISTANCE as usize + 1) as i32;
                let distance = distance - MAX_FRAME_DISTANCE;
                (motion, distance, direction)
            };
            let motion: Vec<_> = (0..3).map(|_| motion()).collect();

            let mut expected = Grid::new(0..rows, 0..columns, SavedMotion::default());
            for &(ref motion, distance, direction) in &motion {
                for (row, column) in (0..rows).flat_map(|y| (0..columns).map(move |x| (y, x))) {
                    let saved = motion[(row, column)];
                    let mv = saved.over(distance);
                    let target = |place: usize, mv: i16| {
                        usize::try_from(place as i32 + direction * i32::from(mv / 64))
                    };
                    let (Ok(y), Ok(x)) = (target(row, mv.row), target(column, mv.col)) else {
                        continue;
                    };
                    let is_allowed = y / BAND == row / BAND
                        && x + BAND >= column / BAND * BAND
                        && x < (column / BAND + 2) * BAND;
                    if !saved.is_none() && y < rows && x < columns && is_allowed {
                        expected[(y, x)] = saved;
                    }
                }
            }

            let sources = motion.iter().map(|&(ref motion, distance, direction)| {
                let saved = FrameMotion::with_size(rows, columns);
                // The last rows can come first.
                let middle = rows / 2 / BAND * BAND;
                saved.add_rows(&[motion], middle..rows);
                assert_eq!(saved.is_complete(), middle == 0);
                saved.add_rows(&[motion], 0..middle);
                assert!(saved.is_complete());
                Source { motion: Arc::new(saved), distance, direction }
            });
            let bands = (0..rows.div_ceil(BAND)).map(|_| OnceLock::new()).collect();
            let field = MotionField { sources: sources.collect(), bands, rows, columns };
            for (row, column) in (0..rows).flat_map(|y| (0..columns).map(move |x| (y, x))) {
                let place = (row, column);
                assert!(field[place] == expected[place], "{place:?} of {rows}x{columns}, run {i}");
            }
        }
    }
}
