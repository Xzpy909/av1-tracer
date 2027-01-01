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
use std::ops::{Index, Range};
use std::sync::{Arc, OnceLock};

/// The largest number of frames that a motion vector is stretched over.
const MAX_FRAME_DISTANCE: i32 = 31;

/// The number of rows in 64x64 luma samples. Motion never leaves them in the vertical direction.
const BAND: usize = 8;

/// A motion vector, and how many frames it spans. Zero stands for no vector.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SavedMotion {
    pub mv: Mv,
    pub distance: u32,
}

impl PartialEq for SavedMotion {
    /// Compares everything in one go, because this happens very often.
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let number = |motion: &Self| {
            let (row, col) = (motion.mv.row as u16, motion.mv.col as u16);
            u64::from(row) | u64::from(col) << 16 | u64::from(motion.distance) << 32
        };
        number(self) == number(other)
    }
}

/// 16384 divided by each distance.
const FACTORS: [i32; MAX_FRAME_DISTANCE as usize + 1] = {
    let mut factors = [16384; MAX_FRAME_DISTANCE as usize + 1];
    let mut distance = 1;
    while distance < factors.len() {
        factors[distance] /= distance as i32;
        distance += 1;
    }
    factors
};

impl SavedMotion {
    /// The motion over another number of frames, which is negative for the other direction.
    #[inline]
    pub fn over(self, distance: i32) -> Mv {
        let distance = distance.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE);
        let factor = distance * FACTORS[self.distance as usize % FACTORS.len()];
        let scale = |value: i16| {
            let product = i32::from(value) * factor;
            // Rounded to the nearest number, and away from zero in the middle
            let rounded = (product + (1 << 13) + (product >> 31)) >> 14;
            rounded.clamp(-(1 << 14) + 1, (1 << 14) - 1)
        };
        Mv::new(scale(self.mv.row), scale(self.mv.col))
    }
}

/// Tells which vectors of a frame later frames can use.
pub(crate) struct SavingRules {
    /// How far each reference frame lies in the past, or nothing for those in the future. At
    /// exactly half of the range of the order hints, a frame is in the past but has no distance.
    distances: [Option<u32>; 8],
}

impl SavingRules {
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader) -> Self {
        let current = header.order_hint;
        let distances = header.order_hints.map(|hint| {
            let distance = sequence.relative_distance(current, hint);
            let is_past = sequence.relative_distance(hint, current) < 0;
            let is_usable = (1..=MAX_FRAME_DISTANCE).contains(&distance);
            is_past.then_some(if is_usable { distance as u32 } else { 0 })
        });
        SavingRules { distances }
    }

    /// The motion of a block.
    #[inline]
    pub fn motion(&self, block: &BlockInfo) -> SavedMotion {
        const LIMIT: u16 = (1 << 12) - 1;
        let mut motion = SavedMotion::default();
        for (mv, reference) in block.mv.into_iter().zip(block.references) {
            if reference <= INTRA_FRAME {
                continue;
            }
            let is_small = mv.row.unsigned_abs() <= LIMIT && mv.col.unsigned_abs() <= LIMIT;
            if let (Some(distance), true) = (self.distances[reference as usize], is_small) {
                motion = SavedMotion { mv, distance };
            }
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
    direction: isize,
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
        let mut add = |frame: i8, direction: isize| {
            let Some(reference) = references[frame as usize] else { return false };
            let motion = &reference.motion;
            let has_same_size = (motion.rows, motion.columns) == (rows, columns);
            if !has_same_size || reference.header.frame_type.is_intra() {
                return false;
            }
            let distance = distance(frame);
            if distance.abs() <= MAX_FRAME_DISTANCE {
                let distance = distance * direction as i32;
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
    /// Follows the vectors in some rows to where they meet the new frame.
    fn follow(&self, target: &mut Grid<SavedMotion>) {
        /// Vectors end at most so many columns outside of their 64x64 samples.
        const MARGIN: usize = 8;
        let (rows, columns) = (target.rows(), target.columns().end);
        let source = self.motion.band(rows.start / BAND);
        // The last motion, and how many rows and columns it goes on until the new frame. Most
        // often, the next one is the same.
        let mut last = (SavedMotion::default(), [0; 2]);
        for row in rows.clone() {
            let motion = source.row(row, 0..columns);
            let mut column = 0;
            while column < columns {
                let (start, saved) = (column, motion[column]);
                if saved != last.0 {
                    let mv = saved.over(self.distance);
                    let steps = [mv.row, mv.col].map(|mv| self.direction * isize::from(mv / 64));
                    last = (saved, steps);
                }
                let [down, right] = last.1;
                // All places with the same motion are done together.
                let group = start - start % BAND..start - start % BAND + BAND;
                let is_near = right.unsigned_abs() <= MARGIN;
                let end = if is_near { columns } else { group.end.min(columns) };
                column += 1;
                while column < end && motion[column] == saved {
                    column += 1;
                }
                if saved.distance == 0 {
                    continue;
                }
                let row = row.wrapping_add_signed(down);
                if !rows.contains(&row) {
                    continue;
                }
                let allowed = match is_near {
                    true => 0..columns,
                    false => group.start.saturating_sub(MARGIN)..(group.end + MARGIN).min(columns),
                };
                let shift = |column: usize| {
                    column.saturating_add_signed(right).clamp(allowed.start, allowed.end)
                };
                target.row_mut(row, shift(start)..shift(column)).fill(saved);
            }
        }
    }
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
                    motion.fill(area, column..end, SavedMotion { mv, distance });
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
                        usize::try_from(place as isize + direction * isize::from(mv / 64))
                    };
                    let (Ok(y), Ok(x)) = (target(row, mv.row), target(column, mv.col)) else {
                        continue;
                    };
                    let is_allowed = y / BAND == row / BAND
                        && x + BAND >= column / BAND * BAND
                        && x < (column / BAND + 2) * BAND;
                    if saved.distance > 0 && y < rows && x < columns && is_allowed {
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
