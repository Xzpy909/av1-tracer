//! Motion that is taken over from earlier frames.
//!
//! Each frame keeps a motion vector for every 8x8 luma samples. Assuming that things keep moving
//! at the same speed, these vectors show where the blocks of the next frames are likely to go.

use crate::block::{BlockInfo, Mv};
use crate::frame::Reference;
use crate::grid::Grid;
use crate::header::{
    FrameHeader, SequenceHeader, ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME,
    INTRA_FRAME, LAST2_FRAME, LAST_FRAME,
};
use std::ops::Range;

/// The largest number of frames that a motion vector is stretched over.
const MAX_FRAME_DISTANCE: i32 = 31;

/// A motion vector, and how many frames it spans. Zero stands for no vector.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SavedMotion {
    pub mv: Mv,
    pub distance: u8,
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
    pub fn over(self, distance: i32) -> Mv {
        let distance = distance.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE);
        let factor = distance * FACTORS[usize::from(self.distance) % FACTORS.len()];
        let scale = |value: i16| {
            let product = i32::from(value) * factor;
            // Rounded to the nearest number, and away from zero in the middle
            let rounded = (product.abs() + (1 << 13)) >> 14;
            (rounded * product.signum()).clamp(-(1 << 14) + 1, (1 << 14) - 1)
        };
        Mv::new(scale(self.mv.row), scale(self.mv.col))
    }
}

/// Picks the vectors of a decoded frame that later frames can use.
pub(crate) fn save_motion(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    blocks: &Grid<BlockInfo>,
) -> Grid<SavedMotion> {
    const LIMIT: u16 = (1 << 12) - 1;
    let (rows, columns) = (header.size.mi_rows / 2, header.size.mi_cols / 2);
    let mut motion = Grid::new(0..rows, 0..columns, SavedMotion::default());
    if header.frame_type.is_intra() {
        return motion;
    }
    // Whether each reference frame is in the past, and how far. At exactly half of the range of the
    // order hints, a frame is in the past but has no distance.
    let current = header.order_hint;
    let references = header.order_hints.map(|hint| {
        let distance = sequence.relative_distance(current, hint);
        let is_usable = (1..=MAX_FRAME_DISTANCE).contains(&distance);
        let is_past = sequence.relative_distance(hint, current) < 0;
        (is_past, if is_usable { distance as u8 } else { 0 })
    });
    for row in 0..rows {
        let saved = motion.row_mut(row, 0..columns);
        let blocks = blocks.row(2 * row + 1, 0..2 * columns);
        let mut column = 0;
        while column < columns {
            // Blocks start at multiples of their width, and all of this one has the same motion.
            let block = &blocks[2 * column + 1];
            let width = (block.size.width4() / 2).max(1);
            let end = (column + width - column % width).min(columns);
            let mut motion = SavedMotion::default();
            for (mv, reference) in block.mv.into_iter().zip(block.references) {
                if reference <= INTRA_FRAME {
                    continue;
                }
                let (is_past, distance) = references[reference as usize];
                let is_small = mv.row.unsigned_abs() <= LIMIT && mv.col.unsigned_abs() <= LIMIT;
                if is_past && is_small {
                    motion = SavedMotion { mv, distance };
                }
            }
            saved[column..end].fill(motion);
            column = end;
        }
    }
    motion
}

/// Finds out which motion passes through each 8x8 luma samples of a new frame.
pub(crate) fn project_motion(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    references: &[Option<&Reference>; 8],
) -> Grid<SavedMotion> {
    let (rows, columns) = (header.size.mi_rows / 2, header.size.mi_cols / 2);
    let mut field = Grid::new(0..rows, 0..columns, SavedMotion::default());
    let distance = |frame: i8| {
        sequence.relative_distance(header.order_hints[frame as usize], header.order_hint)
    };
    // Later projections replace earlier ones at the same place.
    let mut project = |frame: i8, is_future: bool| {
        references[frame as usize].is_some_and(|reference| {
            project_frame(&mut field, reference, distance(frame), is_future)
        })
    };

    let last = references[LAST_FRAME as usize];
    let last_altref = last.map(|r| r.header.order_hints[ALTREF_FRAME as usize]);
    if last_altref != Some(header.order_hints[GOLDEN_FRAME as usize]) {
        project(LAST_FRAME, false);
    }
    let mut remaining = 2;
    for frame in [BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME] {
        let is_allowed = remaining > 0 || frame != ALTREF_FRAME;
        if distance(frame) > 0 && is_allowed && project(frame, true) {
            remaining -= 1;
        }
    }
    if remaining > 0 {
        project(LAST2_FRAME, false);
    }
    field
}

/// Follows the vectors of a reference frame to where they meet the current one. Returns false if
/// the frame has no suitable vectors.
fn project_frame(
    field: &mut Grid<SavedMotion>,
    reference: &Reference,
    distance: i32,
    is_future: bool,
) -> bool {
    let (rows, columns) = (field.rows().end, field.columns().end);
    let motion = &reference.motion;
    let has_same_size = motion.rows().end == rows && motion.columns().end == columns;
    if !has_same_size || reference.header.frame_type.is_intra() {
        return false;
    }
    if distance.abs() > MAX_FRAME_DISTANCE {
        return true;
    }
    let sign = if is_future { 1 } else { -1 };
    // Moves positions in a group of 8, and leaves out those that end up too far away from it.
    let shift = |positions: Range<usize>, motion: i16, count: usize, limit: usize| {
        let group = positions.start & !7;
        let allowed = group.saturating_sub(limit)..(group + 8 + limit).min(count);
        let shift = |position: usize| {
            let position = position as isize + sign * isize::from(motion / 64);
            position.clamp(allowed.start as isize, allowed.end as isize) as usize
        };
        shift(positions.start)..shift(positions.end)
    };
    // The last vector and where it leads. Most often, the next one is the same.
    let mut last = (SavedMotion::default(), Mv::ZERO);
    for row in 0..rows {
        for (group, vectors) in motion.row(row, 0..columns).chunks(8).enumerate() {
            let mut start = 8 * group;
            for same in vectors.chunk_by(|a, b| a == b) {
                let (from, saved) = (start..start + same.len(), same[0]);
                start = from.end;
                if saved.distance == 0 {
                    continue;
                }
                if saved != last.0 {
                    last = (saved, saved.over(distance * sign as i32));
                }
                let columns = shift(from, last.1.col, columns, 8);
                for row in shift(row..row + 1, last.1.row, rows, 0) {
                    field.row_mut(row, columns.clone()).fill(saved);
                }
            }
        }
    }
    true
}
