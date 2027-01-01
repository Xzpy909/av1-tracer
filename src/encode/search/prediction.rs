//! Predicting blocks from other frames.

use super::keys::mix;
use super::memory;
use crate::block::{mode, BlockInfo, BlockSize, Mv};
use crate::encode::frame::FrameContext;
use crate::encode::plan::PlannedBlock;
use crate::header::{INTRA_FRAME, NONE};
use crate::predict::blend;
use crate::predict::copy::CopySource;
use crate::predict::inter::{predict, Buffers, Motion, Scale, Source, ToPrediction, ToSamples};
use crate::predict::warp::Warp;
use crate::tile::candidates::Surroundings;
use crate::tile::MotionMode;

/// The largest width and height of a block.
const MAX_SIZE: usize = 64;
/// The largest number of samples in a block.
const MAX_AREA: usize = MAX_SIZE * MAX_SIZE;

/// Room for predictions that will be combined.
pub(super) struct Room {
    buffers: Buffers<u16>,
    parts: Parts,
    /// A prediction that is mixed with another one.
    other: Vec<u16>,
}

impl Default for Room {
    fn default() -> Self {
        Room {
            buffers: Buffers::for_size(MAX_SIZE),
            parts: Parts::default(),
            other: vec![0; MAX_AREA],
        }
    }
}

/// The last predictions from one of two reference frames, with more precision than samples. Many
/// pairs of frames have one in common, and blocks of different sizes often need the same.
struct Parts {
    /// The samples of one after the other. When this is full, it starts again.
    samples: Vec<i16>,
    /// Where the next one goes. This is never set back, so it shows which ones are still there.
    next: usize,
    /// The place of each one depends on its key. A later one can take the place.
    entries: Vec<Entry>,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    /// What has been predicted, or 0 if there is nothing yet.
    key: u128,
    start: usize,
}

impl Default for Parts {
    fn default() -> Self {
        Parts {
            samples: vec![0; Self::ROOM],
            next: 0,
            entries: vec![Entry::default(); Self::PLACES],
        }
    }
}

impl Parts {
    /// The number of samples there is room for.
    const ROOM: usize = 16 * MAX_AREA;
    const PLACES: usize = 256;

    fn entry(&mut self, key: u128) -> &mut Entry {
        &mut self.entries[mix(key) as usize % Self::PLACES]
    }

    /// The start of a prediction, if it is still there. Then it also stays while the next one is
    /// added.
    fn find(&mut self, key: u128) -> Option<usize> {
        let first = (self.next + 2 * MAX_AREA).saturating_sub(Self::ROOM);
        let entry = self.entry(key);
        (entry.key == key && entry.start >= first).then_some(entry.start % Self::ROOM)
    }

    /// Makes room for a prediction, and returns where it starts.
    fn add(&mut self, key: u128, length: usize) -> usize {
        let mut start = self.next;
        if start % Self::ROOM + length > Self::ROOM {
            start = start.next_multiple_of(Self::ROOM);
        }
        // Each one starts at a cache line.
        self.next = start + length.next_multiple_of(32);
        *self.entry(key) = Entry { key, start };
        start % Self::ROOM
    }
}

/// Predicts blocks with the motion that has been chosen for them.
pub(super) struct Predictor<'a> {
    pub frame: &'a FrameContext<'a>,
    /// The blocks that are already decided.
    pub surroundings: Surroundings<'a>,
    pub room: &'a mut Room,
}

/// A rectangle of samples in one plane.
#[derive(Clone, Copy)]
struct Area {
    plane: usize,
    row: usize,
    column: usize,
    width: usize,
    height: usize,
}

impl Predictor<'_> {
    /// Predicts a plane of an inter block.
    pub fn predict_plane(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        output: &mut [u16],
        stride: usize,
    ) {
        let (shift_x, shift_y) = self.frame.shifts(plane);
        let size = block.plane_size(plane);
        let area = Area {
            plane,
            row: (block.row >> shift_y) * 4,
            column: (block.column >> shift_x) * 4,
            width: size.width(),
            height: size.height(),
        };
        let Some(inter) = &block.inter else { return };
        if inter.references[0] == INTRA_FRAME {
            return self.copy_area(inter.mv[0], area, output, stride);
        }
        let own = (block.size.width() >> shift_x, block.size.height() >> shift_y);
        if own.0 < area.width || own.1 < area.height {
            if let Some(blocks) = self.shared_blocks(block, area) {
                // Each part of the color planes is predicted like the luma block at its place.
                for (info, y, x) in blocks {
                    let (row, column) = (area.row + y, area.column + x);
                    let part = Area { row, column, width: own.0, height: own.1, ..area };
                    self.predict_area(&info, None, part, &mut output[y * stride + x..], stride);
                }
                return;
            }
        }
        self.predict_area(&block.info(), inter.warp.as_ref(), area, output, stride);
        if inter.motion_mode == MotionMode::Overlapped {
            for is_above in [true, false] {
                if !is_above || size >= BlockSize::B8x8 {
                    self.mix_with_neighbors(block, is_above, area, output, stride);
                }
            }
        }
    }

    /// Predicts the luma samples of a block that only moves. Returns them, and the distance between
    /// their rows. They are only written to the output if they are not simply a part of the other
    /// frame.
    pub fn predict_luma<'a>(
        &'a mut self,
        (references, mv, filters): memory::Motion,
        (row, column): (usize, usize),
        size: BlockSize,
        output: &'a mut [u16],
    ) -> (&'a [u16], usize) {
        let (width, height) = (size.width(), size.height());
        let area = Area { plane: 0, row: row * 4, column: column * 4, width, height };
        if filters[0] == memory::CAMERA {
            self.follow_camera_roughly(references, area, output);
            return (output, width);
        }
        if references[1] == NONE && (mv[0].row | mv[0].col) & 7 == 0 {
            let row = area.row as isize + isize::from(mv[0].row >> 3);
            let column = area.column as isize + isize::from(mv[0].col >> 3);
            let mut source = source(self.frame, references[0], 0);
            return source.fetch((row, height), (column, width), output);
        }
        let mode = mode::NEAREST_MV;
        let mut info = BlockInfo { mode, references, mv, ..BlockInfo::default() };
        info.set_filters(filters);
        self.predict_area(&info, None, area, output, width);
        (output, width)
    }

    /// Predicts luma samples with the motion of the camera. This is much faster than the exact
    /// prediction, but only good enough to compare it with others.
    fn follow_camera_roughly(&mut self, references: [i8; 2], area: Area, output: &mut [u16]) {
        let first = self.follow_with_parts(references[0], area);
        let second = match references[1] {
            NONE => first,
            name => self.follow_with_parts(name, area),
        };
        let bit_depth = self.frame.sequence.info.bit_depth;
        let samples = &self.room.parts.samples;
        let parts = [first, second].map(|start| &samples[start..][..area.width * area.height]);
        blend::mix(parts, [8, 8], bit_depth, output, area.width, area.width);
    }

    /// Lets each part with 8x8 luma samples move like its center, without any distortion. Returns
    /// the start of the result in `Parts::samples`.
    fn follow_with_parts(&mut self, name: i8, area: Area) -> usize {
        let Room { buffers, parts, .. } = &mut *self.room;
        let key = key(name, Mv::ZERO, [memory::PARTS_WITH_CAMERA; 2], area);
        if let Some(start) = parts.find(key) {
            return start;
        }
        let length = area.width * area.height;
        let start = parts.add(key, length);
        let samples = &mut parts.samples[start..][..length];
        let mut source = source(self.frame, name, area.plane);
        let bit_depth = self.frame.sequence.info.bit_depth;
        let warp = self.frame.camera_warp(mode::GLOBAL_MV, name);
        for y in (0..area.height).step_by(8) {
            for x in (0..area.width).step_by(8) {
                let (row, column) = (area.row + y, area.column + x);
                let part = Area { row, column, width: 8, height: 8, ..area };
                let mv = warp.map_or(Mv::ZERO, |warp| warp.motion_at((row + 4, column + 4)));
                // Vectors for smaller planes have the precision that is needed here.
                let motion =
                    Motion { shift_x: 1, shift_y: 1, ..motion(self.frame, part, mv, [0; 2]) };
                let output = &mut samples[y * area.width + x..];
                predict(&mut source, &motion, bit_depth, buffers, ToPrediction, output, area.width);
            }
        }
        start
    }

    /// Copies an area from another place in the same frame.
    fn copy_area(&mut self, mv: Mv, area: Area, output: &mut [u16], stride: usize) {
        let (place, size) = ((area.row, area.column), (area.width, area.height));
        let source = CopySource::new(place, size, mv, self.frame.shifts(area.plane));
        let finished = &self.frame.copies.expect("blocks can be copied").finished;
        let samples = &mut self.room.other;
        for (row, line) in source.rows().zip(samples.chunks_exact_mut(source.columns().len())) {
            finished.read(area.plane, row, source.columns(), line);
        }
        source.draw(samples, output, stride);
    }

    /// The luma blocks that share an area of a color plane, if all of them are predicted from
    /// other frames. Each has its place in the area.
    fn shared_blocks(
        &self,
        block: &PlannedBlock,
        area: Area,
    ) -> Option<Vec<(BlockInfo, usize, usize)>> {
        let (shift_x, shift_y) = self.frame.shifts(area.plane);
        let (width, height) = (block.size.width() >> shift_x, block.size.height() >> shift_y);
        let (rows, columns) = (area.height / height, area.width / width);
        // The block itself is the last one.
        let (first_row, first_column) = (block.row + 1 - rows, block.column + 1 - columns);
        let mut blocks = Vec::new();
        for (row, column) in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column)))
        {
            let info = match (row + 1, column + 1) == (rows, columns) {
                true => block.info(),
                false => {
                    let place = (Some(first_row + row), Some(first_column + column));
                    *self.surroundings.block_at(place.0, place.1)?
                }
            };
            if info.is_intra() {
                return None;
            }
            blocks.push((info, row * height, column * width));
        }
        Some(blocks)
    }

    /// Predicts an area with the reference frames and vectors of a block.
    // Otherwise the processor has to wait until the area is in its memory.
    #[inline(always)]
    fn predict_area(
        &mut self,
        info: &BlockInfo,
        warp: Option<&Warp>,
        area: Area,
        output: &mut [u16],
        stride: usize,
    ) {
        let bit_depth = self.frame.sequence.info.bit_depth;
        let size = (area.width, area.height);
        let buffers = &mut self.room.buffers;
        if info.references[1] == NONE {
            let mut source = source(self.frame, info.references[0], area.plane);
            let rounding = ToSamples::new(bit_depth);
            let warp = warp.or_else(|| self.frame.camera_warp(info.mode, info.references[0]));
            match warp {
                Some(warp) if size.0 >= 8 && size.1 >= 8 => {
                    let place = (area.row, area.column);
                    let shifts = self.frame.shifts(area.plane);
                    warp.predict::<u16, _>(
                        &mut source,
                        place,
                        size,
                        shifts,
                        bit_depth,
                        rounding,
                        output,
                        stride,
                    );
                }
                _ => {
                    let motion = motion(self.frame, area, info.mv[0], info.filters());
                    predict(&mut source, &motion, bit_depth, buffers, rounding, output, stride);
                }
            }
            return;
        }
        let [first, second] = [0, 1].map(|list| self.predict_part(info, list, area));
        let length = area.width * area.height;
        let samples = &self.room.parts.samples;
        let parts = [&samples[first..][..length], &samples[second..][..length]];
        blend::mix(parts, [8, 8], bit_depth, output, stride, area.width);
    }

    /// Predicts an area from one of the two reference frames of a block. Returns the start of the
    /// result in `Parts::samples`.
    fn predict_part(&mut self, info: &BlockInfo, list: usize, area: Area) -> usize {
        let (name, mv) = (info.references[list], info.mv[list]);
        let is_large = area.width >= 8 && area.height >= 8;
        let warp = self.frame.camera_warp(info.mode, name).filter(|_| is_large);
        let Room { buffers, parts, .. } = &mut *self.room;
        let key = match warp {
            Some(_) => key(name, Mv::ZERO, [memory::CAMERA; 2], area),
            None => key(name, mv, info.filters(), area),
        };
        if let Some(start) = parts.find(key) {
            return start;
        }
        let length = area.width * area.height;
        let start = parts.add(key, length);
        let mut source = source(self.frame, name, area.plane);
        let motion = motion(self.frame, area, mv, info.filters());
        let bit_depth = self.frame.sequence.info.bit_depth;
        let samples = &mut parts.samples[start..][..length];
        if let Some(warp) = warp {
            let (place, size) = ((area.row, area.column), (area.width, area.height));
            let shifts = self.frame.shifts(area.plane);
            warp.predict::<u16, _>(
                &mut source,
                place,
                size,
                shifts,
                bit_depth,
                ToPrediction,
                samples,
                area.width,
            );
            return start;
        }
        predict(&mut source, &motion, bit_depth, buffers, ToPrediction, samples, area.width);
        start
    }

    /// Mixes the upper or the left edge of a block with predictions that use the vectors of its
    /// neighbors.
    fn mix_with_neighbors(
        &mut self,
        block: &PlannedBlock,
        is_above: bool,
        area: Area,
        output: &mut [u16],
        stride: usize,
    ) {
        let (shift_x, shift_y) = self.frame.shifts(area.plane);
        let frame_size = &self.frame.header.size;
        let (start, end, log2) = if is_above {
            let end = block.column + block.size.width4();
            (block.column, end.min(frame_size.mi_cols), block.size.width_log2())
        } else {
            let end = block.row + block.size.height4();
            (block.row, end.min(frame_size.mi_rows), block.size.height_log2())
        };
        let (mut place, mut count) = (start, 0);
        while count < (log2 - 2).min(4) && place < end {
            let other = match is_above {
                true => self.surroundings.block_at(block.row.checked_sub(1), Some(place | 1)),
                false => self.surroundings.block_at(Some(place | 1), block.column.checked_sub(1)),
            };
            let Some(other) = other else { return };
            let length = if is_above { other.size.width4() } else { other.size.height4() };
            let length = length.clamp(2, 16);
            let first = place;
            place += length;
            if other.is_intra() {
                continue;
            }
            count += 1;
            let part = if is_above {
                Area {
                    column: (first * 4) >> shift_x,
                    width: area.width.min((length * 4) >> shift_x),
                    height: (area.height / 2).min(32 >> shift_y),
                    ..area
                }
            } else {
                Area {
                    row: (first * 4) >> shift_y,
                    width: (area.width / 2).min(32 >> shift_x),
                    height: area.height.min((length * 4) >> shift_y),
                    ..area
                }
            };
            let bit_depth = self.frame.sequence.info.bit_depth;
            let mut source = source(self.frame, other.references[0], area.plane);
            let motion = motion(self.frame, part, other.mv[0], other.filters());
            let Room { buffers, other: samples, .. } = &mut *self.room;
            let rounding = ToSamples::new(bit_depth);
            predict(&mut source, &motion, bit_depth, buffers, rounding, samples, part.width);
            let samples = &samples[..part.width * part.height];
            let output = &mut output[(part.row - area.row) * stride + part.column - area.column..];
            let size = (part.width, part.height);
            if is_above {
                blend::mix_from_above(samples, output, stride, size);
            } else {
                blend::mix_from_left(samples, output, stride, size);
            }
        }
    }
}

/// A number that stands for a prediction from another frame.
fn key(name: i8, mv: Mv, filters: [u8; 2], area: Area) -> u128 {
    let Area { plane, row, column, width, height } = area;
    let numbers = [mv.row as u16, mv.col as u16, row as u16, column as u16];
    let bytes = [name as u8, filters[0], filters[1], plane as u8, width as u8, height as u8];
    let key = bytes.into_iter().fold(0, |key, byte| key << 8 | u128::from(byte));
    numbers.into_iter().fold(key, |key, number| key << 16 | u128::from(number))
}

/// A plane of a reference frame.
fn source<'a>(frame: &FrameContext<'a>, name: i8, plane: usize) -> Source<'a, u16> {
    let references = frame.inter.map(|inter| &inter.references[name as usize]);
    let reference = references.and_then(|reference| reference.as_ref());
    let reference = reference.expect("blocks only use frames that exist");
    Source::new(&reference.reference.picture, plane)
}

fn motion(frame: &FrameContext, area: Area, mv: Mv, filters: [u8; 2]) -> Motion {
    let (shift_x, shift_y) = frame.shifts(area.plane);
    let Area { row, column, width, height, .. } = area;
    let (rows, scale) = (height, Scale::NONE);
    Motion { row, column, width, height, rows, mv, shift_x, shift_y, scale, filters }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictions_stay_for_a_while() {
        let mut parts = Parts::default();
        assert_eq!(parts.find(1), None);
        let mut starts = Vec::new();
        for key in 1..200 {
            let length = [16, 256, 2048, MAX_AREA][key % 4];
            let start = parts.add(key as u128, length);
            // The samples of the one before stay in place.
            if let Some(&(last, last_length)) = starts.last() {
                assert!(last + last_length <= start || start + length <= last);
            }
            assert!(start + length <= Parts::ROOM && start % 32 == 0);
            assert_eq!(parts.find(key as u128), Some(start));
            starts.push((start, length));
        }
        assert_eq!(parts.find(1), None);
    }

    #[test]
    fn keys_differ() {
        let area = Area { plane: 1, row: 1000, column: 2000, width: 64, height: 32 };
        let mv = Mv { row: -3, col: 5 };
        let keys = [
            key(1, mv, [0, 1], area),
            key(2, mv, [0, 1], area),
            key(1, Mv { row: 5, col: -3 }, [0, 1], area),
            key(1, mv, [1, 0], area),
            key(1, mv, [0, 1], Area { plane: 2, ..area }),
            key(1, mv, [0, 1], Area { row: 2000, column: 1000, ..area }),
            key(1, mv, [0, 1], Area { width: 32, height: 64, ..area }),
        ];
        for (i, key) in keys.iter().enumerate() {
            assert!(*key != 0 && !keys[..i].contains(key));
        }
    }
}
