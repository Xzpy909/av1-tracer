//! Predicting blocks from other frames.

use crate::block::{BlockInfo, BlockSize, Mv};
use crate::encode::frame::FrameContext;
use crate::encode::plan::PlannedBlock;
use crate::header::{INTRA_FRAME, NONE};
use crate::predict::blend;
use crate::predict::copy::CopySource;
use crate::predict::inter::{predict, Buffers, Motion, Scale, Source, ToPrediction, ToSamples};
use crate::predict::warp::Warp;
use crate::tile::candidates::Surroundings;
use crate::tile::MotionMode;

/// The largest number of samples in a block.
const MAX_AREA: usize = 64 * 64;

/// Room for predictions that will be combined.
pub(super) struct Room {
    buffers: Buffers,
    /// The last predictions for pairs of reference frames. Many pairs have one in common.
    parts: [Part; 8],
    /// A prediction that is mixed with another one.
    other: Vec<u16>,
}

/// A prediction from one of two reference frames, with more precision than samples.
#[derive(Default)]
struct Part {
    /// The reference frame, vector, filters and area.
    kind: Option<(i8, Mv, [u8; 2], Area)>,
    samples: Vec<i16>,
    /// How many others have been used since this one.
    age: usize,
}

impl Default for Room {
    fn default() -> Self {
        Room { buffers: Buffers::default(), parts: Default::default(), other: vec![0; MAX_AREA] }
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
#[derive(Clone, Copy, PartialEq)]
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
                    self.surroundings.block_at(place.0, place.1)?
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
            let source = source(self.frame, info.references[0], area.plane);
            let rounding = ToSamples::new(bit_depth);
            match warp {
                Some(warp) if size.0 >= 8 && size.1 >= 8 => {
                    let place = (area.row, area.column);
                    let shifts = self.frame.shifts(area.plane);
                    warp.predict(&source, place, size, shifts, bit_depth, rounding, output, stride);
                }
                _ => {
                    let motion = motion(self.frame, area, info.mv[0], info.filters);
                    predict(&source, &motion, bit_depth, buffers, rounding, output, stride);
                }
            }
            return;
        }
        let parts = [0, 1].map(|list| self.predict_part(info, list, area));
        let parts = parts.map(|i| &self.room.parts[i].samples[..area.width * area.height]);
        blend::mix(parts, [8, 8], bit_depth, output, stride, area.width);
    }

    /// Predicts an area from one of the two reference frames of a block. Returns the index of the
    /// result in `Room::parts`.
    fn predict_part(&mut self, info: &BlockInfo, list: usize, area: Area) -> usize {
        let (name, mv) = (info.references[list], info.mv[list]);
        let kind = Some((name, mv, info.filters, area));
        let Room { buffers, parts, .. } = &mut *self.room;
        parts.iter_mut().for_each(|part| part.age += 1);
        let known = parts.iter().position(|part| part.kind == kind);
        let index = known.unwrap_or_else(|| {
            let oldest = (0..parts.len()).max_by_key(|&i| parts[i].age).unwrap_or(0);
            let part = &mut parts[oldest];
            part.kind = kind;
            part.samples.resize(MAX_AREA, 0);
            let source = source(self.frame, name, area.plane);
            let motion = motion(self.frame, area, mv, info.filters);
            let bit_depth = self.frame.sequence.info.bit_depth;
            let samples = &mut part.samples[..];
            predict(&source, &motion, bit_depth, buffers, ToPrediction, samples, area.width);
            oldest
        });
        parts[index].age = 0;
        index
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
            let source = source(self.frame, other.references[0], area.plane);
            let motion = motion(self.frame, part, other.mv[0], other.filters);
            let Room { buffers, other: samples, .. } = &mut *self.room;
            let rounding = ToSamples::new(bit_depth);
            predict(&source, &motion, bit_depth, buffers, rounding, samples, part.width);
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

/// A plane of a reference frame.
fn source<'a>(frame: &FrameContext<'a>, name: i8, plane: usize) -> Source<'a> {
    let references = frame.inter.map(|inter| &inter.references[name as usize]);
    let reference = references.and_then(|reference| reference.as_ref());
    let reference = reference.expect("blocks only use frames that exist");
    Source::new(&reference.reference.picture, plane)
}

fn motion(frame: &FrameContext, area: Area, mv: Mv, filters: [u8; 2]) -> Motion {
    let (shift_x, shift_y) = frame.shifts(area.plane);
    let Area { row, column, width, height, .. } = area;
    Motion { row, column, width, height, mv, shift_x, shift_y, scale: Scale::NONE, filters }
}
