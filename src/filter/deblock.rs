//! Deblocking: smooths the edges between transforms.

use crate::block::{mode, BlockInfo, TxSize};
use crate::draw::Drawing;
use crate::grid::Grid;
use crate::header::{FrameHeader, INTRA_FRAME};
use std::ops::Range;

const MAX_LEVEL: i32 = 63;

/// The direction of the edges.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Vertical,
    Horizontal,
}

/// The settings for all edges of a frame.
pub(crate) struct Deblock {
    /// For each plane, those for vertical and for horizontal edges. There are none if nothing is
    /// smoothed.
    strengths: Vec<Option<[Strengths; 2]>>,
}

impl Deblock {
    pub fn new(header: &FrameHeader, planes: usize) -> Self {
        let levels = header.loop_filter.levels;
        let is_used = |plane: usize| {
            (levels[0] > 0 || levels[1] > 0) && (plane == 0 || levels[plane + 1] > 0)
        };
        let strengths = |plane: usize| {
            let passes = [Pass::Vertical, Pass::Horizontal];
            is_used(plane).then(|| passes.map(|pass| Strengths::new(header, plane, pass)))
        };
        Deblock { strengths: (0..planes).map(strengths).collect() }
    }

    fn filters<'a>(
        &'a self,
        drawing: &'a Drawing,
        pass: Pass,
    ) -> impl Iterator<Item = PlaneFilter<'a>> {
        self.strengths.iter().enumerate().filter_map(move |(plane, strengths)| {
            Some(PlaneFilter {
                header: &drawing.header,
                strengths: &strengths.as_ref()?[pass as usize],
                blocks: &drawing.blocks,
                tx_sizes: &drawing.tx_sizes,
                plane,
                shifts: drawing.shifts(plane),
                bit_depth: drawing.sequence.info.bit_depth,
            })
        })
    }

    /// Smooths the vertical edges in some rows, given in units of 4 luma samples. No edge has an
    /// influence on another one of the same direction, so the order does not matter.
    pub fn smooth_vertical_edges(
        &self,
        drawing: &Drawing,
        planes: &mut [Grid<u16>],
        rows: Range<usize>,
    ) {
        for filter in self.filters(drawing, Pass::Vertical) {
            filter.filter_vertical_edges(&mut planes[filter.plane], rows.clone());
        }
    }

    /// Smooths the horizontal edges at the top of some rows. Samples on both sides must have gone
    /// through the filter for vertical edges before.
    pub fn smooth_horizontal_edges(
        &self,
        drawing: &Drawing,
        planes: &mut [Grid<u16>],
        rows: Range<usize>,
    ) {
        for filter in self.filters(drawing, Pass::Horizontal) {
            filter.filter_horizontal_edges(&mut planes[filter.plane], rows.clone());
        }
    }
}

/// How strongly the edges of each kind of block are smoothed, from 0 to 63.
struct Strengths {
    /// The place in the lists of strengths: vertical and horizontal luma edges, U and V.
    index: usize,
    /// By the segment, reference frame and kind of mode, if there are no changes by blocks.
    table: [[[u8; 2]; 8]; 8],
}

impl Strengths {
    fn new(header: &FrameHeader, plane: usize, pass: Pass) -> Self {
        let index = if plane > 0 { plane + 1 } else { usize::from(pass == Pass::Horizontal) };
        let mut strengths = Strengths { index, table: [[[0; 2]; 8]; 8] };
        for segment in 0..8 {
            for reference in 0..8 {
                for kind in 0..2 {
                    strengths.table[segment][reference][kind] =
                        strengths.compute(header, segment as u8, reference, kind, 0);
                }
            }
        }
        strengths
    }

    fn compute(
        &self,
        header: &FrameHeader,
        segment: u8,
        reference: usize,
        kind: usize,
        change: i8,
    ) -> u8 {
        let filter = &header.loop_filter;
        let level = i32::from(filter.levels[self.index]) + i32::from(change);
        let mut level = level.clamp(0, MAX_LEVEL);
        if let Some(change) = header.segmentation.loop_filter_delta(segment, self.index) {
            level = (level + change).clamp(0, MAX_LEVEL);
        }
        if filter.delta_enabled {
            let shift = level >> 5;
            level += i32::from(filter.ref_deltas[reference]) << shift;
            if reference as i8 != INTRA_FRAME {
                level += i32::from(filter.mode_deltas[kind]) << shift;
            }
            level = level.clamp(0, MAX_LEVEL);
        }
        level as u8
    }

    fn get(&self, header: &FrameHeader, block: &BlockInfo) -> u8 {
        let reference = block.references[0].max(INTRA_FRAME) as usize;
        let is_global = matches!(block.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV);
        let kind = usize::from(block.mode >= mode::NEAREST_MV && !is_global);
        let deltas = &header.deltas;
        if !deltas.loop_filter {
            return self.table[usize::from(block.segment_id)][reference][kind];
        }
        let index = if deltas.loop_filter_multi { self.index } else { 0 };
        self.compute(header, block.segment_id, reference, kind, block.delta_lf[index])
    }
}

/// Smooths edges of one direction in one plane.
struct PlaneFilter<'a> {
    header: &'a FrameHeader,
    strengths: &'a Strengths,
    blocks: &'a Grid<BlockInfo>,
    tx_sizes: &'a Grid<TxSize>,
    plane: usize,
    shifts: (usize, usize),
    bit_depth: u8,
}

impl PlaneFilter<'_> {
    /// The block and transform at a position, which is in units of 4 luma samples.
    fn at(&self, row: usize, column: usize) -> (&BlockInfo, TxSize) {
        let (shift_x, shift_y) = self.shifts;
        let place = (row | shift_y, column | shift_x);
        let block = &self.blocks[place];
        let size = if self.plane == 0 {
            self.tx_sizes[place]
        } else if self.header.lossless[usize::from(block.segment_id)] {
            TxSize::T4x4
        } else {
            let size = block.size.subsampled(shift_x, shift_y);
            size.map_or(TxSize::T4x4, |size| size.uv_tx_size())
        };
        (block, size)
    }

    /// The number of samples that may be used on each side of an edge between two transforms.
    fn reach(&self, length: usize, previous: usize) -> usize {
        match (length.min(previous), self.plane) {
            (4, _) => 2,
            (_, 1..) => 3,
            (8, _) => 4,
            _ => 7,
        }
    }

    fn filter_vertical_edges(&self, samples: &mut Grid<u16>, rows: Range<usize>) {
        let (shift_x, shift_y) = self.shifts;
        let size = &self.header.size;
        let stride = samples.stride();
        let rows = rows.start..rows.end.min(size.height.div_ceil(4));
        for row in rows.step_by(1 << shift_y) {
            let mut before: Option<(&BlockInfo, TxSize)> = None;
            let mut column = 0;
            while column * 4 < size.width {
                let (block, tx_size) = self.at(row, column);
                let x = (column * 4) >> shift_x;
                if let Some((other, other_size)) = before {
                    let is_block_edge = x % self.plane_length(block.size.width(), shift_x) == 0;
                    let level = self.level(block, other, is_block_edge);
                    if level > 0 {
                        let reach = self.reach(tx_size.width(), other_size.width());
                        let limits = Limits::new(self.header, level, self.bit_depth);
                        let samples = samples.tail_mut((row * 4) >> shift_y, x - reach);
                        smooth_edge(samples, 1, stride, reach, &limits);
                    }
                }
                before = Some((block, tx_size));
                column += tx_size.width4() << shift_x;
            }
        }
    }

    fn filter_horizontal_edges(&self, samples: &mut Grid<u16>, rows: Range<usize>) {
        let (shift_x, shift_y) = self.shifts;
        let size = &self.header.size;
        let stride = samples.stride();
        let start = rows.start.next_multiple_of(1 << shift_y).max(1 << shift_y);
        let rows = start..rows.end.min(size.height.div_ceil(4));
        for row in rows.step_by(1 << shift_y) {
            let y = (row * 4) >> shift_y;
            for column in (0..size.width.div_ceil(4)).step_by(1 << shift_x) {
                let (block, tx_size) = self.at(row, column);
                if y % tx_size.height() != 0 {
                    continue;
                }
                let (other, other_size) = self.at(row - (1 << shift_y), column);
                let is_block_edge = y % self.plane_length(block.size.height(), shift_y) == 0;
                let level = self.level(block, other, is_block_edge);
                if level > 0 {
                    let reach = self.reach(tx_size.height(), other_size.height());
                    let limits = Limits::new(self.header, level, self.bit_depth);
                    let samples = samples.tail_mut(y - reach, (column * 4) >> shift_x);
                    smooth_edge(samples, stride, 1, reach, &limits);
                }
            }
        }
    }

    /// The width or height of a block in this plane.
    fn plane_length(&self, length: usize, shift: usize) -> usize {
        (length >> shift).max(4)
    }

    /// How strongly to smooth the edge between two transforms. Within a block there is nothing to
    /// smooth if it is only a prediction from another frame.
    fn level(&self, block: &BlockInfo, other: &BlockInfo, is_block_edge: bool) -> u8 {
        if !is_block_edge && block.skip && !block.is_intra() {
            return 0;
        }
        match self.strengths.get(self.header, block) {
            0 => self.strengths.get(self.header, other),
            level => level,
        }
    }
}

/// The largest differences between samples for each kind of smoothing.
struct Limits {
    /// Between neighbors on one side.
    inner: i32,
    /// Across the edge.
    edge: i32,
    /// Above this, only the closest samples are changed.
    detail: i32,
    /// In a flat area, where more samples are changed.
    flat: i32,
    bit_depth: u8,
}

impl Limits {
    fn new(header: &FrameHeader, level: u8, bit_depth: u8) -> Self {
        let sharpness = i32::from(header.loop_filter.sharpness);
        let level = i32::from(level);
        let mut inner = level >> (i32::from(sharpness > 0) + i32::from(sharpness > 4));
        if sharpness > 0 {
            inner = inner.min(9 - sharpness);
        }
        let inner = inner.max(1);
        let shift = bit_depth - 8;
        Limits {
            inner: inner << shift,
            edge: (2 * (level + 2) + inner) << shift,
            detail: level >> 4 << shift,
            flat: 1 << shift,
            bit_depth,
        }
    }
}

/// Smooths 4 lines across an edge. The samples start with the first one that is read, `reach`
/// samples before the edge.
fn smooth_edge(samples: &mut [u16], across: usize, along: usize, reach: usize, limits: &Limits) {
    for i in 0..4 {
        let samples = &mut samples[i * along..];
        match reach {
            2 => smooth_line::<2, 4>(samples, across, limits),
            3 => smooth_line::<3, 6>(samples, across, limits),
            4 => smooth_line::<4, 8>(samples, across, limits),
            _ => smooth_line::<7, 14>(samples, across, limits),
        }
    }
}

/// Smooths one line, with `N` samples on each side of the edge.
#[inline(always)]
fn smooth_line<const N: usize, const BOTH: usize>(
    samples: &mut [u16],
    across: usize,
    limits: &Limits,
) {
    let samples = &mut samples[..(BOTH - 1) * across + 1];
    let mut line = [0i32; BOTH];
    for (value, &sample) in line.iter_mut().zip(samples.iter().step_by(across)) {
        *value = i32::from(sample);
    }
    // The samples before and after the edge, starting at the edge
    let p = |i: usize| line[N - 1 - i];
    let q = |i: usize| line[N + i];
    let steps = |i: usize| (p(i + 1) - p(i)).abs().max((q(i + 1) - q(i)).abs());
    let from_edge = |i: usize| (p(i) - p(0)).abs().max((q(i) - q(0)).abs());

    let is_smooth = (0..N.min(4) - 1).all(|i| steps(i) <= limits.inner)
        && (p(0) - q(0)).abs() * 2 + (p(1) - q(1)).abs() / 2 <= limits.edge;
    if !is_smooth {
        return;
    }
    let is_flat = N > 2 && (1..N.min(4)).all(|i| from_edge(i) <= limits.flat);
    if !is_flat {
        let narrow = smooth_narrow([p(1), p(0), q(0), q(1)], limits);
        for (i, value) in narrow.into_iter().enumerate() {
            samples[(N - 2 + i) * across] = value;
        }
        return;
    }
    let is_wide = N == 7 && (4..7).all(|i| from_edge(i) <= limits.flat);
    if N == 7 && !is_wide {
        smooth_flat::<BOTH>(&line, 3, 0, 3, samples, across);
    } else {
        let (taps, doubled, shift) = match N {
            3 => (2, 1, 3),
            4 => (3, 0, 3),
            _ => (6, 1, 4),
        };
        smooth_flat::<BOTH>(&line, taps, doubled, shift, samples, across);
    }
}

/// Changes the two closest samples on each side of the edge.
#[inline(always)]
fn smooth_narrow([p1, p0, q0, q1]: [i32; 4], limits: &Limits) -> [u16; 4] {
    let half = 128 << (limits.bit_depth - 8);
    let clamp = |value: i32| value.clamp(-half, half - 1);
    let has_detail = (p1 - p0).abs() > limits.detail || (q1 - q0).abs() > limits.detail;
    let difference = if has_detail { clamp(p1 - q1) } else { 0 };
    let difference = clamp(difference + 3 * (q0 - p0));
    let change_q = clamp(difference + 4) >> 3;
    let change_p = clamp(difference + 3) >> 3;
    let outer = if has_detail { 0 } else { (change_q + 1) >> 1 };
    let max = 2 * half - 1;
    [p1 + outer, p0 + change_p, q0 - change_q, q1 - outer].map(|v| v.clamp(0, max) as u16)
}

/// Replaces samples by averages. An average has `taps` samples on each side of the center, and
/// the ones up to `doubled` away from it count twice.
#[inline(always)]
fn smooth_flat<const BOTH: usize>(
    line: &[i32; BOTH],
    taps: usize,
    doubled: usize,
    shift: u32,
    samples: &mut [u16],
    across: usize,
) {
    let edge = BOTH / 2;
    // The outermost samples that are used stay the same.
    let (first, last) = (edge - taps - 1, edge + taps);
    for i in edge - taps..edge + taps {
        let mut sum = 1 << shift >> 1;
        for j in 0..=2 * taps {
            let value = line[(i + j).saturating_sub(taps).clamp(first, last)];
            sum += if j.abs_diff(taps) <= doubled { 2 * value } else { value };
        }
        samples[i * across] = (sum >> shift) as u16;
    }
}
