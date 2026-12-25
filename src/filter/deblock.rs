//! Deblocking: smooths the edges between transforms.

use super::CodedFrame;
use crate::block::{mode, BlockInfo, TxSize};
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
        frame: &CodedFrame<'a>,
        pass: Pass,
    ) -> impl Iterator<Item = PlaneFilter<'a>> {
        let frame = *frame;
        self.strengths.iter().enumerate().filter_map(move |(plane, strengths)| {
            Some(PlaneFilter {
                header: frame.header,
                strengths: &strengths.as_ref()?[pass as usize],
                blocks: frame.blocks,
                tx_sizes: frame.tx_sizes,
                plane,
                shifts: frame.shifts(plane),
                bit_depth: frame.sequence.info.bit_depth,
            })
        })
    }

    /// Smooths the vertical edges in some rows, given in units of 4 luma samples. No edge has an
    /// influence on another one of the same direction, so the order does not matter.
    pub fn smooth_vertical_edges(
        &self,
        frame: &CodedFrame,
        planes: &mut [Grid<u16>],
        rows: Range<usize>,
    ) {
        for filter in self.filters(frame, Pass::Vertical) {
            filter.filter_vertical_edges(&mut planes[filter.plane], rows.clone());
        }
    }

    /// Smooths the horizontal edges at the top of some rows. Samples on both sides must have gone
    /// through the filter for vertical edges before.
    pub fn smooth_horizontal_edges(
        &self,
        frame: &CodedFrame,
        planes: &mut [Grid<u16>],
        rows: Range<usize>,
    ) {
        for filter in self.filters(frame, Pass::Horizontal) {
            filter.filter_horizontal_edges(&mut planes[filter.plane], rows.clone());
        }
    }

    /// Smooths all edges of one plane in some rows, which must be all of the frame or a part that
    /// starts where no edge is smoothed.
    pub fn smooth_plane(
        &self,
        frame: &CodedFrame,
        plane: usize,
        samples: &mut Grid<u16>,
        rows: Range<usize>,
    ) {
        for filter in self.filters(frame, Pass::Vertical).filter(|filter| filter.plane == plane) {
            filter.filter_vertical_edges(samples, rows.clone());
        }
        for filter in self.filters(frame, Pass::Horizontal).filter(|filter| filter.plane == plane) {
            filter.filter_horizontal_edges(samples, rows.clone());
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
    inner: i16,
    /// Across the edge.
    edge: i16,
    /// Above this, only the closest samples are changed.
    detail: i16,
    /// In a flat area, where more samples are changed.
    flat: i16,
    bit_depth: u8,
}

impl Limits {
    fn new(header: &FrameHeader, level: u8, bit_depth: u8) -> Self {
        let sharpness = i16::from(header.loop_filter.sharpness);
        let level = i16::from(level);
        let mut inner = level >> (i16::from(sharpness > 0) + i16::from(sharpness > 4));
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

/// How many lines across an edge are smoothed at once.
const LANES: usize = 4;

/// A sample of each line.
type Lanes = [i16; LANES];

/// Smooths 4 lines across an edge. The samples start with the first one that is read, `reach`
/// samples before the edge.
fn smooth_edge(samples: &mut [u16], across: usize, along: usize, reach: usize, limits: &Limits) {
    match reach {
        2 => smooth_lines::<2, 4>(samples, across, along, limits),
        3 => smooth_lines::<3, 6>(samples, across, along, limits),
        4 => smooth_lines::<4, 8>(samples, across, along, limits),
        _ => smooth_lines::<7, 14>(samples, across, along, limits),
    }
}

#[inline(always)]
fn lanes(value: impl Fn(usize) -> i16) -> Lanes {
    std::array::from_fn(value)
}

/// The larger one of two differences, for each line.
#[inline(always)]
fn largest_difference([a, b]: [&Lanes; 2], [c, d]: [&Lanes; 2]) -> Lanes {
    lanes(|l| (a[l] - b[l]).abs().max((c[l] - d[l]).abs()))
}

#[inline(always)]
fn max(a: Lanes, b: Lanes) -> Lanes {
    lanes(|l| a[l].max(b[l]))
}

/// Smooths lines with `N` samples on each side of the edge.
#[inline(always)]
fn smooth_lines<const N: usize, const BOTH: usize>(
    samples: &mut [u16],
    across: usize,
    along: usize,
    limits: &Limits,
) {
    let samples = &mut samples[..(BOTH - 1) * across + (LANES - 1) * along + 1];
    let mut line = [[0i16; LANES]; BOTH];
    for (i, values) in line.iter_mut().enumerate() {
        *values = lanes(|l| samples[i * across + l * along] as i16);
    }
    // The samples before and after the edge, starting at the edge
    let p = |i: usize| &line[N - 1 - i];
    let q = |i: usize| &line[N + i];
    let steps = |i: usize| largest_difference([p(i + 1), p(i)], [q(i + 1), q(i)]);
    let from_edge = |i: usize| largest_difference([p(i), p(0)], [q(i), q(0)]);

    let first_steps = steps(0);
    let inner = (1..N.min(4) - 1).fold(first_steps, |inner, i| max(inner, steps(i)));
    let (p0, p1, q0, q1) = (p(0), p(1), q(0), q(1));
    let edge = lanes(|l| (p0[l] - q0[l]).abs() * 2 + (p1[l] - q1[l]).abs() / 2);
    let is_smooth: [bool; LANES] =
        std::array::from_fn(|l| (inner[l] <= limits.inner) & (edge[l] <= limits.edge));
    if is_smooth == [false; LANES] {
        return;
    }

    let mut is_flat = [false; LANES];
    if N > 2 {
        let distance = (2..N.min(4)).fold(first_steps, |d, i| max(d, from_edge(i)));
        is_flat = std::array::from_fn(|l| is_smooth[l] & (distance[l] <= limits.flat));
    }
    let mut is_wide = [false; LANES];
    if N == 7 && is_flat != [false; LANES] {
        let distance = max(from_edge(4), max(from_edge(5), from_edge(6)));
        is_wide = std::array::from_fn(|l| is_flat[l] & (distance[l] <= limits.flat));
    }

    let mut store = |first: usize, values: &[Lanes], used: [bool; LANES]| {
        for (i, values) in values.iter().enumerate() {
            for l in 0..LANES {
                if used[l] {
                    samples[(first + i) * across + l * along] = values[l] as u16;
                }
            }
        }
    };
    if is_flat != is_smooth {
        let narrow = smooth_narrow([p1, p0, q0, q1], &first_steps, limits);
        store(N - 2, &narrow, std::array::from_fn(|l| is_smooth[l] & !is_flat[l]));
    }
    if is_flat != is_wide {
        let used = std::array::from_fn(|l| is_flat[l] & !is_wide[l]);
        match N {
            3 => store(1, &smooth_flat::<4, BOTH>(&line, 1, 3), used),
            _ => store(N - 3, &smooth_flat::<6, BOTH>(&line, 0, 3), used),
        }
    }
    if is_wide != [false; LANES] {
        store(1, &smooth_flat::<12, BOTH>(&line, 1, 4), is_wide);
    }
}

/// Changes the two closest samples on each side of the edge.
#[inline(always)]
fn smooth_narrow([p1, p0, q0, q1]: [&Lanes; 4], steps: &Lanes, limits: &Limits) -> [Lanes; 4] {
    let half = 128 << (limits.bit_depth - 8);
    let clamp = |value: i16| value.clamp(-half, half - 1);
    let mut output = [[0; LANES]; 4];
    for l in 0..LANES {
        let has_detail = steps[l] > limits.detail;
        let difference = if has_detail { clamp(p1[l] - q1[l]) } else { 0 };
        let difference = clamp(difference + 3 * (q0[l] - p0[l]));
        let change_q = clamp(difference + 4) >> 3;
        let change_p = clamp(difference + 3) >> 3;
        let outer = if has_detail { 0 } else { (change_q + 1) >> 1 };
        let limit = |value: i16| value.clamp(0, 2 * half - 1);
        output[0][l] = limit(p1[l] + outer);
        output[1][l] = limit(p0[l] + change_p);
        output[2][l] = limit(q0[l] - change_q);
        output[3][l] = limit(q1[l] - outer);
    }
    output
}

/// Gives averages for the `COUNT` samples around the edge. An average has `COUNT / 2` samples on
/// each side of the center, and the ones up to `doubled` away from it count twice.
#[inline(always)]
fn smooth_flat<const COUNT: usize, const BOTH: usize>(
    line: &[Lanes; BOTH],
    doubled: usize,
    shift: u32,
) -> [Lanes; COUNT] {
    let (edge, taps) = (BOTH / 2, COUNT / 2);
    // The outermost samples that are used stay the same.
    let (first, last) = (edge - taps - 1, edge + taps);
    let start = edge - taps;
    // The sample at a distance from the first average. The sums can need all 16 bits.
    let at = |i: isize| &line[start.saturating_add_signed(i).clamp(first, last)];
    let (taps, doubled) = (taps as isize, doubled as isize);
    let mut sums = [1u16 << shift >> 1; LANES];
    let add = |sums: &mut [u16; LANES], values: &Lanes| {
        for l in 0..LANES {
            sums[l] = sums[l].wrapping_add(values[l] as u16);
        }
    };
    (-taps..=taps).for_each(|i| add(&mut sums, at(i)));
    (-doubled..=doubled).for_each(|i| add(&mut sums, at(i)));
    let mut output = [[0; LANES]; COUNT];
    for (i, output) in (0..).zip(&mut output) {
        *output = lanes(|l| (sums[l] >> shift) as i16);
        add(&mut sums, at(i + taps + 1));
        add(&mut sums, at(i + doubled + 1));
        let old = at(i - taps).iter().zip(at(i - doubled));
        for (sum, (&a, &b)) in sums.iter_mut().zip(old) {
            *sum = sum.wrapping_sub((a as u16).wrapping_add(b as u16));
        }
    }
    output
}
