//! Deblocking: smooths the edges between transforms.

use super::CodedFrame;
use crate::block::{flag, mode, BlockInfo, TxSize};
use crate::grid::{Grid, GridMut};
use crate::header::{FrameHeader, INTRA_FRAME};
use crate::sample::Sample;
use crate::simd::{dispatch, Shorts, Simd};
use std::ops::{DerefMut, Range};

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
                changes: frame.delta_lf,
                tx_sizes: frame.tx_sizes,
                plane,
                shifts: frame.shifts(plane),
                bit_depth: frame.sequence.info.bit_depth,
            })
        })
    }

    /// Smooths the vertical edges in some rows, given in units of 4 luma samples. No edge has an
    /// influence on another one of the same direction, so the order does not matter.
    pub fn smooth_vertical_edges<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        frame: &CodedFrame,
        planes: &mut [Grid<T, D>],
        rows: Range<usize>,
    ) {
        for filter in self.filters(frame, Pass::Vertical) {
            filter.filter_vertical_edges(planes[filter.plane].view_mut(), rows.clone());
        }
    }

    /// Smooths the horizontal edges at the top of some rows. Samples on both sides must have gone
    /// through the filter for vertical edges before.
    pub fn smooth_horizontal_edges<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        frame: &CodedFrame,
        planes: &mut [Grid<T, D>],
        rows: Range<usize>,
    ) {
        for filter in self.filters(frame, Pass::Horizontal) {
            filter.filter_horizontal_edges(planes[filter.plane].view_mut(), rows.clone());
        }
    }

    /// Smooths the vertical edges in some rows of one plane, and then the horizontal edges at the
    /// top of others.
    pub fn smooth_plane<T: Sample>(
        &self,
        frame: &CodedFrame,
        plane: usize,
        samples: &mut Grid<T>,
        [vertical, horizontal]: [Range<usize>; 2],
    ) {
        for filter in self.filters(frame, Pass::Vertical).filter(|filter| filter.plane == plane) {
            filter.filter_vertical_edges(samples.view_mut(), vertical.clone());
        }
        for filter in self.filters(frame, Pass::Horizontal).filter(|filter| filter.plane == plane) {
            filter.filter_horizontal_edges(samples.view_mut(), horizontal.clone());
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

    /// The strength for a block. It can come with changes for a part of the frame.
    fn get(&self, header: &FrameHeader, block: &BlockInfo, changes: Option<&[i8; 4]>) -> u8 {
        let reference = block.references[0].max(INTRA_FRAME) as usize;
        let is_global = matches!(block.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV);
        let kind = usize::from(block.mode >= mode::NEAREST_MV && !is_global);
        let index = if header.deltas.loop_filter_multi { self.index } else { 0 };
        match changes.map_or(0, |changes| changes[index]) {
            0 => self.table[usize::from(block.segment_id)][reference][kind],
            change => self.compute(header, block.segment_id, reference, kind, change),
        }
    }
}

/// Smooths edges of one direction in one plane.
struct PlaneFilter<'a> {
    header: &'a FrameHeader,
    strengths: &'a Strengths,
    blocks: &'a Grid<BlockInfo>,
    tx_sizes: &'a Grid<TxSize>,
    /// Changes of the strengths for each 64x64 samples, if there are any.
    changes: Option<&'a Grid<[i8; 4]>>,
    plane: usize,
    shifts: (usize, usize),
    bit_depth: u8,
}

impl PlaneFilter<'_> {
    /// The block and transform at a position, which is in units of 4 luma samples.
    fn at(&self, row: usize, column: usize) -> Part<'_> {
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
        let changes = self.changes.map(|changes| &changes[(row / 16, column / 16)]);
        Part { block, size, changes }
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

    fn filter_vertical_edges<T: Sample>(&self, mut samples: GridMut<T>, rows: Range<usize>) {
        let stride = samples.stride();
        let step = 1 << self.shifts.1;
        let rows = rows.start..rows.end.min(self.header.size.height.div_ceil(4));
        // Two rows of transforms often have the same edges.
        for row in rows.clone().step_by(2 * step) {
            let both = [row, row + step];
            let mut walks = [Walk::default(); 2];
            let mut edges = [self.next_edge(row, &mut walks[0]), None];
            if both[1] < rows.end {
                edges[1] = self.next_edge(both[1], &mut walks[1]);
            }
            while let Some(first) = edges.into_iter().flatten().map(|edge| edge.place).min() {
                let used = edges.map(|edge| edge.is_some_and(|edge| edge.place == first));
                let is_same = used[0] && edges[0] == edges[1];
                for i in 0..2 {
                    let Some(edge) = edges[i].filter(|_| used[i]) else { continue };
                    if i == 0 || !is_same {
                        let y = (both[i] * 4) >> self.shifts.1;
                        let limits = Limits::new(self.header, edge.level, self.bit_depth);
                        let start = edge.place - edge.reach.max(4);
                        let count = if is_same { 8 } else { 4 };
                        smooth_rows(samples.tail_mut(y, start), stride, count, edge.reach, &limits);
                    }
                    edges[i] = self.next_edge(both[i], &mut walks[i]);
                }
            }
        }
    }

    /// Finds the next vertical edge in a row that has to be smoothed. The row is in units of 4
    /// luma samples.
    #[inline]
    fn next_edge<'a>(&'a self, row: usize, walk: &mut Walk<'a>) -> Option<Edge> {
        let shift_x = self.shifts.0;
        while walk.column * 4 < self.header.size.width {
            let part = self.at(row, walk.column);
            let place = (walk.column * 4) >> shift_x;
            walk.column += part.size.width4() << shift_x;
            let Some(other) = walk.before.replace(part) else { continue };
            let is_block_edge = place % self.plane_length(part.block.size.width(), shift_x) == 0;
            let level = self.level(part, other, is_block_edge);
            if level > 0 {
                let reach = self.reach(part.size.width(), other.size.width());
                return Some(Edge { place, reach, level });
            }
        }
        None
    }

    fn filter_horizontal_edges<T: Sample>(&self, mut samples: GridMut<T>, rows: Range<usize>) {
        let (shift_x, shift_y) = self.shifts;
        let size = &self.header.size;
        let start = rows.start.next_multiple_of(1 << shift_y).max(1 << shift_y);
        let rows = start..rows.end.min(size.height.div_ceil(4));
        let columns = size.width.div_ceil(4);
        for row in rows.step_by(1 << shift_y) {
            let y = (row * 4) >> shift_y;
            // The last edges with the same properties, and where they start and end
            let mut run: Option<(Edge, usize)> = None;
            let mut column = 0;
            while column < columns {
                let part = self.at(row, column);
                let end = (column + (part.size.width4() << shift_x)).min(columns);
                if y % part.size.height() != 0 {
                    column = end;
                    continue;
                }
                let is_block_edge = y % self.plane_length(part.block.size.height(), shift_y) == 0;
                for column in (column..end).step_by(1 << shift_x) {
                    let other = self.at(row - (1 << shift_y), column);
                    let level = self.level(part, other, is_block_edge);
                    if level == 0 {
                        continue;
                    }
                    let place = (column * 4) >> shift_x;
                    let reach = self.reach(part.size.height(), other.size.height());
                    match &mut run {
                        Some((edge, end))
                            if *end == place && (edge.reach, edge.level) == (reach, level) =>
                        {
                            *end += 4;
                        }
                        _ => {
                            if let Some((edge, end)) = run {
                                self.smooth_run(&mut samples, y, edge, end);
                            }
                            run = Some((Edge { place, reach, level }, place + 4));
                        }
                    }
                }
                column = end;
            }
            if let Some((edge, end)) = run {
                self.smooth_run(&mut samples, y, edge, end);
            }
        }
    }

    /// Smooths a horizontal edge from its place up to an end.
    fn smooth_run<T: Sample>(&self, samples: &mut GridMut<T>, y: usize, edge: Edge, end: usize) {
        let stride = samples.stride();
        let limits = Limits::new(self.header, edge.level, self.bit_depth);
        let samples = samples.tail_mut(y - edge.reach, edge.place);
        let (mut done, all) = (0, end - edge.place);
        while done < all {
            let count = [16, 8, 4].into_iter().find(|count| done + count <= all).unwrap_or(4);
            smooth_columns(&mut samples[done..], stride, count, edge.reach, &limits);
            done += count;
        }
    }

    /// The width or height of a block in this plane.
    fn plane_length(&self, length: usize, shift: usize) -> usize {
        (length >> shift).max(4)
    }

    /// How strongly to smooth the edge between two transforms. Within a block there is nothing to
    /// smooth if it is only a prediction from another frame.
    fn level(&self, part: Part, other: Part, is_block_edge: bool) -> u8 {
        if !is_block_edge && part.block.has(flag::SKIP) && !part.block.is_intra() {
            return 0;
        }
        let level = |part: Part| self.strengths.get(self.header, part.block, part.changes);
        match level(part) {
            0 => level(other),
            level => level,
        }
    }
}

/// A transform and its block.
#[derive(Clone, Copy)]
struct Part<'a> {
    block: &'a BlockInfo,
    size: TxSize,
    changes: Option<&'a [i8; 4]>,
}

/// Where an edge crosses a row or column of transforms, and how it is smoothed.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Edge {
    /// The number of samples before it.
    place: usize,
    reach: usize,
    level: u8,
}

/// How far a search for edges has come in a row.
#[derive(Clone, Copy, Default)]
struct Walk<'a> {
    /// In units of 4 luma samples.
    column: usize,
    before: Option<Part<'a>>,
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

dispatch! {
    /// Smooths a horizontal edge for 4, 8 or 16 columns. The samples start `reach` rows above it.
    fn smooth_columns[T: Sample](
        samples: &mut [T],
        stride: usize,
        count: usize,
        reach: usize,
        limits: &Limits,
    ) = columns_with_any_reach;

    /// Smooths a vertical edge for 4 or 8 rows. The samples start `reach` columns before it, but at
    /// least 4.
    fn smooth_rows[T: Sample](
        samples: &mut [T],
        stride: usize,
        count: usize,
        reach: usize,
        limits: &Limits,
    ) = rows_with_any_reach;
}

#[inline(always)]
fn columns_with_any_reach<S: Simd, T: Sample>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    count: usize,
    reach: usize,
    limits: &Limits,
) {
    match reach {
        2 => any_columns::<_, T, 2, 4>(simd, samples, stride, count, limits),
        3 => any_columns::<_, T, 3, 6>(simd, samples, stride, count, limits),
        4 => any_columns::<_, T, 4, 8>(simd, samples, stride, count, limits),
        _ => any_columns::<_, T, 7, 14>(simd, samples, stride, count, limits),
    }
}

#[inline(always)]
fn any_columns<S: Simd, T: Sample, const N: usize, const BOTH: usize>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    count: usize,
    limits: &Limits,
) {
    match count {
        4 => columns::<_, T, N, BOTH, 4>(simd.four(), samples, stride, limits),
        8 => columns::<_, T, N, BOTH, 8>(simd.four(), samples, stride, limits),
        _ => columns::<_, T, N, BOTH, 16>(simd.eight(), samples, stride, limits),
    }
}

/// Smooths `COUNT` columns with `N` samples on each side of the edge.
#[inline(always)]
fn columns<S: Simd, T: Sample, const N: usize, const BOTH: usize, const COUNT: usize>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    limits: &Limits,
) {
    let samples = &mut samples[..(BOTH - 1) * stride + COUNT];
    let mut line = [simd.short_pairs(0, 0); BOTH];
    for i in 0..BOTH {
        line[i] = simd.load_shorts::<_, COUNT>(&samples[i * stride..]);
    }
    let changed = smooth::<S, N, BOTH>(simd, &mut line, COUNT, limits);
    for i in N - changed..N + changed {
        line[i].store::<_, COUNT>(&mut samples[i * stride..]);
    }
}

#[inline(always)]
fn rows_with_any_reach<S: Simd, T: Sample>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    count: usize,
    reach: usize,
    limits: &Limits,
) {
    let simd = simd.four();
    match reach {
        2 => rows::<_, T, 2, 4>(simd, samples, stride, count, limits),
        3 => rows::<_, T, 3, 6>(simd, samples, stride, count, limits),
        4 => rows::<_, T, 4, 8>(simd, samples, stride, count, limits),
        _ => long_rows(simd, samples, stride, count, limits),
    }
}

/// Smooths rows with up to 4 samples on each side of the edge.
#[inline(always)]
fn rows<S: Simd, T: Sample, const N: usize, const BOTH: usize>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    count: usize,
    limits: &Limits,
) {
    let samples = &mut samples[..(count - 1) * stride + 8];
    let mut columns = load_columns(simd, samples, stride, count);
    let mut line = [simd.short_pairs(0, 0); BOTH];
    line.copy_from_slice(&columns[4 - N..4 + N]);
    if smooth::<S, N, BOTH>(simd, &mut line, count, limits) > 0 {
        columns[4 - N..4 + N].copy_from_slice(&line);
        store_columns::<S, T>(columns, samples, stride, count);
    }
}

/// Smooths rows with 7 samples on each side of the edge.
#[inline(always)]
fn long_rows<S: Simd, T: Sample>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    count: usize,
    limits: &Limits,
) {
    let samples = &mut samples[..(count - 1) * stride + 14];
    let mut line = [simd.short_pairs(0, 0); 14];
    let first = load_columns(simd, samples, stride, count);
    let last = load_columns(simd, &samples[6..], stride, count);
    line[..8].copy_from_slice(&first);
    line[8..].copy_from_slice(&last[2..]);
    let changed = smooth::<S, 7, 14>(simd, &mut line, count, limits);
    let mut store = |first: usize| {
        let mut columns = [line[0]; 8];
        columns.copy_from_slice(&line[first..first + 8]);
        store_columns::<S, T>(columns, &mut samples[first..], stride, count);
    };
    match changed {
        0 => {}
        1..=4 => store(3),
        _ => {
            store(0);
            store(6);
        }
    }
}

/// Loads 8 columns of 4 or 8 rows.
#[inline(always)]
fn load_columns<S: Simd, T: Sample>(
    simd: S,
    samples: &[T],
    stride: usize,
    count: usize,
) -> [S::Shorts; 8] {
    let mut rows = [simd.short_pairs(0, 0); 8];
    for i in 0..count {
        rows[i] = simd.load_shorts::<_, 8>(&samples[i * stride..]);
    }
    transpose(rows)
}

#[inline(always)]
fn store_columns<S: Simd, T: Sample>(
    columns: [S::Shorts; 8],
    samples: &mut [T],
    stride: usize,
    count: usize,
) {
    let rows = transpose(columns);
    for i in 0..count {
        rows[i].store::<_, 8>(&mut samples[i * stride..]);
    }
}

/// Turns 8 rows into columns.
#[inline(always)]
fn transpose<T: Shorts>(mut rows: [T; 8]) -> [T; 8] {
    // The place of a number is made of the 3 bits for its row and the 3 bits for its column. Each
    // step moves all of them up by one bit, and the highest one to the end.
    for _ in 0..3 {
        let mut next = rows;
        for i in 0..4 {
            [next[2 * i], next[2 * i + 1]] = rows[i].interleave(rows[i + 4]);
        }
        rows = next;
    }
    rows
}

/// Smooths lines with `N` samples on each side of the edge. If there are only 4 of them, the rest
/// of the vectors must be zero. Returns how many samples on each side have changed at most.
#[inline(always)]
fn smooth<S: Simd, const N: usize, const BOTH: usize>(
    simd: S,
    line: &mut [S::Shorts; BOTH],
    count: usize,
    limits: &Limits,
) -> usize {
    let used = match count {
        4 => simd.load_shorts::<_, 4>(&[-1i16; 4]),
        _ => simd.short_pairs(-1, -1),
    };
    let (p1, p0, q0, q1) = (line[N - 2], line[N - 1], line[N], line[N + 1]);
    let first_steps = (p1 - p0).abs().max((q1 - q0).abs());
    let mut steps = first_steps;
    for i in 1..N.min(4) - 1 {
        steps = steps.max((line[N - 2 - i] - line[N - 1 - i]).abs());
        steps = steps.max((line[N + 1 + i] - line[N + i]).abs());
    }
    let edge = (p0 - q0).abs();
    let edge = edge + edge + (p1 - q1).abs().shift_right(1);
    let is_smooth = is_at_most(simd, steps, limits.inner);
    let is_smooth = is_smooth.and(is_at_most(simd, edge, limits.edge)).and(used);
    if is_smooth.is_zero() {
        return 0;
    }

    let mut is_flat = simd.short_pairs(0, 0);
    if N > 2 {
        let mut distance = first_steps;
        for i in 2..N.min(4) {
            distance = distance.max((line[N - 1 - i] - p0).abs()).max((line[N + i] - q0).abs());
        }
        is_flat = is_at_most(simd, distance, limits.flat).and(is_smooth);
    }
    let mut result = *line;
    let mut changed = 2;
    if !(is_smooth - is_flat).is_zero() {
        let narrow = smooth_narrow(simd, [p1, p0, q0, q1], first_steps, limits);
        for i in 0..4 {
            result[N - 2 + i] = result[N - 2 + i].replace(is_smooth, narrow[i]);
        }
    }
    if N > 2 && !is_flat.is_zero() {
        if N == 3 {
            let flat = average::<S, 4, BOTH>(simd, line, 1, 3);
            for i in 0..4 {
                result[N - 2 + i] = result[N - 2 + i].replace(is_flat, flat[i]);
            }
        } else {
            changed = 3;
            let flat = average::<S, 6, BOTH>(simd, line, 0, 3);
            for i in 0..6 {
                result[N - 3 + i] = result[N - 3 + i].replace(is_flat, flat[i]);
            }
        }
        if N == 7 {
            let mut distance = simd.short_pairs(0, 0);
            for i in 4..7 {
                distance = distance.max((line[N - 1 - i] - p0).abs()).max((line[N + i] - q0).abs());
            }
            let is_wide = is_at_most(simd, distance, limits.flat).and(is_flat);
            if !is_wide.is_zero() {
                changed = 6;
                let wide = average::<S, 12, BOTH>(simd, line, 1, 4);
                for i in 0..12 {
                    result[1 + i] = result[1 + i].replace(is_wide, wide[i]);
                }
            }
        }
    }
    *line = result;
    changed
}

#[inline(always)]
fn is_at_most<S: Simd>(simd: S, values: S::Shorts, limit: i16) -> S::Shorts {
    simd.short_pairs(limit + 1, limit + 1).is_above(values)
}

/// Changes the two closest samples on each side of the edge.
#[inline(always)]
fn smooth_narrow<S: Simd>(
    simd: S,
    [p1, p0, q0, q1]: [S::Shorts; 4],
    steps: S::Shorts,
    limits: &Limits,
) -> [S::Shorts; 4] {
    let half = 128 << (limits.bit_depth - 8);
    let (lowest, highest) = (-half, half - 1);
    let has_detail = steps.is_above(simd.short_pairs(limits.detail, limits.detail));
    let across = q0 - p0;
    let difference = (p1 - q1).clamp(lowest, highest).and(has_detail);
    let difference = (difference + across + across + across).clamp(lowest, highest);
    let change_p = (difference + simd.short_pairs(3, 3)).clamp(lowest, highest).shift_right(3);
    let change_q = (difference + simd.short_pairs(4, 4)).clamp(lowest, highest).shift_right(3);
    let none = simd.short_pairs(0, 0);
    let outer = (change_q + simd.short_pairs(1, 1)).shift_right(1).replace(has_detail, none);
    let mut results = [p1 + outer, p0 + change_p, q0 - change_q, q1 - outer];
    for result in &mut results {
        *result = result.clamp(0, 2 * half - 1);
    }
    results
}

/// Gives averages for the `COUNT` samples around the edge. An average has `COUNT / 2` samples on
/// each side of the center, and the ones up to `doubled` away from it count twice.
#[inline(always)]
fn average<S: Simd, const COUNT: usize, const BOTH: usize>(
    simd: S,
    line: &[S::Shorts; BOTH],
    doubled: usize,
    shift: u32,
) -> [S::Shorts; COUNT] {
    let (edge, taps) = (BOTH / 2, COUNT / 2);
    // The outermost samples that are used stay the same.
    let (first, last) = (edge - taps - 1, edge + taps);
    // The sample at a distance from the first average
    let at = |i: usize, before: usize| (edge - taps + i).saturating_sub(before).clamp(first, last);
    // The sums can need all 16 bits.
    let mut sum = simd.short_pairs(1 << shift >> 1, 1 << shift >> 1);
    for i in 0..=2 * taps {
        sum = sum + line[at(i, taps)];
    }
    for i in 0..=2 * doubled {
        sum = sum + line[at(i, doubled)];
    }
    let mut output = [sum; COUNT];
    for i in 0..COUNT {
        output[i] = sum.shift_right_unsigned(shift);
        sum = sum + line[at(i + taps + 1, 0)] - line[at(i, taps)];
        sum = sum + line[at(i + doubled + 1, 0)] - line[at(i, doubled)];
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::with_all_vectors;

    /// The samples of a line across an edge, computed like in the specification.
    fn smooth_line(line: &[u16], reach: usize, limits: &Limits) -> Vec<u16> {
        let samples: Vec<i32> = line.iter().map(|&sample| i32::from(sample)).collect();
        // The samples before and after the edge, starting at the edge
        let p = |i: usize| samples[reach - 1 - i];
        let q = |i: usize| samples[reach + i];
        let from_edge = |range: Range<usize>, limit: i16| {
            let mut distances = range.map(|i| (p(i) - p(0)).abs().max((q(i) - q(0)).abs()));
            distances.all(|distance| distance <= i32::from(limit))
        };
        let steps = |i: usize| (p(i + 1) - p(i)).abs().max((q(i + 1) - q(i)).abs());
        let edge = (p(0) - q(0)).abs() * 2 + (p(1) - q(1)).abs() / 2;
        let is_smooth = (0..reach.min(4) - 1).all(|i| steps(i) <= i32::from(limits.inner))
            && edge <= i32::from(limits.edge);
        let is_flat = reach > 2 && from_edge(1..reach.min(4), limits.flat);
        let is_wide = reach == 7 && from_edge(4..7, limits.flat);
        let mut output = line.to_vec();
        if is_smooth && is_flat {
            let (taps, doubled, shift) = match reach {
                3 => (2, 1, 3),
                7 if is_wide => (6, 1, 4),
                _ => (3, 0, 3),
            };
            for i in reach - taps..reach + taps {
                // The outermost samples that are used stand for all behind them.
                let at = |k: i32| {
                    let ends = [reach - taps - 1, reach + taps].map(|end| end as i32);
                    samples[(i as i32 + k).clamp(ends[0], ends[1]) as usize]
                };
                let taps = taps as i32;
                let sum =
                    (-taps..=taps).map(at).sum::<i32>() + (-doubled..=doubled).map(at).sum::<i32>();
                output[i] = ((sum + (1 << shift >> 1)) >> shift) as u16;
            }
        } else if is_smooth {
            let half = 128 << (limits.bit_depth - 8);
            let clamp = |value: i32| value.clamp(-half, half - 1);
            let has_detail = steps(0) > i32::from(limits.detail);
            let difference = if has_detail { clamp(p(1) - q(1)) } else { 0 };
            let difference = clamp(difference + 3 * (q(0) - p(0)));
            let [change_q, change_p] = [4, 3].map(|rounding| clamp(difference + rounding) >> 3);
            let outer = if has_detail { 0 } else { (change_q + 1) >> 1 };
            let results = [p(1) + outer, p(0) + change_p, q(0) - change_q, q(1) - outer];
            for (output, result) in output[reach - 2..].iter_mut().zip(results) {
                *output = result.clamp(0, 2 * half - 1) as u16;
            }
        }
        output
    }

    #[test]
    fn matches_simple_way() {
        let mut state = 1u32;
        let mut random = |limit: u32| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) % limit
        };
        for i in 0..6000 {
            let bit_depth = [8, 10, 12][i % 3];
            let shift = bit_depth - 8;
            let level = 1 + random(63) as i16;
            let limits = Limits {
                inner: level << shift,
                edge: (3 * level + 4) << shift,
                detail: level >> 4 << shift,
                flat: 1 << shift,
                bit_depth,
            };
            // Two areas that are almost flat, with some lines that are not
            let base = [random(1 << bit_depth) as i32, random(100) as i32 - 50];
            let noise = [1, 2 << shift, 8 << shift][random(3) as usize];
            let samples: Vec<u16> = (0..16 * 16)
                .map(|k| {
                    let (x, noise) = (k % 16, if random(40) == 0 { 60 << shift } else { noise });
                    let side = if x < 7 { 0 } else { base[1] << shift };
                    let value = base[0] + side + random(noise) as i32;
                    value.clamp(0, (1 << bit_depth) - 1) as u16
                })
                .collect();
            with_all_vectors!(check_with(&samples, &limits));
        }
    }

    /// Smooths an edge between the columns 7 and 8 of a square with 16 samples on each side, and
    /// the same for rows.
    fn check_with<S: Simd>(simd: S, samples: &[u16], limits: &Limits) {
        for (reach, count) in [2, 3, 4, 7].into_iter().flat_map(|r| [4, 8, 16].map(|c| (r, c))) {
            let mut expected = samples.to_vec();
            for row in expected.chunks_exact_mut(16).take(count) {
                let line = &mut row[7 - reach..7 + reach];
                line.copy_from_slice(&smooth_line(line, reach, limits));
            }
            let mut output = samples.to_vec();
            if count <= 8 {
                let samples = &mut output[7 - reach.max(4)..];
                rows_with_any_reach(simd, samples, 16, count, reach, limits);
                assert!(output == expected, "rows, {reach} {count}");
            }
            let turn = |samples: &[u16]| -> Vec<u16> {
                (0..256).map(|i| samples[i % 16 * 16 + i / 16]).collect()
            };
            let mut output = turn(samples);
            columns_with_any_reach(simd, &mut output[(7 - reach) * 16..], 16, count, reach, limits);
            assert!(turn(&output) == expected, "columns, {reach} {count}");
        }
    }
}
