//! Smoothing edges. Vectors have 16-bit numbers for the lines that cross an edge, and each of them can
//! have another level and reach another number of samples.

use super::edges::{LEVEL, LONG, LONGEST};
use crate::sample::Sample;
use crate::simd::{dispatch, Rows, RowsMut, Shorts, Simd};

/// The edges that cross 8 places next to each other, if the rest is zero.
const LEVELS: u64 = LEVEL as u64 * 0x0101_0101_0101_0101;

/// What is the same for all edges in a plane.
#[derive(Clone, Copy)]
pub(super) struct Settings {
    pub sharpness: u8,
    pub bit_depth: u8,
    /// The color planes have a shorter filter.
    pub is_color: bool,
}

/// How many samples on each side of an edge are used. This depends on the shortest transform. With
/// several edges at once it is the largest number.
#[derive(Clone, Copy)]
enum Reach {
    Two,
    Three,
    Four,
    Seven,
}

impl Settings {
    /// `edges` has all bits of some edges.
    #[inline(always)]
    fn reach(&self, edges: u8) -> Reach {
        match (edges & LONG != 0, edges & LONGEST != 0) {
            (false, _) => Reach::Two,
            _ if self.is_color => Reach::Three,
            (_, false) => Reach::Four,
            _ => Reach::Seven,
        }
    }
}

dispatch! {
    /// Smooths the vertical edges in up to 4 rows of transforms. `edges` has those of each row one
    /// after the other. Edges of the same direction have no influence on each other.
    pub(super) fn smooth_rows[T: Sample](
        samples: &mut [T], stride: usize, edges: &[u8], rows: usize, settings: &Settings,
    ) = rows_with_vectors;

    /// Smooths the horizontal edges below the first `above` lines.
    pub(super) fn smooth_columns[T: Sample](
        samples: &mut [T], stride: usize, above: usize, edges: &[u8], settings: &Settings,
    ) = columns_with_vectors;
}

/// The 8 edges that start at a place. There can be fewer.
#[inline(always)]
fn load_edges(edges: &[u8], x: usize) -> u64 {
    match edges[x..].first_chunk() {
        Some(edges) => u64::from_le_bytes(*edges),
        None => {
            let mut all = [0; 8];
            all[..edges.len() - x].copy_from_slice(&edges[x..]);
            u64::from_le_bytes(all)
        }
    }
}

#[inline(always)]
fn rows_with_vectors<S: Simd, T: Sample>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    edges: &[u8],
    rows: usize,
    settings: &Settings,
) {
    let columns = edges.len() / rows;
    for x in (0..columns).step_by(8) {
        let mut parts = [0; 4];
        let mut all = 0;
        for (i, part) in parts.iter_mut().enumerate().take(rows) {
            *part = load_edges(&edges[..(i + 1) * columns], i * columns + x);
            all |= *part;
        }
        // All rows that have an edge at a place are smoothed there together.
        let mut left = all & LEVELS;
        while left != 0 {
            let bit = left.trailing_zeros() / 8 * 8;
            left &= !(0xff << bit);
            let place = (x + bit as usize / 8) * 4;
            let mut edges = 0;
            for (i, part) in parts.iter().enumerate() {
                edges |= (part >> bit & 0xff) << (8 * i);
            }
            if rows == 4 {
                let reach = settings.reach((all >> bit) as u8);
                smooth_lines::<_, T, 16>(
                    simd.eight(),
                    samples,
                    stride,
                    place,
                    edges,
                    reach,
                    settings,
                );
                continue;
            }
            for i in 0..rows {
                let edge = (edges >> (8 * i)) as u8;
                if edge & LEVEL != 0 {
                    let (samples, reach) = (&mut samples[4 * i * stride..], settings.reach(edge));
                    smooth_lines::<_, T, 4>(
                        simd.four(),
                        samples,
                        stride,
                        place,
                        edge.into(),
                        reach,
                        settings,
                    );
                }
            }
        }
    }
}

/// Smooths `LINES` rows of samples at a vertical edge.
#[inline(always)]
fn smooth_lines<S: Simd, T: Sample, const LINES: usize>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    place: usize,
    edges: u64,
    reach: Reach,
    settings: &Settings,
) {
    let edges = simd.repeat_bytes(edges);
    match reach {
        Reach::Two => {
            short_lines::<_, T, 2, 4, LINES>(simd, samples, stride, place, edges, settings)
        }
        Reach::Three => {
            short_lines::<_, T, 3, 6, LINES>(simd, samples, stride, place, edges, settings);
        }
        Reach::Four => {
            short_lines::<_, T, 4, 8, LINES>(simd, samples, stride, place, edges, settings);
        }
        Reach::Seven => long_lines::<_, T, LINES>(simd, samples, stride, place, edges, settings),
    }
}

/// The same with up to 4 samples on each side of the edge.
#[inline(always)]
fn short_lines<S: Simd, T: Sample, const N: usize, const BOTH: usize, const LINES: usize>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    place: usize,
    edges: S::Shorts,
    settings: &Settings,
) {
    let samples = &mut samples[place - 4..][..(LINES - 1) * stride + 8];
    let mut columns = load_columns::<_, T, LINES>(simd, samples, stride);
    let mut line = [edges; BOTH];
    line.copy_from_slice(&columns[4 - N..4 + N]);
    match smooth::<S, N, BOTH>(simd, &mut line, edges, settings) {
        0 => {}
        1..=2 => {
            let columns = [line[N - 2], line[N - 1], line[N], line[N + 1]];
            store_four_columns::<S, T, LINES>(columns, &mut samples[2..], stride);
        }
        _ => {
            columns[4 - N..4 + N].copy_from_slice(&line);
            store_columns::<S, T, LINES>(columns, samples, stride);
        }
    }
}

/// The same with 7 samples on each side of the edge.
#[inline(always)]
fn long_lines<S: Simd, T: Sample, const LINES: usize>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    place: usize,
    edges: S::Shorts,
    settings: &Settings,
) {
    let samples = &mut samples[place - 8..][..(LINES - 1) * stride + 16];
    let first = load_columns::<_, T, LINES>(simd, samples, stride);
    let last = load_columns::<_, T, LINES>(simd, &samples[8..], stride);
    let mut line = [edges; 14];
    line[..7].copy_from_slice(&first[1..]);
    line[7..].copy_from_slice(&last[..7]);
    match smooth::<S, 7, 14>(simd, &mut line, edges, settings) {
        0 => {}
        1..=2 => {
            let columns = [line[5], line[6], line[7], line[8]];
            store_four_columns::<S, T, LINES>(columns, &mut samples[6..], stride);
        }
        3..=4 => {
            let mut columns = [edges; 8];
            columns.copy_from_slice(&line[3..11]);
            store_columns::<S, T, LINES>(columns, &mut samples[4..], stride);
        }
        _ => {
            let (mut before, mut behind) = (first, last);
            before[1..].copy_from_slice(&line[..7]);
            behind[..7].copy_from_slice(&line[7..]);
            store_columns::<S, T, LINES>(before, samples, stride);
            store_columns::<S, T, LINES>(behind, &mut samples[8..], stride);
        }
    }
}

/// Loads 8 columns. Each part of a vector with 128 bits has the next 8 lines.
#[inline(always)]
fn load_columns<S: Simd, T: Sample, const LINES: usize>(
    simd: S,
    samples: &[T],
    stride: usize,
) -> [S::Shorts; 8] {
    let mut lines = [simd.shorts(0); 8];
    for i in 0..LINES.min(8) {
        let parts = Rows::<_, 8>::new((&samples[i * stride..], 8 * stride), LINES.div_ceil(8));
        lines[i] = simd.load_rows(parts, 0);
    }
    transpose(lines)
}

#[inline(always)]
fn store_columns<S: Simd, T: Sample, const LINES: usize>(
    columns: [S::Shorts; 8],
    samples: &mut [T],
    stride: usize,
) {
    let lines = transpose(columns);
    for i in 0..LINES.min(8) {
        let parts = (&mut samples[i * stride..], 8 * stride);
        lines[i].store_rows(&mut RowsMut::<_, 8>::new(parts, LINES.div_ceil(8)), 0);
    }
}

/// Stores only 4 columns.
#[inline(always)]
fn store_four_columns<S: Simd, T: Sample, const LINES: usize>(
    columns: [S::Shorts; 4],
    samples: &mut [T],
    stride: usize,
) {
    let (first, last) = (columns[0].interleave(columns[2]), columns[1].interleave(columns[3]));
    for i in 0..LINES.min(8) / 4 {
        // Each part of these has two lines.
        let pairs = first[i].interleave(last[i]);
        for (k, pair) in pairs.into_iter().enumerate() {
            let samples = (&mut samples[(4 * i + 2 * k) * stride..], stride);
            if LINES == 16 {
                pair.store_rows(&mut RowsMut::<_, 4, 2>::pair(samples, 2, 8), 0);
            } else {
                pair.store_rows(&mut RowsMut::<_, 4>::new(samples, 2), 0);
            }
        }
    }
}

/// Turns 8 rows into columns, in each part with 128 bits.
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

#[inline(always)]
fn columns_with_vectors<S: Simd, T: Sample>(
    simd: S,
    samples: &mut [T],
    stride: usize,
    above: usize,
    edges: &[u8],
    settings: &Settings,
) {
    let whole = edges.len() / 4 * 4;
    for x in (0..edges.len()).step_by(8) {
        let eight = load_edges(edges, x);
        if eight & LEVELS == 0 {
            continue;
        }
        for x in (x..whole.min(x + 8)).step_by(4) {
            let edges = eight >> (8 * (x % 8)) & 0xffff_ffff;
            if edges & LEVELS != 0 {
                let reach = settings.reach((edges | edges >> 8 | edges >> 16 | edges >> 24) as u8);
                let samples = (&mut samples[4 * x..], stride);
                smooth_edge::<_, T, 16>(simd.eight(), samples, above, edges, reach, settings);
            }
        }
        // There can be a few places left.
        for x in whole.max(x)..edges.len().min(x + 8) {
            let edge = edges[x];
            if edge & LEVEL != 0 {
                let (samples, reach) = ((&mut samples[4 * x..], stride), settings.reach(edge));
                smooth_edge::<_, T, 4>(simd.four(), samples, above, edge.into(), reach, settings);
            }
        }
    }
}

/// Smooths `COLUMNS` columns of samples at a horizontal edge.
#[inline(always)]
fn smooth_edge<S: Simd, T: Sample, const COLUMNS: usize>(
    simd: S,
    samples: (&mut [T], usize),
    above: usize,
    edges: u64,
    reach: Reach,
    settings: &Settings,
) {
    let edges = simd.repeat_bytes(edges);
    match reach {
        Reach::Two => columns::<_, T, 2, 4, COLUMNS>(simd, samples, above, edges, settings),
        Reach::Three => columns::<_, T, 3, 6, COLUMNS>(simd, samples, above, edges, settings),
        Reach::Four => columns::<_, T, 4, 8, COLUMNS>(simd, samples, above, edges, settings),
        Reach::Seven => columns::<_, T, 7, 14, COLUMNS>(simd, samples, above, edges, settings),
    }
}

/// The same with `N` samples on each side of the edge.
#[inline(always)]
fn columns<S: Simd, T: Sample, const N: usize, const BOTH: usize, const COLUMNS: usize>(
    simd: S,
    (samples, stride): (&mut [T], usize),
    above: usize,
    edges: S::Shorts,
    settings: &Settings,
) {
    let samples = &mut samples[(above - N) * stride..][..(BOTH - 1) * stride + COLUMNS];
    let mut line = [edges; BOTH];
    for i in 0..BOTH {
        line[i] = simd.load_shorts::<_, COLUMNS>(&samples[i * stride..]);
    }
    let changed = smooth::<S, N, BOTH>(simd, &mut line, edges, settings);
    for i in N - changed..N + changed {
        line[i].store::<_, COLUMNS>(&mut samples[i * stride..]);
    }
}

/// Limits for the differences between samples for each kind of smoothing.
struct Limits<V> {
    /// Between neighbors on one side. They have to be below this.
    inner: V,
    /// The same across the edge.
    edge: V,
    /// The same in a flat area, where more samples are changed.
    flat: V,
    /// Above this, only the closest samples are changed.
    detail: V,
    /// Masks for the edges that have a level, and for the kinds of the transforms.
    is_used: V,
    is_long: V,
    is_longest: V,
}

impl<V: Shorts> Limits<V> {
    #[inline(always)]
    fn new<S: Simd<Shorts = V>>(simd: S, edges: V, settings: &Settings) -> Self {
        let level = edges.and(simd.shorts(LEVEL.into()));
        let mut inner = level;
        if settings.sharpness > 0 {
            inner = level.shift_right(1 + u32::from(settings.sharpness > 4));
            inner = inner.min(simd.shorts(9 - i16::from(settings.sharpness)));
        }
        let one = simd.shorts(1);
        let inner = inner.max(one);
        let edge = level + level + inner + simd.shorts(4);
        let scale = simd.shorts(1 << (settings.bit_depth - 8));
        Limits {
            inner: inner.multiply(scale) + one,
            edge: edge.multiply(scale) + one,
            flat: scale + one,
            detail: level.shift_right(4).multiply(scale),
            is_used: level.is_above(simd.shorts(0)),
            is_long: edges.is_above(simd.shorts(i16::from(LONG) - 1)),
            is_longest: edges.is_above(simd.shorts(i16::from(LONGEST) - 1)),
        }
    }
}

/// Smooths lines with `N` samples on each side of the edge. Returns how many of them have changed at
/// most.
#[inline(always)]
fn smooth<S: Simd, const N: usize, const BOTH: usize>(
    simd: S,
    line: &mut [S::Shorts; BOTH],
    edges: S::Shorts,
    settings: &Settings,
) -> usize {
    let limits = Limits::new(simd, edges, settings);
    let (p1, p0, q0, q1) = (line[N - 2], line[N - 1], line[N], line[N + 1]);
    let first_steps = (p1 - p0).abs().max((q1 - q0).abs());
    let mut steps = first_steps;
    if N > 2 {
        let mut more = (line[N - 3] - p1).abs().max((line[N + 2] - q1).abs());
        if N > 3 {
            more = more.max((line[N - 4] - line[N - 3]).abs());
            more = more.max((line[N + 3] - line[N + 2]).abs());
        }
        steps = steps.max(more.and(limits.is_long));
    }
    let edge = (p0 - q0).abs();
    let edge = edge + edge + (p1 - q1).abs().shift_right(1);
    let is_smooth = limits.inner.is_above(steps).and(limits.edge.is_above(edge));
    let is_smooth = is_smooth.and(limits.is_used);
    if is_smooth.is_zero() {
        return 0;
    }

    let mut is_flat = simd.shorts(0);
    if N > 2 {
        let mut distance = first_steps;
        for i in 2..N.min(4) {
            distance = distance.max((line[N - 1 - i] - p0).abs()).max((line[N + i] - q0).abs());
        }
        is_flat = limits.flat.is_above(distance).and(limits.is_long).and(is_smooth);
    }
    let mut result = *line;
    let mut changed = 2;
    if !(is_smooth - is_flat).is_zero() {
        let has_detail = first_steps.is_above(limits.detail);
        let narrow = smooth_narrow(simd, [p1, p0, q0, q1], has_detail, settings);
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
            let mut distance = simd.shorts(0);
            for i in 4..7 {
                distance = distance.max((line[N - 1 - i] - p0).abs()).max((line[N + i] - q0).abs());
            }
            let is_wide = limits.flat.is_above(distance).and(limits.is_longest).and(is_flat);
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

/// Changes the two closest samples on each side of the edge.
#[inline(always)]
fn smooth_narrow<S: Simd>(
    simd: S,
    [p1, p0, q0, q1]: [S::Shorts; 4],
    has_detail: S::Shorts,
    settings: &Settings,
) -> [S::Shorts; 4] {
    let half = 128 << (settings.bit_depth - 8);
    let (lowest, highest) = (-half, half - 1);
    let across = q0 - p0;
    let difference = (p1 - q1).clamp(lowest, highest).and(has_detail);
    let difference = (difference + across + across + across).clamp(lowest, highest);
    let change_p = (difference + simd.shorts(3)).clamp(lowest, highest).shift_right(3);
    let change_q = (difference + simd.shorts(4)).clamp(lowest, highest).shift_right(3);
    let none = simd.shorts(0);
    let outer = (change_q + simd.shorts(1)).shift_right(1).replace(has_detail, none);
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
    let mut sum = simd.shorts(1 << shift >> 1);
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
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;
    use std::ops::Range;

    /// The samples of a line across an edge, computed like in the specification.
    fn smooth_line(line: &[u16], reach: usize, level: u8, settings: &Settings) -> Vec<u16> {
        let samples: Vec<i32> = line.iter().map(|&sample| i32::from(sample)).collect();
        let (level, sharpness) = (i32::from(level), i32::from(settings.sharpness));
        let shift = settings.bit_depth - 8;
        let mut inner = level >> (i32::from(sharpness > 0) + i32::from(sharpness > 4));
        if sharpness > 0 {
            inner = inner.min(9 - sharpness);
        }
        let inner = inner.max(1);
        // The samples before and after the edge, starting at the edge
        let p = |i: usize| samples[reach - 1 - i];
        let q = |i: usize| samples[reach + i];
        let is_flat = |range: Range<usize>| {
            let mut distances = range.map(|i| (p(i) - p(0)).abs().max((q(i) - q(0)).abs()));
            distances.all(|distance| distance <= 1 << shift)
        };
        let steps = |i: usize| (p(i + 1) - p(i)).abs().max((q(i + 1) - q(i)).abs());
        let edge = (p(0) - q(0)).abs() * 2 + (p(1) - q(1)).abs() / 2;
        let is_smooth = (0..reach.min(4) - 1).all(|i| steps(i) <= inner << shift)
            && edge <= (2 * (level + 2) + inner) << shift;
        let is_wide = reach == 7 && is_flat(4..7);
        let mut output = line.to_vec();
        if is_smooth && reach > 2 && is_flat(1..reach.min(4)) {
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
            let half = 128 << shift;
            let clamp = |value: i32| value.clamp(-half, half - 1);
            let has_detail = steps(0) > level >> 4 << shift;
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

    /// The number of lines in a test, and of samples in each of them.
    const LINES: usize = 11 * 4;
    const WIDTH: usize = 36;

    /// Turns rows of samples into columns.
    fn turn<T: Copy>(samples: &[T]) -> Vec<T> {
        (0..samples.len()).map(|i| samples[i % LINES * WIDTH + i / LINES]).collect()
    }

    /// Smooths vertical edges, in up to 4 rows at once.
    fn check_rows<S: Simd, T: Sample>(
        simd: S,
        samples: &[T],
        edges: &[u8],
        expected: &[T],
        settings: &Settings,
    ) {
        let mut output = samples.to_vec();
        for (output, edges) in output.chunks_mut(16 * WIDTH).zip(edges.chunks(4)) {
            let mut all = vec![0; edges.len() * WIDTH / 4];
            for (all, edge) in all.chunks_exact_mut(WIDTH / 4).zip(edges) {
                all[4] = *edge;
            }
            rows_with_vectors(simd, output, WIDTH, &all, edges.len(), settings);
        }
        assert!(output == expected);
    }

    /// Smooths a horizontal edge.
    fn check_columns<S: Simd, T: Sample>(
        simd: S,
        samples: &[T],
        edges: &[u8],
        expected: &[T],
        settings: &Settings,
    ) {
        for above in [7, 10] {
            let mut output = turn(samples);
            let start = &mut output[(16 - above) * LINES..];
            columns_with_vectors(simd, start, LINES, above, edges, settings);
            assert!(output == turn(expected));
        }
    }

    #[test]
    fn matches_simple_way() {
        let mut random = Random::new(1);
        for i in 0..3000 {
            let settings = Settings {
                bit_depth: [8, 10, 12][i % 3],
                sharpness: random.below(8) as u8 * random.below(2) as u8,
                is_color: random.below(3) == 0,
            };
            let shift = settings.bit_depth - 8;
            let limit = 1 << settings.bit_depth;
            let (mut samples, mut edges) = (Vec::new(), Vec::new());
            let level = random.below(64) as u8;
            for _ in 0..LINES / 4 {
                // Most places have the same level.
                let level = if random.below(4) == 0 { random.below(64) as u8 } else { level };
                let level = if random.below(5) == 0 { 0 } else { level };
                edges.push(level | [0, LONG, LONG | LONGEST, LONG | LONGEST][random.below(4)]);
            }
            // Two areas that are almost flat, with some lines that are not
            let base = [random.below(limit) as i32, random.below(100) as i32 - 50];
            let noise = [1, 2 << shift, 8 << shift][random.below(3)];
            for i in 0..LINES * WIDTH {
                let noise = if random.below(60) == 0 { 60 << shift } else { noise };
                let side = if i % WIDTH < 16 { 0 } else { base[1] << shift };
                let value = base[0] + side + random.below(noise) as i32;
                samples.push(value.clamp(0, limit as i32 - 1) as u16);
            }
            let mut expected = samples.clone();
            let lines = expected.chunks_exact_mut(WIDTH).enumerate();
            for (i, line) in lines.filter(|(i, _)| edges[i / 4] & LEVEL > 0) {
                let edge = edges[i / 4];
                let reach = match edge & !LEVEL {
                    0 => 2,
                    _ if settings.is_color => 3,
                    LONG => 4,
                    _ => 7,
                };
                let line = &mut line[16 - reach..16 + reach];
                line.copy_from_slice(&smooth_line(line, reach, edge & LEVEL, &settings));
            }
            with_all_vectors!(check_rows(&samples[..], &edges, &expected, &settings));
            with_all_vectors!(check_columns(&samples[..], &edges, &expected, &settings));
            if settings.bit_depth == 8 {
                let [samples, expected] = [samples, expected]
                    .map(|samples| samples.iter().map(|&sample| sample as u8).collect::<Vec<u8>>());
                with_all_vectors!(check_rows(&samples[..], &edges, &expected, &settings));
                with_all_vectors!(check_columns(&samples[..], &edges, &expected, &settings));
            }
        }
    }
}
