//! Smoothing edges. A vector has a sample of each line that crosses an edge. Each of the lines can have
//! another level and reach another number of samples.

use super::edges::{LEVEL, LONG, LONGEST};
use crate::sample::Sample;
use crate::simd::{dispatch, Bytes, Rows, RowsMut, Shorts, Simd};
use std::ops::{Add, Sub};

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
    /// `edges` has up to 8 edges, whose bits are all taken together.
    #[inline(always)]
    fn reach(&self, edges: u64) -> Reach {
        let edges = edges | edges >> 32;
        let edges = edges | edges >> 16;
        let edges = (edges | edges >> 8) as u8;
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
                let samples = (&mut *samples, stride);
                if T::IS_BYTE && !S::IS_PORTABLE {
                    smooth_lines::<_, T, 16>(InBytes(simd.four()), samples, place, edges, settings);
                } else if S::IS_PORTABLE || S::Eight::IS_TWICE {
                    for i in 0..2 {
                        let edges = edges >> (16 * i) & 0xffff;
                        if edges & LEVELS != 0 {
                            let samples = (&mut samples.0[8 * i * stride..], stride);
                            let numbers = InShorts(simd.four());
                            smooth_lines::<_, T, 8>(numbers, samples, place, edges, settings);
                        }
                    }
                } else {
                    let numbers = InShorts(simd.eight());
                    smooth_lines::<_, T, 16>(numbers, samples, place, edges, settings);
                }
                continue;
            }
            for i in 0..rows {
                let edge = edges >> (8 * i) & 0xff;
                if edge & LEVELS != 0 {
                    let samples = (&mut samples[4 * i * stride..], stride);
                    smooth_lines::<_, T, 4>(InShorts(simd.four()), samples, place, edge, settings);
                }
            }
        }
    }
}

/// Smooths `LINES` rows of samples at a vertical edge.
#[inline(always)]
fn smooth_lines<N: Numbers, T: Sample, const LINES: usize>(
    numbers: N,
    samples: (&mut [T], usize),
    place: usize,
    edges: u64,
    settings: &Settings,
) {
    match settings.reach(edges) {
        Reach::Two => {
            short_lines::<_, T, 2, 4, LINES>(numbers, samples, place, edges, settings);
        }
        Reach::Three => {
            short_lines::<_, T, 3, 6, LINES>(numbers, samples, place, edges, settings);
        }
        Reach::Four => {
            short_lines::<_, T, 4, 8, LINES>(numbers, samples, place, edges, settings);
        }
        Reach::Seven => long_lines::<_, T, LINES>(numbers, samples, place, edges, settings),
    }
}

/// The same with up to 4 samples on each side of the edge.
#[inline(always)]
fn short_lines<N: Numbers, T: Sample, const SIDE: usize, const BOTH: usize, const LINES: usize>(
    numbers: N,
    (samples, stride): (&mut [T], usize),
    place: usize,
    edges: u64,
    settings: &Settings,
) {
    let samples = &mut samples[place - 4..][..(LINES - 1) * stride + 8];
    let mut columns = numbers.load_columns::<T, LINES>(samples, stride);
    let mut line = [numbers.repeat(0); BOTH];
    line.copy_from_slice(&columns[4 - SIDE..4 + SIDE]);
    match smooth::<N, SIDE, BOTH>(numbers, &mut line, edges, settings) {
        0 => {}
        1..=2 => {
            let columns = [line[SIDE - 2], line[SIDE - 1], line[SIDE], line[SIDE + 1]];
            numbers.store_four_columns::<T, LINES>(columns, &mut samples[2..], stride);
        }
        _ => {
            columns[4 - SIDE..4 + SIDE].copy_from_slice(&line);
            numbers.store_columns::<T, LINES>(columns, samples, stride);
        }
    }
}

/// The same with 7 samples on each side of the edge.
#[inline(always)]
fn long_lines<N: Numbers, T: Sample, const LINES: usize>(
    numbers: N,
    (samples, stride): (&mut [T], usize),
    place: usize,
    edges: u64,
    settings: &Settings,
) {
    let samples = &mut samples[place - 8..][..(LINES - 1) * stride + 16];
    let first = numbers.load_columns::<T, LINES>(samples, stride);
    let last = numbers.load_columns::<T, LINES>(&samples[8..], stride);
    let mut line = [numbers.repeat(0); 14];
    line[..7].copy_from_slice(&first[1..]);
    line[7..].copy_from_slice(&last[..7]);
    match smooth::<N, 7, 14>(numbers, &mut line, edges, settings) {
        0 => {}
        1..=2 => {
            let columns = [line[5], line[6], line[7], line[8]];
            numbers.store_four_columns::<T, LINES>(columns, &mut samples[6..], stride);
        }
        3..=4 => {
            let mut columns = first;
            columns.copy_from_slice(&line[3..11]);
            numbers.store_columns::<T, LINES>(columns, &mut samples[4..], stride);
        }
        _ => {
            let (mut before, mut behind) = (first, last);
            before[1..].copy_from_slice(&line[..7]);
            behind[..7].copy_from_slice(&line[7..]);
            numbers.store_columns::<T, LINES>(before, samples, stride);
            numbers.store_columns::<T, LINES>(behind, &mut samples[8..], stride);
        }
    }
}

/// The next 8 places with an edge, and where they start. `start` is a multiple of 8.
#[inline(always)]
fn find_edges(edges: &[u8], start: usize) -> Option<(usize, u64)> {
    (start..edges.len())
        .step_by(8)
        .map(|x| (x, load_edges(edges, x)))
        .find(|(_, edges)| edges & LEVELS != 0)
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
    let mut next = 0;
    while let Some((x, eight)) = find_edges(edges, next) {
        next = x + 8;
        let [first, last] = [eight & LEVELS & 0xffff_ffff, (eight & LEVELS) >> 32];
        let has_long = T::IS_BYTE && !S::IS_PORTABLE && !S::Eight::IS_TWICE;
        if has_long && first != 0 && last != 0 && x + 8 <= whole {
            let samples = (&mut samples[4 * x..], stride);
            smooth_edge::<_, T, 32>(InBytes(simd.eight()), samples, above, eight, settings);
            continue;
        }
        for x in (x..whole.min(x + 8)).step_by(4) {
            let edges = eight >> (8 * (x % 8)) & 0xffff_ffff;
            if edges & LEVELS == 0 {
                continue;
            }
            let samples = (&mut samples[4 * x..], stride);
            if T::IS_BYTE && !S::IS_PORTABLE {
                smooth_edge::<_, T, 16>(InBytes(simd.four()), samples, above, edges, settings);
            } else if S::IS_PORTABLE || S::Eight::IS_TWICE {
                for i in 0..2 {
                    let edges = edges >> (16 * i) & 0xffff;
                    if edges & LEVELS != 0 {
                        let samples = (&mut samples.0[8 * i..], stride);
                        let numbers = InShorts(simd.four());
                        smooth_edge::<_, T, 8>(numbers, samples, above, edges, settings);
                    }
                }
            } else {
                smooth_edge::<_, T, 16>(InShorts(simd.eight()), samples, above, edges, settings);
            }
        }
        // There can be a few places left.
        for x in whole.max(x)..edges.len().min(x + 8) {
            let edge = edges[x].into();
            if edge & LEVELS != 0 {
                let samples = (&mut samples[4 * x..], stride);
                smooth_edge::<_, T, 4>(InShorts(simd.four()), samples, above, edge, settings);
            }
        }
    }
}

/// Smooths `COLUMNS` columns of samples at a horizontal edge.
#[inline(always)]
fn smooth_edge<N: Numbers, T: Sample, const COLUMNS: usize>(
    numbers: N,
    samples: (&mut [T], usize),
    above: usize,
    edges: u64,
    settings: &Settings,
) {
    match settings.reach(edges) {
        Reach::Two => columns::<_, T, 2, 4, COLUMNS>(numbers, samples, above, edges, settings),
        Reach::Three => columns::<_, T, 3, 6, COLUMNS>(numbers, samples, above, edges, settings),
        Reach::Four => columns::<_, T, 4, 8, COLUMNS>(numbers, samples, above, edges, settings),
        Reach::Seven => columns::<_, T, 7, 14, COLUMNS>(numbers, samples, above, edges, settings),
    }
}

/// The same with `SIDE` samples on each side of the edge.
#[inline(always)]
fn columns<N: Numbers, T: Sample, const SIDE: usize, const BOTH: usize, const COLUMNS: usize>(
    numbers: N,
    (samples, stride): (&mut [T], usize),
    above: usize,
    edges: u64,
    settings: &Settings,
) {
    let samples = (&mut samples[(above - SIDE) * stride..], stride);
    let mut rows = RowsMut::<_, COLUMNS>::new(samples, BOTH);
    let mut line = [numbers.repeat(0); BOTH];
    for i in 0..BOTH {
        line[i] = numbers.load::<T, COLUMNS>(rows.as_rows().row(i));
    }
    let changed = smooth::<N, SIDE, BOTH>(numbers, &mut line, edges, settings);
    for i in SIDE - changed..SIDE + changed {
        numbers.store::<T, COLUMNS>(line[i], rows.row(i));
    }
}

/// How the filter computes with the samples in a vector. Masks have all bits or none of them.
trait Numbers: Copy {
    type Vector: Copy + Add<Output = Self::Vector> + Sub<Output = Self::Vector>;
    /// Sums of up to 16 samples for each line.
    type Sums: Copy;

    fn load<T: Sample, const LINES: usize>(self, samples: &[T]) -> Self::Vector;
    fn store<T: Sample, const LINES: usize>(self, numbers: Self::Vector, samples: &mut [T]);
    fn load_columns<T: Sample, const LINES: usize>(
        self,
        samples: &[T],
        stride: usize,
    ) -> [Self::Vector; 8];
    fn store_columns<T: Sample, const LINES: usize>(
        self,
        columns: [Self::Vector; 8],
        samples: &mut [T],
        stride: usize,
    );
    fn store_four_columns<T: Sample, const LINES: usize>(
        self,
        columns: [Self::Vector; 4],
        samples: &mut [T],
        stride: usize,
    );

    fn repeat(self, number: u8) -> Self::Vector;
    /// Repeats each edge for its lines.
    fn repeat_edges(self, edges: u64) -> Self::Vector;
    /// Turns a limit for samples with 8 bits into one for the bit depth.
    fn scale(self, limit: Self::Vector, settings: &Settings) -> Self::Vector;
    fn shift_right(self, numbers: Self::Vector, bits: u32) -> Self::Vector;
    fn min(self, a: Self::Vector, b: Self::Vector) -> Self::Vector;
    fn max(self, a: Self::Vector, b: Self::Vector) -> Self::Vector;
    fn distance(self, a: Self::Vector, b: Self::Vector) -> Self::Vector;
    /// The step at the edge: two times the distance between the closest samples, and a half of the one
    /// between the next samples. It can be lower if it is larger than every limit.
    fn step_across(self, closest: Self::Vector, next: Self::Vector) -> Self::Vector;
    fn is_at_most(self, numbers: Self::Vector, limit: Self::Vector) -> Self::Vector;
    fn and(self, numbers: Self::Vector, mask: Self::Vector) -> Self::Vector;
    /// Takes the numbers from the other vector where the mask is set.
    fn replace(
        self,
        numbers: Self::Vector,
        mask: Self::Vector,
        other: Self::Vector,
    ) -> Self::Vector;
    fn is_zero(self, mask: Self::Vector) -> bool;

    /// Changes the two closest samples on each side of the edge, or only the closest one if there is a
    /// detail.
    fn smooth_narrow(
        self,
        samples: [Self::Vector; 4],
        is_plain: Self::Vector,
        settings: &Settings,
    ) -> [Self::Vector; 4];

    fn sums(self, number: i16) -> Self::Sums;
    fn add(self, sums: Self::Sums, samples: Self::Vector) -> Self::Sums;
    fn subtract(self, sums: Self::Sums, samples: Self::Vector) -> Self::Sums;
    /// Divides sums by a power of two. The results are samples.
    fn divide(self, sums: Self::Sums, shift: u32) -> Self::Vector;
}

/// Computes with 16 bits.
#[derive(Clone, Copy)]
struct InShorts<S>(S);

impl<S: Simd> Numbers for InShorts<S> {
    type Vector = S::Shorts;
    type Sums = S::Shorts;

    #[inline(always)]
    fn load<T: Sample, const LINES: usize>(self, samples: &[T]) -> S::Shorts {
        self.0.load_shorts::<T, LINES>(samples)
    }

    #[inline(always)]
    fn store<T: Sample, const LINES: usize>(self, numbers: S::Shorts, samples: &mut [T]) {
        numbers.store::<T, LINES>(samples);
    }

    #[inline(always)]
    fn load_columns<T: Sample, const LINES: usize>(
        self,
        samples: &[T],
        stride: usize,
    ) -> [S::Shorts; 8] {
        let rows = Rows::<_, 8>::new((samples, stride), LINES);
        // Each part of a vector with 128 bits has the next 8 lines.
        let mut lines = [self.0.shorts(0); 8];
        for i in 0..LINES.min(8) {
            lines[i] = self.0.load_rows(rows.every::<8>(i), 0);
        }
        transpose(lines)
    }

    #[inline(always)]
    fn store_columns<T: Sample, const LINES: usize>(
        self,
        columns: [S::Shorts; 8],
        samples: &mut [T],
        stride: usize,
    ) {
        let mut rows = RowsMut::<_, 8>::new((samples, stride), LINES);
        let lines = transpose(columns);
        for i in 0..LINES.min(8) {
            lines[i].store_rows(&mut rows.every::<8>(i), 0);
        }
    }

    #[inline(always)]
    fn store_four_columns<T: Sample, const LINES: usize>(
        self,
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

    #[inline(always)]
    fn repeat(self, number: u8) -> S::Shorts {
        self.0.shorts(number.into())
    }

    #[inline(always)]
    fn repeat_edges(self, edges: u64) -> S::Shorts {
        self.0.repeat_bytes(edges)
    }

    #[inline(always)]
    fn scale(self, limit: S::Shorts, settings: &Settings) -> S::Shorts {
        limit.multiply(self.0.shorts(1 << (settings.bit_depth - 8)))
    }

    #[inline(always)]
    fn shift_right(self, numbers: S::Shorts, bits: u32) -> S::Shorts {
        numbers.shift_right(bits)
    }

    #[inline(always)]
    fn min(self, a: S::Shorts, b: S::Shorts) -> S::Shorts {
        a.min(b)
    }

    #[inline(always)]
    fn max(self, a: S::Shorts, b: S::Shorts) -> S::Shorts {
        a.max(b)
    }

    #[inline(always)]
    fn distance(self, a: S::Shorts, b: S::Shorts) -> S::Shorts {
        a.distance(b)
    }

    #[inline(always)]
    fn step_across(self, closest: S::Shorts, next: S::Shorts) -> S::Shorts {
        closest + closest + next.shift_right(1)
    }

    #[inline(always)]
    fn is_at_most(self, numbers: S::Shorts, limit: S::Shorts) -> S::Shorts {
        (limit + self.0.shorts(1)).is_above(numbers)
    }

    #[inline(always)]
    fn and(self, numbers: S::Shorts, mask: S::Shorts) -> S::Shorts {
        numbers.and(mask)
    }

    #[inline(always)]
    fn replace(self, numbers: S::Shorts, mask: S::Shorts, other: S::Shorts) -> S::Shorts {
        numbers.replace(mask, other)
    }

    #[inline(always)]
    fn is_zero(self, mask: S::Shorts) -> bool {
        mask.is_zero()
    }

    #[inline(always)]
    fn smooth_narrow(
        self,
        [p1, p0, q0, q1]: [S::Shorts; 4],
        is_plain: S::Shorts,
        settings: &Settings,
    ) -> [S::Shorts; 4] {
        let simd = self.0;
        let half = 128 << (settings.bit_depth - 8);
        let (lowest, highest) = (-half, half - 1);
        let across = q0 - p0;
        let difference = (p1 - q1).clamp(lowest, highest).replace(is_plain, simd.shorts(0));
        let difference = (difference + across + across + across).clamp(lowest, highest);
        let change_p = (difference + simd.shorts(3)).clamp(lowest, highest).shift_right(3);
        let change_q = (difference + simd.shorts(4)).clamp(lowest, highest).shift_right(3);
        let outer = (change_q + simd.shorts(1)).shift_right(1).and(is_plain);
        let mut results = [p1 + outer, p0 + change_p, q0 - change_q, q1 - outer];
        for result in &mut results {
            *result = result.clamp(0, 2 * half - 1);
        }
        results
    }

    #[inline(always)]
    fn sums(self, number: i16) -> S::Shorts {
        self.0.shorts(number)
    }

    #[inline(always)]
    fn add(self, sums: S::Shorts, samples: S::Shorts) -> S::Shorts {
        sums + samples
    }

    #[inline(always)]
    fn subtract(self, sums: S::Shorts, samples: S::Shorts) -> S::Shorts {
        sums - samples
    }

    #[inline(always)]
    fn divide(self, sums: S::Shorts, shift: u32) -> S::Shorts {
        // They can need all 16 bits.
        sums.shift_right_unsigned(shift)
    }
}

/// Computes with 8 bits, for samples that have as many.
#[derive(Clone, Copy)]
struct InBytes<S>(S);

impl<S: Simd> Numbers for InBytes<S> {
    type Vector = S::Bytes;
    type Sums = [S::Shorts; 2];

    #[inline(always)]
    fn load<T: Sample, const LINES: usize>(self, samples: &[T]) -> S::Bytes {
        self.0.load_bytes(&samples[..LINES])
    }

    #[inline(always)]
    fn store<T: Sample, const LINES: usize>(self, numbers: S::Bytes, samples: &mut [T]) {
        numbers.store_start(&mut samples[..LINES]);
    }

    #[inline(always)]
    fn load_columns<T: Sample, const LINES: usize>(
        self,
        samples: &[T],
        stride: usize,
    ) -> [S::Bytes; 8] {
        let rows = Rows::<_, 8>::new((samples, stride), LINES);
        // Each vector has a line and the one that comes 8 lines later.
        let mut lines = [self.0.bytes(0); 8];
        for i in 0..8 {
            lines[i] = self.0.load_rows_of_bytes(rows.every::<8>(i), 0);
        }
        S::Bytes::transpose(lines)
    }

    #[inline(always)]
    fn store_columns<T: Sample, const LINES: usize>(
        self,
        columns: [S::Bytes; 8],
        samples: &mut [T],
        stride: usize,
    ) {
        let mut rows = RowsMut::<_, 8>::new((samples, stride), LINES);
        let lines = S::Bytes::transpose(columns);
        for i in 0..8 {
            lines[i].store_rows(&mut rows.every::<8>(i), 0);
        }
    }

    #[inline(always)]
    fn store_four_columns<T: Sample, const LINES: usize>(
        self,
        [a, b, c, d]: [S::Bytes; 4],
        samples: &mut [T],
        stride: usize,
    ) {
        let mut rows = RowsMut::<_, 4>::new((samples, stride), LINES);
        let (first, last) = (a.interleave(c), b.interleave(d));
        for i in 0..2 {
            for (k, lines) in first[i].interleave(last[i]).into_iter().enumerate() {
                lines.store_rows(&mut rows, 8 * i + 4 * k);
            }
        }
    }

    #[inline(always)]
    fn repeat(self, number: u8) -> S::Bytes {
        self.0.bytes(number)
    }

    #[inline(always)]
    fn repeat_edges(self, edges: u64) -> S::Bytes {
        self.0.repeat_in_bytes(edges)
    }

    #[inline(always)]
    fn scale(self, limit: S::Bytes, _: &Settings) -> S::Bytes {
        limit
    }

    #[inline(always)]
    fn shift_right(self, numbers: S::Bytes, bits: u32) -> S::Bytes {
        numbers.shift_right_unsigned(bits)
    }

    #[inline(always)]
    fn min(self, a: S::Bytes, b: S::Bytes) -> S::Bytes {
        a.min_unsigned(b)
    }

    #[inline(always)]
    fn max(self, a: S::Bytes, b: S::Bytes) -> S::Bytes {
        a.max_unsigned(b)
    }

    #[inline(always)]
    fn distance(self, a: S::Bytes, b: S::Bytes) -> S::Bytes {
        a.distance(b)
    }

    #[inline(always)]
    fn step_across(self, closest: S::Bytes, next: S::Bytes) -> S::Bytes {
        let next = next.shift_right_unsigned(1);
        closest.add_and_limit_unsigned(closest).add_and_limit_unsigned(next)
    }

    #[inline(always)]
    fn is_at_most(self, numbers: S::Bytes, limit: S::Bytes) -> S::Bytes {
        numbers.is_at_most(limit)
    }

    #[inline(always)]
    fn and(self, numbers: S::Bytes, mask: S::Bytes) -> S::Bytes {
        numbers.and(mask)
    }

    #[inline(always)]
    fn replace(self, numbers: S::Bytes, mask: S::Bytes, other: S::Bytes) -> S::Bytes {
        numbers.replace(mask, other)
    }

    #[inline(always)]
    fn is_zero(self, mask: S::Bytes) -> bool {
        mask.to_shorts().is_zero()
    }

    #[inline(always)]
    fn smooth_narrow(
        self,
        samples: [S::Bytes; 4],
        is_plain: S::Bytes,
        _: &Settings,
    ) -> [S::Bytes; 4] {
        // Samples that are 128 lower are from -128 to 127, like the numbers that change them.
        let half = self.repeat(128);
        let [p1, p0, q0, q1] =
            [samples[0] - half, samples[1] - half, samples[2] - half, samples[3] - half];
        let across = q0.subtract_and_limit(p0);
        let mut difference = p1.subtract_and_limit(q1).replace(is_plain, self.repeat(0));
        for _ in 0..3 {
            difference = difference.add_and_limit(across);
        }
        let change_p = difference.add_and_limit(self.repeat(3)).shift_right(3);
        let change_q = difference.add_and_limit(self.repeat(4)).shift_right(3);
        // A half of it, rounded up
        let outer = ((change_q + half).average(half) - half).and(is_plain);
        [
            p1.add_and_limit(outer) + half,
            p0.add_and_limit(change_p) + half,
            q0.subtract_and_limit(change_q) + half,
            q1.subtract_and_limit(outer) + half,
        ]
    }

    #[inline(always)]
    fn sums(self, number: i16) -> [S::Shorts; 2] {
        [self.0.shorts(number); 2]
    }

    #[inline(always)]
    fn add(self, sums: [S::Shorts; 2], samples: S::Bytes) -> [S::Shorts; 2] {
        let samples = samples.widen();
        [sums[0] + samples[0], sums[1] + samples[1]]
    }

    #[inline(always)]
    fn subtract(self, sums: [S::Shorts; 2], samples: S::Bytes) -> [S::Shorts; 2] {
        let samples = samples.widen();
        [sums[0] - samples[0], sums[1] - samples[1]]
    }

    #[inline(always)]
    fn divide(self, [first, second]: [S::Shorts; 2], shift: u32) -> S::Bytes {
        S::Bytes::narrow([first.shift_right_unsigned(shift), second.shift_right_unsigned(shift)])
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

/// Limits for the differences between samples for each kind of smoothing.
struct Limits<V> {
    /// Between neighbors on one side
    inner: V,
    /// The same across the edge
    edge: V,
    /// The same in a flat area, where more samples are changed
    flat: V,
    /// Above this, only the closest samples are changed.
    detail: V,
    /// Masks for the edges that have a level, and for the kinds of the transforms
    is_used: V,
    is_long: V,
    is_longest: V,
}

impl<V: Copy + Add<Output = V>> Limits<V> {
    #[inline(always)]
    fn new<N: Numbers<Vector = V>>(numbers: N, edges: u64, settings: &Settings) -> Self {
        let edges = numbers.repeat_edges(edges);
        let level = numbers.and(edges, numbers.repeat(LEVEL));
        let mut inner = level;
        if settings.sharpness > 0 {
            inner = numbers.shift_right(level, 1 + u32::from(settings.sharpness > 4));
            inner = numbers.min(inner, numbers.repeat(9 - settings.sharpness));
        }
        let one = numbers.repeat(1);
        let inner = numbers.max(inner, one);
        let edge = level + level + inner + numbers.repeat(4);
        Limits {
            inner: numbers.scale(inner, settings),
            edge: numbers.scale(edge, settings),
            flat: numbers.scale(one, settings),
            detail: numbers.scale(numbers.shift_right(level, 4), settings),
            is_used: numbers.is_at_most(one, level),
            is_long: numbers.is_at_most(numbers.repeat(LONG), edges),
            is_longest: numbers.is_at_most(numbers.repeat(LONGEST), edges),
        }
    }
}

/// Smooths lines with `SIDE` samples on each side of the edge. Returns how many of them have changed at
/// most.
#[inline(always)]
fn smooth<N: Numbers, const SIDE: usize, const BOTH: usize>(
    numbers: N,
    line: &mut [N::Vector; BOTH],
    edges: u64,
    settings: &Settings,
) -> usize {
    let limits = Limits::new(numbers, edges, settings);
    // The places of the closest samples
    let (p, q) = (SIDE - 1, SIDE);
    let (p1, p0, q0, q1) = (line[p - 1], line[p], line[q], line[q + 1]);
    /// The largest difference between any of the pairs of samples.
    macro_rules! largest {
        ($first:expr $(, $from:expr => $to:expr)*) => {{
            let mut largest = $first;
            $(largest = numbers.max(largest, numbers.distance($from, $to));)*
            largest
        }};
    }
    let first_steps = largest!(numbers.distance(p1, p0), q1 => q0);
    let mut steps = first_steps;
    if SIDE > 2 {
        let mut more = largest!(numbers.distance(line[p - 2], p1), line[q + 2] => q1);
        if SIDE > 3 {
            more = largest!(more, line[p - 3] => line[p - 2], line[q + 3] => line[q + 2]);
        }
        steps = numbers.max(steps, numbers.and(more, limits.is_long));
    }
    let step = numbers.step_across(numbers.distance(p0, q0), numbers.distance(p1, q1));
    let is_smooth = numbers.and(numbers.is_at_most(steps, limits.inner), limits.is_used);
    let is_smooth = numbers.and(is_smooth, numbers.is_at_most(step, limits.edge));
    if numbers.is_zero(is_smooth) {
        return 0;
    }

    let mut is_flat = numbers.repeat(0);
    if SIDE > 2 {
        let mut distance = first_steps;
        for i in 2..SIDE.min(4) {
            distance = largest!(distance, line[p - i] => p0, line[q + i] => q0);
        }
        is_flat = numbers.and(numbers.is_at_most(distance, limits.flat), limits.is_long);
        is_flat = numbers.and(is_flat, is_smooth);
    }
    let mut result = *line;
    let mut changed = 2;
    if !numbers.is_zero(is_smooth - is_flat) {
        let is_plain = numbers.is_at_most(first_steps, limits.detail);
        let narrow = numbers.smooth_narrow([p1, p0, q0, q1], is_plain, settings);
        for i in 0..4 {
            result[p - 1 + i] = numbers.replace(result[p - 1 + i], is_smooth, narrow[i]);
        }
    }
    if SIDE > 2 && !numbers.is_zero(is_flat) {
        if SIDE == 3 {
            let flat = average::<N, 4, BOTH>(numbers, line, 1, 3);
            for i in 0..4 {
                result[p - 1 + i] = numbers.replace(result[p - 1 + i], is_flat, flat[i]);
            }
        } else {
            changed = 3;
            let flat = average::<N, 6, BOTH>(numbers, line, 0, 3);
            for i in 0..6 {
                result[p - 2 + i] = numbers.replace(result[p - 2 + i], is_flat, flat[i]);
            }
        }
        if SIDE == 7 {
            let mut distance = numbers.repeat(0);
            for i in 4..7 {
                distance = largest!(distance, line[p - i] => p0, line[q + i] => q0);
            }
            let is_wide = numbers.and(numbers.is_at_most(distance, limits.flat), is_flat);
            let is_wide = numbers.and(is_wide, limits.is_longest);
            if !numbers.is_zero(is_wide) {
                changed = 6;
                let wide = average::<N, 12, BOTH>(numbers, line, 1, 4);
                for i in 0..12 {
                    result[1 + i] = numbers.replace(result[1 + i], is_wide, wide[i]);
                }
            }
        }
    }
    *line = result;
    changed
}

/// Gives averages for the `COUNT` samples around the edge. An average has `COUNT / 2` samples on
/// each side of the center, and the ones up to `doubled` away from it count twice.
#[inline(always)]
fn average<N: Numbers, const COUNT: usize, const BOTH: usize>(
    numbers: N,
    line: &[N::Vector; BOTH],
    doubled: usize,
    shift: u32,
) -> [N::Vector; COUNT] {
    let (edge, taps) = (BOTH / 2, COUNT / 2);
    // The outermost samples that are used stay the same.
    let (first, last) = (edge - taps - 1, edge + taps);
    // The sample at a distance from the first average
    let at = |i: usize, before: usize| (edge - taps + i).saturating_sub(before).clamp(first, last);
    let mut sums = numbers.sums(1 << shift >> 1);
    for i in 0..=2 * taps {
        sums = numbers.add(sums, line[at(i, taps)]);
    }
    for i in 0..=2 * doubled {
        sums = numbers.add(sums, line[at(i, doubled)]);
    }
    let mut output = [line[0]; COUNT];
    for i in 0..COUNT {
        output[i] = numbers.divide(sums, shift);
        sums = numbers.add(sums, line[at(i + taps + 1, 0)]);
        sums = numbers.subtract(sums, line[at(i, taps)]);
        sums = numbers.add(sums, line[at(i + doubled + 1, 0)]);
        sums = numbers.subtract(sums, line[at(i, doubled)]);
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
