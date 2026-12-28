//! Prediction from other frames: fetching samples and interpolating between them.

use crate::block::Mv;
use crate::frame::Picture;
use crate::sample::Sample;
use crate::simd::{dispatch, Ints, Rows, RowsMut, Short, Shorts, Simd};
use crate::tables::interpolation::SUBPEL_FILTERS;
use std::marker::PhantomData;

/// The number of the filter for smooth areas. The usual one has the number 0.
pub(crate) const SMOOTH: u8 = 1;
/// The number of the filter that keeps the most detail.
pub(crate) const SHARP: u8 = 2;
/// The number of the filter that mixes the two closest samples.
pub(crate) const BILINEAR: u8 = 3;

/// The largest width and height of a block.
pub(crate) const MAX_SIZE: usize = 128;

/// Subtracted from predictions that will be combined with others, so they fit into 16 bits.
pub(crate) const BIAS: i32 = 8192;

/// How much larger a reference frame is than the current one, in units of 1/16384.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scale {
    x: u32,
    y: u32,
}

impl Scale {
    pub const NONE: Scale = Scale { x: 1 << 14, y: 1 << 14 };

    /// Works out the scale from the sizes of the frames. A reference frame can be up to twice as
    /// large as the current one in each direction, or 16 times smaller.
    pub fn new(size: (usize, usize), reference: (usize, usize)) -> Option<Self> {
        let scale = |size: usize, reference: usize| {
            let is_allowed = 2 * size >= reference && size <= 16 * reference;
            is_allowed.then(|| (((reference << 14) + size / 2) / size) as u32)
        };
        Some(Scale { x: scale(size.0, reference.0)?, y: scale(size.1, reference.1)? })
    }

    pub fn is_scaled(self) -> bool {
        self != Self::NONE
    }
}

/// Where a block comes from in one direction, in units of 1/1024 sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Position {
    start: i32,
    /// The distance between two samples.
    step: i32,
}

impl Position {
    /// `position` is the place of the block, and `mv` the part of its motion vector.
    fn new(position: usize, mv: i16, shift: usize, scale: u32) -> Self {
        let original = ((position as i64) << 4) + i64::from((2 * i32::from(mv)) >> shift) + 8;
        let base = original * i64::from(scale) - (8 << 14);
        let start = ((base.abs() + 128) >> 8) * base.signum() + 32;
        Position { start: start as i32, step: ((scale + 8) >> 4) as i32 }
    }

    /// The first sample, and how many are needed for a block with this many samples.
    fn range(self, count: usize) -> (isize, usize) {
        let first = (self.start >> 10) as isize - 3;
        let length = (((count as i32 - 1) * self.step + 1023) >> 10) + 8;
        (first, length as usize)
    }

    /// The first position within the samples that `range` describes.
    fn offset(self) -> i32 {
        self.start & 1023
    }
}

/// How the results of a filter are rounded and stored.
pub(crate) trait Rounding: Copy {
    type Sample: Short;
    /// Whether samples stay the same if they do not go through a filter.
    const KEEPS_SAMPLES: bool;

    /// What is added to the sum after the vertical filter, and by how many bits the result is
    /// shifted. The scale of the sum is `1 << (14 - FIRST)`, where `FIRST` is the number of bits
    /// that were removed after the horizontal filter.
    fn steps(self) -> (i32, u32);

    /// Limits the results after that.
    fn limit<V: Shorts>(self, values: V) -> V;

    /// The results for samples that do not go through a filter. `scale` is how much larger
    /// predictions are.
    fn copy<S: Simd>(self, simd: S, samples: S::Shorts, scale: i16) -> S::Shorts;
}

/// For blocks with one prediction: results are final samples.
#[derive(Clone, Copy)]
pub(crate) struct ToSamples<T> {
    shift: u32,
    max: i16,
    samples: PhantomData<T>,
}

/// For blocks with two predictions: results have a few more bits.
#[derive(Clone, Copy)]
pub(crate) struct ToPrediction;

impl<T: Sample> ToSamples<T> {
    pub fn new(bit_depth: u8) -> Self {
        ToSamples {
            shift: 14 - first_shift(bit_depth),
            max: (1 << bit_depth) - 1,
            samples: PhantomData,
        }
    }
}

impl<T: Sample> Rounding for ToSamples<T> {
    type Sample = T;
    const KEEPS_SAMPLES: bool = true;

    #[inline(always)]
    fn steps(self) -> (i32, u32) {
        (1 << self.shift >> 1, self.shift)
    }

    #[inline(always)]
    fn limit<V: Shorts>(self, values: V) -> V {
        values.clamp(0, self.max)
    }

    #[inline(always)]
    fn copy<S: Simd>(self, _: S, samples: S::Shorts, _scale: i16) -> S::Shorts {
        samples
    }
}

impl Rounding for ToPrediction {
    type Sample = i16;
    const KEEPS_SAMPLES: bool = false;

    #[inline(always)]
    fn steps(self) -> (i32, u32) {
        (64 - (BIAS << 7), 7)
    }

    #[inline(always)]
    fn limit<V: Shorts>(self, values: V) -> V {
        values
    }

    #[inline(always)]
    fn copy<S: Simd>(self, simd: S, samples: S::Shorts, scale: i16) -> S::Shorts {
        samples.multiply(simd.shorts(scale)) - simd.shorts(BIAS as i16)
    }
}

/// Limits a number to 16 bits. Vector instructions do this in one step, so it is a good start for
/// other limits.
#[inline(always)]
pub(crate) fn to_i16(value: i32) -> i16 {
    value.clamp(-(1 << 15), (1 << 15) - 1) as i16
}

/// How many bits are removed after the horizontal filter.
pub(crate) fn first_shift(bit_depth: u8) -> u32 {
    if bit_depth == 12 {
        5
    } else {
        3
    }
}

/// A plane of a reference frame.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    picture: &'a Picture,
    plane: usize,
    shift_y: usize,
    width: usize,
    height: usize,
}

impl<'a> Source<'a> {
    pub fn new(picture: &'a Picture, plane: usize) -> Self {
        let (shift_x, shift_y) = picture.shifts(plane);
        let (width, height) = picture.size.plane_size(shift_x, shift_y);
        Source { picture, plane, shift_y, width, height }
    }

    /// Gives samples of a rectangle and the distance between its rows. This needs a copy behind the
    /// edges of the plane, where its outermost samples are repeated.
    pub fn fetch<T: Sample>(
        &self,
        (row, rows): (isize, usize),
        (column, columns): (isize, usize),
        buffer: &'a mut [T],
    ) -> (&'a [T], usize) {
        let last_row = self.height as isize - 1;
        let clamp = |row: isize| row.clamp(0, last_row) as usize;
        let (first, end) = (clamp(row), clamp(row + rows as isize - 1));
        let band_of = |row: usize| self.picture.band_of(row, self.shift_y);
        let samples = self.picture.bands::<T>(self.plane, band_of(first), band_of(end));
        let is_inside = row >= 0 && row + rows as isize - 1 <= last_row;
        let has_columns = column >= 0 && column as usize + columns <= self.width;
        if is_inside && has_columns {
            let stride = samples.stride();
            return (samples.into_tail(row as usize, column as usize), stride);
        }
        let last = self.width as isize - 1;
        // How many samples lie before, in and behind the plane
        let before = (-column).clamp(0, columns as isize) as usize;
        let behind = (column + columns as isize - 1 - last).clamp(0, columns as isize) as usize;
        for (i, output) in buffer.chunks_exact_mut(columns).take(rows).enumerate() {
            let row = samples.row(clamp(row + i as isize), 0..self.width);
            output[..before].fill(row[0]);
            if before + behind < columns {
                let start = (column + before as isize) as usize;
                let count = columns - before - behind;
                output[before..before + count].copy_from_slice(&row[start..start + count]);
            }
            output[columns - behind..].fill(row[last as usize]);
        }
        (buffer, columns)
    }
}

/// Space for intermediate results.
pub(crate) struct Buffers<T> {
    fetched: Vec<T>,
    filtered: Vec<i16>,
}

impl<T: Sample> Default for Buffers<T> {
    fn default() -> Self {
        // Scaled blocks need up to twice as many samples in each direction.
        Buffers::with_room(2 * MAX_SIZE + 9, MAX_SIZE)
    }
}

impl<T: Sample> Buffers<T> {
    /// Room for blocks with up to this width and height, if no frame is scaled.
    pub fn for_size(size: usize) -> Self {
        Buffers::with_room(size + 7, size)
    }

    /// `needed` is the largest number of samples that are needed in each direction.
    fn with_room(needed: usize, size: usize) -> Self {
        Buffers { fetched: vec![T::default(); needed * needed], filtered: vec![0; needed * size] }
    }
}

/// Which block to predict, and from where.
#[derive(Clone, Copy)]
pub(crate) struct Motion {
    /// The position in the plane, in samples.
    pub row: usize,
    pub column: usize,
    pub width: usize,
    pub height: usize,
    pub mv: Mv,
    /// How much smaller the plane is than luma, as powers of two.
    pub shift_x: usize,
    pub shift_y: usize,
    pub scale: Scale,
    /// Filters in the vertical and horizontal direction.
    pub filters: [u8; 2],
}

/// Small blocks use shorter filters.
fn filter_kind(filter: u8, length: usize) -> usize {
    match filter {
        0 | 2 if length <= 4 => 4,
        1 if length <= 4 => 5,
        _ => usize::from(filter.min(BILINEAR)),
    }
}

/// Predicts a block from a plane of another frame.
pub(crate) fn predict<T: Sample, R: Rounding>(
    source: &Source,
    motion: &Motion,
    bit_depth: u8,
    buffers: &mut Buffers<T>,
    rounding: R,
    output: &mut [R::Sample],
    stride: usize,
) {
    let (width, height) = (motion.width, motion.height);
    let x = Position::new(motion.column, motion.mv.col, motion.shift_x, motion.scale.x);
    let y = Position::new(motion.row, motion.mv.row, motion.shift_y, motion.scale.y);
    let filters_x = &SUBPEL_FILTERS[filter_kind(motion.filters[1], width)];
    let filters_y = &SUBPEL_FILTERS[filter_kind(motion.filters[0], height)];
    let (columns, rows) = (x.range(width), y.range(height));
    let shift = first_shift(bit_depth);
    let half = 1 << shift >> 1;
    let phase = |offset: i32| (offset >> 6 & 15) as usize;

    if motion.scale.is_scaled() {
        let (input, input_stride) = source.fetch(rows, columns, &mut buffers.fetched);
        let filtered = &mut buffers.filtered[..rows.1 * width];
        for (input, output) in input.chunks(input_stride).zip(filtered.chunks_exact_mut(width)) {
            for (i, value) in output.iter_mut().enumerate() {
                let position = x.offset() + i as i32 * x.step;
                let samples = &input[(position >> 10) as usize..][..8];
                let sum: i32 = samples
                    .iter()
                    .zip(&filters_x[phase(position)])
                    .map(|(&sample, &tap)| sample.to_i32() * i32::from(tap))
                    .sum();
                *value = ((sum + half) >> shift) as i16;
            }
        }
        for (i, output) in output.chunks_mut(stride).take(height).enumerate() {
            let position = y.offset() + i as i32 * y.step;
            let taps = &filters_y[phase(position)];
            let input = &filtered[((position >> 10) as usize + first_tap(taps)) * width..];
            let steps = rounding.steps();
            filter_columns(input, width, taps, steps, rounding, output, stride, (width, 1));
        }
        return;
    }

    let taps_x = &filters_x[phase(x.offset())];
    let taps_y = &filters_y[phase(y.offset())];
    let (columns, rows) = (needed_samples(columns, taps_x), needed_samples(rows, taps_y));
    let (input, input_stride) = source.fetch(rows, columns, &mut buffers.fetched);
    // The scale of samples that did not go through the horizontal filter
    let raise = 7 - shift;
    let (offset, last_shift) = rounding.steps();
    let size = (width, height);
    match (phase(x.offset()), phase(y.offset())) {
        (0, 0) => copy(input, input_stride, 1 << raise, rounding, output, stride, size),
        (0, _) => {
            // All sums are multiples of the scale.
            let steps = (offset >> raise, last_shift - raise);
            filter_columns(input, input_stride, taps_y, steps, rounding, output, stride, size);
        }
        (_, 0) => {
            // The results of the first filter would be 128 times as large. Shifting twice is the
            // same as shifting once.
            let steps = (half + (offset >> 7 << shift), shift + last_shift - 7);
            filter_rows(input, input_stride, taps_x, steps, rounding, output, stride, size);
        }
        _ => {
            let filtered = &mut buffers.filtered[..rows.1 * width];
            filter_rows(
                input,
                input_stride,
                taps_x,
                (half, shift),
                ToPrediction,
                filtered,
                width,
                (width, rows.1),
            );
            let steps = (offset, last_shift);
            filter_columns(filtered, width, taps_y, steps, rounding, output, stride, size);
        }
    }
}

/// Leaves out samples that are multiplied with zero. The others are given as the first one, and
/// how many there are. That is for a filter with 8 factors.
fn needed_samples((first, count): (isize, usize), taps: &[i16; 8]) -> (isize, usize) {
    if taps[3] == 128 {
        // Whole samples stay as they are.
        return (first + 3, count - 7);
    }
    let skipped = first_tap(taps);
    (first + skipped as isize, count - 2 * skipped)
}

/// The first factor of a filter that has to be used. Just as many can be left out at the end.
fn first_tap(taps: &[i16; 8]) -> usize {
    match taps {
        [0, 0, _, _, _, _, 0, 0] => 2,
        [0, _, _, _, _, _, _, 0] => 1,
        _ => 0,
    }
}

dispatch! {
    /// Computes a weighted sum of values next to each other for each output. The input starts with
    /// the first one that has to be used, see [`first_tap`]. `steps` says what is added to the sum,
    /// and by how many bits the result is shifted.
    fn filter_rows[T: Sample, R: Rounding](
        input: &[T],
        input_stride: usize,
        taps: &[i16; 8],
        steps: (i32, u32),
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
        size: (usize, usize),
    ) = rows_of_any_width;

    /// The same for values below each other.
    fn filter_columns[T: Short, R: Rounding](
        input: &[T],
        input_stride: usize,
        taps: &[i16; 8],
        steps: (i32, u32),
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
        size: (usize, usize),
    ) = columns_of_any_width;

    /// Copies samples without a filter. `scale` is how much larger predictions are.
    fn copy[T: Sample, R: Rounding](
        input: &[T],
        input_stride: usize,
        scale: i16,
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
        size: (usize, usize),
    ) = copy_any_width;
}

/// Calls a function for a certain number of factors, and a certain number of samples that are
/// filtered side by side.
macro_rules! with_constants {
    ($filter:ident::<$type:ty>, $simd:ident, $taps:ident, $width:expr, $($argument:expr),*) => {{
        let (four, eight) = ($simd.four(), $simd.eight());
        match (first_tap($taps), $width) {
            (2, 2) => $filter::<_, $type, R, 4, 2>(four, $($argument),*),
            (2, 4) => $filter::<_, $type, R, 4, 4>(four, $($argument),*),
            (2, 8) => $filter::<_, $type, R, 4, 8>(four, $($argument),*),
            (2, 16) => $filter::<_, $type, R, 4, 16>(eight, $($argument),*),
            (1, 2) => $filter::<_, $type, R, 6, 2>(four, $($argument),*),
            (1, 4) => $filter::<_, $type, R, 6, 4>(four, $($argument),*),
            (1, 8) => $filter::<_, $type, R, 6, 8>(four, $($argument),*),
            (1, 16) => $filter::<_, $type, R, 6, 16>(eight, $($argument),*),
            (_, 2) => $filter::<_, $type, R, 8, 2>(four, $($argument),*),
            (_, 4) => $filter::<_, $type, R, 8, 4>(four, $($argument),*),
            (_, 8) => $filter::<_, $type, R, 8, 8>(four, $($argument),*),
            (_, 16) => $filter::<_, $type, R, 8, 16>(eight, $($argument),*),
            (2, _) if S::LANES == 16 => $filter::<_, $type, R, 4, 32>($simd, $($argument),*),
            (1, _) if S::LANES == 16 => $filter::<_, $type, R, 6, 32>($simd, $($argument),*),
            _ if S::LANES == 16 => $filter::<_, $type, R, 8, 32>($simd, $($argument),*),
            (2, _) => $filter::<_, $type, R, 4, 16>(eight, $($argument),*),
            (1, _) => $filter::<_, $type, R, 6, 16>(eight, $($argument),*),
            _ => $filter::<_, $type, R, 8, 16>(eight, $($argument),*),
        }
    }};
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rows_of_any_width<S: Simd, T: Sample, R: Rounding>(
    simd: S,
    input: &[T],
    input_stride: usize,
    taps: &[i16; 8],
    steps: (i32, u32),
    rounding: R,
    output: &mut [R::Sample],
    stride: usize,
    size: (usize, usize),
) {
    let (input, output) = ((input, input_stride), (output, stride));
    with_constants!(rows::<T>, simd, taps, size.0, input, taps, steps, rounding, output, size);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn columns_of_any_width<S: Simd, T: Short, R: Rounding>(
    simd: S,
    input: &[T],
    input_stride: usize,
    taps: &[i16; 8],
    steps: (i32, u32),
    rounding: R,
    output: &mut [R::Sample],
    stride: usize,
    size: (usize, usize),
) {
    let (input, output) = ((input, input_stride), (output, stride));
    with_constants!(columns::<T>, simd, taps, size.0, input, taps, steps, rounding, output, size);
}

/// Filters `W` samples at a time with `N` factors.
#[inline(always)]
fn rows<S: Simd, T: Short, R: Rounding, const N: usize, const W: usize>(
    simd: S,
    (input, input_stride): (&[T], usize),
    taps: &[i16; 8],
    (offset, shift): (i32, u32),
    rounding: R,
    (output, stride): (&mut [R::Sample], usize),
    (width, height): (usize, usize),
) {
    if T::IS_BYTE && W >= 8 {
        let size = (width, height);
        let (input, output) = ((input, input_stride), (output, stride));
        return rows_of_bytes::<S, T, R, N, W>(
            simd,
            input,
            taps,
            (offset, shift),
            rounding,
            output,
            size,
        );
    }
    let factors = factors::<S, N>(simd, taps);
    for x in (0..width).step_by(W) {
        // The samples for each factor
        let mut inputs = [Rows::<_, W>::new((&input[x..], input_stride), height); N];
        for (i, samples) in inputs.iter_mut().enumerate() {
            *samples = Rows::new((&input[x + i..], input_stride), height);
        }
        let mut output = RowsMut::<_, W>::new((&mut output[x..], stride), height);
        for y in 0..height {
            // The products of neighbors give the sums for every second sample.
            let (mut even, mut odd) = (simd.ints(offset), simd.ints(offset));
            for (i, &factors) in factors[..N / 2].iter().enumerate() {
                let samples = simd.load_shorts::<_, W>(inputs[2 * i].row(y));
                even = even + samples.multiply_pairs(factors);
                let samples = simd.load_shorts::<_, W>(inputs[2 * i + 1].row(y));
                odd = odd + samples.multiply_pairs(factors);
            }
            let results = rounding.limit(even.shift_and_alternate(odd, shift));
            results.store::<_, W>(output.row(y));
        }
    }
}

/// The same as [`rows`] for bytes. All factors are even, and with half of them the sums fit into 16
/// bits.
#[inline(always)]
fn rows_of_bytes<S: Simd, T: Short, R: Rounding, const N: usize, const W: usize>(
    simd: S,
    (input, input_stride): (&[T], usize),
    taps: &[i16; 8],
    (offset, shift): (i32, u32),
    rounding: R,
    (output, stride): (&mut [R::Sample], usize),
    (width, height): (usize, usize),
) {
    let mut factors = [simd.shorts(0); 4];
    for (factors, taps) in factors.iter_mut().zip(taps[4 - N / 2..4 + N / 2].chunks_exact(2)) {
        let [first, second] = [taps[0], taps[1]].map(|tap| (tap / 2) as u8);
        *factors = simd.shorts(i16::from_le_bytes([first, second]));
    }
    // The upper bits are added after the shift, because there would be no room for them before.
    let (before, after) = (offset & ((1 << shift) - 1), offset >> shift);
    let (before, after) = (simd.shorts(before as i16 / 2), simd.shorts(after as i16));
    for x in (0..width).step_by(W) {
        let input = &input[x..];
        let mut output = RowsMut::<_, W>::new((&mut output[x..], stride), height);
        for y in 0..height {
            let sums = simd.sum_bytes::<T, N>(&input[y * input_stride..], &factors);
            let results = (sums + before).shift_right(shift - 1) + after;
            rounding.limit(results).store::<_, W>(output.row(y));
        }
    }
}

/// Filters `W` samples at a time with `N` factors.
#[inline(always)]
fn columns<S: Simd, T: Short, R: Rounding, const N: usize, const W: usize>(
    simd: S,
    (input, input_stride): (&[T], usize),
    taps: &[i16; 8],
    (offset, shift): (i32, u32),
    rounding: R,
    (output, stride): (&mut [R::Sample], usize),
    (width, height): (usize, usize),
) {
    let factors = factors::<S, N>(simd, taps);
    for x in (0..width).step_by(W) {
        let input = Rows::<_, W>::new((&input[x..], input_stride), height + N - 1);
        let mut output = RowsMut::<_, W>::new((&mut output[x..], stride), height);
        // Rows that are mixed with the ones below. Every second row of the output needs the same
        // ones, so there are two lists.
        let mut pairs = [[[simd.shorts(0); 2]; 4]; 2];
        let mut last = simd.load_shorts::<_, W>(input.row(0));
        for y in 1..N - 1 {
            let next = simd.load_shorts::<_, W>(input.row(y));
            pairs[(y - 1) % 2][(y - 1) / 2] = last.interleave(next);
            last = next;
        }
        for start in (0..height).step_by(2) {
            for (i, pairs) in pairs.iter_mut().enumerate() {
                let y = start + i;
                if y == height {
                    break;
                }
                let next = simd.load_shorts::<_, W>(input.row(y + N - 1));
                pairs[N / 2 - 1] = last.interleave(next);
                last = next;
                let (mut first, mut second) = (simd.ints(offset), simd.ints(offset));
                for (&[a, b], &factors) in pairs[..N / 2].iter().zip(&factors) {
                    first = first + a.multiply_pairs(factors);
                    second = second + b.multiply_pairs(factors);
                }
                let results = first.shift_right(shift).pack(second.shift_right(shift));
                rounding.limit(results).store::<_, W>(output.row(y));
                for i in 1..N / 2 {
                    pairs[i - 1] = pairs[i];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn copy_any_width<S: Simd, T: Sample, R: Rounding>(
    simd: S,
    input: &[T],
    input_stride: usize,
    scale: i16,
    rounding: R,
    output: &mut [R::Sample],
    stride: usize,
    size: (usize, usize),
) {
    let (input, output) = ((input, input_stride), (output, stride));
    match size.0 {
        2 => copy_columns::<_, T, R, 2>(simd.four(), input, scale, rounding, output, size),
        4 => copy_columns::<_, T, R, 4>(simd.four(), input, scale, rounding, output, size),
        8 => copy_columns::<_, T, R, 8>(simd.four(), input, scale, rounding, output, size),
        64.. if R::KEEPS_SAMPLES && T::IS_BYTE => {
            copy_columns::<_, T, R, 64>(simd, input, scale, rounding, output, size);
        }
        32.. if S::LANES == 16 || R::KEEPS_SAMPLES => {
            copy_columns::<_, T, R, 32>(simd, input, scale, rounding, output, size);
        }
        _ => copy_columns::<_, T, R, 16>(simd.eight(), input, scale, rounding, output, size),
    }
}

/// Copies `W` samples at a time.
#[inline(always)]
fn copy_columns<S: Simd, T: Sample, R: Rounding, const W: usize>(
    simd: S,
    (input, input_stride): (&[T], usize),
    scale: i16,
    rounding: R,
    (output, stride): (&mut [R::Sample], usize),
    (width, height): (usize, usize),
) {
    for x in (0..width).step_by(W) {
        let input = Rows::<_, W>::new((&input[x..], input_stride), height);
        let mut output = RowsMut::<_, W>::new((&mut output[x..], stride), height);
        for y in 0..height {
            if R::KEEPS_SAMPLES {
                *output.row(y) = input.row(y).map(|sample| R::Sample::from_i16(sample.to_i16()));
                continue;
            }
            let samples = simd.load_shorts::<_, W>(input.row(y));
            rounding.copy(simd, samples, scale).store::<_, W>(output.row(y));
        }
    }
}

/// Pairs of the `N` factors in the middle.
#[inline(always)]
fn factors<S: Simd, const N: usize>(simd: S, taps: &[i16; 8]) -> [S::Shorts; 4] {
    let mut factors = [simd.short_pairs(0, 0); 4];
    for (factors, taps) in factors.iter_mut().zip(taps[4 - N / 2..4 + N / 2].chunks_exact(2)) {
        *factors = simd.short_pairs(taps[0], taps[1]);
    }
    factors
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::tests::picture;
    use crate::grid::Grid;

    /// The formula of the specification, sample by sample.
    fn slow_prediction(
        samples: &Grid<u16>,
        source: &Source,
        motion: &Motion,
        bit_depth: u8,
        last_shift: u32,
    ) -> Vec<i32> {
        let x = Position::new(motion.column, motion.mv.col, motion.shift_x, motion.scale.x);
        let y = Position::new(motion.row, motion.mv.row, motion.shift_y, motion.scale.y);
        let filters_x = &SUBPEL_FILTERS[filter_kind(motion.filters[1], motion.width)];
        let filters_y = &SUBPEL_FILTERS[filter_kind(motion.filters[0], motion.height)];
        let round = |value: i32, shift: u32| (value + (1 << shift >> 1)) >> shift;
        let mut result = Vec::new();
        for r in 0..motion.height as i32 {
            for c in 0..motion.width as i32 {
                let row = (y.start & 1023) + r * y.step;
                let column = x.start + c * x.step;
                let sum = (0..8)
                    .map(|i| {
                        let sample_row = (y.start >> 10) + (row >> 10) + i - 3;
                        let sample_row = sample_row.clamp(0, source.height as i32 - 1) as usize;
                        let sum = (0..8)
                            .map(|j| {
                                let sample_column = (column >> 10) + j - 3;
                                let last = source.width as i32 - 1;
                                let sample_column = sample_column.clamp(0, last) as usize;
                                i32::from(samples[(sample_row, sample_column)])
                                    * i32::from(filters_x[(column >> 6 & 15) as usize][j as usize])
                            })
                            .sum();
                        round(sum, first_shift(bit_depth))
                            * i32::from(filters_y[(row >> 6 & 15) as usize][i as usize])
                    })
                    .sum();
                result.push(round(sum, last_shift));
            }
        }
        result
    }

    #[test]
    fn matches_formula() {
        check_formula::<u8>(&[8]);
        check_formula::<u16>(&[8, 10, 12]);
    }

    fn check_formula<T: Sample>(bit_depths: &[u8]) {
        let (width, height) = (61, 47);
        for &bit_depth in bit_depths {
            let mut samples = Grid::new(0..height + 5, 0..width + 3, 0);
            let mut state = 1u32;
            for row in 0..height {
                for sample in samples.row_mut(row, 0..width) {
                    state = state.wrapping_mul(1103515245).wrapping_add(12345);
                    // Mostly extreme values
                    let max = (1 << bit_depth) - 1;
                    *sample = match state >> 28 {
                        0..=6 => 0,
                        7..=13 => max,
                        _ => (state >> 8) as u16 & max,
                    };
                }
            }
            let picture = picture::<T>(samples.clone(), width, height, bit_depth);
            let source = Source::new(&picture, 0);
            let mut buffers = Buffers::<T>::default();
            let half = Scale::new((width, height), (width / 2 + 1, height / 2)).unwrap();
            let larger = Scale::new((width / 2 + 1, height - 7), (width, height)).unwrap();
            for scale in [Scale::NONE, half, larger] {
                for (row, col) in
                    [(0, 0), (8, -16), (3, 0), (0, 5), (-13, 22), (-500, 900), (301, -407), (6, 7)]
                {
                    for (w, h) in [(2, 2), (4, 8), (16, 4), (32, 16)] {
                        for filters in [[0, 0], [1, 2], [2, 1], [3, 3]] {
                            let motion = Motion {
                                row: 8,
                                column: 16,
                                width: w,
                                height: h,
                                mv: Mv { row, col },
                                shift_x: 1,
                                shift_y: 0,
                                scale,
                                filters,
                            };
                            let max = (1 << bit_depth) - 1;
                            let rounding = ToSamples::new(bit_depth);
                            let mut output = vec![T::default(); 40 * h];
                            predict(
                                &source,
                                &motion,
                                bit_depth,
                                &mut buffers,
                                rounding,
                                &mut output,
                                40,
                            );
                            let shift = 14 - first_shift(bit_depth);
                            let expected =
                                slow_prediction(&samples, &source, &motion, bit_depth, shift);
                            for (output, expected) in output.chunks(40).zip(expected.chunks(w)) {
                                for (&value, &expected) in output.iter().zip(expected) {
                                    assert_eq!(value.to_i32(), expected.clamp(0, max));
                                }
                            }
                            let mut output = vec![0; w * h];
                            predict(
                                &source,
                                &motion,
                                bit_depth,
                                &mut buffers,
                                ToPrediction,
                                &mut output,
                                w,
                            );
                            let expected =
                                slow_prediction(&samples, &source, &motion, bit_depth, 7);
                            for (&value, &expected) in output.iter().zip(&expected) {
                                assert_eq!(i32::from(value) + BIAS, expected);
                            }
                        }
                    }
                }
            }
        }
    }
}
