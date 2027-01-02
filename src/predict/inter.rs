//! Prediction from other frames: fetching samples and interpolating between them.

use crate::block::Mv;
use crate::frame::Picture;
use crate::sample::Sample;
use crate::simd::{dispatch, load_early, Ints, Rows, RowsMut, Short, Shorts, Simd};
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

    /// The first sample for the one with this number, within those that `range` describes, and its
    /// filter.
    #[inline(always)]
    fn at(self, index: usize, filters: &[[i16; 8]; 16]) -> (usize, &[i16; 8]) {
        let position = (self.start & 1023) + index as i32 * self.step;
        ((position >> 10) as usize, &filters[(position >> 6 & 15) as usize])
    }
}

/// How the results of a filter are rounded, and what is stored.
pub(crate) trait Rounding: Copy {
    /// What the output is made of.
    type Sample: Short;
    /// Whether samples stay the same if they do not go through a filter.
    const KEEPS_SAMPLES: bool;

    /// What is added to the sum after the vertical filter, and by how many bits the result is
    /// shifted. The scale of the sum is `1 << (14 - FIRST)`, where `FIRST` is the number of bits
    /// that were removed after the horizontal filter.
    fn steps(self) -> (i32, u32);

    /// The results for samples that do not go through a filter. `scale` is how much larger
    /// predictions are.
    fn copy<S: Simd>(self, simd: S, samples: S::Shorts, scale: i16) -> S::Shorts;

    /// The same for a part of the block that starts there.
    fn part(self, _row: usize, _column: usize) -> Self {
        self
    }

    /// Stores a vector with one row of the output, or with several if they have less than 16
    /// numbers. `y` is the first one.
    fn store<S: Simd, const W: usize>(
        self,
        simd: S,
        values: S::Shorts,
        output: &mut RowsMut<Self::Sample, W>,
        y: usize,
    );
}

/// Results that only depend on what comes out of the filter.
pub(crate) trait Limit: Rounding {
    /// Limits the results after they were shifted.
    fn limit<S: Simd>(self, simd: S, values: S::Shorts) -> S::Shorts;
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

/// For the second prediction of a block: results are the average of both. Such blocks have at least
/// 4 rows and columns.
#[derive(Clone, Copy)]
pub(crate) struct ToAverage<'a, T> {
    /// The first prediction, and the distance between its rows. There have to be at least 16 numbers
    /// from the start of each row on.
    first: &'a [i16],
    width: usize,
    samples: ToSamples<T>,
}

impl<T: Sample> ToSamples<T> {
    pub fn new(bit_depth: u8) -> Self {
        ToSamples {
            shift: 14 - first_shift(bit_depth),
            max: (1 << bit_depth) - 1,
            samples: PhantomData,
        }
    }
}

impl<T: Sample> Limit for ToSamples<T> {
    #[inline(always)]
    fn limit<S: Simd>(self, _: S, values: S::Shorts) -> S::Shorts {
        if T::IS_BYTE && S::LIMITS_BYTES {
            return values;
        }
        values.clamp(0, self.max)
    }
}

impl Limit for ToPrediction {
    #[inline(always)]
    fn limit<S: Simd>(self, _: S, values: S::Shorts) -> S::Shorts {
        values
    }
}

impl<'a, T: Sample> ToAverage<'a, T> {
    pub fn new(first: &'a [i16], width: usize, bit_depth: u8) -> Self {
        ToAverage { first, width, samples: ToSamples::new(bit_depth) }
    }
}

/// Stores a vector with a row, or with several if they have less than 16 numbers.
#[inline(always)]
fn store_rows<V: Shorts, T: Short, const W: usize>(
    values: V,
    output: &mut RowsMut<T, W>,
    y: usize,
) {
    if W < 16 {
        values.store_rows(output, y);
    } else {
        values.store::<_, W>(output.row(y));
    }
}

impl<T: Sample> Rounding for ToSamples<T> {
    type Sample = T;
    const KEEPS_SAMPLES: bool = true;

    #[inline(always)]
    fn steps(self) -> (i32, u32) {
        let shift = if T::IS_BYTE { 11 } else { self.shift };
        (1 << shift >> 1, shift)
    }

    #[inline(always)]
    fn copy<S: Simd>(self, _: S, samples: S::Shorts, _scale: i16) -> S::Shorts {
        samples
    }

    #[inline(always)]
    fn store<S: Simd, const W: usize>(
        self,
        simd: S,
        values: S::Shorts,
        output: &mut RowsMut<T, W>,
        y: usize,
    ) {
        store_rows(self.limit(simd, values), output, y);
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
    fn copy<S: Simd>(self, simd: S, samples: S::Shorts, scale: i16) -> S::Shorts {
        samples.multiply(simd.shorts(scale)) - simd.shorts(BIAS as i16)
    }

    #[inline(always)]
    fn store<S: Simd, const W: usize>(
        self,
        _: S,
        values: S::Shorts,
        output: &mut RowsMut<i16, W>,
        y: usize,
    ) {
        if W < 16 && S::LANES == 8 {
            // Most often this is enough.
            if let Some(rows) = output.joined::<16>(y) {
                values.store::<_, 16>(rows);
                return;
            }
        }
        store_rows(values, output, y);
    }
}

impl<T: Sample> Rounding for ToAverage<'_, T> {
    type Sample = T;
    const KEEPS_SAMPLES: bool = false;

    #[inline(always)]
    fn steps(self) -> (i32, u32) {
        ToPrediction.steps()
    }

    #[inline(always)]
    fn copy<S: Simd>(self, simd: S, samples: S::Shorts, scale: i16) -> S::Shorts {
        ToPrediction.copy(simd, samples, scale)
    }

    #[inline(always)]
    fn part(self, row: usize, column: usize) -> Self {
        ToAverage { first: &self.first[row * self.width + column..], ..self }
    }

    #[inline(always)]
    fn store<S: Simd, const W: usize>(
        self,
        simd: S,
        values: S::Shorts,
        output: &mut RowsMut<T, W>,
        y: usize,
    ) {
        let first = simd.load_line(&self.first[y * self.width..]);
        // The sum has this many more bits than a sample.
        let shift = if T::IS_BYTE { 5 } else { self.samples.shift - 6 };
        let average = first.add_and_limit(values).multiply_high(simd.shorts(1 << (15 - shift)));
        let average = average + simd.shorts(((2 * BIAS) >> shift) as i16);
        store_rows(self.samples.limit(simd, average), output, y);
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
pub(crate) struct Source<'a, T> {
    picture: &'a Picture,
    plane: usize,
    shift_y: usize,
    width: usize,
    height: usize,
    /// The samples from the first row on that are finished for sure, and the distance between rows.
    samples: &'a [T],
    stride: usize,
    finished: usize,
}

impl<'a, T: Sample> Source<'a, T> {
    pub fn new(picture: &'a Picture, plane: usize) -> Self {
        let (shift_x, shift_y) = picture.shifts(plane);
        let (width, height) = picture.size.plane_size(shift_x, shift_y);
        Source { picture, plane, shift_y, width, height, samples: &[], stride: 0, finished: 0 }
    }

    /// Gives samples of a rectangle and the distance between its rows. This needs a copy behind the
    /// edges of the plane, where its outermost samples are repeated.
    #[inline(always)]
    pub fn fetch<'b>(
        &mut self,
        (row, rows): (isize, usize),
        (column, columns): (isize, usize),
        buffers: &'b mut Buffers<T>,
    ) -> (&'b [T], usize)
    where
        'a: 'b,
    {
        let (y, x) = (row as usize, column as usize);
        let is_inside = row >= 0 && column >= 0 && x + columns <= self.width;
        if is_inside && y + rows <= self.finished {
            return (&self.samples[y * self.stride + x..], self.stride);
        }
        self.fetch_slowly((row, rows), (column, columns), buffers)
    }

    /// Asks the processor to load the samples for an area that is predicted soon, so that there is less
    /// to wait for then. `rows` is how many of its rows are needed. This leaves out what is not
    /// finished.
    #[inline]
    pub fn load_early(&self, area: &Area, rows: usize, mv: Mv) {
        // The usual filters need 2 samples before the block. Finding out if there is a filter at all
        // takes longer than loading a bit more.
        let range = |position: usize, mv: i16, shift: usize, count: usize, end: usize| {
            let start = position as isize + isize::from(mv >> (3 + shift)) - 2;
            let end = (start + count as isize).clamp(0, end as isize);
            start.max(0) as usize..end as usize
        };
        let rows = range(area.row, mv.row, area.shift_y, rows + 5, self.height);
        let columns = range(area.column, mv.col, area.shift_x, area.width + 8, self.width);
        if !rows.is_empty() && !columns.is_empty() && rows.end <= self.finished {
            let samples = &self.samples[rows.start * self.stride + columns.start..];
            load_early(samples, self.stride, rows.len(), columns.len());
        }
    }

    #[inline(never)]
    fn fetch_slowly<'b>(
        &mut self,
        (row, rows): (isize, usize),
        (column, columns): (isize, usize),
        buffers: &'b mut Buffers<T>,
    ) -> (&'b [T], usize)
    where
        'a: 'b,
    {
        let last_row = self.height as isize - 1;
        let clamp = |row: isize| row.clamp(0, last_row) as usize;
        let end = clamp(row + rows as isize - 1) + 1;
        if end > self.finished {
            // All rows up to these are usually finished before them, so there is no longer wait.
            let band = self.picture.band_of(end - 1, self.shift_y);
            let samples = self.picture.bands(self.plane, 0, band);
            (self.stride, self.samples) = (samples.stride(), samples.into_tail(0, 0));
            self.finished = self.samples.len().div_ceil(self.stride).min(self.height);
        }
        let (samples, stride) = (self.samples, self.stride);
        let is_inside = row >= 0 && row + rows as isize - 1 <= last_row;
        if is_inside && column >= 0 && column as usize + columns <= self.width {
            return (&samples[row as usize * stride + column as usize..], stride);
        }
        let last = self.width as isize - 1;
        // How many samples lie before and behind the plane, and how many in it
        let before = (-column).clamp(0, columns as isize) as usize;
        let behind = (column + columns as isize - 1 - last).clamp(0, columns as isize) as usize;
        let inside = columns.saturating_sub(before + behind);

        // Chunks of a fixed size are faster to write than the exact number of samples. They go over
        // the end of each part, where the next one is written later.
        let room = columns + CHUNK;
        let output = &mut buffers.fetched[..rows * room];
        let start = |i: usize| clamp(row + i as isize) * stride;
        for x in (0..before).step_by(CHUNK) {
            for (i, output) in output.chunks_exact_mut(room).enumerate() {
                output[x..][..CHUNK].fill(samples[start(i)]);
            }
        }
        for x in (0..inside).step_by(CHUNK) {
            let first = (column + before as isize) as usize + x;
            for (i, output) in output.chunks_exact_mut(room).enumerate() {
                let (samples, output) = (&samples[start(i) + first..], &mut output[before + x..]);
                if samples.len() >= CHUNK {
                    output[..CHUNK].copy_from_slice(&samples[..CHUNK]);
                } else {
                    output[..samples.len()].copy_from_slice(samples);
                }
            }
        }
        for x in (columns - behind..columns).step_by(CHUNK) {
            for (i, output) in output.chunks_exact_mut(room).enumerate() {
                output[x..][..CHUNK].fill(samples[start(i) + self.width - 1]);
            }
        }
        (output, room)
    }
}

/// How many samples are copied at once.
const CHUNK: usize = 32;

/// Space for intermediate results.
pub(crate) struct Buffers<T> {
    /// Copied samples. There is room for a chunk behind each row.
    fetched: Vec<T>,
    /// For frames with another size.
    filtered: Vec<i16>,
}

impl<T: Sample> Default for Buffers<T> {
    fn default() -> Self {
        // Scaled blocks need up to twice as many samples in each direction.
        let needed = 2 * MAX_SIZE + 9;
        Buffers { filtered: vec![0; needed * MAX_SIZE], ..Self::with_room(needed) }
    }
}

impl<T: Sample> Buffers<T> {
    /// Room for blocks with up to this width and height, if no frame is scaled.
    pub fn for_size(size: usize) -> Self {
        Self::with_room(size + 8)
    }

    /// `needed` is the largest number of samples that are needed in each direction.
    fn with_room(needed: usize) -> Self {
        Buffers { fetched: vec![T::default(); needed * (needed + CHUNK)], filtered: Vec::new() }
    }
}

/// A rectangle of samples in one plane. Functions take a reference to it, because a copy can be slow
/// right after it was made: the processor loads two numbers at once then, and has to wait until both
/// have arrived in memory.
#[derive(Clone, Copy)]
pub(crate) struct Area {
    pub plane: usize,
    pub row: usize,
    pub column: usize,
    pub width: usize,
    pub height: usize,
    /// How much smaller the plane is than luma, as powers of two.
    pub shift_x: usize,
    pub shift_y: usize,
}

/// Which block to predict, and from where.
#[derive(Clone, Copy)]
pub(crate) struct Motion<'a> {
    pub area: &'a Area,
    /// How many of the rows are needed: all, or a multiple of 4 if the others lie behind the end of
    /// the frame. What these will have does not matter.
    pub rows: usize,
    pub mv: Mv,
    pub scale: Scale,
    /// Filters in the vertical and horizontal direction.
    pub filters: [u8; 2],
}

/// Small blocks use shorter filters.
#[inline]
fn filter_kind(filter: u8, length: usize) -> usize {
    match filter {
        0 | 2 if length <= 4 => 4,
        1 if length <= 4 => 5,
        _ => usize::from(filter.min(BILINEAR)),
    }
}

/// What has to be done for a block. The numbers of factors are 4 for sizes up to 4, otherwise 6.
/// Only the sharp filter needs 8, and then they are used in both directions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Copy,
    Rows,
    RowsWithEight,
    /// For columns with 4, 6 and 8 factors.
    Columns,
    ColumnsWithSix,
    ColumnsWithEight,
    /// For both directions. These are the numbers for columns.
    Both,
    BothWithSix,
    BothWithEight,
}

/// Predicts a block from a plane of another frame.
pub(crate) fn predict<T: Sample, R: Rounding>(
    source: &mut Source<T>,
    motion: &Motion,
    bit_depth: u8,
    buffers: &mut Buffers<T>,
    rounding: R,
    output: &mut [R::Sample],
    stride: usize,
) {
    if motion.scale.is_scaled() {
        predict_scaled(source, motion, bit_depth, buffers, rounding, output, stride);
        return;
    }
    let area = motion.area;
    let (width, height) = (area.width, area.height);
    if width < 4 || height < 4 {
        // Such blocks are parts of larger ones, which are just as fast.
        let mut larger = [R::Sample::default(); 16 * 4];
        let (larger_width, rows) = (width.max(4), height.max(4));
        let area = &Area { width: larger_width, height: rows, ..*area };
        let motion = Motion { area, rows, ..*motion };
        predict(source, &motion, bit_depth, buffers, rounding, &mut larger, larger_width);
        let rows = larger.chunks_exact(larger_width).take(height);
        for (output, samples) in output.chunks_mut(stride).zip(rows) {
            match width {
                // The compiler does not need to call a function for this.
                2 => output[..2].copy_from_slice(&samples[..2]),
                _ => output[..width].copy_from_slice(&samples[..width]),
            }
        }
        return;
    }

    // Places in units of 1/16 sample
    let place = |position: usize, mv: i16, shift: usize| {
        (position as i32) * 16 + ((2 * i32::from(mv)) >> shift)
    };
    let x = place(area.column, motion.mv.col, area.shift_x);
    let y = place(area.row, motion.mv.row, area.shift_y);
    let kinds = [filter_kind(motion.filters[1], width), filter_kind(motion.filters[0], height)];
    let phases = [x & 15, y & 15].map(|phase| phase as usize);
    let (has_rows, has_columns) = (phases[0] > 0, phases[1] > 0);
    let needs_eight =
        (has_rows && kinds[0] == SHARP.into()) || (has_columns && kinds[1] == SHARP.into());
    let work = match (has_rows, has_columns) {
        (false, false) => Work::Copy,
        (true, false) if needs_eight => Work::RowsWithEight,
        (true, false) => Work::Rows,
        (false, true) if needs_eight => Work::ColumnsWithEight,
        (false, true) if height <= 4 => Work::Columns,
        (false, true) => Work::ColumnsWithSix,
        _ if needs_eight => Work::BothWithEight,
        _ if height <= 4 => Work::Both,
        _ => Work::BothWithSix,
    };
    // Which samples are needed, without any that would be multiplied with zero
    let count = motion.rows;
    let mut columns = ((x >> 4) as isize, width);
    if has_rows {
        let (before, room) = match (width, needs_eight) {
            (4, _) => (1, 4),
            (_, true) => (3, 8),
            _ => (2, 8),
        };
        columns = (columns.0 - before, width + room);
    }
    let mut rows = ((y >> 4) as isize, count);
    if has_columns {
        let before = if needs_eight {
            3
        } else if height <= 4 {
            1
        } else {
            2
        };
        rows = (rows.0 - before, count + 2 * before as usize + 1);
    }
    let input = source.fetch(rows, columns, buffers);
    let taps = [&SUBPEL_FILTERS[kinds[0]][phases[0]], &SUBPEL_FILTERS[kinds[1]][phases[1]]];
    let shift = first_shift(bit_depth);
    let (output, size) = ((output, stride), (width, count));
    #[cfg(target_arch = "aarch64")]
    if T::IS_BYTE {
        if let Some(simd) = crate::simd::Neon::with_matrices() {
            filter_with_matrices(simd, input, taps, work, shift, rounding, output, size);
            return;
        }
    }
    filter(input, taps, work, shift, rounding, output, size);
}

/// The same as [`filter`] for ARM processors that can multiply matrices of bytes.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn filter_with_matrices<T: Sample, R: Rounding>(
    simd: impl Simd,
    input: (&[T], usize),
    taps: [&[i16; 8]; 2],
    work: Work,
    shift: u32,
    rounding: R,
    output: (&mut [R::Sample], usize),
    size: (usize, usize),
) {
    filter_any_width(simd, input, taps, work, shift, rounding, output, size);
}

/// The same for a frame with another size. Each row and each sample can need another filter.
fn predict_scaled<T: Sample, R: Rounding>(
    source: &mut Source<T>,
    motion: &Motion,
    bit_depth: u8,
    buffers: &mut Buffers<T>,
    rounding: R,
    output: &mut [R::Sample],
    stride: usize,
) {
    let area = motion.area;
    let (width, height) = (area.width, area.height);
    let x = Position::new(area.column, motion.mv.col, area.shift_x, motion.scale.x);
    let y = Position::new(area.row, motion.mv.row, area.shift_y, motion.scale.y);
    let filters = [(motion.filters[1], width), (motion.filters[0], height)]
        .map(|(filter, length)| &SUBPEL_FILTERS[filter_kind(filter, length)]);
    let (columns, rows) = (x.range(width), y.range(height));
    let mut filtered = std::mem::take(&mut buffers.filtered);
    let (input, input_stride) = source.fetch(rows, columns, buffers);
    let shift = first_shift(bit_depth);
    // The vertical filter uses vectors with 16 numbers.
    let room = width.next_multiple_of(16);
    let used = &mut filtered[..rows.1 * room];
    for (input, output) in input.chunks(input_stride).zip(used.chunks_exact_mut(room)) {
        for (i, value) in output[..width].iter_mut().enumerate() {
            let (first, taps) = x.at(i, filters[0]);
            let samples = &input[first..][..8];
            let products = samples.iter().zip(taps);
            let sum: i32 = products.map(|(&sample, &tap)| sample.to_i32() * i32::from(tap)).sum();
            *value = ((sum + (1 << shift >> 1)) >> shift) as i16;
        }
    }
    filter_scaled(used, (y, filters[1]), rounding, (output, stride), (width, height));
    buffers.filtered = filtered;
}

dispatch! {
    /// Filters a block. The input starts with the first sample that is needed. `taps` are for rows
    /// and for columns. `shift` is how many bits are removed after the horizontal filter.
    fn filter[T: Sample, R: Rounding](
        input: (&[T], usize),
        taps: [&[i16; 8]; 2],
        work: Work,
        shift: u32,
        rounding: R,
        output: (&mut [R::Sample], usize),
        size: (usize, usize),
    ) = filter_any_width;

    /// Applies the vertical filter for a frame with another size. The input has the samples after
    /// the horizontal filter. Its rows are rounded up to a multiple of 16.
    fn filter_scaled[R: Rounding](
        input: &[i16],
        positions: (Position, &[[i16; 8]; 16]),
        rounding: R,
        output: (&mut [R::Sample], usize),
        size: (usize, usize),
    ) = filter_scaled_columns;
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_any_width<S: Simd, T: Sample, R: Rounding>(
    simd: S,
    input: (&[T], usize),
    taps: [&[i16; 8]; 2],
    work: Work,
    shift: u32,
    rounding: R,
    output: (&mut [R::Sample], usize),
    size: (usize, usize),
) {
    // Bytes always have the same.
    let steps = (if T::IS_BYTE { 3 } else { shift }, rounding);
    let (width, height) = size;
    let (four, eight, place) = (simd.four(), simd.eight(), (0, height));
    match width {
        4 if S::IS_PORTABLE => {
            filter_strip::<_, T, R, 4, 8, 4, 4>(four, input, taps, work, steps, output, place);
        }
        // With larger vectors, the program would only become larger.
        _ if S::IS_PORTABLE => {
            for x in (0..width).step_by(8) {
                let (output, place) = ((&mut *output.0, output.1), (x, height));
                filter_strip::<_, T, R, 8, 16, 6, 8>(four, input, taps, work, steps, output, place);
            }
        }
        4 => filter_strip::<_, T, R, 4, 8, 4, 4>(eight, input, taps, work, steps, output, place),
        8 => filter_strip::<_, T, R, 8, 16, 6, 8>(eight, input, taps, work, steps, output, place),
        32.. if S::LANES == 16 => {
            for x in (0..width).step_by(32) {
                let (output, place) = ((&mut *output.0, output.1), (x, height));
                filter_strip::<_, T, R, 32, 40, 6, 8>(
                    simd, input, taps, work, steps, output, place,
                );
            }
        }
        _ => {
            for x in (0..width).step_by(16) {
                let (output, place) = ((&mut *output.0, output.1), (x, height));
                filter_strip::<_, T, R, 16, 24, 6, 8>(
                    eight, input, taps, work, steps, output, place,
                );
            }
        }
    }
}

/// Filters `W` samples at a time, from column `x` on. `C` is how many samples of a row are needed for
/// that. `N` is the number of factors for rows, and `M` the same if the vertical filter has 8.
#[inline(always)]
fn filter_strip<
    S: Simd,
    T: Sample,
    R: Rounding,
    const W: usize,
    const C: usize,
    const N: usize,
    const M: usize,
>(
    simd: S,
    input: (&[T], usize),
    [taps_x, taps_y]: [&[i16; 8]; 2],
    work: Work,
    (shift, rounding): (u32, R),
    output: (&mut [R::Sample], usize),
    (x, height): (usize, usize),
) {
    let input = (&input.0[x..], input.1);
    let mut output = Output {
        rounding: rounding.part(0, x),
        rows: RowsMut::<_, W>::new((&mut output.0[x..], output.1), height),
        height,
    };
    let half = 1 << shift >> 1;
    // The scale of samples that did not go through the horizontal filter
    let raise = 7 - shift;
    let (offset, last_shift) = rounding.steps();
    // The results of the first filter would be 128 times as large. Shifting twice is the same as
    // shifting once.
    let only_rows = (half + (offset >> 7 << shift), shift + last_shift - 7);
    // All sums are multiples of the scale.
    let only_columns = (offset >> raise, last_shift - raise);
    let (first, last) = ((half, shift), (offset, last_shift));
    match work {
        Work::Copy => copy(simd, Rows::new(input, height), 1 << raise, &mut output),
        Work::Rows => {
            let rows = Filtered::<_, T, C, N>::new(simd, input, height, taps_x, only_rows);
            filter_rows(simd, rows, &mut output);
        }
        Work::RowsWithEight => {
            let rows = Filtered::<_, T, C, M>::new(simd, input, height, taps_x, only_rows);
            filter_rows(simd, rows, &mut output);
        }
        Work::Columns => {
            let rows = Rows::<_, W>::new(input, height + 3);
            filter_columns::<_, _, _, W, 4>(simd, rows, taps_y, only_columns, &mut output);
        }
        Work::ColumnsWithSix => {
            let rows = Rows::<_, W>::new(input, height + 5);
            filter_columns::<_, _, _, W, 6>(simd, rows, taps_y, only_columns, &mut output);
        }
        Work::ColumnsWithEight => {
            let rows = Rows::<_, W>::new(input, height + 7);
            filter_columns::<_, _, _, W, 8>(simd, rows, taps_y, only_columns, &mut output);
        }
        Work::Both => {
            let rows = Filtered::<_, T, C, N>::new(simd, input, height + 3, taps_x, first);
            filter_columns::<_, _, _, W, 4>(simd, rows, taps_y, last, &mut output);
        }
        Work::BothWithSix => {
            let rows = Filtered::<_, T, C, N>::new(simd, input, height + 5, taps_x, first);
            filter_columns::<_, _, _, W, 6>(simd, rows, taps_y, last, &mut output);
        }
        Work::BothWithEight => {
            let rows = Filtered::<_, T, C, M>::new(simd, input, height + 7, taps_x, first);
            filter_columns::<_, _, _, W, 8>(simd, rows, taps_y, last, &mut output);
        }
    }
}

/// Where the results go.
struct Output<'a, R: Rounding, const W: usize> {
    rounding: R,
    rows: RowsMut<'a, R::Sample, W>,
    height: usize,
}

impl<R: Rounding, const W: usize> Output<'_, R, W> {
    /// Stores one row, or several if they have less than 16 numbers.
    #[inline(always)]
    fn store<S: Simd>(&mut self, simd: S, values: S::Shorts, y: usize) {
        self.rounding.store(simd, values, &mut self.rows, y);
    }
}

/// The rows that go into the vertical filter.
trait Input<S: Simd, const W: usize>: Copy {
    /// A vector with one row, or with several if they have less than 16 numbers.
    fn rows(self, simd: S, y: usize) -> S::Shorts;
}

/// Samples as they are.
impl<S: Simd, T: Short, const W: usize> Input<S, W> for Rows<'_, T, W> {
    #[inline(always)]
    fn rows(self, simd: S, y: usize) -> S::Shorts {
        if W < 16 {
            simd.load_rows(self, y)
        } else {
            simd.load_shorts::<_, W>(self.row(y))
        }
    }
}

/// Samples that go through the horizontal filter first, which has `N` factors.
#[derive(Clone, Copy)]
struct Filtered<'a, S: Simd, T, const C: usize, const N: usize> {
    samples: Rows<'a, T, C>,
    factors: [S::Shorts; 4],
    /// What is added to the sums, and by how many bits they are shifted.
    steps: (i32, u32),
}

impl<'a, S: Simd, T: Sample, const C: usize, const N: usize> Filtered<'a, S, T, C, N> {
    #[inline(always)]
    fn new(
        simd: S,
        input: (&'a [T], usize),
        height: usize,
        taps: &[i16; 8],
        steps: (i32, u32),
    ) -> Self {
        let mut factors = factors::<S, N>(simd, taps);
        if T::IS_BYTE {
            // All factors are even, and with half of them the sums fit into 16 bits.
            for (factors, taps) in
                factors.iter_mut().zip(taps[4 - N / 2..4 + N / 2].chunks_exact(2))
            {
                let halves = [taps[0], taps[1]].map(|tap| (tap / 2) as u8);
                *factors = simd.shorts(i16::from_le_bytes(halves));
            }
        }
        Filtered { samples: Rows::new(input, height), factors, steps }
    }
}

impl<S: Simd, T: Sample, const W: usize, const C: usize, const N: usize> Input<S, W>
    for Filtered<'_, S, T, C, N>
{
    #[inline(always)]
    fn rows(self, simd: S, y: usize) -> S::Shorts {
        let (offset, shift) = self.steps;
        if T::IS_BYTE {
            // The upper bits are added after the shift, because there would be no room for them
            // before.
            let (before, after) = (offset & ((1 << shift) - 1), offset >> shift);
            let (samples, factors) = (self.samples, &self.factors);
            let sums = simd.sum_bytes::<T, W, C, N>(samples, y, factors, before as i16 / 2);
            let results = sums.shift_right(shift - 1);
            return if after == 0 { results } else { results + simd.shorts(after as i16) };
        }
        if S::PAIRS_ARE_FREE {
            let mut pairs = [[simd.shorts(0); 2]; 4];
            for (i, pair) in pairs[..N / 2].iter_mut().enumerate() {
                let first: Rows<T, W> = self.samples.columns(2 * i);
                let second: Rows<T, W> = self.samples.columns(2 * i + 1);
                *pair = first.rows(simd, y).pair(second.rows(simd, y));
            }
            return simd.mix(&pairs[..N / 2], &self.factors[..N / 2], self.steps);
        }
        // The products of neighbors give the sums for every second sample.
        let (mut even, mut odd) = (simd.ints(offset), simd.ints(offset));
        for (i, &factors) in self.factors[..N / 2].iter().enumerate() {
            let samples: Rows<T, W> = self.samples.columns(2 * i);
            even = even + samples.rows(simd, y).multiply_pairs(factors);
            let samples: Rows<T, W> = self.samples.columns(2 * i + 1);
            odd = odd + samples.rows(simd, y).multiply_pairs(factors);
        }
        even.shift_and_alternate(odd, shift)
    }
}

/// How many rows a vector has.
#[inline(always)]
fn rows_at_once<S: Simd, const W: usize>() -> usize {
    (2 * S::LANES / W).max(1)
}

#[inline(always)]
fn filter_rows<S: Simd, R: Rounding, I: Input<S, W>, const W: usize>(
    simd: S,
    input: I,
    output: &mut Output<R, W>,
) {
    for y in (0..output.height).step_by(rows_at_once::<S, W>()) {
        output.store(simd, input.rows(simd, y), y);
    }
}

/// Copies samples without a filter. `scale` is how much larger predictions are.
#[inline(always)]
fn copy<S: Simd, T: Sample, R: Rounding, const W: usize>(
    simd: S,
    input: Rows<T, W>,
    scale: i16,
    output: &mut Output<R, W>,
) {
    if R::KEEPS_SAMPLES {
        for y in 0..output.height {
            let samples = input.row(y).map(|sample| R::Sample::from_i16(sample.to_i16()));
            *output.rows.row(y) = samples;
        }
        return;
    }
    for y in (0..output.height).step_by(rows_at_once::<S, W>()) {
        let samples = output.rounding.copy(simd, input.rows(simd, y), scale);
        output.store(simd, samples, y);
    }
}

/// Filters the columns of some rows with `N` factors. `steps` says what is added to the sum, and by
/// how many bits the result is shifted.
#[inline(always)]
fn filter_columns<S: Simd, R: Rounding, I: Input<S, W>, const W: usize, const N: usize>(
    simd: S,
    input: I,
    taps: &[i16; 8],
    steps: (i32, u32),
    output: &mut Output<R, W>,
) {
    let factors = factors::<S, N>(simd, taps);
    let count = rows_at_once::<S, W>();
    if count > 1 {
        // The last vector of those before the first results ends with the last row that is not new.
        // For the first vector there are not enough rows, so some of it is never used.
        let start = (N - 1) % count;
        let first = input.rows(simd, 0);
        let mut window =
            Window { last: first.slide(start * W / 4, first), pairs: [[simd.shorts(0); 2]; 4] };
        for y in (start..N - 1).step_by(count) {
            window.add::<W, N>(input.rows(simd, y), count);
        }
        for y in (0..output.height).step_by(count) {
            window.add::<W, N>(input.rows(simd, y + N - 1), count);
            let results = simd.mix(&window.pairs[..N / 2], &factors[..N / 2], steps);
            output.store(simd, results, y);
        }
        return;
    }

    // Rows that are mixed with the ones below. Every second row of the output needs the same ones,
    // so there are two lists.
    let mut pairs = [[[simd.shorts(0); 2]; 4]; 2];
    let mut last = input.rows(simd, 0);
    for y in 1..N - 1 {
        let next = input.rows(simd, y);
        pairs[(y - 1) % 2][(y - 1) / 2] = last.pair(next);
        last = next;
    }
    /// Filters the next row with one of the lists. With a loop for both of them, compilers keep the
    /// lists in memory.
    macro_rules! next_row {
        ($pairs:expr, $y:expr) => {
            let next = input.rows(simd, $y + N - 1);
            $pairs[N / 2 - 1] = last.pair(next);
            last = next;
            let results = simd.mix(&$pairs[..N / 2], &factors[..N / 2], steps);
            output.store(simd, results, $y);
            for i in 1..N / 2 {
                $pairs[i - 1] = $pairs[i];
            }
        };
    }
    for y in (0..output.height).step_by(2) {
        next_row!(pairs[0], y);
        next_row!(pairs[1], y + 1);
    }
}

/// The rows that the next results of the vertical filter need, if vectors have 2 or 4 of them.
struct Window<V> {
    /// The last rows so far.
    last: V,
    /// Rows that are mixed with the ones below. Each entry starts two rows after the one before.
    pairs: [[V; 2]; 4],
}

impl<V: Shorts> Window<V> {
    /// Adds as many rows as there are in a vector.
    #[inline(always)]
    fn add<const W: usize, const N: usize>(&mut self, next: V, count: usize) {
        let new = count / 2;
        for i in new..N / 2 {
            self.pairs[i - new] = self.pairs[i];
        }
        for i in 0..new {
            let first = self.last.slide((2 * i + 1) * W / 4, next);
            let second = self.last.slide((2 * i + 2) * W / 4, next);
            self.pairs[N / 2 - new + i] = first.pair(second);
        }
        self.last = next;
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

#[inline(always)]
fn filter_scaled_columns<S: Simd, R: Rounding>(
    simd: S,
    input: &[i16],
    (position, filters): (Position, &[[i16; 8]; 16]),
    rounding: R,
    (output, stride): (&mut [R::Sample], usize),
    (width, height): (usize, usize),
) {
    let simd = simd.eight();
    let room = width.next_multiple_of(16);
    for (y, output) in output.chunks_mut(stride).take(height).enumerate() {
        let (first, taps) = position.at(y, filters);
        let factors = factors::<_, 8>(simd, taps);
        let mut results = [R::Sample::default(); MAX_SIZE];
        for x in (0..width).step_by(16) {
            let rows = Rows::<_, 16>::new((&input[first * room + x..], room), 8);
            let mut pairs = [[simd.shorts(0); 2]; 4];
            for (i, pair) in pairs.iter_mut().enumerate() {
                let (a, b) = (rows.rows(simd, 2 * i), rows.rows(simd, 2 * i + 1));
                *pair = a.pair(b);
            }
            let values = simd.mix(&pairs, &factors, rounding.steps());
            let mut results = RowsMut::<_, 16>::new((&mut results[x..], 16), 1);
            rounding.part(y, x).store(simd, values, &mut results, 0);
        }
        output[..width].copy_from_slice(&results[..width]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::frame::tests::picture;
    use crate::grid::Grid;
    use crate::simd::with_each_level;

    /// The formula of the specification, sample by sample.
    fn slow_prediction(
        samples: &Grid<u16>,
        (width, height): (usize, usize),
        motion: &Motion,
        bit_depth: u8,
        last_shift: u32,
    ) -> Vec<i32> {
        let area = motion.area;
        let x = Position::new(area.column, motion.mv.col, area.shift_x, motion.scale.x);
        let y = Position::new(area.row, motion.mv.row, area.shift_y, motion.scale.y);
        let filters_x = &SUBPEL_FILTERS[filter_kind(motion.filters[1], area.width)];
        let filters_y = &SUBPEL_FILTERS[filter_kind(motion.filters[0], area.height)];
        let round = |value: i32, shift: u32| (value + (1 << shift >> 1)) >> shift;
        let mut result = Vec::new();
        for r in 0..area.height as i32 {
            for c in 0..area.width as i32 {
                let row = (y.start & 1023) + r * y.step;
                let column = x.start + c * x.step;
                let sum = (0..8)
                    .map(|i| {
                        let sample_row = (y.start >> 10) + (row >> 10) + i - 3;
                        let sample_row = sample_row.clamp(0, height as i32 - 1) as usize;
                        let sum = (0..8)
                            .map(|j| {
                                let sample_column = (column >> 10) + j - 3;
                                let last = width as i32 - 1;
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
        const SIZES: [(usize, usize); 11] = [
            (2, 2),
            (2, 8),
            (4, 2),
            (4, 4),
            (4, 16),
            (8, 4),
            (8, 8),
            (16, 4),
            (16, 8),
            (32, 8),
            (64, 16),
        ];
        let (width, height) = (91, 47);
        let mut random = Random::new(1);
        for &bit_depth in bit_depths {
            let max = (1 << bit_depth) - 1;
            let mut samples = Grid::new(0..height + 5, 0..width + 3, 0);
            for row in 0..height {
                for sample in samples.row_mut(row, 0..width) {
                    // Mostly extreme values
                    *sample = [0, 0, max, max, random.below(max + 1)][random.below(5)] as u16;
                }
            }
            let picture = picture::<T>(samples.clone(), width, height, bit_depth);
            let half = Scale::new((width, height), (width / 2 + 1, height / 2)).unwrap();
            let larger = Scale::new((width / 2 + 1, height - 7), (width, height)).unwrap();
            let places = [(0, 0), (8, -16), (3, 0), (0, 5), (-13, 22), (-500, 900), (301, -407)];
            for (i, (w, h)) in (0..).zip(SIZES) {
                for (j, (row, col)) in (i..).zip(places) {
                    for filters in [[0, 0], [1, 2], [2, 1], [3, 3]] {
                        let scale = [Scale::NONE, Scale::NONE, half, larger][(i + j) % 4];
                        let area = &Area {
                            plane: 1,
                            row: 8,
                            column: 16,
                            width: w,
                            height: h,
                            shift_x: 1,
                            shift_y: 0,
                        };
                        let motion = Motion { area, rows: h, mv: Mv { row, col }, scale, filters };
                        let expected = |last_shift| {
                            slow_prediction(
                                &samples,
                                (width, height),
                                &motion,
                                bit_depth,
                                last_shift,
                            )
                        };
                        let values = expected(14 - first_shift(bit_depth));
                        let values: Vec<_> =
                            values.iter().map(|&value| value.clamp(0, max as i32)).collect();
                        let first: Vec<i16> =
                            (0..w * h + 16).map(|_| random.below(20000) as i16 - 10000).collect();
                        let expected = [&values[..], &expected(7)];
                        check_blocks::<T>(&picture, &motion, bit_depth, &first, expected);
                    }
                }
            }
        }
    }

    /// Compares all kinds of results. `first` is the other prediction for the average.
    fn check_blocks<T: Sample>(
        picture: &Picture,
        motion: &Motion,
        bit_depth: u8,
        first: &[i16],
        [samples, prediction]: [&[i32]; 2],
    ) {
        let (width, height) = (motion.area.width, motion.area.height);
        let mut source = Source::<T>::new(picture, 0);
        let mut buffers = Buffers::default();
        with_each_level(|| {
            let rounding = ToSamples::new(bit_depth);
            let mut output = vec![T::default(); 70 * height];
            predict(&mut source, motion, bit_depth, &mut buffers, rounding, &mut output, 70);
            for (output, expected) in output.chunks(70).zip(samples.chunks(width)) {
                assert!(output[..width].iter().map(|value| value.to_i32()).eq(expected.to_vec()));
                assert!(output[width..].iter().all(|value| value.to_i32() == 0));
            }

            let mut output = vec![0; width * height];
            predict(&mut source, motion, bit_depth, &mut buffers, ToPrediction, &mut output, width);
            let expected = prediction.iter().map(|value| value - BIAS);
            assert!(output.iter().map(|&value| i32::from(value)).eq(expected));

            if width >= 4 && height >= 4 {
                let rounding = ToAverage::new(first, width, bit_depth);
                let mut output = vec![T::default(); width * height];
                predict(&mut source, motion, bit_depth, &mut buffers, rounding, &mut output, width);
                let shift = 8 - first_shift(bit_depth);
                for ((value, &first), &second) in output.iter().zip(first).zip(prediction) {
                    let average = (i32::from(first) + BIAS + second + (1 << shift >> 1)) >> shift;
                    assert_eq!(value.to_i32(), average.clamp(0, (1 << bit_depth) - 1));
                }
            }
        });
    }
}
