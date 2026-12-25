//! Prediction from other frames: fetching samples and interpolating between them.

use crate::block::Mv;
use crate::frame::Picture;
use crate::tables::interpolation::SUBPEL_FILTERS;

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
    type Sample: Copy + Default;

    /// Takes the sum after the vertical filter. Its scale is `1 << (14 - FIRST)`, where `FIRST`
    /// is the number of bits that were removed after the horizontal filter.
    fn store(self, sum: i32) -> Self::Sample;

    /// The same for samples that did not go through a filter. `shift` gives them the right scale.
    fn copy(self, samples: &[u16], output: &mut [Self::Sample], shift: u32);
}

/// For blocks with one prediction: results are final samples.
#[derive(Clone, Copy)]
pub(crate) struct ToSamples {
    shift: u32,
    max: i16,
}

/// For blocks with two predictions: results have a few more bits.
#[derive(Clone, Copy)]
pub(crate) struct ToPrediction;

impl ToSamples {
    pub fn new(bit_depth: u8) -> Self {
        ToSamples { shift: 14 - first_shift(bit_depth), max: (1 << bit_depth) - 1 }
    }
}

impl Rounding for ToSamples {
    type Sample = u16;

    #[inline(always)]
    fn store(self, sum: i32) -> u16 {
        to_i16((sum + (1 << self.shift >> 1)) >> self.shift).clamp(0, self.max) as u16
    }

    #[inline(always)]
    fn copy(self, samples: &[u16], output: &mut [u16], _shift: u32) {
        output.copy_from_slice(samples);
    }
}

impl Rounding for ToPrediction {
    type Sample = i16;

    #[inline(always)]
    fn store(self, sum: i32) -> i16 {
        to_i16((sum + 64 - (BIAS << 7)) >> 7)
    }

    #[inline(always)]
    fn copy(self, samples: &[u16], output: &mut [i16], shift: u32) {
        for (output, &sample) in output.iter_mut().zip(samples) {
            *output = ((sample as i16) << (shift - 7)) - BIAS as i16;
        }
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

    /// Gives samples of a rectangle and the distance between its rows. This needs a copy if the
    /// rows are not all in one band, and behind the edges of the plane, where its outermost samples
    /// are repeated.
    pub fn fetch(
        &self,
        (row, rows): (isize, usize),
        (column, columns): (isize, usize),
        buffer: &'a mut [u16],
    ) -> (&'a [u16], usize) {
        let last_row = self.height as isize - 1;
        let is_inside = row >= 0 && row + rows as isize - 1 <= last_row;
        let has_columns = column >= 0 && column as usize + columns <= self.width;
        let clamp = |row: isize| row.clamp(0, last_row) as usize;
        let band_of = |row: usize| self.picture.band_of(row, self.shift_y);
        let mut band = band_of(clamp(row));
        let mut samples = &self.picture.band(band)[self.plane];
        if is_inside && has_columns && band_of(clamp(row + rows as isize - 1)) == band {
            return (samples.tail(row as usize, column as usize), samples.stride());
        }
        let last = self.width as isize - 1;
        // How many samples lie before, in and behind the plane
        let before = (-column).clamp(0, columns as isize) as usize;
        let behind = (column + columns as isize - 1 - last).clamp(0, columns as isize) as usize;
        for (i, output) in buffer.chunks_exact_mut(columns).take(rows).enumerate() {
            let row = clamp(row + i as isize);
            if band_of(row) != band {
                band = band_of(row);
                samples = &self.picture.band(band)[self.plane];
            }
            if has_columns {
                let start = column as usize;
                output.copy_from_slice(samples.row(row, start..start + columns));
                continue;
            }
            let row = samples.row(row, 0..self.width);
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
pub(crate) struct Buffers {
    fetched: Vec<u16>,
    filtered: Vec<i16>,
}

impl Default for Buffers {
    fn default() -> Self {
        // Scaled blocks need up to twice as many samples in each direction.
        let side = 2 * MAX_SIZE + 9;
        Buffers { fetched: vec![0; side * side], filtered: vec![0; side * MAX_SIZE] }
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
pub(crate) fn predict<R: Rounding>(
    source: &Source,
    motion: &Motion,
    bit_depth: u8,
    buffers: &mut Buffers,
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
    let (input, input_stride) = source.fetch(rows, columns, &mut buffers.fetched);
    let shift = first_shift(bit_depth);
    let half = 1 << shift >> 1;
    let phase = |offset: i32| (offset >> 6 & 15) as usize;

    if motion.scale.is_scaled() {
        let filtered = &mut buffers.filtered[..rows.1 * width];
        for (input, output) in input.chunks(input_stride).zip(filtered.chunks_exact_mut(width)) {
            for (i, value) in output.iter_mut().enumerate() {
                let position = x.offset() + i as i32 * x.step;
                let samples = &input[(position >> 10) as usize..][..8];
                let sum: i32 = samples
                    .iter()
                    .zip(&filters_x[phase(position)])
                    .map(|(&sample, &tap)| i32::from(sample) * i32::from(tap))
                    .sum();
                *value = ((sum + half) >> shift) as i16;
            }
        }
        for (i, output) in output.chunks_mut(stride).take(height).enumerate() {
            let position = y.offset() + i as i32 * y.step;
            let input = &filtered[(position >> 10) as usize * width..];
            let taps = Taps::new(&filters_y[phase(position)]);
            taps.filter(input, (width, width), output, stride, (width, 1), |sum| {
                rounding.store(sum)
            });
        }
        return;
    }

    let (phase_x, phase_y) = (phase(x.offset()), phase(y.offset()));
    let taps_x = Taps::new(&filters_x[phase_x]);
    let taps_y = Taps::new(&filters_y[phase_y]);
    // The scale of samples that did not go through the horizontal filter
    let raise = 7 - shift;
    let size = (width, height);
    match (phase_x, phase_y) {
        (0, 0) => {
            let input = input[3 * input_stride..].chunks(input_stride);
            for (input, output) in input.zip(output.chunks_mut(stride)).take(height) {
                rounding.copy(&input[3..3 + width], &mut output[..width], raise + 7);
            }
        }
        (0, _) => {
            let distances = (input_stride, input_stride);
            taps_y.filter(&input[3..], distances, output, stride, size, |sum| {
                rounding.store(sum << raise)
            });
        }
        (_, 0) => {
            let input = &input[3 * input_stride..];
            taps_x.filter(input, (1, input_stride), output, stride, size, |sum| {
                rounding.store(((sum + half) >> shift) << 7)
            });
        }
        _ => {
            // Shorter filters do not need all rows.
            let skipped = taps_y.first;
            let rows = height + taps_y.count - 1;
            let filtered = &mut buffers.filtered[skipped * width..(skipped + rows) * width];
            let input = &input[skipped * input_stride..];
            taps_x.filter(input, (1, input_stride), filtered, width, (width, rows), |sum| {
                to_i16((sum + half) >> shift)
            });
            taps_y.filter(&buffers.filtered, (width, width), output, stride, size, |sum| {
                rounding.store(sum)
            });
        }
    }
}

/// How many samples are filtered side by side.
const LANES: usize = 8;

/// The factors of a filter.
struct Taps {
    /// Copies of each factor. Reading them from memory with the samples lets the compiler use the
    /// instructions for products of 16-bit numbers, which are much faster than those for 32 bits.
    values: [[i16; LANES]; 8],
    /// Which factors are not zero.
    first: usize,
    count: usize,
}

impl Taps {
    #[inline]
    fn new(taps: &[i16; 8]) -> Self {
        let count = match taps {
            [0, 0, 0, _, _, 0, 0, 0] => 2,
            [0, 0, _, _, _, _, 0, 0] => 4,
            [0, _, _, _, _, _, _, 0] => 6,
            _ => 8,
        };
        Taps { values: taps.map(|tap| [tap; LANES]), first: 4 - count / 2, count }
    }

    /// Computes a weighted sum of 8 values for each output. The distances are those between the
    /// 8 values, and between the rows of the input.
    #[inline(always)]
    fn filter<T: FilterInput, O: Copy>(
        &self,
        input: &[T],
        distances: (usize, usize),
        output: &mut [O],
        stride: usize,
        size: (usize, usize),
        round: impl Fn(i32) -> O + Copy,
    ) {
        match self.count {
            2 => self.filter_with::<T, O, 2>(input, distances, output, stride, size, round),
            4 => self.filter_with::<T, O, 4>(input, distances, output, stride, size, round),
            6 => self.filter_with::<T, O, 6>(input, distances, output, stride, size, round),
            _ => self.filter_with::<T, O, 8>(input, distances, output, stride, size, round),
        }
    }

    #[inline(never)]
    fn filter_with<T: FilterInput, O: Copy, const N: usize>(
        &self,
        input: &[T],
        distances: (usize, usize),
        output: &mut [O],
        stride: usize,
        size: (usize, usize),
        round: impl Fn(i32) -> O + Copy,
    ) {
        let input = &input[self.first * distances.0..];
        let taps = self.values[self.first..].first_chunk::<N>().expect("there are 8 factors");
        match size.0 {
            2 => filter_blocks::<T, O, N, 2>(input, distances, taps, output, stride, size, round),
            4 => filter_blocks::<T, O, N, 4>(input, distances, taps, output, stride, size, round),
            _ => {
                filter_blocks::<T, O, N, LANES>(input, distances, taps, output, stride, size, round)
            }
        }
    }
}

/// Filters `L` samples at a time, with `N` factors.
#[inline(always)]
fn filter_blocks<T: FilterInput, O: Copy, const N: usize, const L: usize>(
    input: &[T],
    (distance, input_stride): (usize, usize),
    taps: &[[i16; LANES]; N],
    output: &mut [O],
    stride: usize,
    (width, height): (usize, usize),
    round: impl Fn(i32) -> O,
) {
    for (y, output) in output.chunks_mut(stride).take(height).enumerate() {
        let input = &input[y * input_stride..];
        let parts: [&[T]; N] = std::array::from_fn(|k| &input[k * distance..][..width]);
        for (x, output) in output[..width].chunks_exact_mut(L).enumerate() {
            let start = x * L;
            let samples: [&[T]; N] = std::array::from_fn(|k| &parts[k][start..start + L]);
            for i in 0..L {
                let products = (0..N).map(|k| samples[k][i].widen() * i32::from(taps[k][i]));
                output[i] = round(products.sum());
            }
        }
    }
}

/// A sample that is multiplied with filter taps. All values fit into 16 bits with a sign.
pub(crate) trait FilterInput: Copy {
    fn widen(self) -> i32;
}

impl FilterInput for u16 {
    #[inline(always)]
    fn widen(self) -> i32 {
        i32::from(self as i16)
    }
}

impl FilterInput for i16 {
    #[inline(always)]
    fn widen(self) -> i32 {
        i32::from(self)
    }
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
        let (width, height) = (61, 47);
        for bit_depth in [8, 10, 12] {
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
            let picture = picture(samples.clone(), width, height, bit_depth);
            let source = Source::new(&picture, 0);
            let mut buffers = Buffers::default();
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
                            let mut output = vec![0; 40 * h];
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
                                    assert_eq!(i32::from(value), expected.clamp(0, max));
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
