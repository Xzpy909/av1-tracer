//! Loop restoration: brings a frame closer to the original, with filters that the encoder has
//! chosen for each part.

use crate::grid::{Grid, GridMut};
use crate::header::{FrameHeader, SequenceHeader};
use crate::sample::Sample;
use crate::simd::{dispatch, Ints, Short, Shorts, Simd};
use crate::tile::RestorationFilter;
use std::ops::{Deref, Range};

/// The filters use samples up to this far away.
pub(crate) const REACH: usize = 3;
/// The frame is filtered in stripes of this many luma rows. The first one is 8 rows shorter.
const STRIPE: usize = 64;
const STRIPE_OFFSET: usize = 8;
/// The last unit in a row can be half a unit wider than others.
const MAX_WIDTH: usize = 384;
/// The width of the samples of a unit together with those around it.
pub(crate) const STRIDE: usize = MAX_WIDTH + 16;

/// The filters for the parts of a plane, or for those in some rows.
pub(crate) struct Units {
    pub filters: Grid<Option<RestorationFilter>>,
    /// How many rows of units the whole plane has.
    rows: usize,
    /// The width and height of a unit. The last one gets the rest of the plane.
    size: usize,
    width: usize,
    height: usize,
    shift_y: usize,
    bit_depth: u8,
}

/// The part of a unit that lies in one stripe.
#[derive(Clone)]
pub(crate) struct Part {
    /// The place of the unit, counted in units.
    pub unit: (usize, usize),
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    /// The rows of the whole stripe, which can go beyond the plane.
    stripe: Range<usize>,
}

impl Units {
    /// The units of a plane, before they have filters.
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader, plane: usize) -> Self {
        let (shift_x, shift_y) = sequence.shifts(plane);
        let (width, height) = header.size.plane_size(shift_x, shift_y);
        let restoration = &header.restoration[plane];
        let (rows, columns) = (restoration.unit_count(height), restoration.unit_count(width));
        Units {
            filters: Grid::new(0..rows, 0..columns, None),
            rows,
            size: 1 << restoration.unit_size_log2,
            width,
            height,
            shift_y,
            bit_depth: sequence.info.bit_depth,
        }
    }

    /// The units in some rows of the plane, if one of them has a filter.
    pub fn in_rows(&self, rows: Range<usize>) -> Option<Self> {
        let first = self.unit_row(rows.start);
        let (units, columns) = (first..self.unit_row(rows.end - 1) + 1, self.filters.columns());
        let count = units.len() * columns.len();
        let filters = &self.filters.tail(first, 0)[..count];
        filters
            .iter()
            .any(|filter| filter.is_some())
            .then(|| Units { filters: Grid::from_data(units, columns, filters.to_vec()), ..*self })
    }

    /// Filters some rows of the plane in place. This needs up to `REACH` more rows on each side if they
    /// belong to the same stripe. Those of other stripes are taken from `deblocked`, a version of
    /// the frame before the directional filter.
    pub fn restore<T: Sample>(
        &self,
        deblocked: &Grid<T>,
        samples: &mut GridMut<T>,
        rows: Range<usize>,
        buffers: &mut Buffers,
    ) {
        let mut last = None;
        for part in self.parts(rows) {
            let Some(filter) = self.filters[part.unit] else { continue };
            // The part to the left has changed if it was filtered, but the buffer still has its
            // samples.
            let is_left =
                |last: &Part| last.rows == part.rows && last.columns.end == part.columns.start;
            let edge = last.filter(is_left).map(|last| buffers.last_columns(&last));
            self.load(&part, deblocked, samples, buffers);
            for (line, edge) in buffers.input.chunks_exact_mut(STRIDE).zip(edge.iter().flatten()) {
                line[..REACH].copy_from_slice(edge);
            }
            let stride = samples.stride();
            let output = samples.tail_mut(part.rows.start, part.columns.start);
            buffers.filter(self.area(&part), filter, output, stride);
            last = Some(part);
        }
    }

    /// Which units have a row of the plane.
    fn unit_row(&self, row: usize) -> usize {
        ((row + (STRIPE_OFFSET >> self.shift_y)) / self.size).min(self.rows - 1)
    }

    /// The parts of the units in some rows of the plane.
    pub fn parts(&self, rows: Range<usize>) -> impl Iterator<Item = Part> + '_ {
        let offset = STRIPE_OFFSET >> self.shift_y;
        let height = STRIPE >> self.shift_y;
        let last = rows.end.min(self.height);
        let mut y = rows.start;
        let stripes = std::iter::from_fn(move || {
            let start = (y + offset) / height * height;
            let stripe = start.saturating_sub(offset)..start + height - offset;
            let rows = y..stripe.end.min(last);
            y = rows.end;
            (!rows.is_empty()).then(|| (self.unit_row(rows.start), rows, stripe))
        });
        stripes.flat_map(move |(row, rows, stripe)| {
            self.filters.columns().map(move |unit| {
                let end = match unit + 1 == self.filters.columns().end {
                    true => self.width,
                    false => (unit + 1) * self.size,
                };
                let columns = unit * self.size..end;
                Part { unit: (row, unit), rows: rows.clone(), columns, stripe: stripe.clone() }
            })
        })
    }

    /// Copies the samples of a part and those around it.
    pub fn load<T: Sample, D: Deref<Target = [T]>>(
        &self,
        part: &Part,
        deblocked: &Grid<T>,
        input: &Grid<T, D>,
        buffers: &mut Buffers,
    ) {
        let Part { rows, columns, stripe, .. } = part;
        let lines = buffers.input.chunks_exact_mut(STRIDE);
        for (i, line) in (0..rows.len() + 2 * REACH).zip(lines) {
            // The rows are those of the stripe, two on each side, and copies of the outer ones.
            let row = (rows.start + i).max(stripe.start + 1).min(stripe.end + 1 + REACH);
            let row = (row.max(REACH) - REACH).min(self.height - 1);
            let source = match stripe.contains(&row) {
                true => input.row(row, 0..self.width),
                false => deblocked.row(row, 0..self.width),
            };
            copy_row(source, columns.clone(), line);
        }
    }

    fn area(&self, part: &Part) -> Area {
        Area { rows: part.rows.len(), columns: part.columns.len(), bit_depth: self.bit_depth }
    }
}

/// Copies part of a row with `REACH` samples more on each side. The outermost samples of the
/// plane are repeated.
fn copy_row<T: Sample>(row: &[T], columns: Range<usize>, output: &mut [u16]) {
    let start = columns.start.saturating_sub(REACH);
    let end = (columns.end + REACH).min(row.len());
    let before = REACH - (columns.start - start);
    let output = &mut output[..columns.len() + 2 * REACH];
    output[..before].fill(row[0].to_u16());
    for (output, sample) in output[before..].iter_mut().zip(&row[start..end]) {
        *output = sample.to_u16();
    }
    output[before + end - start..].fill(row[row.len() - 1].to_u16());
}

pub(crate) struct Buffers {
    /// The samples of a stripe with those around it.
    input: Vec<u16>,
    filtered: Vec<i16>,
    /// For the self-guided filter. This is empty until there is one.
    boxes: Vec<BoxFilter>,
}

impl Default for Buffers {
    fn default() -> Self {
        let size = STRIDE * (STRIPE + 2 * REACH);
        Buffers { input: vec![0; size], filtered: vec![0; size], boxes: Vec::new() }
    }
}

impl Buffers {
    /// The samples that have been loaded, in lines with a distance of `STRIDE`. There are `REACH`
    /// more of them on each side.
    pub fn input(&self) -> &[u16] {
        &self.input
    }

    /// The last `REACH` samples of each line of the part that was loaded.
    fn last_columns(&self, part: &Part) -> Vec<[u16; REACH]> {
        let lines = self.input.chunks_exact(STRIDE);
        lines.map(|line| std::array::from_fn(|i| line[part.columns.len() + i])).collect()
    }

    /// Runs a filter for the samples that have been loaded.
    fn filter<T: Sample>(
        &mut self,
        area: Area,
        filter: RestorationFilter,
        output: &mut [T],
        stride: usize,
    ) {
        match filter {
            RestorationFilter::Wiener(factors) => wiener(self, area, factors, output, stride),
            RestorationFilter::SelfGuided(set, weights) => {
                self_guided(self, area, set, weights, output, stride);
            }
        }
    }
}

/// The size of the part of a stripe that is filtered at once.
#[derive(Clone, Copy)]
struct Area {
    rows: usize,
    columns: usize,
    bit_depth: u8,
}

dispatch! {
    /// The Wiener filter: a horizontal and a vertical filter that make the average error small.
    fn wiener[T: Sample](
        buffers: &mut Buffers,
        area: Area,
        factors: [[i8; 3]; 2],
        output: &mut [T],
        stride: usize,
    ) = wiener_with_vectors;

    /// The self-guided filter: mixes two smoothed versions with the samples.
    fn self_guided[T: Sample](
        buffers: &mut Buffers,
        area: Area,
        set: u8,
        weights: [i8; 2],
        output: &mut [T],
        stride: usize,
    ) = self_guided_with_vectors;
}

#[inline(always)]
fn wiener_with_vectors<S: Simd, T: Sample>(
    simd: S,
    buffers: &mut Buffers,
    area: Area,
    factors: [[i8; 3]; 2],
    output: &mut [T],
    stride: usize,
) {
    match S::LANES {
        16 => wiener_steps::<S, T, 32>(simd, buffers, area, factors, output, stride),
        8 => wiener_steps::<S, T, 16>(simd, buffers, area, factors, output, stride),
        _ => wiener_steps::<S, T, 8>(simd, buffers, area, factors, output, stride),
    }
}

/// Runs both filters. `N` is the number of samples in a vector.
#[inline(always)]
fn wiener_steps<S: Simd, T: Sample, const N: usize>(
    simd: S,
    buffers: &mut Buffers,
    Area { rows, columns, bit_depth }: Area,
    [vertical, horizontal]: [[i8; 3]; 2],
    output: &mut [T],
    stride: usize,
) {
    let first_shift = if bit_depth == 12 { 5 } else { 3 };
    // The results of the first filter go from `-offset` to `3 * offset - 1`. With the same distance
    // to zero on both sides, there is room for the sum of two of them in 16 bits.
    let offset = 1 << (bit_depth + 7 - first_shift - 1);
    let first = Steps {
        factors: horizontal,
        offset: -(offset << first_shift),
        shift: first_shift.into(),
        limits: ((-2 * offset) as i16, (2 * offset - 1) as i16),
    };
    let last = Steps {
        factors: vertical,
        offset: offset * 128,
        shift: (14 - first_shift).into(),
        limits: (0, ((1 << bit_depth) - 1) as i16),
    };

    let width = columns.next_multiple_of(N);
    let lines = buffers.input.chunks_exact(STRIDE).zip(buffers.filtered.chunks_exact_mut(STRIDE));
    for (input, filtered) in lines.take(rows + 2 * REACH) {
        let mut parts = [input; 7];
        for i in 0..7 {
            parts[i] = &input[i..i + width];
        }
        filter_line::<S, _, _, N>(simd, parts, first, &mut filtered[..columns]);
    }
    for (y, output) in output.chunks_mut(stride).take(rows).enumerate() {
        let mut parts = [&buffers.filtered[..]; 7];
        for i in 0..7 {
            parts[i] = &buffers.filtered[(y + i) * STRIDE..][..width];
        }
        filter_line::<S, _, _, N>(simd, parts, last, &mut output[..columns]);
    }
}

/// What a Wiener filter does in one direction.
#[derive(Clone, Copy)]
struct Steps {
    /// The factors for the outer samples on both sides. The one in the middle makes the sum 128.
    factors: [i8; 3],
    /// What is added before the result is divided.
    offset: i32,
    shift: u32,
    limits: (i16, i16),
}

/// Filters a line. The parts are those that belong to each factor, and their lengths are multiples
/// of `N`. The sum of two numbers has to fit into 16 bits.
#[inline(always)]
fn filter_line<S: Simd, T: Short, O: Short, const N: usize>(
    simd: S,
    parts: [&[T]; 7],
    Steps { factors, offset, shift, limits }: Steps,
    output: &mut [O],
) {
    let [a, b, c] = factors.map(i16::from);
    let middle = 128 - 2 * (a + b + c);
    let (outer, inner) = (simd.short_pairs(a, b), simd.short_pairs(c, middle));
    let mut start = 0;
    while start < output.len() {
        let mut samples = [simd.shorts(0); 7];
        for i in 0..7 {
            samples[i] = simd.load_shorts::<_, N>(&parts[i][start..start + N]);
        }
        let [s0, s1, s2, s3, s4, s5, s6] = samples;
        let first = (s0 + s6).interleave(s1 + s5);
        let last = (s2 + s4).interleave(s3);
        let mut halves = [simd.ints(0); 2];
        for i in 0..2 {
            let sum = first[i].multiply_pairs(outer) + last[i].multiply_pairs(inner);
            halves[i] = sum.offset(offset + (1 << shift >> 1)).shift_right(shift);
        }
        let results = halves[0].pack(halves[1]).clamp(limits.0, limits.1);
        let output = &mut output[start..];
        if output.len() >= N {
            results.store::<_, N>(output);
        } else {
            let mut all = [O::default(); N];
            results.store::<_, N>(&mut all);
            output.copy_from_slice(&all[..output.len()]);
        }
        start += N;
    }
}

/// The strengths of the two filters for each parameter set. The first filter looks 2 samples far,
/// the second one 1 sample. Zero stands for no filter.
const STRENGTHS: [[u32; 2]; 16] = [
    [12, 4],
    [15, 6],
    [18, 8],
    [21, 9],
    [24, 10],
    [29, 11],
    [36, 12],
    [45, 13],
    [56, 14],
    [68, 15],
    [0, 5],
    [0, 8],
    [0, 11],
    [0, 14],
    [30, 0],
    [75, 0],
];

#[inline(always)]
fn self_guided_with_vectors<S: Simd, T: Sample>(
    _: S,
    buffers: &mut Buffers,
    area: Area,
    set: u8,
    weights: [i8; 2],
    output: &mut [T],
    stride: usize,
) {
    let [first, second] = STRENGTHS[usize::from(set)];
    let size = buffers.input.len();
    buffers.boxes.resize_with(2, || BoxFilter::new(size));
    let (boxes_first, boxes_second) = buffers.boxes.split_at_mut(1);
    let (boxes_first, boxes_second) = (&mut boxes_first[0], &mut boxes_second[0]);
    if first > 0 {
        boxes_first.smooth::<2>(&buffers.input, area, first);
    }
    if second > 0 {
        boxes_second.smooth::<1>(&buffers.input, area, second);
    }
    let weights = weights.map(i32::from);
    let rest = 128 - weights[0] - weights[1];
    let max = (1 << area.bit_depth) - 1;
    for (y, output) in output.chunks_mut(stride).take(area.rows).enumerate() {
        let input = &buffers.input[(y + REACH) * STRIDE + REACH..][..area.columns];
        let row = y * STRIDE..y * STRIDE + area.columns;
        let smoothed = [&boxes_first.output[row.clone()], &boxes_second.output[row]];
        for (x, (output, &sample)) in output.iter_mut().zip(input).enumerate() {
            let sample = i32::from(sample) << 4;
            let mut sum = weights[1] * sample;
            sum += weights[0] * if first > 0 { smoothed[0][x] } else { sample };
            sum += rest * if second > 0 { smoothed[1][x] } else { sample };
            *output = T::new(((sum + (1 << 10)) >> 11).clamp(0, max));
        }
    }
}

/// Smooths samples where they are similar to the ones around.
struct BoxFilter {
    /// Sums of the samples and of their squares, for the square around each sample.
    sums: Vec<u32>,
    squares: Vec<u32>,
    /// How much of the sample to keep, and what to add. These arrays start one sample above and
    /// to the left of the output.
    factors: Vec<u16>,
    offsets: Vec<u32>,
    /// The result with 4 more bits than the samples.
    output: Vec<i32>,
}

impl BoxFilter {
    fn new(size: usize) -> Self {
        BoxFilter {
            sums: vec![0; size],
            squares: vec![0; size],
            factors: vec![0; size],
            offsets: vec![0; size],
            output: vec![0; size],
        }
    }

    /// Runs the filter with squares that reach `R` samples far.
    #[inline(always)]
    fn smooth<const R: usize>(&mut self, input: &[u16], area: Area, strength: u32) {
        let Area { rows, columns, bit_depth } = area;
        // Every other row is enough for the larger squares.
        let step = R;
        let (width, height) = (columns + 2, rows + 2);
        // Sums of the samples on vertical lines
        let mut line_sums = [0u32; STRIDE];
        let mut line_squares = [0u32; STRIDE];
        for y in (0..height).step_by(step) {
            line_sums.fill(0);
            line_squares.fill(0);
            // The square of the first row starts R rows above row -1.
            let start = y + REACH - 1 - R;
            for row in input[start * STRIDE..].chunks_exact(STRIDE).take(2 * R + 1) {
                let lines = line_sums.iter_mut().zip(&mut line_squares);
                for ((sum, square), &sample) in lines.zip(row).take(columns + 2 * REACH) {
                    let sample = u32::from(sample);
                    *sum += sample;
                    *square += sample * sample;
                }
            }
            let range = y * STRIDE..y * STRIDE + width;
            let first = REACH - 1 - R;
            add_neighbors::<R>(&line_sums[first..], &mut self.sums[range.clone()]);
            add_neighbors::<R>(&line_squares[first..], &mut self.squares[range]);
        }

        let count = ((2 * R + 1) * (2 * R + 1)) as u32;
        let scaled = count * count * strength;
        let scale = ((1 << 20) + scaled / 2) / scaled;
        let one_over_count = ((1 << 12) + count / 2) / count;
        let shift = u32::from(bit_depth - 8);
        for y in (0..height).step_by(step) {
            let range = y * STRIDE..y * STRIDE + width;
            let sums = self.sums[range.clone()].iter().zip(&self.squares[range.clone()]);
            let results = self.factors[range.clone()].iter_mut().zip(&mut self.offsets[range]);
            for ((factor, offset), (&sum, &square)) in results.zip(sums) {
                let square = (square + (1 << (2 * shift) >> 1)) >> (2 * shift);
                let rounded = (sum + (1 << shift >> 1)) >> shift;
                let variance = (square * count).saturating_sub(rounded * rounded);
                let z = ((variance * scale + (1 << 19)) >> 20).min(255);
                let keep = KEEP[z as usize];
                *factor = keep;
                *offset = (u32::from(256 - keep) * sum * one_over_count + (1 << 11)) >> 12;
            }
        }

        for y in 0..rows {
            let samples = &input[(y + REACH) * STRIDE + REACH..][..columns];
            let output = &mut self.output[y * STRIDE..][..columns];
            let row = |y: usize| y * STRIDE..y * STRIDE + width;
            let values = |y: usize| (&self.factors[row(y)], &self.offsets[row(y)]);
            if R == 1 {
                let (above, middle, below) = (values(y), values(y + 1), values(y + 2));
                for x in 0..columns {
                    let factor = around(above.0, x, 3, 4)
                        + around(middle.0, x, 4, 4)
                        + around(below.0, x, 3, 4);
                    let offset = around(above.1, x, 3, 4)
                        + around(middle.1, x, 4, 4)
                        + around(below.1, x, 3, 4);
                    output[x] = round_output(factor, samples[x], offset, 5);
                }
            } else if y % 2 == 0 {
                let (above, below) = (values(y), values(y + 2));
                for x in 0..columns {
                    let factor = around(above.0, x, 5, 6) + around(below.0, x, 5, 6);
                    let offset = around(above.1, x, 5, 6) + around(below.1, x, 5, 6);
                    output[x] = round_output(factor, samples[x], offset, 5);
                }
            } else {
                let middle = values(y + 1);
                for x in 0..columns {
                    let factor = around(middle.0, x, 5, 6);
                    let offset = around(middle.1, x, 5, 6);
                    output[x] = round_output(factor, samples[x], offset, 4);
                }
            }
        }
    }
}

/// How much of a sample to keep, for each amount of details.
const KEEP: [u16; 256] = {
    let mut table = [1; 256];
    let mut z = 1;
    while z < 255 {
        table[z] = ((z * 256 + z / 2) / (z + 1)) as u16;
        z += 1;
    }
    table[255] = 256;
    table
};

/// A weighted sum of a value and its neighbors in the same line.
#[inline(always)]
fn around<T: Copy + Into<u32>>(line: &[T], x: usize, outer: u32, center: u32) -> u32 {
    outer * (line[x].into() + line[x + 2].into()) + center * line[x + 1].into()
}

/// Puts together a smoothed sample. The sum of the weights is a power of two.
#[inline(always)]
fn round_output(factor: u32, sample: u16, offset: u32, weight_bits: u32) -> i32 {
    let shift = 8 + weight_bits - 4;
    (((i32::from(factor as u16 as i16) * i32::from(sample as i16)) as u32
        + offset
        + (1 << shift >> 1))
        >> shift) as i32
}

/// Adds up `2 * R + 1` values next to each other for each output.
#[inline(always)]
fn add_neighbors<const R: usize>(input: &[u32], output: &mut [u32]) {
    let count = output.len();
    let input = &input[..count + 2 * R];
    for (i, output) in output.iter_mut().enumerate() {
        *output = input[i..=i + 2 * R].iter().sum();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::predict::inter::to_i16;
    use crate::simd::with_all_vectors;

    const AREA: Area = Area { rows: 9, columns: 77, bit_depth: 8 };
    /// The distance between the rows of the output
    const WIDTH: usize = 80;

    fn buffers(bit_depth: u8) -> Buffers {
        let mut random = Random::new(1);
        let mut buffers = Buffers::default();
        for (i, sample) in buffers.input.iter_mut().enumerate() {
            // Noise with different strengths, and some samples at the limits
            let limit = [2, 30, 1 << bit_depth][i / 60 % 3];
            *sample = random.below(limit) as u16;
        }
        buffers
    }

    /// The formula of the specification for one sample.
    fn slow_wiener(input: &[u16], bit_depth: u8, factors: [[i8; 3]; 2], y: usize, x: usize) -> u16 {
        let [vertical, horizontal] = factors.map(|factors| {
            let [a, b, c] = factors.map(i32::from);
            [a, b, c, 128 - 2 * (a + b + c), c, b, a]
        });
        let shift = if bit_depth == 12 { 5 } else { 3 };
        let offset = 1 << (bit_depth + 6 - shift);
        let limit = (1 << (bit_depth + 8 - shift)) - 1;
        let sum = |factors: [i32; 7], value: &dyn Fn(usize) -> i32, shift: u8| {
            let products = (0..7).map(|i| factors[i] * value(i));
            (products.sum::<i32>() + (1 << shift >> 1)) >> shift
        };
        let row = |i: usize| {
            let sample = |k: usize| i32::from(input[(y + i) * STRIDE + x + k]);
            sum(horizontal, &sample, shift).clamp(-offset, limit - offset)
        };
        to_i16(sum(vertical, &row, 14 - shift)).clamp(0, (1 << bit_depth) - 1) as u16
    }

    #[inline(always)]
    fn check_wiener<S: Simd>(simd: S, bit_depth: u8) {
        let mut buffers = buffers(bit_depth);
        let area = Area { bit_depth, ..AREA };
        for factors in [[[3, -7, 15]; 2], [[-5, -23, -17], [10, 8, 46]], [[0, 8, 46], [0, -23, 5]]]
        {
            let mut output = vec![9999; WIDTH * AREA.rows];
            wiener_with_vectors(simd, &mut buffers, area, factors, &mut output, WIDTH);
            for (i, &sample) in output.iter().enumerate() {
                let (y, x) = (i / WIDTH, i % WIDTH);
                let expected = match x < AREA.columns {
                    true => slow_wiener(&buffers.input, bit_depth, factors, y, x),
                    false => 9999,
                };
                assert_eq!(sample, expected, "{factors:?} with {bit_depth} bits, {y} {x}");
            }
        }
    }

    #[test]
    fn wiener_matches_formula() {
        for bit_depth in [8, 10, 12] {
            with_all_vectors!(check_wiener(bit_depth));
        }
    }

    /// The units next to each other get the samples from before the filter, although all of them are
    /// in the same memory.
    #[test]
    fn units_do_not_affect_others() {
        let mut random = Random::new(2);
        let (width, height) = (150, 140);
        for (shift_y, size) in [(0, 64), (1, 32)] {
            let [rows, columns] = [height, width].map(|length| (length + size / 2) / size);
            let mut filters = Grid::new(0..rows, 0..columns, None);
            for filter in filters.data_mut() {
                *filter = match random.below(3) {
                    0 => None,
                    1 => Some(RestorationFilter::Wiener([[3, -7, 15]; 2])),
                    _ => Some(RestorationFilter::SelfGuided(random.below(16) as u8, [-32, 31])),
                };
            }
            let units = Units { filters, rows, size, width, height, shift_y, bit_depth: 10 };
            let mut picture = || {
                let samples: Vec<u16> =
                    (0..width * height).map(|_| random.below(1024) as u16).collect();
                Grid::from_data(0..height, 0..width, samples)
            };
            let (deblocked, samples) = (picture(), picture());

            let mut buffers = Buffers::default();
            let mut expected = samples.clone();
            for part in units.parts(0..height) {
                let Some(filter) = units.filters[part.unit] else { continue };
                units.load(&part, &deblocked, &samples, &mut buffers);
                let output = expected.tail_mut(part.rows.start, part.columns.start);
                buffers.filter(units.area(&part), filter, output, width);
            }
            // Most of these do not start with a stripe.
            for count in [height, 40] {
                for start in (0..height).step_by(count) {
                    let rows = start..(start + count).min(height);
                    let mut result = samples.clone();
                    units.restore(&deblocked, &mut result.view_mut(), rows.clone(), &mut buffers);
                    for row in 0..height {
                        let expected = if rows.contains(&row) { &expected } else { &samples };
                        assert_eq!(result.row(row, 0..width), expected.row(row, 0..width));
                    }
                }
            }
        }
    }
}
