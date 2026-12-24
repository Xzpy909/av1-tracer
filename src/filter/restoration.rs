//! Loop restoration: brings a frame closer to the original, with filters that the encoder has
//! chosen for each part.

use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader};
use crate::tile::{RestorationFilter, RestorationUnit};

/// The filters use samples up to this far away.
const REACH: usize = 3;
/// The frame is filtered in stripes of this many luma rows. The first one is 8 rows shorter.
const STRIPE: usize = 64;
const STRIPE_OFFSET: usize = 8;
/// The last unit in a row can be half a unit wider than others.
const MAX_WIDTH: usize = 384;
/// The width of the samples of a unit together with those around it.
const STRIDE: usize = MAX_WIDTH + 2 * REACH;

/// Filters all units. The samples around a stripe are taken from `deblocked`, a version of the
/// frame before the directional filter.
pub(super) fn restore(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    units: &[RestorationUnit],
    deblocked: &[Grid<u16>],
    input: &[Grid<u16>],
) -> Vec<Grid<u16>> {
    let mut output = input.to_vec();
    let mut buffers = Buffers::default();
    let bit_depth = sequence.info.bit_depth;
    for unit in units {
        let (deblocked, input) = (&deblocked[unit.plane], &input[unit.plane]);
        let output = &mut output[unit.plane];
        let shifts = if unit.plane > 0 { sequence.info.layout.shifts() } else { (0, 0) };
        let (width, height) = header.size.plane_size(shifts.0, shifts.1);
        let size = 1usize << header.restoration[unit.plane].unit_size_log2;
        // The last unit gets the rest of the plane.
        let end = |index: usize, length: usize| match (index + 1) * size + size / 2 > length {
            true => length,
            false => (index + 1) * size,
        };
        let columns = unit.column * size..end(unit.column, width);
        let offset = STRIPE_OFFSET >> shifts.1;
        let first = (unit.row * size).saturating_sub(offset);
        let last = match end(unit.row, height) {
            end if end == height => height,
            end => end - offset,
        };
        let mut y = first;
        while y < last {
            let stripe = (y + offset) / (STRIPE >> shifts.1) * (STRIPE >> shifts.1);
            let rows = stripe.saturating_sub(offset)..stripe + (STRIPE >> shifts.1) - offset;
            let next = rows.end.min(last);
            for (i, line) in (0..next - y + 2 * REACH).zip(buffers.input.chunks_exact_mut(STRIDE)) {
                // The rows are those of the stripe, two on each side, and copies of the outer ones.
                let row = (y + i).max(rows.start + 1).min(rows.end + 1 + REACH);
                let row = (row.max(REACH) - REACH).min(height - 1);
                let source = if rows.contains(&row) { input } else { deblocked };
                copy_row(source, row, columns.clone(), width, line);
            }
            let area = Area { rows: next - y, columns: columns.len(), bit_depth };
            let stride = output.stride();
            let samples = output.from_mut(y, columns.start);
            match unit.filter {
                RestorationFilter::Wiener(factors) => {
                    wiener(&mut buffers, area, factors, samples, stride);
                }
                RestorationFilter::SelfGuided(set, weights) => {
                    self_guided(&mut buffers, area, set, weights, samples, stride);
                }
            }
            y = next;
        }
    }
    output
}

/// Copies part of a row with `REACH` samples more on each side. The outermost samples of the
/// plane are repeated.
fn copy_row(
    source: &Grid<u16>,
    row: usize,
    columns: std::ops::Range<usize>,
    width: usize,
    output: &mut [u16],
) {
    let row = source.row(row, 0..width);
    let start = columns.start.saturating_sub(REACH);
    let end = (columns.end + REACH).min(width);
    let before = REACH - (columns.start - start);
    let output = &mut output[..columns.len() + 2 * REACH];
    output[..before].fill(row[0]);
    output[before..before + end - start].copy_from_slice(&row[start..end]);
    output[before + end - start..].fill(row[width - 1]);
}

struct Buffers {
    /// The samples of a stripe with those around it.
    input: Vec<u16>,
    filtered: Vec<i16>,
    boxes: [BoxFilter; 2],
}

impl Default for Buffers {
    fn default() -> Self {
        let size = STRIDE * (STRIPE + 2 * REACH);
        Buffers {
            input: vec![0; size],
            filtered: vec![0; size],
            boxes: [BoxFilter::new(size), BoxFilter::new(size)],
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

/// The Wiener filter: a horizontal and a vertical filter that make the average error small.
fn wiener(
    buffers: &mut Buffers,
    Area { rows, columns, bit_depth }: Area,
    factors: [[i8; 3]; 2],
    output: &mut [u16],
    stride: usize,
) {
    let [vertical, horizontal] = factors.map(|factors| {
        let [a, b, c] = factors.map(i32::from);
        [a, b, c, 128 - 2 * (a + b + c), c, b, a]
    });
    let first_shift = if bit_depth == 12 { 5 } else { 3 };
    let last_shift = 14 - first_shift;
    let offset = 1 << (bit_depth + 7 - first_shift - 1);
    let limit = (1 << (bit_depth + 8 - first_shift)) - 1;
    let lines = buffers.input.chunks_exact(STRIDE).zip(buffers.filtered.chunks_exact_mut(STRIDE));
    for (input, filtered) in lines.take(rows + 2 * REACH) {
        let parts = [0, 1, 2, 3, 4, 5, 6].map(|i| &input[i..i + columns]);
        for (x, filtered) in filtered[..columns].iter_mut().enumerate() {
            let mut sum = 1 << first_shift >> 1;
            for (part, factor) in parts.iter().zip(&horizontal) {
                sum += i32::from(part[x]) * factor;
            }
            *filtered = (sum >> first_shift).clamp(-offset, limit - offset) as i16;
        }
    }
    let max = (1 << bit_depth) - 1;
    for (y, output) in output.chunks_mut(stride).take(rows).enumerate() {
        let parts = [0, 1, 2, 3, 4, 5, 6]
            .map(|i| &buffers.filtered[(y + i) * STRIDE..(y + i) * STRIDE + columns]);
        for (x, output) in output[..columns].iter_mut().enumerate() {
            let mut sum = 1 << last_shift >> 1;
            for (part, factor) in parts.iter().zip(&vertical) {
                sum += i32::from(part[x]) * factor;
            }
            *output = (sum >> last_shift).clamp(0, max) as u16;
        }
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

/// The self-guided filter: mixes two smoothed versions with the samples.
fn self_guided(
    buffers: &mut Buffers,
    area: Area,
    set: u8,
    weights: [i8; 2],
    output: &mut [u16],
    stride: usize,
) {
    let [first, second] = STRENGTHS[usize::from(set)];
    let [boxes_first, boxes_second] = &mut buffers.boxes;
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
            *output = ((sum + (1 << 10)) >> 11).clamp(0, max) as u16;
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
    factors: Vec<u32>,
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
                let keep = match z {
                    0 => 1,
                    255 => 256,
                    z => (z * 256 + z / 2) / (z + 1),
                };
                *factor = keep;
                *offset = ((256 - keep) * sum * one_over_count + (1 << 11)) >> 12;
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
                    let sum = |a: &[u32], b: &[u32], c: &[u32]| {
                        let straight = a[x + 1] + b[x] + b[x + 1] + b[x + 2] + c[x + 1];
                        let diagonal = a[x] + a[x + 2] + c[x] + c[x + 2];
                        4 * straight + 3 * diagonal
                    };
                    let factor = sum(above.0, middle.0, below.0);
                    let offset = sum(above.1, middle.1, below.1);
                    output[x] = round_output(factor, samples[x], offset, 5);
                }
            } else if y % 2 == 0 {
                let (above, below) = (values(y), values(y + 2));
                for x in 0..columns {
                    let sum = |a: &[u32], b: &[u32]| {
                        6 * (a[x + 1] + b[x + 1]) + 5 * (a[x] + a[x + 2] + b[x] + b[x + 2])
                    };
                    let factor = sum(above.0, below.0);
                    let offset = sum(above.1, below.1);
                    output[x] = round_output(factor, samples[x], offset, 5);
                }
            } else {
                let middle = values(y + 1);
                for x in 0..columns {
                    let sum = |a: &[u32]| 6 * a[x + 1] + 5 * (a[x] + a[x + 2]);
                    output[x] = round_output(sum(middle.0), samples[x], sum(middle.1), 4);
                }
            }
        }
    }
}

/// Puts together a smoothed sample. The sum of the weights is a power of two.
#[inline(always)]
fn round_output(factor: u32, sample: u16, offset: u32, weight_bits: u32) -> i32 {
    let shift = 8 + weight_bits - 4;
    ((factor * u32::from(sample) + offset + (1 << shift >> 1)) >> shift) as i32
}

/// Adds up `2 * R + 1` values next to each other for each output.
fn add_neighbors<const R: usize>(input: &[u32], output: &mut [u32]) {
    let count = output.len();
    let input = &input[..count + 2 * R];
    for (i, output) in output.iter_mut().enumerate() {
        *output = input[i..=i + 2 * R].iter().sum();
    }
}
