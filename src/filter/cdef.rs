//! The constrained directional enhancement filter (CDEF): removes noise around edges while
//! following their direction.

use super::CodedFrame;
use crate::grid::Grid;
use crate::header::{CdefStrength, FrameHeader, FrameSize};
use std::ops::Range;

/// How far the filter looks, in samples.
const REACH: usize = 2;
/// Stands for samples outside of the frame. It is so different from all others that it has no
/// influence on them.
const OUTSIDE: i16 = 0x4000;

/// Whether a frame uses the filter at all.
pub(super) fn is_used(header: &FrameHeader) -> bool {
    let cdef = &header.cdef;
    cdef.luma.iter().chain(&cdef.chroma).any(|strength| *strength != CdefStrength::default())
}

/// Filters some rows of luma samples, and the same part of the other planes. `outputs` has a copy
/// of the samples. The input has space around the frame, which this fills.
pub(crate) fn filter_directions(
    frame: &CodedFrame,
    rows: Range<usize>,
    inputs: &mut [Grid<u16>],
    outputs: &mut [Grid<u16>],
) {
    let cdef = &frame.header.cdef;
    mark_outside(frame, rows.clone(), inputs);
    let mut blocks = Vec::with_capacity(16);
    for row in (rows.start / 4..rows.end / 4).step_by(2) {
        for column in (0..frame.header.size.mi_cols).step_by(16) {
            let Ok(index) = usize::try_from(frame.cdef[(row / 16, column / 16)]) else {
                continue;
            };
            blocks.clear();
            add_blocks(frame, row, column, &mut blocks);
            if cdef.luma[index].primary > 0 || cdef.chroma[index].primary > 0 {
                for block in &mut blocks {
                    block.find_direction(&inputs[0], frame.sequence.info.bit_depth);
                }
            }
            for (plane, (input, output)) in inputs.iter().zip(outputs.iter_mut()).enumerate() {
                let strength = if plane > 0 { cdef.chroma[index] } else { cdef.luma[index] };
                if strength == CdefStrength::default() {
                    continue;
                }
                let filter = Filter::new(frame, plane, strength);
                for block in &blocks {
                    let (y, x) = block.place(frame.shifts(plane));
                    let stride = output.stride();
                    filter.apply(block, input, output.tail_mut(y, x), stride);
                }
            }
        }
    }
}

/// Collects the blocks of 8x8 luma samples in a row that the filter does not leave out. The
/// position is in units of 4 luma samples. The row ends with an area of 64x64 samples.
pub(crate) fn add_blocks(frame: &CodedFrame, row: usize, column: usize, blocks: &mut Vec<Block>) {
    for column in (column..frame.header.size.mi_cols.min(column + 16)).step_by(2) {
        let is_skipped = |row| frame.blocks.row(row, column..column + 2).iter().all(|b| b.skip);
        if !(is_skipped(row) && is_skipped(row + 1)) {
            blocks.push(Block { row, column, direction: 0, variance: 0 });
        }
    }
}

/// Marks the samples around the frame, as far as they are close to some rows of luma samples.
pub(crate) fn mark_outside(frame: &CodedFrame, rows: Range<usize>, planes: &mut [Grid<u16>]) {
    for (plane, samples) in planes.iter_mut().enumerate() {
        mark_outside_plane(samples, rows.clone(), &frame.header.size, frame.shifts(plane));
    }
}

fn mark_outside_plane(
    samples: &mut Grid<u16>,
    rows: Range<usize>,
    size: &FrameSize,
    (shift_x, shift_y): (usize, usize),
) {
    let width = (size.mi_cols * 4) >> shift_x;
    let height = (size.mi_rows * 4) >> shift_y;
    let rows = rows.start >> shift_y..rows.end >> shift_y;
    let stride = samples.stride();
    for i in 0..rows.len() + 2 * REACH {
        let start = samples.index(rows.start.wrapping_sub(REACH).wrapping_add(i), 0);
        let row = &mut samples.data_mut()[start - REACH..][..width + 2 * REACH];
        debug_assert!(row.len() <= stride);
        if (rows.start + i).wrapping_sub(REACH) < height {
            row[..REACH].fill(OUTSIDE as u16);
            row[REACH + width..].fill(OUTSIDE as u16);
        } else {
            row.fill(OUTSIDE as u16);
        }
    }
}

/// A block of 8x8 luma samples.
pub(crate) struct Block {
    /// The position in units of 4 luma samples.
    row: usize,
    column: usize,
    /// The direction of lines in the block, in steps of 22.5 degrees.
    direction: usize,
    /// How clear the direction is.
    variance: i32,
}

impl Block {
    /// The position in a plane, in samples.
    pub fn place(&self, (shift_x, shift_y): (usize, usize)) -> (usize, usize) {
        ((self.row * 4) >> shift_y, (self.column * 4) >> shift_x)
    }

    /// Compares how similar the samples along lines in each direction are.
    pub fn find_direction(&mut self, luma: &Grid<u16>, bit_depth: u8) {
        // The sums of the samples on each line
        let mut lines = [[0i16; 15]; 8];
        let mut add = |direction: usize, first: usize, values: &[i16]| {
            for (sum, value) in lines[direction][first..].iter_mut().zip(values) {
                *sum += value;
            }
        };
        for i in 0..8 {
            let row = luma.row(self.row * 4 + i, self.column * 4..self.column * 4 + 8);
            let row: [i16; 8] = std::array::from_fn(|j| (row[j] >> (bit_depth - 8)) as i16 - 128);
            let reversed: [i16; 8] = std::array::from_fn(|j| row[7 - j]);
            let pairs: [i16; 4] = std::array::from_fn(|j| row[2 * j] + row[2 * j + 1]);
            let reversed_pairs: [i16; 4] = std::array::from_fn(|j| pairs[3 - j]);
            add(0, i, &row);
            add(1, i, &pairs);
            add(2, i, &[pairs.iter().sum()]);
            add(3, i, &reversed_pairs);
            add(4, i, &reversed);
            add(5, 3 - i / 2, &row);
            add(6, 0, &row);
            add(7, i / 2, &row);
        }
        /// 840 divided by the number of samples on a line
        const FACTORS: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];
        let square = |x: i16| i32::from(x) * i32::from(x);
        let mut costs = [0; 8];
        for direction in [2, 6] {
            costs[direction] = lines[direction][..8].iter().map(|&x| square(x)).sum::<i32>() * 105;
        }
        for direction in [0, 4] {
            let line = &lines[direction];
            costs[direction] = square(line[7]) * 105;
            for i in 0..7 {
                costs[direction] += (square(line[i]) + square(line[14 - i])) * FACTORS[i + 1];
            }
        }
        for direction in [1, 3, 5, 7] {
            let line = &lines[direction];
            costs[direction] = line[3..8].iter().map(|&x| square(x)).sum::<i32>() * 105;
            for j in 0..3 {
                costs[direction] += (square(line[j]) + square(line[10 - j])) * FACTORS[2 * j + 2];
            }
        }
        let mut best = 0;
        for (direction, &cost) in costs.iter().enumerate() {
            if cost > best {
                best = cost;
                self.direction = direction;
            }
        }
        self.variance = (best - costs[(self.direction + 4) & 7]) >> 10;
    }
}

/// The filter for the blocks of a 64x64 area in one plane.
pub(crate) struct Filter {
    strength: CdefStrength,
    damping: u8,
    bit_depth: u8,
    is_luma: bool,
    shifts: (usize, usize),
}

impl Filter {
    pub fn new(frame: &CodedFrame, plane: usize, strength: CdefStrength) -> Self {
        Filter {
            strength,
            damping: frame.header.cdef.damping - u8::from(plane > 0),
            bit_depth: frame.sequence.info.bit_depth,
            is_luma: plane == 0,
            shifts: frame.shifts(plane),
        }
    }

    /// Filters a block. The output is a copy of its samples.
    pub fn apply(&self, block: &Block, input: &Grid<u16>, output: &mut [u16], stride: usize) {
        let shift = self.bit_depth - 8;
        let mut primary = i32::from(self.strength.primary) << shift;
        let secondary = i32::from(self.strength.secondary) << shift;
        let mut direction = if primary > 0 { block.direction } else { 0 };
        if self.is_luma {
            // Weaker where there is no clear direction
            let clarity = (block.variance >> 6).checked_ilog2().map_or(0, |log2| log2.min(12));
            let is_flat = block.variance == 0;
            primary = if is_flat { 0 } else { (primary * (4 + clarity as i32) + 8) >> 4 };
        } else if primary > 0 {
            direction = match self.shifts {
                (1, 0) => [7, 0, 2, 4, 5, 6, 6, 6][direction],
                (0, 1) => [1, 2, 2, 2, 3, 4, 6, 0][direction],
                _ => direction,
            };
        }
        if primary == 0 && secondary == 0 {
            return;
        }
        let taps = if primary >> shift & 1 == 0 { [4, 2] } else { [3, 3] };
        let damping = u32::from(self.damping + shift);
        let kernel = Kernel {
            primary: Constraint::new(primary, damping),
            secondary: Constraint::new(secondary, damping),
            primary_taps: taps,
            direction,
        };
        let (y, x) = block.place(self.shifts);
        let place = input.index(y, x);
        let height = 8 >> self.shifts.1;
        if self.shifts.0 == 0 {
            kernel.filter::<8>(input, place, output, stride, height);
        } else {
            kernel.filter::<4>(input, place, output, stride, height);
        }
    }
}

/// Limits the influence of samples that are very different.
#[derive(Clone, Copy)]
struct Constraint {
    threshold: i16,
    shift: u32,
}

impl Constraint {
    fn new(threshold: i32, damping: u32) -> Self {
        let log2 = threshold.checked_ilog2().unwrap_or(0);
        Constraint { threshold: threshold as i16, shift: damping.saturating_sub(log2) }
    }

    #[inline(always)]
    fn apply(self, difference: i16) -> i16 {
        let size = difference.abs();
        let limited = (self.threshold - (size >> self.shift)).max(0).min(size);
        let sign = difference >> 15;
        (limited ^ sign) - sign
    }
}

struct Kernel {
    primary: Constraint,
    secondary: Constraint,
    primary_taps: [i16; 2],
    direction: usize,
}

impl Kernel {
    /// Filters a block that is `W` samples wide, 8 samples at a time.
    fn filter<const W: usize>(
        &self,
        input: &Grid<u16>,
        place: usize,
        output: &mut [u16],
        stride: usize,
        height: usize,
    ) {
        // If only one of the two is used, the result always stays between the samples that have
        // an influence, so the others are not needed.
        match (self.primary.threshold > 0, self.secondary.threshold > 0) {
            (true, true) => self.filter_with::<W, true, true>(input, place, output, stride, height),
            (true, false) => {
                self.filter_with::<W, true, false>(input, place, output, stride, height)
            }
            _ => self.filter_with::<W, false, true>(input, place, output, stride, height),
        }
    }

    #[inline(never)]
    fn filter_with<const W: usize, const PRIMARY: bool, const SECONDARY: bool>(
        &self,
        input: &Grid<u16>,
        place: usize,
        output: &mut [u16],
        stride: usize,
        height: usize,
    ) {
        let distances =
            |direction: usize| OFFSETS[direction & 7].map(|(y, x)| y * input.stride() as isize + x);
        let along = distances(self.direction);
        let across = [distances(self.direction + 2), distances(self.direction + 6)];
        let (input, input_stride) = (input.data(), input.stride());
        let rows = 8 / W;
        for (y, output) in output.chunks_mut(stride * rows).take(height / rows).enumerate() {
            let place = place + y * rows * input_stride;
            // One or two rows
            let load = |place: usize| -> [i16; 8] {
                let mut samples = [0; 8];
                for (row, samples) in samples.chunks_exact_mut(W).enumerate() {
                    let input: &[u16; W] =
                        input[place + row * input_stride..][..W].try_into().unwrap();
                    for (sample, &input) in samples.iter_mut().zip(input) {
                        *sample = input as i16;
                    }
                }
                samples
            };
            let samples = load(place);
            let mut sum = Sum { samples, sum: [0; 8], min: samples, max: samples };
            for k in 0..2 {
                let mut add = |distance: isize, constraint: Constraint, tap: i16| {
                    sum.add(load(place.wrapping_add_signed(distance)), constraint, tap);
                    sum.add(load(place.wrapping_add_signed(-distance)), constraint, tap);
                };
                if PRIMARY {
                    add(along[k], self.primary, self.primary_taps[k]);
                }
                if SECONDARY {
                    add(across[0][k], self.secondary, 2 - k as i16);
                    add(across[1][k], self.secondary, 2 - k as i16);
                }
            }
            let result = sum.finish();
            for (output, result) in output.chunks_mut(stride).zip(result.chunks_exact(W)) {
                output[..W].copy_from_slice(result);
            }
        }
    }
}

/// The influence of other samples on 8 samples.
struct Sum {
    samples: [i16; 8],
    sum: [i16; 8],
    /// The range of all samples so far.
    min: [i16; 8],
    max: [i16; 8],
}

impl Sum {
    #[inline(always)]
    fn add(&mut self, others: [i16; 8], constraint: Constraint, tap: i16) {
        for i in 0..8 {
            let (sample, other) = (self.samples[i], others[i]);
            self.sum[i] += tap * constraint.apply(other - sample);
            self.min[i] = self.min[i].min(other);
            self.max[i] = self.max[i].max(if other == OUTSIDE { sample } else { other });
        }
    }

    #[inline(always)]
    fn finish(&self) -> [u16; 8] {
        std::array::from_fn(|i| {
            let change = (8 + self.sum[i] + (self.sum[i] >> 15)) >> 4;
            (self.samples[i] + change).max(self.min[i]).min(self.max[i]) as u16
        })
    }
}

/// The rows and columns to the two next samples in each direction.
const OFFSETS: [[(isize, isize); 2]; 8] = [
    [(-1, 1), (-2, 2)],
    [(0, 1), (-1, 2)],
    [(0, 1), (0, 2)],
    [(0, 1), (1, 2)],
    [(1, 1), (2, 2)],
    [(1, 0), (2, 1)],
    [(1, 0), (2, 0)],
    [(1, 0), (2, -1)],
];
