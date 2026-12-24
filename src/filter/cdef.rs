//! The constrained directional enhancement filter (CDEF): removes noise around edges while
//! following their direction.

use crate::grid::Grid;
use crate::header::{CdefStrength, FrameHeader, SequenceHeader};
use crate::tile::Decoded;

/// How far the filter looks, in samples.
const REACH: usize = 2;
/// Stands for samples outside of the frame. It is so different from all others that it has no
/// influence on them.
const OUTSIDE: i16 = 0x4000;
/// The width of a block of 64x64 samples with those around it.
const STRIDE: usize = 64 + 2 * REACH;

type Area = [i16; STRIDE * STRIDE];

/// Filters a frame. There is no result if nothing changes.
pub(super) fn filter_directions(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    decoded: &Decoded,
    input: &[Grid<u16>],
) -> Option<Vec<Grid<u16>>> {
    let cdef = &header.cdef;
    let is_used = |strengths: &[CdefStrength]| {
        strengths.iter().any(|strength| *strength != CdefStrength::default())
    };
    if !is_used(&cdef.luma) && !is_used(&cdef.chroma) {
        return None;
    }
    let mut output = input.to_vec();
    let mut area = [0; STRIDE * STRIDE];
    let (rows, columns) = (header.size.mi_rows, header.size.mi_cols);
    for row in (0..rows).step_by(16) {
        for column in (0..columns).step_by(16) {
            let Ok(index) = usize::try_from(decoded.cdef[(row / 16, column / 16)]) else {
                continue;
            };
            let mut blocks = Vec::with_capacity(64);
            for r in (row..rows.min(row + 16)).step_by(2) {
                for c in (column..columns.min(column + 16)).step_by(2) {
                    let is_skipped = |r, c| decoded.blocks[(r, c)].skip;
                    if !(is_skipped(r, c)
                        && is_skipped(r + 1, c)
                        && is_skipped(r, c + 1)
                        && is_skipped(r + 1, c + 1))
                    {
                        blocks.push(Block::new(r, c));
                    }
                }
            }
            let bit_depth = sequence.info.bit_depth;
            if cdef.luma[index].primary > 0 || cdef.chroma[index].primary > 0 {
                for block in &mut blocks {
                    block.find_direction(&input[0], bit_depth);
                }
            }
            for (plane, (input, output)) in input.iter().zip(&mut output).enumerate() {
                let strength = if plane > 0 { cdef.chroma[index] } else { cdef.luma[index] };
                if strength == CdefStrength::default() || blocks.is_empty() {
                    continue;
                }
                let shifts = if plane > 0 { sequence.info.layout.shifts() } else { (0, 0) };
                let size = ((columns * 4) >> shifts.0, (rows * 4) >> shifts.1);
                let start = ((column * 4) >> shifts.0, (row * 4) >> shifts.1);
                copy_area(input, start, size, (64 >> shifts.0, 64 >> shifts.1), &mut area);
                let filter = Filter {
                    strength,
                    damping: cdef.damping - u8::from(plane > 0),
                    bit_depth,
                    is_luma: plane == 0,
                    shifts,
                };
                for block in &blocks {
                    let x = (block.column * 4) >> shifts.0;
                    let y = (block.row * 4) >> shifts.1;
                    let stride = output.stride();
                    let place = (y - start.1 + REACH) * STRIDE + (x - start.0 + REACH);
                    filter.apply(block, &area, place, output.from_mut(y, x), stride);
                }
            }
        }
    }
    Some(output)
}

/// Copies a block of up to 64x64 samples with those around it. The start and the sizes have the
/// horizontal value first.
fn copy_area(
    input: &Grid<u16>,
    (start_x, start_y): (usize, usize),
    (width, height): (usize, usize),
    (block_width, block_height): (usize, usize),
    area: &mut Area,
) {
    let first = start_x.saturating_sub(REACH);
    let last = (start_x + block_width + REACH).min(width);
    // How many samples are outside on the left
    let before = first + REACH - start_x;
    for (i, output) in area.chunks_exact_mut(STRIDE).take(block_height + 2 * REACH).enumerate() {
        output.fill(OUTSIDE);
        let y = start_y + i;
        if (REACH..height + REACH).contains(&y) {
            let input = input.row(y - REACH, first..last);
            for (output, &input) in output[before..].iter_mut().zip(input) {
                *output = input as i16;
            }
        }
    }
}

/// A block of 8x8 luma samples.
struct Block {
    /// The position in units of 4 luma samples.
    row: usize,
    column: usize,
    /// The direction of lines in the block, in steps of 22.5 degrees.
    direction: usize,
    /// How clear the direction is.
    variance: i32,
}

impl Block {
    fn new(row: usize, column: usize) -> Self {
        Block { row, column, direction: 0, variance: 0 }
    }

    /// Compares how similar the samples along lines in each direction are.
    fn find_direction(&mut self, luma: &Grid<u16>, bit_depth: u8) {
        // The sums of the samples on each line
        let mut lines = [[0i32; 15]; 8];
        for i in 0..8 {
            let row = luma.row(self.row * 4 + i, self.column * 4..self.column * 4 + 8);
            for (j, &sample) in row.iter().enumerate() {
                let x = i32::from(sample >> (bit_depth - 8)) - 128;
                lines[0][i + j] += x;
                lines[1][i + j / 2] += x;
                lines[2][i] += x;
                lines[3][3 + i - j / 2] += x;
                lines[4][7 + i - j] += x;
                lines[5][3 - i / 2 + j] += x;
                lines[6][j] += x;
                lines[7][i / 2 + j] += x;
            }
        }
        /// 840 divided by the number of samples on a line
        const FACTORS: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];
        let square = |x: i32| x * x;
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
struct Filter {
    strength: CdefStrength,
    damping: u8,
    bit_depth: u8,
    is_luma: bool,
    shifts: (usize, usize),
}

impl Filter {
    fn apply(&self, block: &Block, area: &Area, place: usize, output: &mut [u16], stride: usize) {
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
        let height = 8 >> self.shifts.1;
        if self.shifts.0 == 0 {
            kernel.filter::<8>(area, place, output, stride, height);
        } else {
            kernel.filter::<4>(area, place, output, stride, height);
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
        if difference < 0 {
            -limited
        } else {
            limited
        }
    }
}

struct Kernel {
    primary: Constraint,
    secondary: Constraint,
    primary_taps: [i16; 2],
    direction: usize,
}

impl Kernel {
    /// Filters a block that is `W` samples wide.
    fn filter<const W: usize>(
        &self,
        area: &Area,
        place: usize,
        output: &mut [u16],
        stride: usize,
        height: usize,
    ) {
        for (y, output) in output.chunks_mut(stride).take(height).enumerate() {
            let place = place + y * STRIDE;
            let row = |place: usize| -> &[i16; W] { area[place..place + W].try_into().unwrap() };
            let samples = row(place);
            let (mut sum, mut min, mut max) = ([0i16; W], *samples, *samples);
            let mut add = |distance: isize, constraint: Constraint, tap: i16| {
                for place in
                    [place.wrapping_add_signed(distance), place.wrapping_add_signed(-distance)]
                {
                    let others = row(place);
                    for i in 0..W {
                        let other = others[i];
                        sum[i] += tap * constraint.apply(other - samples[i]);
                        min[i] = min[i].min(other);
                        max[i] = max[i].max(if other == OUTSIDE { samples[i] } else { other });
                    }
                }
            };
            for k in 0..2 {
                // Without a strength, the samples still widen the range of the result.
                add(OFFSETS[self.direction][k], self.primary, self.primary_taps[k]);
                add(OFFSETS[(self.direction + 2) & 7][k], self.secondary, 2 - k as i16);
                add(OFFSETS[(self.direction + 6) & 7][k], self.secondary, 2 - k as i16);
            }
            let output: &mut [u16; W] = (&mut output[..W]).try_into().unwrap();
            for i in 0..W {
                let change = (8 + sum[i] - i16::from(sum[i] < 0)) >> 4;
                output[i] = (samples[i] + change).clamp(min[i], max[i]) as u16;
            }
        }
    }
}

/// Distances to the two next samples in each direction.
const OFFSETS: [[isize; 2]; 8] = {
    const S: isize = STRIDE as isize;
    [
        [1 - S, 2 - 2 * S],
        [1, 2 - S],
        [1, 2],
        [1, 2 + S],
        [1 + S, 2 + 2 * S],
        [S, 1 + 2 * S],
        [S, 2 * S],
        [S, 2 * S - 1],
    ]
};
