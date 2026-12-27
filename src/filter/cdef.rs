//! The constrained directional enhancement filter (CDEF): removes noise around edges while
//! following their direction.

use super::CodedFrame;
use crate::grid::Grid;
use crate::header::{CdefStrength, FrameHeader, FrameSize};
use crate::simd::{dispatch, Rows, RowsMut, Shorts, Simd};
use std::ops::{DerefMut, Range};

/// How far the filter looks, in samples.
pub(crate) const REACH: usize = 2;
/// Stands for samples outside of the frame. It is so different from all others that it has no
/// influence on them. With a sign it is below all of them, and without one it is above.
const OUTSIDE: u16 = 0x8000;

/// Whether a frame uses the filter at all.
pub(super) fn is_used(header: &FrameHeader) -> bool {
    let cdef = &header.cdef;
    cdef.luma.iter().chain(&cdef.chroma).any(|strength| *strength != CdefStrength::default())
}

/// Filters some rows of luma samples, and the same part of the other planes. `outputs` has a copy
/// of the samples. The input has space around the frame, which `mark_outside` must have filled.
pub(crate) fn filter_directions<D: DerefMut<Target = [u16]>>(
    frame: &CodedFrame,
    rows: Range<usize>,
    inputs: &[Grid<u16>],
    outputs: &mut [Grid<u16, D>],
) {
    let cdef = &frame.header.cdef;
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
            row[..REACH].fill(OUTSIDE);
            row[REACH + width..].fill(OUTSIDE);
        } else {
            row.fill(OUTSIDE);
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

/// One more than the largest value of `Block::clarity`.
pub(crate) const CLARITIES: usize = 14;

impl Block {
    /// How clear the direction is, in a few steps. This is 0 if there is none.
    pub fn clarity(&self) -> usize {
        match self.variance {
            0 => 0,
            variance => {
                let log2 = (variance >> 6).checked_ilog2().unwrap_or(0) as usize;
                (1 + log2).min(CLARITIES - 1)
            }
        }
    }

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
        let kernel = self.kernel(block);
        if kernel.primary.threshold == 0 && kernel.secondary.threshold == 0 {
            return;
        }
        let (y, x) = block.place(self.shifts);
        let place = input.index(y, x);
        let input = (input.data(), input.stride());
        let height = 8 >> self.shifts.1;
        if self.shifts.0 == 0 {
            filter_block(
                kernel,
                input,
                place,
                RowsMut::<_, 8>::new((output, stride), height),
                height,
            );
        } else {
            filter_block(
                kernel,
                input,
                place,
                RowsMut::<_, 4>::new((output, stride), height),
                height,
            );
        }
    }

    /// Finds out how to filter a block.
    fn kernel(&self, block: &Block) -> Kernel {
        Kernel { direction: self.direction(block), ..self.kernel_for(block.clarity()) }
    }

    /// The direction of the lines in a block, in this plane. This is 0 if the filter has no strength
    /// along the lines.
    pub fn direction(&self, block: &Block) -> usize {
        match self.shifts {
            _ if self.strength.primary == 0 => 0,
            (1, 0) => [7, 0, 2, 4, 5, 6, 6, 6][block.direction],
            (0, 1) => [1, 2, 2, 2, 3, 4, 6, 0][block.direction],
            _ => block.direction,
        }
    }

    /// How to filter all blocks with the same clarity, without their direction.
    pub fn kernel_for(&self, clarity: usize) -> Kernel {
        let shift = self.bit_depth - 8;
        let mut primary = i32::from(self.strength.primary) << shift;
        let secondary = i32::from(self.strength.secondary) << shift;
        if self.is_luma {
            // Weaker where there is no clear direction
            primary = if clarity == 0 { 0 } else { (primary * (3 + clarity as i32) + 8) >> 4 };
        }
        Kernel::new([primary, secondary], self.damping, self.bit_depth, 0)
    }
}

/// Limits the influence of samples that are very different.
#[derive(Clone, Copy)]
pub(crate) struct Constraint {
    threshold: i16,
    shift: u32,
}

impl Constraint {
    fn new(threshold: i32, damping: u32) -> Self {
        let log2 = threshold.checked_ilog2().unwrap_or(0);
        Constraint { threshold: threshold as i16, shift: damping.saturating_sub(log2) }
    }

    /// The influence of samples with these differences. `sizes` has their absolute values.
    #[inline(always)]
    pub fn apply<S: Simd>(self, simd: S, difference: S::Shorts, size: S::Shorts) -> S::Shorts {
        let limit = simd.shorts(self.threshold).reduce(size.shift_right_unsigned(self.shift));
        limit.min_unsigned(size).negate_with(difference)
    }
}

/// How to filter a block.
#[derive(Clone, Copy)]
pub(crate) struct Kernel {
    /// For samples along the lines in the block.
    pub primary: Constraint,
    /// The factors for the closest samples along the lines, and for the next ones.
    pub primary_taps: [i16; 2],
    /// For samples in the two directions between the lines and those across them.
    pub secondary: Constraint,
    pub direction: usize,
}

impl Kernel {
    /// The first strength is for samples along the lines, and the second one for all others.
    pub fn new(strengths: [i32; 2], damping: u8, bit_depth: u8, direction: usize) -> Self {
        let shift = bit_depth - 8;
        let [primary, secondary] =
            strengths.map(|strength| Constraint::new(strength, u32::from(damping + shift)));
        let primary_taps = if strengths[0] >> shift & 1 == 0 { [4, 2] } else { [3, 3] };
        Kernel { primary, primary_taps, secondary, direction }
    }
}

/// An array, and the distance between its rows.
type Samples<'a> = (&'a [u16], usize);

dispatch! {
    /// Filters a block.
    fn filter_block[const W: usize](
        kernel: Kernel,
        input: Samples,
        place: usize,
        output: RowsMut<u16, W>,
        height: usize,
    ) = block_of_any_kind;
}

#[inline(always)]
fn block_of_any_kind<S: Simd, const W: usize>(
    simd: S,
    kernel: Kernel,
    input: Samples,
    place: usize,
    output: RowsMut<u16, W>,
    height: usize,
) {
    // If only one of the two is used, the result always stays between the samples that have an
    // influence, so the others are not needed.
    let is_used = (kernel.primary.threshold > 0, kernel.secondary.threshold > 0);
    macro_rules! filter {
        ($simd:expr) => {
            match is_used {
                (true, true) => {
                    filter::<_, W, true, true>($simd, kernel, input, place, output, height)
                }
                (true, false) => {
                    filter::<_, W, true, false>($simd, kernel, input, place, output, height)
                }
                _ => filter::<_, W, false, true>($simd, kernel, input, place, output, height),
            }
        };
    }
    // The smallest blocks have 16 samples.
    if W == 4 {
        filter!(simd.eight());
    } else {
        filter!(simd);
    }
}

#[inline(always)]
fn filter<S: Simd, const W: usize, const PRIMARY: bool, const SECONDARY: bool>(
    simd: S,
    kernel: Kernel,
    input: Samples,
    place: usize,
    mut output: RowsMut<u16, W>,
    height: usize,
) {
    let samples = Rows::<_, W>::new((&input.0[place..], input.1), height);
    let along = neighbors::<W>(input, place, height, kernel.direction);
    let across = [2, 6].map(|turn| neighbors::<W>(input, place, height, kernel.direction + turn));
    for y in (0..height).step_by(2 * S::LANES / W) {
        let samples = simd.load_rows(samples, y);
        let mut sum = simd.shorts(0);
        // The range of all samples that have an influence
        let (mut min, mut max) = (samples, samples);
        if PRIMARY {
            let mut sums = [simd.shorts(0); 2];
            for (i, rows) in along.iter().enumerate() {
                let others = simd.load_rows(*rows, y);
                (min, max) = (min.min_unsigned(others), max.max(others));
                let difference = others - samples;
                let influence = kernel.primary.apply(simd, difference, difference.abs());
                sums[i / 2] = sums[i / 2] + influence;
            }
            sum = add_primary(simd, sums, kernel.primary_taps);
        }
        if SECONDARY {
            let mut sums = [simd.shorts(0); 2];
            for (i, rows) in across.as_flattened().iter().enumerate() {
                let others = simd.load_rows(*rows, y);
                (min, max) = (min.min_unsigned(others), max.max(others));
                let difference = others - samples;
                let influence = kernel.secondary.apply(simd, difference, difference.abs());
                sums[i % 4 / 2] = sums[i % 4 / 2] + influence;
            }
            sum = sum + add_secondary(sums);
        }
        let mut result = change(simd, samples, sum);
        if PRIMARY && SECONDARY {
            result = result.max(min).min(max);
        }
        result.store_rows(&mut output, y);
    }
}

/// Finds the samples around each sample of a block in one direction: the closest ones on both
/// sides, and the next ones.
#[inline(always)]
pub(crate) fn neighbors<const W: usize>(
    (input, stride): Samples<'_>,
    place: usize,
    height: usize,
    direction: usize,
) -> [Rows<'_, u16, W>; 4] {
    let rows = |(y, x): (isize, isize)| {
        let place = place.wrapping_add_signed(y * stride as isize + x);
        Rows::new((&input[place..], stride), height)
    };
    let [near, far] = OFFSETS[direction % 8];
    [rows(near), rows((-near.0, -near.1)), rows(far), rows((-far.0, -far.1))]
}

/// Adds up the influence of the closest samples along the lines, and of the next ones.
#[inline(always)]
pub(crate) fn add_primary<S: Simd>(simd: S, sums: [S::Shorts; 2], taps: [i16; 2]) -> S::Shorts {
    sums[0].multiply(simd.shorts(taps[0])) + sums[1].multiply(simd.shorts(taps[1]))
}

/// The same for the other directions, where the closest samples count twice.
#[inline(always)]
pub(crate) fn add_secondary<V: Shorts>(sums: [V; 2]) -> V {
    sums[0] + sums[0] + sums[1]
}

/// Changes samples by the sum of all influences, which is 16 times as large.
#[inline(always)]
pub(crate) fn change<S: Simd>(simd: S, samples: S::Shorts, sum: S::Shorts) -> S::Shorts {
    samples + (simd.shorts(8) + sum + sum.shift_right(15)).shift_right(4)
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;

    /// The distance between rows of the test pictures.
    pub(crate) const STRIDE: usize = 16;
    /// Where blocks start in them.
    pub(crate) const PLACE: usize = 3 * STRIDE + 3;

    /// Samples in and around a block, some of them outside of the frame.
    pub(crate) fn surroundings(bit_depth: u8, random: &mut Random) -> Vec<u16> {
        let max = (1 << bit_depth) - 1;
        // Differences of all sizes are likely.
        let (start, range) = (random.below(max), [4, 40, max][random.below(3)]);
        let mut sample = || (start + random.below(range + 1)).min(max) as u16;
        let mut samples: Vec<u16> = (0..14 * STRIDE).map(|_| sample()).collect();
        for (row, samples) in samples.chunks_mut(STRIDE).enumerate() {
            if start % 3 == 0 && row < 3 {
                samples.fill(OUTSIDE);
            }
            if start % 5 == 0 {
                samples[..3].fill(OUTSIDE);
            }
        }
        samples
    }

    /// Filters one sample, like the specification.
    pub(crate) fn slow_filter(kernel: &Kernel, input: &[u16], place: usize) -> u16 {
        let sample = i32::from(input[place]);
        let (mut sum, mut min, mut max) = (0, sample, sample);
        for (k, sign, turn) in (0..12).map(|i| (i % 2, [-1, 1][i / 2 % 2], [0, 2, 6][i / 4])) {
            let (y, x) = OFFSETS[(kernel.direction + turn) % 8][k];
            let other = input[place.wrapping_add_signed(sign * (y * STRIDE as isize + x))];
            if other == OUTSIDE {
                continue;
            }
            let other = i32::from(other);
            (min, max) = (min.min(other), max.max(other));
            let (constraint, tap) = match turn {
                0 => (kernel.primary, kernel.primary_taps[k]),
                _ => (kernel.secondary, 2 - k as i16),
            };
            let size = (other - sample).abs();
            let limit = (i32::from(constraint.threshold) - (size >> constraint.shift)).max(0);
            sum += i32::from(tap) * limit.min(size) * (other - sample).signum();
        }
        (sample + ((8 + sum - i32::from(sum < 0)) >> 4)).clamp(min, max) as u16
    }

    #[test]
    fn matches_formula() {
        // The last argument is only there to choose the width.
        fn check<S: Simd, const W: usize>(
            simd: S,
            kernel: Kernel,
            input: &[u16],
            height: usize,
            _: [(); W],
        ) {
            let mut output = vec![0; 8 * 10];
            let rows = RowsMut::<_, W>::new((&mut output, 10), height);
            block_of_any_kind(simd, kernel, (input, STRIDE), PLACE, rows, height);
            for (y, output) in output.chunks(10).enumerate() {
                for (x, &sample) in output.iter().enumerate() {
                    let expected = match x < W && y < height {
                        true => slow_filter(&kernel, input, PLACE + y * STRIDE + x),
                        false => 0,
                    };
                    assert_eq!(sample, expected, "row {y}, column {x}");
                }
            }
        }

        let mut random = Random::new(1);
        for i in 0..600 {
            let bit_depth = [8, 10, 12][i % 3];
            let mut strength = || (random.below(16) * random.below(2)) as i32;
            let strengths = [strength(), strength()].map(|strength| strength << (bit_depth - 8));
            if strengths == [0; 2] {
                continue;
            }
            let damping = 2 + random.below(5) as u8;
            let kernel = Kernel::new(strengths, damping, bit_depth, random.below(8));
            let input = surroundings(bit_depth, &mut random);
            with_all_vectors!(check(kernel, &input, 8, [(); 8]));
            with_all_vectors!(check(kernel, &input, [4, 8][i % 2], [(); 4]));
        }
    }
}
