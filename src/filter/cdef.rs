//! The constrained directional enhancement filter (CDEF): removes noise around edges while
//! following their direction.

use super::CodedFrame;
use crate::block::flag;
use crate::grid::Grid;
use crate::header::{CdefStrength, FrameHeader, FrameSize};
use crate::sample::Sample;
use crate::simd::{
    arrange, dispatch, Bytes, Ints, Offset, Rows, RowsMut, Short, Shorts, Simd, Surroundings,
};
use std::ops::{DerefMut, Range};

/// How far the filter looks, in samples.
pub(crate) const REACH: usize = 2;
/// Stands for samples outside of the frame. It is so different from all others that it has no
/// influence on them. With a sign it is below all of them, and without one it is above.
const OUTSIDE: u16 = 0x8000;
/// How far rows are apart in the copy of a block's surroundings.
const STRIDE: usize = 16;

/// Whether a frame uses the filter at all.
pub(super) fn is_used(header: &FrameHeader) -> bool {
    let cdef = &header.cdef;
    cdef.luma.iter().chain(&cdef.chroma).any(|strength| *strength != CdefStrength::default())
}

/// Filters some rows of luma samples, and the same part of the other planes. If `is_copy` is set, the
/// outputs already have the samples of the input. Otherwise those that stay the same are copied.
pub(crate) fn filter_directions<T: Sample, D: DerefMut<Target = [T]>>(
    frame: &CodedFrame,
    rows: Range<usize>,
    inputs: &[Grid<T>],
    outputs: &mut [Grid<T, D>],
    is_copy: bool,
) {
    let cdef = &frame.header.cdef;
    let columns = frame.header.size.mi_cols;
    let mut blocks = Vec::with_capacity(16);
    for row in (rows.start / 4..rows.end / 4).step_by(2) {
        // Where the part of each plane starts that still has to be copied. Copying long parts of a
        // row at once is faster.
        let mut waiting = [0; 3];
        for column in (0..columns).step_by(16) {
            let Ok(index) = usize::try_from(frame.cdef[(row / 16, column / 16)]) else {
                continue;
            };
            blocks.clear();
            add_blocks(frame, row, column, &mut blocks);
            if blocks.is_empty() {
                continue;
            }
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
                let shifts = frame.shifts(plane);
                let filter = Filter::new(frame, plane, strength);
                for block in &blocks {
                    let (y, x) = block.place(shifts);
                    let stride = output.stride();
                    if !filter.apply(block, input, output.tail_mut(y, x), stride) || is_copy {
                        continue;
                    }
                    copy_blocks(input, output, (row, waiting[plane]..block.column), shifts);
                    waiting[plane] = block.column + 2;
                }
            }
        }
        if !is_copy {
            for (plane, (input, output)) in inputs.iter().zip(outputs.iter_mut()).enumerate() {
                copy_blocks(input, output, (row, waiting[plane]..columns), frame.shifts(plane));
            }
        }
    }
}

/// Copies a row of blocks with 8x8 luma samples. The position is in units of 4 luma samples.
fn copy_blocks<T: Sample, D: DerefMut<Target = [T]>>(
    input: &Grid<T>,
    output: &mut Grid<T, D>,
    (row, columns): (usize, Range<usize>),
    (shift_x, shift_y): (usize, usize),
) {
    if columns.is_empty() {
        return;
    }
    let columns = (columns.start * 4) >> shift_x..(columns.end * 4) >> shift_x;
    for row in (row * 4) >> shift_y..((row + 2) * 4) >> shift_y {
        output.copy_row(input, row, columns.clone());
    }
}

/// Collects the blocks of 8x8 luma samples in a row that the filter does not leave out. The
/// position is in units of 4 luma samples. The row ends with an area of 64x64 samples.
pub(crate) fn add_blocks(frame: &CodedFrame, row: usize, column: usize, blocks: &mut Vec<Block>) {
    for column in (column..frame.header.size.mi_cols.min(column + 16)).step_by(2) {
        let is_skipped =
            |row| frame.blocks.row(row, column..column + 2).iter().all(|b| b.has(flag::SKIP));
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
    pub fn find_direction<T: Sample>(&mut self, luma: &Grid<T>, bit_depth: u8) {
        let samples = (luma.tail(self.row * 4, self.column * 4), luma.stride());
        let costs = compare_directions(Rows::new(samples, 8), bit_depth - 8);
        // The first one of the highest costs. The direction is put below the cost, so that this
        // needs no branches, which would be hard to predict.
        let numbers: [i64; 8] = std::array::from_fn(|i| i64::from(costs[i]) << 3 | (7 - i as i64));
        let best = numbers.into_iter().fold(i64::MIN, i64::max);
        self.direction = 7 - (best & 7) as usize;
        self.variance = (costs[self.direction] - costs[(self.direction + 4) & 7]) >> 10;
    }
}

dispatch! {
    /// Adds up the samples along the lines in each direction. The more the sums differ from the gray
    /// in the middle, the more similar the samples on each line are.
    fn compare_directions[T: Sample](samples: Rows<T, 8>, shift: u8) -> [i32; 8] = compare_with_vectors;
}

#[inline(always)]
fn compare_with_vectors<S: Simd, T: Sample>(simd: S, samples: Rows<T, 8>, shift: u8) -> [i32; 8] {
    /// Moves numbers up by each distance, and what falls out of the vector to the start of another.
    const UP: [[u8; 16]; 8] = moves(0);
    const OUT: [[u8; 16]; 8] = moves(8);
    const fn moves(start: isize) -> [[u8; 16]; 8] {
        let mut moves = [[0; 16]; 8];
        let mut distance = 0;
        while distance < 8 {
            moves[distance] = arrange(start - distance as isize, 1);
            distance += 1;
        }
        moves
    }
    /// The numbers with an even index, and all others
    const EVEN: [u8; 16] = arrange(0, 2);
    const ODD: [u8; 16] = arrange(1, 2);

    // The first half of each vector has a row of the block, and the second one that of the block
    // turned upside down. This changes one direction into another, so each step is for two of them.
    let simd = simd.eight();
    let mut rows = [simd.shorts(0); 8];
    // The sums of two samples next to each other in a row, and of those below each other in two rows
    let (mut pairs, mut sums_of_rows) = (rows, [simd.shorts(0); 4]);
    for y in 0..8 {
        let both = simd.load_parts(&[samples.row(y), samples.row(7 - y)]);
        rows[y] = both.shift_right_unsigned(u32::from(shift)) - simd.shorts(128);
        pairs[y] = rows[y].arrange(&EVEN) + rows[y].arrange(&ODD);
        sums_of_rows[y / 2] = sums_of_rows[y / 2] + rows[y];
    }

    /// Moves each row by another distance, so that all samples of a line are below each other. Then
    /// adds them up.
    macro_rules! add_moved {
        ($rows:ident, $distances:expr) => {{
            let mut sums = [simd.shorts(0); 2];
            for (row, distance) in $rows.into_iter().zip($distances) {
                sums[0] = sums[0] + row.arrange(&UP[distance]);
                sums[1] = sums[1] + row.arrange(&OUT[distance]);
            }
            sums
        }};
    }
    /// Adds up the squares of the sums of all lines. Each is multiplied by 840 divided by the number
    /// of samples on the line. The lines at both ends have the same number of samples, so the last
    /// ones are put next to the first ones in the opposite order.
    macro_rules! add_squares {
        ($sums:expr, $last:expr, $factors:expr) => {{
            const LAST: [u8; 16] = $last;
            const FACTORS: [[i32; 8]; 2] = $factors;
            let [first, last] = $sums;
            let [low, high] = first.interleave(last.arrange(&LAST));
            low.multiply_pairs(low) * simd.load_ints(&FACTORS[0])
                + high.multiply_pairs(high) * simd.load_ints(&FACTORS[1])
        }};
    }
    // Directions 0 and 4
    let diagonal = add_squares!(
        add_moved!(rows, 0..8),
        arrange(6, -1),
        [[840, 420, 280, 210, 840, 420, 280, 210], [168, 140, 120, 105, 168, 140, 120, 105]]
    );
    // Directions 1 and 3
    let flat = add_squares!(
        add_moved!(pairs, 0..8),
        arrange(2, -1),
        [[420, 210, 140, 105, 420, 210, 140, 105], [105; 8]]
    );
    // Directions 5 and 7
    let steep = add_squares!(
        add_moved!(sums_of_rows, (0..4).rev()),
        arrange(2, -1),
        [[420, 210, 140, 105, 420, 210, 140, 105], [105; 8]]
    );
    // Direction 6, where both halves are the same
    let [a, b, c, d] = sums_of_rows;
    let columns = a + b + c + d;
    let columns = columns.multiply_pairs(columns) * 105;
    // Direction 2: the first half has the sums of the upper four rows, the second half the others.
    let line = |y: usize| pairs[y].multiply_pairs(simd.shorts(1));
    let lines = line(0).add_neighbors(line(1)).add_neighbors(line(2).add_neighbors(line(3)));

    let costs = diagonal.add_neighbors(flat).add_neighbors(steep.add_neighbors(columns));
    let (mut both, mut upright) = ([0; 8], [0; 8]);
    costs.store(&mut both);
    (lines * lines).store(&mut upright);
    let rows = upright.iter().sum::<i32>() * 105;
    [both[0], both[1], rows, both[5], both[4], both[2], both[3], both[6]]
}

/// The filter for the blocks of a 64x64 area in one plane.
pub(crate) struct Filter {
    strength: CdefStrength,
    damping: u8,
    bit_depth: u8,
    is_luma: bool,
    shifts: (usize, usize),
    /// The size of the plane in samples.
    height: usize,
    width: usize,
}

impl Filter {
    pub fn new(frame: &CodedFrame, plane: usize, strength: CdefStrength) -> Self {
        let (shift_x, shift_y) = frame.shifts(plane);
        Filter {
            strength,
            damping: frame.header.cdef.damping - u8::from(plane > 0),
            bit_depth: frame.sequence.info.bit_depth,
            is_luma: plane == 0,
            shifts: (shift_x, shift_y),
            height: (frame.header.size.mi_rows * 4) >> shift_y,
            width: (frame.header.size.mi_cols * 4) >> shift_x,
        }
    }

    /// Filters a block. Returns false if this would not change anything.
    pub fn apply<T: Sample>(
        &self,
        block: &Block,
        input: &Grid<T>,
        output: &mut [T],
        stride: usize,
    ) -> bool {
        let kernel = self.kernel(block);
        if kernel.primary.threshold == 0 && kernel.secondary.threshold == 0 {
            return false;
        }
        let (y, x) = block.place(self.shifts);
        let (width, height) = (8 >> self.shifts.0, 8 >> self.shifts.1);
        if y == 0 || x == 0 || y + height == self.height || x + width == self.width {
            let surroundings = self.surroundings(input, (y, x), (width, height));
            let samples = (&surroundings[..], STRIDE);
            self.filter(kernel, samples, REACH * STRIDE + REACH, output, stride);
        } else {
            let samples = (input.data(), input.stride());
            self.filter(kernel, samples, input.index(y, x), output, stride);
        }
        true
    }

    /// Copies a block at the edge of the plane with the samples around it. Places outside of the
    /// plane are marked.
    fn surroundings<T: Sample>(
        &self,
        input: &Grid<T>,
        (y, x): (usize, usize),
        (width, height): (usize, usize),
    ) -> [u16; 12 * STRIDE] {
        let mut result = [OUTSIDE; 12 * STRIDE];
        let columns = x.saturating_sub(REACH)..(x + width + REACH).min(self.width);
        for row in y.saturating_sub(REACH)..(y + height + REACH).min(self.height) {
            let samples = input.row(row, columns.clone());
            let start = (row + REACH - y) * STRIDE + columns.start + REACH - x;
            for (result, sample) in result[start..].iter_mut().zip(samples) {
                *result = sample.to_u16();
            }
        }
        result
    }

    /// Filters a block at a place in the input.
    fn filter<I: Short, T: Sample>(
        &self,
        kernel: Kernel,
        input: Samples<I>,
        place: usize,
        output: &mut [T],
        stride: usize,
    ) {
        let output = (output, stride);
        match self.shifts {
            (0, _) => filter_block(kernel, input, place, output, [[(); 8]; 8]),
            (_, 0) => filter_block(kernel, input, place, output, [[(); 4]; 8]),
            _ => filter_block(kernel, input, place, output, [[(); 4]; 4]),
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

    /// The influence of other samples if all of them are bytes.
    #[inline(always)]
    fn apply_to_bytes<S: Simd>(self, simd: S, samples: S::Bytes, others: S::Bytes) -> S::Bytes {
        let above = others.reduce(samples);
        let size = above.or(samples.reduce(others));
        let limit = simd.bytes(self.threshold as u8).reduce(size.shift_right(self.shift));
        limit.min(size).negate_where_zero(above)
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
type Samples<'a, T> = (&'a [T], usize);

dispatch! {
    /// Filters a block. The last argument is only there for its size.
    fn filter_block[I: Short, T: Sample, const W: usize, const H: usize](
        kernel: Kernel,
        input: Samples<I>,
        place: usize,
        output: (&mut [T], usize),
        _size: [[(); W]; H],
    ) = block_of_any_kind;
}

#[inline(always)]
fn block_of_any_kind<S: Simd, I: Short, T: Sample, const W: usize, const H: usize>(
    simd: S,
    kernel: Kernel,
    input: Samples<I>,
    place: usize,
    output: (&mut [T], usize),
    _: [[(); W]; H],
) {
    // If only one of the two is used, the result always stays between the samples that have an
    // influence, so the others are not needed.
    let is_used = (kernel.primary.threshold > 0, kernel.secondary.threshold > 0);
    macro_rules! filter_bytes {
        ($simd:expr) => {
            match is_used {
                (true, true) => {
                    filter_bytes::<_, I, T, W, H, true, true>($simd, kernel, input, place, output)
                }
                (true, false) => {
                    filter_bytes::<_, I, T, W, H, true, false>($simd, kernel, input, place, output)
                }
                _ => {
                    filter_bytes::<_, I, T, W, H, false, true>($simd, kernel, input, place, output)
                }
            }
        };
    }
    macro_rules! filter {
        ($simd:expr) => {
            match is_used {
                (true, true) => {
                    filter::<_, I, T, W, H, true, true>($simd, kernel, input, place, output)
                }
                (true, false) => {
                    filter::<_, I, T, W, H, true, false>($simd, kernel, input, place, output)
                }
                _ => filter::<_, I, T, W, H, false, true>($simd, kernel, input, place, output),
            }
        };
    }
    // The smallest blocks have 16 samples.
    if I::IS_BYTE && T::IS_BYTE {
        match (W, H) {
            (4, 4) => filter_bytes!(simd.four()),
            (4, _) => filter_bytes!(simd.eight()),
            _ => filter_bytes!(simd),
        }
    } else if W == 4 {
        filter!(simd.eight());
    } else {
        filter!(simd);
    }
}

#[inline(always)]
fn filter<
    S: Simd,
    I: Short,
    T: Sample,
    const W: usize,
    const H: usize,
    const PRIMARY: bool,
    const SECONDARY: bool,
>(
    simd: S,
    kernel: Kernel,
    input: Samples<I>,
    place: usize,
    output: (&mut [T], usize),
) {
    let input = Surroundings::<_, W>::new(input, place, H);
    let mut output = RowsMut::<_, W>::new(output, H);
    let samples = input.block();
    let along = neighbors(&input, kernel.direction);
    let across = [2, 6].map(|turn| neighbors(&input, kernel.direction + turn));
    for y in (0..H).step_by(2 * S::LANES / W) {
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

/// The same as [`filter`] for bytes. Strengths are up to 15 along the lines and up to 4 in the other
/// directions, so the sums fit into bytes until they are multiplied.
#[inline(always)]
fn filter_bytes<
    S: Simd,
    I: Short,
    T: Sample,
    const W: usize,
    const H: usize,
    const PRIMARY: bool,
    const SECONDARY: bool,
>(
    simd: S,
    kernel: Kernel,
    input: Samples<I>,
    place: usize,
    output: (&mut [T], usize),
) {
    let input = Surroundings::<_, W>::new(input, place, H);
    let mut output = RowsMut::<_, W>::new(output, H);
    let along = neighbors(&input, kernel.direction);
    let across = [2, 6].map(|turn| neighbors(&input, kernel.direction + turn));
    let zero = simd.bytes(0);
    for y in (0..H).step_by(4 * S::LANES / W) {
        let samples = simd.load_rows_of_bytes(input.block(), y);
        // The range of all samples that have an influence
        let (mut min, mut max) = (samples, samples);
        // The influence of the closest samples along the lines and of the next ones, and the same for
        // the other directions
        let mut sums = [zero; 4];
        if PRIMARY {
            for (i, rows) in along.into_iter().enumerate() {
                let others = simd.load_rows_of_bytes(rows, y);
                (min, max) = (min.min(others), max.max(others));
                sums[i / 2] = sums[i / 2] + kernel.primary.apply_to_bytes(simd, samples, others);
            }
        }
        if SECONDARY {
            for (i, &rows) in across.as_flattened().iter().enumerate() {
                let others = simd.load_rows_of_bytes(rows, y);
                (min, max) = (min.min(others), max.max(others));
                let influence = kernel.secondary.apply_to_bytes(simd, samples, others);
                sums[2 + i % 4 / 2] = sums[2 + i % 4 / 2] + influence;
            }
        }
        let primary = sums[0].mix(sums[1], kernel.primary_taps.map(|tap| tap as u8));
        let secondary = sums[2].mix(sums[3], [2, 1]);
        let mut changes = [simd.shorts(0); 2];
        for (i, change) in changes.iter_mut().enumerate() {
            let sum = match (PRIMARY, SECONDARY) {
                (true, true) => primary[i] + secondary[i],
                (true, false) => primary[i],
                _ => secondary[i],
            };
            *change = (simd.shorts(8) + sum + sum.shift_right(15)).shift_right(4);
        }
        let mut result = samples.add_signed(S::Bytes::pack(changes));
        if PRIMARY && SECONDARY {
            result = result.max(min).min(max);
        }
        result.store_rows(&mut output, y);
    }
}

/// Finds the samples around each sample of a block in one direction: the closest ones on both
/// sides, and the next ones.
#[inline(always)]
pub(crate) fn neighbors<'a, T: Copy, const W: usize>(
    input: &Surroundings<'a, T, W>,
    direction: usize,
) -> [Rows<'a, T, W>; 4] {
    let [near, far] = OFFSETS[direction % 8];
    [near, near.turned(), far, far.turned()].map(|offset| input.at(offset))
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
const OFFSETS: [[Offset; 2]; 8] = [
    [Offset::new(-1, 1), Offset::new(-2, 2)],
    [Offset::new(0, 1), Offset::new(-1, 2)],
    [Offset::new(0, 1), Offset::new(0, 2)],
    [Offset::new(0, 1), Offset::new(1, 2)],
    [Offset::new(1, 1), Offset::new(2, 2)],
    [Offset::new(1, 0), Offset::new(2, 1)],
    [Offset::new(1, 0), Offset::new(2, 0)],
    [Offset::new(1, 0), Offset::new(2, -1)],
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
            let (y, x) = OFFSETS[(kernel.direction + turn) % 8][k].position();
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

    /// The costs of all directions, like in the specification. That of the best one is the highest.
    fn slow_costs(samples: &[u16], stride: usize, shift: u8) -> [i32; 8] {
        let mut lines = [[(0, 0); 15]; 8];
        for (y, x) in (0..8).flat_map(|y| (0..8).map(move |x| (y, x))) {
            let sample = i32::from(samples[y * stride + x] >> shift) - 128;
            let places =
                [y + x, y + x / 2, y, 3 + y - x / 2, 7 + y - x, 3 - y / 2 + x, x, y / 2 + x];
            for (lines, place) in lines.iter_mut().zip(places) {
                lines[place].0 += sample;
                lines[place].1 += 1;
            }
        }
        // The more samples there are on a line, the less the square of their sum counts.
        lines.map(|lines| lines.iter().map(|&(sum, count)| sum * sum * 840 / count.max(1)).sum())
    }

    #[test]
    fn directions_match_formula() {
        let mut random = Random::new(2);
        for i in 0..200 {
            let bit_depth = [8, 10, 12][i % 3];
            let samples: Vec<u16> =
                (0..8 * 11).map(|_| random.below(1 << bit_depth) as u16).collect();
            let expected = slow_costs(&samples, 11, bit_depth - 8);
            let rows = Rows::new((&samples[..], 11), 8);
            fn check(simd: impl Simd, rows: Rows<u16, 8>, shift: u8, expected: [i32; 8]) {
                assert_eq!(compare_with_vectors(simd, rows, shift), expected);
            }
            with_all_vectors!(check(rows, bit_depth - 8, expected));
        }
    }

    #[test]
    fn matches_formula() {
        // The last argument is only there to choose the size.
        fn check<S: Simd, T: Sample, const W: usize, const H: usize>(
            simd: S,
            kernel: Kernel,
            input: &[T],
            _: [[(); W]; H],
        ) {
            let mut output = vec![T::default(); 8 * 10];
            let numbers: Vec<_> = input.iter().map(|sample| sample.to_u16()).collect();
            let samples = (input, STRIDE);
            let size = [[(); W]; H];
            block_of_any_kind(simd, kernel, samples, PLACE, (&mut output, 10), size);
            for (y, output) in output.chunks(10).enumerate() {
                for (x, &sample) in output.iter().enumerate() {
                    let expected = match x < W && y < H {
                        true => slow_filter(&kernel, &numbers, PLACE + y * STRIDE + x),
                        false => 0,
                    };
                    assert_eq!(sample.to_u16(), expected, "row {y}, column {x}");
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
            with_all_vectors!(check(kernel, &input, [[(); 8]; 8]));
            with_all_vectors!(check(kernel, &input, [[(); 4]; 8]));
            with_all_vectors!(check(kernel, &input, [[(); 4]; 4]));
            // The strongest filter in the directions across the lines is 4 in real files.
            if bit_depth == 8 && !input.contains(&OUTSIDE) && strengths[1] <= 4 {
                let input: Vec<_> = input.iter().map(|&sample| sample as u8).collect();
                with_all_vectors!(check(kernel, &input, [[(); 8]; 8]));
                with_all_vectors!(check(kernel, &input, [[(); 4]; 8]));
                with_all_vectors!(check(kernel, &input, [[(); 4]; 4]));
            }
        }
    }
}
