//! The constrained directional enhancement filter (CDEF): removes noise around edges while
//! following their direction.

use crate::block::BlockSize;
use crate::grid::Grid;
use crate::header::{CdefStrength, FrameHeader, FrameSize, SequenceHeader};
use crate::sample::Sample;
use crate::simd::{
    arrange, dispatch, BlockLines, Bytes, Distances, Ints, LinesAround, LinesMut, Offset, Rows,
    RowsMut, Short, Shorts, Simd, Strip, StripMut, Surroundings,
};
use std::hint::black_box;
use std::ops::{Add, DerefMut, Range, Sub};

/// How far the filter looks, in samples.
pub(crate) const REACH: usize = 2;
/// Stands for samples outside of the frame. It is so different from all others that it has no
/// influence on them. With a sign it is below all of them, and without one it is above.
const OUTSIDE: u16 = 0x8000;
/// How far rows are apart in the copy of an area at the edge of the frame.
const STRIDE: usize = 64 + 2 * REACH;

/// The blocks of 8x8 luma samples with coefficients, in a part of a frame. The others are not
/// filtered. Each block has a bit, and a byte has those for 64 samples of a row.
#[derive(Default)]
pub(crate) struct CodedBlocks(pub Grid<u8>);

impl CodedBlocks {
    /// Adds a block with coefficients. Its position is in units of 4 luma samples.
    pub fn add(&mut self, (row, column): (usize, usize), size: BlockSize) {
        let (width, height) = (size.width4().div_ceil(2), size.height4().div_ceil(2));
        let (row, column) = (row / 2, column / 2);
        let bits = (0xff >> (8 - width.min(8))) << (column % 8);
        for column in (column..column + width).step_by(8) {
            for row in row..row + height {
                self.0[(row, column / 8)] |= bits;
            }
        }
    }
}

/// What the filter needs to know about some rows of superblocks, and about the blocks right above.
#[derive(Default)]
pub(crate) struct Region {
    pub blocks: CodedBlocks,
    /// See [`CodedFrame`].
    pub choices: Grid<i8>,
}

/// The same for only the last row of blocks.
#[derive(Default)]
pub(crate) struct RegionEnd {
    blocks: Vec<u8>,
    choices: Vec<i8>,
}

impl Region {
    /// Prepares for other rows, given in units of 4 luma samples like the number of columns. The
    /// blocks are still missing.
    pub fn start(&mut self, rows: Range<usize>, columns: usize) {
        // Blocks may reach behind the edge of the frame.
        let columns = columns.div_ceil(32) * 2;
        let Region { blocks: CodedBlocks(blocks), choices } = self;
        blocks.reuse(0..1 + rows.len() / 2, 0..columns, 0);
        blocks.move_to(rows.start / 2, 1);
        blocks.data_mut().fill(0);
        choices.reuse(0..1 + rows.len() / 16, 0..columns, -1);
        choices.move_to(rows.start / 16, 1);
    }

    /// Adds the choices for a tile.
    pub fn add_choices(&mut self, choices: &Grid<i8>) {
        choices.rows().for_each(|row| self.choices.copy_row(choices, row, choices.columns()));
    }

    /// Takes over the blocks above, which are the last ones of another region.
    pub fn add_above(&mut self, end: &RegionEnd) {
        self.blocks.0.data_mut()[..end.blocks.len()].copy_from_slice(&end.blocks);
        self.choices.data_mut()[..end.choices.len()].copy_from_slice(&end.choices);
    }

    /// The last blocks, for the rows below.
    pub fn end(&self) -> RegionEnd {
        fn last_row<T: Copy>(grid: &Grid<T>) -> Vec<T> {
            grid.data()[grid.data().len() - grid.stride()..].to_vec()
        }
        RegionEnd { blocks: last_row(&self.blocks.0), choices: last_row(&self.choices) }
    }
}

/// A frame whose blocks are known, as the filter sees it. This can also be a part of the frame.
#[derive(Clone, Copy)]
pub(crate) struct CodedFrame<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    pub blocks: &'a CodedBlocks,
    /// The filter chosen for each 64x64 samples, or -1 if there are no blocks to filter.
    pub choices: &'a Grid<i8>,
}

impl CodedFrame<'_> {
    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        self.sequence.shifts(plane)
    }
}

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
    // How to filter luma and color with each strength. Both color planes have the same filter.
    let filters = [(0, cdef.luma), (1, cdef.chroma)].map(|(plane, strengths)| {
        strengths.map(|strength| {
            let is_used = strength != CdefStrength::default() && plane < inputs.len();
            is_used.then(|| {
                let filter = Filter::new(frame, plane, strength);
                let kernels: [Kernel; CLARITIES] =
                    std::array::from_fn(|clarity| filter.kernel_for(clarity));
                (filter, kernels)
            })
        })
    });
    let (mut blocks, mut places) = (Vec::with_capacity(8), Vec::with_capacity(8));
    for row in (rows.start / 4..rows.end / 4).step_by(2) {
        // Where the part of the luma plane and the others starts that still has to be copied.
        // Copying long parts of a row at once is faster.
        let mut waiting = [0; 2];
        for column in (0..columns).step_by(16) {
            let Ok(index) = usize::try_from(frame.choices[(row / 16, column / 16)]) else {
                continue;
            };
            blocks.clear();
            add_blocks(frame, row, column, &mut blocks);
            if cdef.luma[index].primary > 0 || cdef.chroma[index].primary > 0 {
                find_directions(&mut blocks, &inputs[0], frame.sequence.info.bit_depth);
            }
            for (is_chroma, filters) in filters.iter().enumerate() {
                let Some((filter, kernels)) = &filters[index] else { continue };
                places.clear();
                let all = blocks.iter().map(|block| filter.place(block));
                places.extend(all.filter(|place| kernels[place.kernel].is_used()));
                if places.is_empty() {
                    continue;
                }
                let planes = planes(is_chroma, inputs.len());
                let (inputs, outputs) = (&inputs[planes.clone()], &mut outputs[planes]);
                if !is_copy {
                    // Unless all blocks here are filtered, the area is copied too.
                    let end = columns.min(column + 16);
                    let is_full = places.len() == (end - column) / 2;
                    let copied = waiting[is_chroma]..if is_full { column } else { end };
                    copy_blocks(inputs, outputs, row, copied, filter.shifts);
                    waiting[is_chroma] = end;
                }
                let y = (row * 4) >> filter.shifts.1;
                filter.apply(y, &mut places, kernels, inputs, outputs);
            }
        }
        if !is_copy {
            for (is_chroma, waiting) in waiting.into_iter().enumerate() {
                let (planes, shifts) = (planes(is_chroma, inputs.len()), frame.shifts(is_chroma));
                let (inputs, outputs) = (&inputs[planes.clone()], &mut outputs[planes]);
                copy_blocks(inputs, outputs, row, waiting..columns, shifts);
            }
        }
    }
}

/// The luma plane, or all others.
fn planes(is_chroma: usize, count: usize) -> Range<usize> {
    if is_chroma > 0 {
        1..count
    } else {
        0..1
    }
}

/// Copies a row of blocks with 8x8 luma samples. The position is in units of 4 luma samples.
fn copy_blocks<T: Sample, D: DerefMut<Target = [T]>>(
    inputs: &[Grid<T>],
    outputs: &mut [Grid<T, D>],
    row: usize,
    columns: Range<usize>,
    (shift_x, shift_y): (usize, usize),
) {
    if columns.is_empty() {
        return;
    }
    let columns = (columns.start * 4) >> shift_x..(columns.end * 4) >> shift_x;
    for (input, output) in inputs.iter().zip(outputs) {
        for row in (row * 4) >> shift_y..((row + 2) * 4) >> shift_y {
            output.copy_row(input, row, columns.clone());
        }
    }
}

/// Collects the blocks of 8x8 luma samples in a row that the filter does not leave out. The
/// position is in units of 4 luma samples. The row ends with an area of 64x64 samples.
pub(crate) fn add_blocks(frame: &CodedFrame, row: usize, column: usize, blocks: &mut Vec<Block>) {
    let count = (frame.header.size.mi_cols - column).div_ceil(2).min(8);
    let mut bits = frame.blocks.0[(row / 2, column / 16)] & (0xff >> (8 - count));
    while bits != 0 {
        let column = column + 2 * bits.trailing_zeros() as usize;
        blocks.push(Block { row, column, direction: 0, clarity: 0 });
        bits &= bits - 1;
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
    /// How clear the direction is, in a few steps. This is 0 if there is none.
    pub clarity: usize,
}

/// One more than the largest value of `Block::clarity`.
pub(crate) const CLARITIES: usize = 14;

impl Block {
    /// The position in a plane, in samples.
    pub fn place(&self, (shift_x, shift_y): (usize, usize)) -> (usize, usize) {
        ((self.row * 4) >> shift_y, (self.column * 4) >> shift_x)
    }
}

dispatch! {
    /// Finds the direction of lines in blocks.
    pub(crate) fn find_directions[T: Sample](
        blocks: &mut [Block],
        luma: &Grid<T>,
        bit_depth: u8,
    ) = find_best_directions;
}

#[inline(always)]
fn find_best_directions<S: Simd, T: Sample>(
    simd: S,
    blocks: &mut [Block],
    luma: &Grid<T>,
    bit_depth: u8,
) {
    for block in blocks {
        let (y, x) = block.place((0, 0));
        let samples = Rows::new((luma.tail(y, x), luma.stride()), 8);
        let costs = compare_directions(simd, samples, bit_depth - 8);
        // The first one of the highest costs. The direction is put below the cost, so that this
        // needs no branches. They would be hard to predict, and have to wait for the costs.
        let numbers: [i64; 8] = std::array::from_fn(|i| i64::from(costs[i]) << 3 | (7 - i as i64));
        let best = numbers.into_iter().fold(i64::MIN, i64::max);
        block.direction = 7 - (best & 7) as usize;
        let variance = (costs[block.direction] - costs[(block.direction + 4) & 7]) as u32 >> 10;
        let log2 = (variance >> 6 | 1).ilog2() as usize;
        block.clarity = (1 + log2).min(CLARITIES - 1) * usize::from(variance > 0);
    }
}

/// Adds up the samples along the lines in each direction. The more the sums differ from the gray in
/// the middle, the more similar the samples on each line are.
#[inline(always)]
fn compare_directions<S: Simd, T: Sample>(simd: S, samples: Rows<T, 8>, shift: u8) -> [i32; 8] {
    if S::ADDS_UP_LINES {
        compare_lines(simd, samples, shift)
    } else if !S::IS_PORTABLE {
        compare_with_vectors(simd, samples, shift)
    } else {
        compare_in_memory(samples, shift)
    }
}

/// The number of the line that a sample lies on, for each direction.
const fn line_through(direction: usize, (y, x): (usize, usize)) -> usize {
    match direction {
        0 => y + x,
        1 => y + x / 2,
        2 => y,
        3 => 3 + y - x / 2,
        4 => 7 + y - x,
        5 => 3 - y / 2 + x,
        6 => x,
        _ => y / 2 + x,
    }
}

/// The lines for [`compare_lines`], in groups of 16, and the factors for the squares of their sums.
const LINES: ([BlockLines; 6], [[i32; 16]; 3]) = {
    /// The direction of each 4 lines in a group, and which pair of them is the first. A pair has the
    /// same number of samples on both lines, because these have the same distance from the middle.
    const PARTS: [[(usize, usize); 4]; 6] = [
        [(1, 0), (3, 0), (5, 0), (7, 0)],
        [(0, 0), (4, 0), (0, 2), (4, 2)],
        [(1, 4), (3, 4), (5, 4), (7, 4)],
        [(1, 2), (3, 2), (5, 2), (7, 2)],
        [(0, 4), (4, 4), (0, 6), (4, 6)],
        [(2, 0), (6, 0), (2, 2), (6, 2)],
    ];
    let (mut groups, mut factors) = ([const { BlockLines::EMPTY }; 6], [[0; 16]; 3]);
    let mut i = 0;
    while i < 6 * 4 * 4 {
        let (group, part) = (i / 16, i / 4 % 4);
        let (direction, pair) = PARTS[group][part];
        let last = match direction {
            0 | 4 => 14,
            2 | 6 => 7,
            _ => 10,
        };
        let pair = pair + i % 4 / 2;
        let line = if i % 2 == 0 { pair } else { last - pair };
        let mut place = 0;
        // The line in the middle can be alone.
        while place < 64 && (i % 2 == 0 || line != pair) {
            let sample = (place / 8, place % 8);
            if line_through(direction, sample) == line {
                let count = groups[group].add(i % 16, sample);
                factors[group % 3][part * 4 + group / 3 * 2 + i % 4 / 2] = 840 / count;
            }
            place += 1;
        }
        i += 1;
    }
    (groups, factors)
};

/// Lets one instruction move all samples of 16 lines next to each other, and another one add them
/// up. `LINES` has their order.
#[inline(always)]
fn compare_lines<S: Simd, T: Sample>(simd: S, samples: Rows<T, 8>, shift: u8) -> [i32; 8] {
    const { assert!(S::LANES == 16 || !S::ADDS_UP_LINES) };
    let sums = simd.add_up_lines(samples, shift.into(), &LINES.0);
    let mut squares = [simd.ints(0); 3];
    for (i, squares) in squares.iter_mut().enumerate() {
        // Each part with 128 bits has two pairs of lines from both groups.
        let sums = sums[i].pack(sums[i + 3]);
        *squares = sums.multiply_pairs(sums) * simd.load_ints(&LINES.1[i]);
    }
    let [a, b, c] = squares;
    let mut costs = [0; 16];
    a.add_neighbors(b).add_neighbors(c).store(&mut costs);
    [
        costs[1] + costs[9],
        costs[0] + costs[2],
        costs[3] + costs[11],
        costs[4] + costs[6],
        costs[5] + costs[13],
        costs[8] + costs[10],
        costs[7] + costs[15],
        costs[12] + costs[14],
    ]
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

/// Does the same without moving numbers inside of vectors. The rows are written between zeros, so
/// that they can be read from other places.
#[inline(always)]
fn compare_in_memory<T: Sample>(samples: Rows<T, 8>, shift: u8) -> [i32; 8] {
    /// 840 divided by the number of samples on each line
    const LONG: [i32; 16] =
        [840, 420, 280, 210, 168, 140, 120, 105, 120, 140, 168, 210, 280, 420, 840, 0];
    const SHORT: [i32; 16] = [420, 210, 140, 105, 105, 105, 105, 105, 140, 210, 420, 0, 0, 0, 0, 0];

    /// Reads each row from another place, so that all samples of a line are below each other. Then
    /// adds them up, and the squares of these sums.
    #[inline(always)]
    fn cost<const N: usize>(
        rows: &[[i16; 24]; N],
        start: impl Fn(usize) -> usize,
        factors: &[i32; 16],
    ) -> i32 {
        let mut sums = [0; 16];
        for (y, row) in rows.iter().enumerate() {
            let row = &row[start(y)..][..16];
            for x in 0..16 {
                sums[x] += row[x];
            }
        }
        let (sums, mut costs) = (black_box(sums), [0; 4]);
        for (i, (&sum, factor)) in sums.iter().zip(factors).enumerate() {
            costs[i % 4] += i32::from(sum) * i32::from(sum) * factor;
        }
        black_box(costs.iter().sum())
    }

    let (mut rows, mut pairs, mut sums_of_rows) = ([[0; 24]; 8], [[0; 24]; 8], [[0; 24]; 4]);
    let (mut lines, mut columns) = ([0; 8], [0; 8]);
    for y in 0..8 {
        let (input, row) = (samples.row(y), &mut rows[y][8..16]);
        for x in 0..8 {
            row[x] = (input[x].to_u16() >> shift) as i16 - 128;
            sums_of_rows[y / 2][8 + x] += row[x];
            columns[x] += row[x];
        }
        let pairs = &mut pairs[y][8..12];
        for x in 0..4 {
            pairs[x] = row[2 * x] + row[2 * x + 1];
        }
        lines[y] = pairs.iter().sum();
    }
    let square = |sums: [i16; 8]| {
        let sums = black_box(sums).map(i32::from);
        black_box(sums.iter().map(|sum| sum * sum).sum::<i32>()) * 105
    };
    // Nothing is known about the numbers behind a black box. Otherwise, the compiler would try to
    // find something better than vectors, which is slower.
    let (rows, pairs, sums_of_rows) = black_box((&rows, &pairs, &sums_of_rows));
    let (long, short) = black_box((&LONG, &SHORT));
    [
        cost(rows, |y| 8 - y, long),
        cost(pairs, |y| 8 - y, short),
        square(lines),
        cost(pairs, |y| 1 + y, short),
        cost(rows, |y| 1 + y, long),
        cost(sums_of_rows, |y| 5 + y, short),
        square(columns),
        cost(sums_of_rows, |y| 8 - y, short),
    ]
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

    fn block_size(&self) -> (usize, usize) {
        (8 >> self.shifts.0, 8 >> self.shifts.1)
    }

    /// Filters blocks of an area in the row at `y`, in luma or both color planes.
    fn apply<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        y: usize,
        blocks: &mut [Place],
        kernels: &[Kernel],
        inputs: &[Grid<T>],
        outputs: &mut [Grid<T, D>],
    ) {
        match (inputs, outputs) {
            ([luma], [output]) => self.apply_to(y, blocks, kernels, [luma], [output]),
            ([u, v], [new_u, new_v]) => self.apply_to(y, blocks, kernels, [u, v], [new_u, new_v]),
            _ => unreachable!("there are always two color planes"),
        }
    }

    fn apply_to<T: Sample, D: DerefMut<Target = [T]>, const PLANES: usize>(
        &self,
        y: usize,
        blocks: &mut [Place],
        kernels: &[Kernel],
        inputs: [&Grid<T>; PLANES],
        outputs: [&mut Grid<T, D>; PLANES],
    ) {
        let (Some(first), Some(last)) = (blocks.first(), blocks.last()) else { return };
        let (width, height) = self.block_size();
        let (start, end) = (first.x, last.x + width);
        // The filter also looks at the samples around the blocks.
        if start > 0 && end < self.width && y > 0 && y + height < self.height {
            let samples = inputs.map(|input| (input.data(), input.stride()));
            let mut outputs = outputs.map(|output| {
                let stride = output.stride();
                (output.tail_mut(y, 0), stride)
            });
            self.filter(blocks, kernels, &samples, inputs[0].index(y, 0), &mut outputs);
            return;
        }

        let copies = inputs.map(|input| self.surroundings(input, y, start..end));
        let (mut results, place) = (copies, REACH * STRIDE + REACH);
        blocks.iter_mut().for_each(|block| block.x -= start);
        let samples = copies.each_ref().map(|copy| (&copy[..], STRIDE));
        let mut places = results.each_mut().map(|result| (&mut result[place..], STRIDE));
        self.filter(blocks, kernels, &samples, place, &mut places);
        for (result, output) in results.iter().zip(outputs) {
            for (row, result) in (y..y + height).zip(result[place..].chunks(STRIDE)) {
                for (sample, &result) in output.row_mut(row, start..end).iter_mut().zip(result) {
                    *sample = T::new(result.into());
                }
            }
        }
    }

    /// Copies blocks at the edge of the frame with the samples around them. Places outside of the
    /// frame are marked.
    fn surroundings<T: Sample>(
        &self,
        input: &Grid<T>,
        y: usize,
        columns: Range<usize>,
    ) -> [u16; 12 * STRIDE] {
        let (_, height) = self.block_size();
        let mut result = [OUTSIDE; 12 * STRIDE];
        let (start, end) = (columns.start.saturating_sub(REACH), columns.end + REACH);
        for row in y.saturating_sub(REACH)..(y + height + REACH).min(self.height) {
            let place = (row + REACH - y) * STRIDE + start + REACH - columns.start;
            let samples = input.row(row, start..end.min(self.width));
            for (result, sample) in result[place..].iter_mut().zip(samples) {
                *result = sample.to_u16();
            }
        }
        result
    }

    /// Filters blocks in a row that starts at `place`.
    fn filter<T: Sample>(
        &self,
        blocks: &[Place],
        kernels: &[Kernel],
        inputs: &[Samples<T>],
        place: usize,
        outputs: &mut [SamplesMut<T>],
    ) {
        let (width, height) = self.block_size();
        if self.strength.primary == 0 {
            let constraint = kernels[0].secondary;
            for blocks in blocks.chunk_by(|a, b| a.x + width == b.x) {
                let (x, size) = (blocks[0].x, (blocks.len() * width, height));
                for (input, (output, stride)) in inputs.iter().zip(&mut *outputs) {
                    let output = (&mut output[x..], *stride);
                    filter_lines(constraint, *input, place + x, output, size);
                }
            }
        } else if let (4, [u, v], [new_u, new_v]) = (width, inputs, &mut *outputs) {
            // Blocks this small are filtered in both planes at once.
            for y in (0..height).step_by(4) {
                let outputs = [&mut *new_u, new_v]
                    .map(|(output, stride)| (&mut output[y * *stride..], *stride));
                filter_blocks(blocks, kernels, [*u, *v], place + y * u.1, outputs, [(); 4]);
            }
        } else {
            for (input, (output, stride)) in inputs.iter().zip(outputs) {
                filter_blocks(blocks, kernels, [*input], place, [(output, *stride)], [(); 8]);
            }
        }
    }

    /// Where a block is in its row, and how to filter it.
    fn place(&self, block: &Block) -> Place {
        let (_, x) = block.place(self.shifts);
        Place { x, direction: self.direction(block), kernel: block.clarity }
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

    /// How to filter all blocks with the same clarity.
    pub fn kernel_for(&self, clarity: usize) -> Kernel {
        let shift = self.bit_depth - 8;
        let mut primary = i32::from(self.strength.primary) << shift;
        let secondary = i32::from(self.strength.secondary) << shift;
        if self.is_luma {
            // Weaker where there is no clear direction
            primary = if clarity == 0 { 0 } else { (primary * (3 + clarity as i32) + 8) >> 4 };
        }
        Kernel::new([primary, secondary], self.damping, self.bit_depth)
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

/// How to filter blocks. The direction is apart from this.
#[derive(Clone, Copy)]
pub(crate) struct Kernel {
    /// For samples along the lines in the block.
    pub primary: Constraint,
    /// The factors for the closest samples along the lines, and for the next ones.
    pub primary_taps: (i16, i16),
    /// For samples in the two directions between the lines and those across them.
    pub secondary: Constraint,
}

impl Kernel {
    /// The first strength is for samples along the lines, and the second one for all others.
    pub fn new(strengths: [i32; 2], damping: u8, bit_depth: u8) -> Self {
        let shift = bit_depth - 8;
        let [primary, secondary] =
            strengths.map(|strength| Constraint::new(strength, u32::from(damping + shift)));
        let primary_taps = if strengths[0] >> shift & 1 == 0 { (4, 2) } else { (3, 3) };
        Kernel { primary, primary_taps, secondary }
    }

    /// Whether this changes anything.
    fn is_used(&self) -> bool {
        self.primary.threshold > 0 || self.secondary.threshold > 0
    }
}

/// A block in a row.
#[derive(Clone, Copy)]
struct Place {
    /// The column of the first sample.
    x: usize,
    direction: usize,
    /// Which of the kernels is for this block.
    kernel: usize,
}

/// An array, and the distance between its rows.
type Samples<'a, T> = (&'a [T], usize);
type SamplesMut<'a, T> = (&'a mut [T], usize);

dispatch! {
    /// Filters blocks in a row that starts at `place`, along the lines in them. Those with 8 rows and
    /// columns are in one plane, and those with 4 are in both color planes. The last argument is only
    /// there for its size.
    fn filter_blocks[T: Sample, const W: usize, const PLANES: usize](
        blocks: &[Place],
        kernels: &[Kernel],
        inputs: [Samples<T>; PLANES],
        place: usize,
        outputs: [SamplesMut<T>; PLANES],
        _size: [(); W],
    ) = blocks_with_lines;

    /// Filters neighboring blocks at once. Only the two closest samples in rows and columns have an
    /// influence.
    fn filter_lines[T: Sample](
        constraint: Constraint,
        input: Samples<T>,
        place: usize,
        output: SamplesMut<T>,
        size: (usize, usize),
    ) = lines_of_any_kind;
}

#[inline(always)]
fn blocks_with_lines<S: Simd, T: Sample, const W: usize, const PLANES: usize>(
    simd: S,
    blocks: &[Place],
    kernels: &[Kernel],
    inputs: [Samples<T>; PLANES],
    place: usize,
    outputs: [SamplesMut<T>; PLANES],
    _: [(); W],
) {
    let (Some(first), Some(last)) = (blocks.first(), blocks.last()) else { return };
    // Only the primary part of the kernels is different, and only for luma. Blocks with 4 columns are
    // always color.
    let first = kernels[first.kernel];
    let width = last.x + W;
    let distances = Distances::new(inputs[0].1, &OFFSETS);
    let input = Strip::new(inputs, place, width, W);
    let mut output = StripMut::new(outputs, width, W);
    macro_rules! filter {
        ($numbers:expr, $has_secondary:literal) => {
            for block in blocks {
                filter_block::<_, T, W, PLANES, $has_secondary>(
                    $numbers,
                    if W == 4 { first } else { kernels[block.kernel] },
                    block.direction,
                    &distances,
                    input.block(block.x),
                    output.block(block.x),
                );
            }
        };
        ($numbers:expr) => {
            if first.secondary.threshold > 0 {
                filter!($numbers, true)
            } else {
                filter!($numbers, false)
            }
        };
    }
    // Larger vectors are slower, because it takes more steps to put rows together.
    let simd = simd.eight();
    if T::IS_BYTE {
        filter!(InBytes(simd));
    } else {
        filter!(InShorts(simd));
    }
}

#[inline(always)]
fn lines_of_any_kind<S: Simd, T: Sample>(
    simd: S,
    constraint: Constraint,
    input: Samples<T>,
    place: usize,
    (output, stride): SamplesMut<T>,
    (width, height): (usize, usize),
) {
    let mut start = 0;
    macro_rules! filter {
        ($numbers:expr, $length:expr) => {{
            let input = LinesAround::new(input, place + start, $length, height);
            let length = (width - start).min($length);
            let output = LinesMut::new((&mut output[start..], stride), length, height);
            filter_part($numbers, constraint, input, output, height);
            start += $length;
        }};
    }
    while start < width {
        let rest = width - start;
        if T::IS_BYTE {
            if rest > 16 {
                filter!(InBytes(simd.eight()), 32);
            } else {
                filter!(InBytes(simd.four()), 16);
            }
        } else if rest > 8 {
            filter!(InShorts(simd.eight()), 16);
        } else {
            filter!(InShorts(simd.four()), 8);
        }
    }
}

/// How the filter computes with the samples in a vector.
trait Numbers: Copy {
    type Vector: Copy + Add<Output = Self::Vector> + Sub<Output = Self::Vector>;
    /// How many samples a vector has.
    const LENGTH: usize;

    fn zero(self) -> Self::Vector;
    /// Loads as many samples as there is room for.
    fn load<T: Short>(self, samples: &[T]) -> Self::Vector;
    /// The same for several rows of a block.
    fn load_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Self::Vector;
    /// Stores as many samples as there is room for.
    fn store<T: Short>(self, samples: Self::Vector, output: &mut [T]);
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        samples: Self::Vector,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    );
    fn min(self, samples: Self::Vector, others: Self::Vector) -> Self::Vector;
    fn max(self, samples: Self::Vector, others: Self::Vector) -> Self::Vector;
    /// The influence of other samples.
    fn influence(
        self,
        constraint: Constraint,
        samples: Self::Vector,
        others: Self::Vector,
    ) -> Self::Vector;
    /// Changes samples. `sums` has the influence of the closest samples along the lines and of the
    /// next ones, and then the same for the other directions.
    fn change<const PRIMARY: bool, const SECONDARY: bool>(
        self,
        samples: Self::Vector,
        sums: [Self::Vector; 4],
        primary_taps: (i16, i16),
    ) -> Self::Vector;
}

/// Computes with 16 bits.
#[derive(Clone, Copy)]
struct InShorts<S>(S);

impl<S: Simd> Numbers for InShorts<S> {
    type Vector = S::Shorts;
    const LENGTH: usize = 2 * S::LANES;

    #[inline(always)]
    fn zero(self) -> S::Shorts {
        self.0.shorts(0)
    }

    #[inline(always)]
    fn load<T: Short>(self, samples: &[T]) -> S::Shorts {
        self.0.load_line(samples)
    }

    #[inline(always)]
    fn load_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> S::Shorts {
        self.0.load_rows(rows, y)
    }

    #[inline(always)]
    fn store<T: Short>(self, samples: S::Shorts, output: &mut [T]) {
        samples.store_start(output);
    }

    #[inline(always)]
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        samples: S::Shorts,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    ) {
        samples.store_rows(rows, y);
    }

    #[inline(always)]
    fn min(self, samples: S::Shorts, others: S::Shorts) -> S::Shorts {
        samples.min_unsigned(others)
    }

    #[inline(always)]
    fn max(self, samples: S::Shorts, others: S::Shorts) -> S::Shorts {
        samples.max(others)
    }

    #[inline(always)]
    fn influence(self, constraint: Constraint, samples: S::Shorts, others: S::Shorts) -> S::Shorts {
        let difference = others - samples;
        constraint.apply(self.0, difference, difference.abs())
    }

    #[inline(always)]
    fn change<const PRIMARY: bool, const SECONDARY: bool>(
        self,
        samples: S::Shorts,
        [near, far, near_across, far_across]: [S::Shorts; 4],
        primary_taps: (i16, i16),
    ) -> S::Shorts {
        let mut sum = add_secondary([near_across, far_across]);
        if PRIMARY {
            let primary = add_primary(self.0, [near, far], primary_taps);
            sum = if SECONDARY { primary + sum } else { primary };
        }
        change(self.0, samples, sum)
    }
}

/// Computes with 8 bits. The samples are 128 lower in vectors, so they are from -128 to 127. This is
/// enough because strengths are up to 15 along the lines and up to 4 in the other directions:
/// larger differences than 127 have no influence, and most sums fit.
#[derive(Clone, Copy)]
struct InBytes<S>(S);

impl<S: Simd> Numbers for InBytes<S> {
    type Vector = S::Bytes;
    const LENGTH: usize = 4 * S::LANES;

    #[inline(always)]
    fn zero(self) -> S::Bytes {
        self.0.bytes(0)
    }

    #[inline(always)]
    fn load<T: Short>(self, samples: &[T]) -> S::Bytes {
        self.0.load_bytes(samples) + self.0.bytes(128)
    }

    #[inline(always)]
    fn load_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> S::Bytes {
        self.0.load_rows_of_bytes(rows, y) + self.0.bytes(128)
    }

    #[inline(always)]
    fn store<T: Short>(self, samples: S::Bytes, output: &mut [T]) {
        (samples + self.0.bytes(128)).store_start(output);
    }

    #[inline(always)]
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        samples: S::Bytes,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    ) {
        (samples + self.0.bytes(128)).store_rows(rows, y);
    }

    #[inline(always)]
    fn min(self, samples: S::Bytes, others: S::Bytes) -> S::Bytes {
        samples.min(others)
    }

    #[inline(always)]
    fn max(self, samples: S::Bytes, others: S::Bytes) -> S::Bytes {
        samples.max(others)
    }

    #[inline(always)]
    fn influence(self, constraint: Constraint, samples: S::Bytes, others: S::Bytes) -> S::Bytes {
        let difference = others.subtract_and_limit(samples);
        let size = difference.abs();
        let threshold = self.0.bytes(constraint.threshold as u8);
        let limit = threshold.reduce(size.shift_right_unsigned(constraint.shift));
        limit.min_unsigned(size).negate_with(difference)
    }

    #[inline(always)]
    fn change<const PRIMARY: bool, const SECONDARY: bool>(
        self,
        samples: S::Bytes,
        [near, far, near_across, far_across]: [S::Bytes; 4],
        primary_taps: (i16, i16),
    ) -> S::Bytes {
        let InBytes(simd) = self;
        // The factors are 4 and 2, or 3 and 3. The sum fits without the 2 or 3 that both have in
        // common.
        let is_twice = primary_taps.0 != primary_taps.1;
        let primary = near + near.and(simd.bytes(if is_twice { 255 } else { 0 })) + far;
        let secondary = near_across + near_across + far_across;
        if PRIMARY && SECONDARY {
            let mut changes = primary.mix(secondary, [if is_twice { 2 } else { 3 }, 1]);
            for sum in &mut changes {
                *sum = divide(simd, *sum);
            }
            return samples.add_and_limit(S::Bytes::pack(changes));
        }
        // Rounds the absolute values, because there is no signed shift for bytes.
        let (sum, size, bits) = if PRIMARY {
            let size = primary.abs();
            let half = size.and(simd.bytes(if is_twice { 0 } else { 255 }));
            // The result is `(2 * size + 8) / 16`, or the same with 3.
            (primary, size + half.average(simd.bytes(7)), 3)
        } else {
            (secondary, secondary.abs() + simd.bytes(8), 4)
        };
        samples + size.shift_right_unsigned(bits).negate_with(sum)
    }
}

/// Filters a block, which can be in several planes. If only samples along the lines have an influence,
/// the result always stays between them, so their range is not needed.
#[inline(always)]
fn filter_block<
    N: Numbers,
    T: Sample,
    const W: usize,
    const PLANES: usize,
    const SECONDARY: bool,
>(
    numbers: N,
    kernel: Kernel,
    direction: usize,
    distances: &Distances<8, 2>,
    input: Surroundings<T, W, PLANES>,
    mut output: RowsMut<T, W, PLANES>,
) {
    let [along, across, other_across] = [0, 2, 6].map(|turn| (direction + turn) % 8);
    let rows = N::LENGTH / W;
    macro_rules! filter_rows {
        ($y:expr) => {
            let y = $y;
            let samples = numbers.load_rows(input.block(), y);
            // The range of all samples that have an influence
            let (mut min, mut max) = (samples, samples);
            // The influence of the samples on both sides
            macro_rules! influence {
                ($constraint:expr, $number:expr) => {{
                    let [others, turned] = input.on_both_sides(distances, $number);
                    let (others, turned) =
                        (numbers.load_rows(others, y), numbers.load_rows(turned, y));
                    if SECONDARY {
                        min = numbers.min(min, numbers.min(others, turned));
                        max = numbers.max(max, numbers.max(others, turned));
                    }
                    numbers.influence($constraint, samples, others)
                        + numbers.influence($constraint, samples, turned)
                }};
            }
            let mut sums = [numbers.zero(); 4];
            sums[0] = influence!(kernel.primary, (along, 0));
            sums[1] = influence!(kernel.primary, (along, 1));
            if SECONDARY {
                sums[2] = influence!(kernel.secondary, (across, 0))
                    + influence!(kernel.secondary, (other_across, 0));
                sums[3] = influence!(kernel.secondary, (across, 1))
                    + influence!(kernel.secondary, (other_across, 1));
            }
            let mut result = numbers.change::<true, SECONDARY>(samples, sums, kernel.primary_taps);
            if SECONDARY {
                result = numbers.min(numbers.max(result, min), max);
            }
            numbers.store_rows(result, &mut output, y);
        };
    }
    // The compiler makes much slower code for a loop, because it wants to count with a pointer for
    // each place.
    macro_rules! repeat {
        ($($step:literal)*) => { $(if $step * rows < W * PLANES { filter_rows!($step * rows); })* };
    }
    repeat!(0 1 2 3);
}

/// Filters a part of [`filter_lines`] that has room in a vector.
#[inline(always)]
fn filter_part<N: Numbers, T: Sample>(
    numbers: N,
    constraint: Constraint,
    input: LinesAround<T>,
    mut output: LinesMut<T>,
    height: usize,
) {
    macro_rules! load {
        ($y:expr, $x:expr; $line:expr) => {
            numbers.load(input.at(Offset::new($y, $x)).line($line))
        };
    }
    macro_rules! influence {
        ($samples:expr, $others:expr) => {
            numbers.influence(constraint, $samples, $others)
        };
    }
    let above = load!(-1, 0; 0);
    let (mut samples, mut below) = (load!(0, 0; 0), load!(1, 0; 0));
    // The influence of each line on the one above it is the same as that in the other direction, but
    // with the opposite sign. So it is only computed once, and the same for the line after the next.
    let mut last_near = influence!(above, samples);
    let mut last_far = [influence!(load!(-2, 0; 0), samples), influence!(above, below)];
    for y in 0..height {
        let next = load!(2, 0; y);
        let (near, far) = (influence!(samples, below), influence!(samples, next));
        let near_sum = near - last_near
            + influence!(samples, load!(0, 1; y))
            + influence!(samples, load!(0, -1; y));
        let far_sum = far - last_far[0]
            + influence!(samples, load!(0, 2; y))
            + influence!(samples, load!(0, -2; y));
        let zero = numbers.zero();
        let result =
            numbers.change::<false, true>(samples, [zero, zero, near_sum, far_sum], (0, 0));
        numbers.store(result, output.line(y));
        (samples, below) = (below, next);
        (last_near, last_far) = (near, [last_far[1], far]);
    }
}

/// Finds the samples around each sample of a block in one direction: the closest ones on both
/// sides, and the next ones.
#[inline(always)]
pub(crate) fn neighbors<'a, T: Copy, const W: usize, const B: usize>(
    input: &Surroundings<'a, T, W, B>,
    direction: usize,
) -> [Rows<'a, T, W, B>; 4] {
    let [near, far] = OFFSETS[direction % 8];
    [near, near.turned(), far, far.turned()].map(|offset| input.at(offset))
}

/// Adds up the influence of the closest samples along the lines, and of the next ones.
#[inline(always)]
pub(crate) fn add_primary<S: Simd>(simd: S, sums: [S::Shorts; 2], taps: (i16, i16)) -> S::Shorts {
    sums[0].multiply(simd.shorts(taps.0)) + sums[1].multiply(simd.shorts(taps.1))
}

/// The same for the other directions, where the closest samples count twice.
#[inline(always)]
pub(crate) fn add_secondary<V: Shorts>(sums: [V; 2]) -> V {
    sums[0] + sums[0] + sums[1]
}

/// Changes samples by the sum of all influences, which is 16 times as large.
#[inline(always)]
pub(crate) fn change<S: Simd>(simd: S, samples: S::Shorts, sum: S::Shorts) -> S::Shorts {
    samples + divide(simd, sum)
}

/// Divides by 16, and rounds.
#[inline(always)]
fn divide<S: Simd>(simd: S, sum: S::Shorts) -> S::Shorts {
    (sum + sum.shift_right(15)).multiply_high(simd.shorts(1 << 11))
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
    pub(crate) const STRIDE: usize = 80;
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
    pub(crate) fn slow_filter(
        kernel: &Kernel,
        direction: usize,
        input: &[u16],
        place: usize,
    ) -> u16 {
        let sample = i32::from(input[place]);
        let (mut sum, mut min, mut max) = (0, sample, sample);
        for (k, sign, turn) in (0..12).map(|i| (i % 2, [-1, 1][i / 2 % 2], [0, 2, 6][i / 4])) {
            let (y, x) = OFFSETS[(direction + turn) % 8][k].position();
            let other = input[place.wrapping_add_signed(sign * (y * STRIDE as isize + x))];
            if other == OUTSIDE {
                continue;
            }
            let other = i32::from(other);
            (min, max) = (min.min(other), max.max(other));
            let (constraint, tap) = match turn {
                0 => (kernel.primary, [kernel.primary_taps.0, kernel.primary_taps.1][k]),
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
                assert_eq!(compare_directions(simd, rows, shift), expected);
            }
            with_all_vectors!(check(rows, bit_depth - 8, expected));
        }
    }

    /// Compares samples with those that [`slow_filter`] makes of some blocks.
    fn compare<T: Sample>(
        (output, stride): Samples<T>,
        input: &[T],
        blocks: &[Place],
        kernels: &[Kernel],
        (width, height): (usize, usize),
    ) {
        let input: Vec<_> = input.iter().map(|sample| sample.to_u16()).collect();
        let mut expected = vec![0; output.len()];
        for &Place { x, direction, kernel } in blocks {
            for (y, x) in (0..height).flat_map(|y| (x..x + width).map(move |x| (y, x))) {
                let place = PLACE + y * STRIDE + x;
                expected[y * stride + x] = slow_filter(&kernels[kernel], direction, &input, place);
            }
        }
        for (i, (sample, expected)) in output.iter().zip(expected).enumerate() {
            assert_eq!(sample.to_u16(), expected, "row {}, column {}", i / stride, i % stride);
        }
    }

    #[test]
    fn blocks_match_formula() {
        // The last argument is only there to choose the size.
        fn check<S: Simd, T: Sample, const W: usize, const PLANES: usize>(
            simd: S,
            blocks: [Place; 3],
            kernels: &[Kernel],
            inputs: [&[T]; PLANES],
            size: [(); W],
        ) {
            let mut outputs = inputs.map(|_| vec![T::default(); 8 * 30]);
            let samples = inputs.map(|input| (input, STRIDE));
            let places = outputs.each_mut().map(|output| (&mut output[..], 30));
            blocks_with_lines(simd, &blocks, kernels, samples, PLACE, places, size);
            for (input, output) in inputs.into_iter().zip(&outputs) {
                compare((output, 30), input, &blocks, kernels, (W, W));
            }
        }

        let mut random = Random::new(1);
        for i in 0..600 {
            let bit_depth = [8, 10, 12][i % 3];
            let primary = 1 + random.below(15) as i32;
            let secondary = [0, 1, 2, 4][random.below(4)];
            let damping = 2 + random.below(5) as u8;
            // Blocks without a clear direction have a weaker filter along the lines, or none.
            let weaker = random.below(primary as usize + 1) as i32;
            let kernels = [0, weaker, primary].map(|primary| {
                let strengths = [primary, secondary].map(|strength| strength << (bit_depth - 8));
                Kernel::new(strengths, damping, bit_depth)
            });
            let blocks = [0, 8, 20].map(|x| Place {
                x,
                direction: random.below(8),
                kernel: random.below(kernels.len()),
            });
            let color = blocks.map(|block| Place { kernel: blocks[0].kernel, ..block });
            let inputs = [(); 2].map(|()| surroundings(bit_depth, &mut random));
            let [u, v] = &inputs;
            with_all_vectors!(check(blocks, &kernels, [u], [(); 8]));
            with_all_vectors!(check(color, &kernels, [u, v], [(); 4]));
            if bit_depth == 8 && !inputs.concat().contains(&OUTSIDE) {
                let inputs = inputs.each_ref().map(|input| to_bytes(input));
                let [u, v] = &inputs;
                with_all_vectors!(check(blocks, &kernels, [u], [(); 8]));
                with_all_vectors!(check(color, &kernels, [u, v], [(); 4]));
            }
        }
    }

    fn to_bytes(samples: &[u16]) -> Vec<u8> {
        samples.iter().map(|&sample| sample as u8).collect()
    }

    #[test]
    fn whole_lines_match_formula() {
        fn check<S: Simd, T: Sample>(simd: S, kernel: Kernel, input: &[T], size: (usize, usize)) {
            let mut output = vec![T::default(); 8 * 70];
            let samples = (input, STRIDE);
            lines_of_any_kind(simd, kernel.secondary, samples, PLACE, (&mut output, 70), size);
            let block = Place { x: 0, direction: 0, kernel: 0 };
            compare((&output, 70), input, &[block], &[kernel], size);
        }

        let mut random = Random::new(1);
        for i in 0..400 {
            let bit_depth = [8, 10, 12][i % 3];
            let input = surroundings(bit_depth, &mut random);
            let strength = [1, 2, 4][random.below(3)] << (bit_depth - 8);
            let kernel = Kernel::new([0, strength], 2 + random.below(5) as u8, bit_depth);
            let size = (4 + 4 * random.below(16), [4, 8][random.below(2)]);
            with_all_vectors!(check(kernel, &input, size));
            if bit_depth == 8 && !input.contains(&OUTSIDE) {
                with_all_vectors!(check(kernel, &to_bytes(&input), size));
            }
        }
    }
}
