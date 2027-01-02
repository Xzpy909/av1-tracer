//! The constrained directional enhancement filter (CDEF): removes noise around edges while
//! following their direction.

mod directions;
mod whole;

pub(crate) use directions::find_directions;

use crate::block::BlockSize;
use crate::grid::Grid;
use crate::header::{CdefStrength, FrameHeader, SequenceHeader};
use crate::sample::Sample;
use crate::simd::{
    dispatch, Bytes, Distances, LinesAround, LinesMut, Offset, Rows, RowsMut, Short, Shorts, Simd,
    Strip, StripMut, Surroundings,
};
use std::ops::{Add, DerefMut, Range, Sub};
use whole::{filter_whole, Strips};

/// How far the filter looks, in samples.
pub(crate) const REACH: usize = 2;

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

/// The directional filters of a frame.
pub(crate) struct DirectionFilters {
    /// Those for luma, and those for both color planes.
    planes: Vec<PlaneFilters>,
    /// Whether the direction of lines is needed for blocks with each strength.
    has_lines: [bool; 8],
}

impl DirectionFilters {
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader) -> Self {
        let planes = 0..sequence.planes().min(2);
        let planes: Vec<_> =
            planes.map(|plane| PlaneFilters::new(sequence, header, plane)).collect();
        let has_lines = |i: usize| planes.iter().any(|plane| plane.kinds[i].is_along_lines());
        DirectionFilters { has_lines: std::array::from_fn(has_lines), planes }
    }
}

/// Filters some rows of luma samples, and the same part of the other planes. If `is_copy` is set, the
/// outputs already have the samples of the input. Otherwise those that stay the same are copied.
pub(crate) fn filter_directions<T: Sample, D: DerefMut<Target = [T]>>(
    frame: &CodedFrame,
    filters: &DirectionFilters,
    rows: Range<usize>,
    inputs: &[Grid<T>],
    outputs: &mut [Grid<T, D>],
    is_copy: bool,
) {
    let columns = frame.header.size.mi_cols;
    let has_lines = |block: &Block| filters.has_lines[block.strength];
    let mut blocks = Vec::with_capacity(columns.div_ceil(2));
    for row in (rows.start / 4..rows.end / 4).step_by(2) {
        blocks.clear();
        for column in (0..columns).step_by(16) {
            if let Ok(strength) = usize::try_from(frame.choices[(row / 16, column / 16)]) {
                add_blocks(frame, row, column, strength, &mut blocks);
            }
        }
        for blocks in blocks.chunk_by_mut(|a, b| has_lines(a) == has_lines(b)) {
            if has_lines(&blocks[0]) {
                find_directions(blocks, &inputs[0], frame.sequence.info.bit_depth);
            }
        }
        for (i, filters) in filters.planes.iter().enumerate() {
            let planes = if i == 0 { 0..1 } else { 1..inputs.len() };
            let (inputs, outputs) = (&inputs[planes.clone()], &mut outputs[planes]);
            if !is_copy {
                filters.copy_others(row, &blocks, inputs, outputs);
            }
            filters.apply(row, &blocks, inputs, outputs);
        }
    }
}

/// The filters for luma or for both color planes, which have the same.
struct PlaneFilters {
    /// For each strength in the header.
    kinds: [Kind; 8],
    /// For each strength and clarity. The last clarities do not exist.
    kernels: [[Kernel; 16]; 8],
    /// The direction of the filter for each strength and each direction of lines in a block.
    directions: [[u8; 8]; 8],
    shifts: (usize, usize),
    /// The size of the plane in samples.
    width: usize,
    height: usize,
}

impl PlaneFilters {
    fn new(sequence: &SequenceHeader, header: &FrameHeader, plane: usize) -> Self {
        let strengths = if plane == 0 { &header.cdef.luma } else { &header.cdef.chroma };
        let filters = strengths.map(|strength| Filter::new(sequence, header, plane, strength));
        let kernels = |filter: &Filter| std::array::from_fn(|clarity| filter.kernel_for(clarity));
        let (shifts, size) = (sequence.shifts(plane), &header.size);
        PlaneFilters {
            kinds: filters.each_ref().map(Filter::kind),
            kernels: filters.each_ref().map(kernels),
            directions: filters.each_ref().map(Filter::directions),
            shifts,
            width: (size.mi_cols * 4) >> shifts.0,
            height: (size.mi_rows * 4) >> shifts.1,
        }
    }

    fn kind(&self, block: &Block) -> Kind {
        self.kinds[block.strength & 7]
    }

    /// The column where a block starts in this plane.
    fn column(&self, block: &Block) -> usize {
        block.place(self.shifts).1
    }

    /// Copies all samples of a row of blocks that stay the same. Copying long parts at once is
    /// faster, so an area of 64 luma samples is only left out if all of its blocks are filtered.
    fn copy_others<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        row: usize,
        blocks: &[Block],
        inputs: &[Grid<T>],
        outputs: &mut [Grid<T, D>],
    ) {
        let rows = (row * 4) >> self.shifts.1..((row + 2) * 4) >> self.shifts.1;
        let mut copy = |columns: Range<usize>| {
            if !columns.is_empty() {
                for (input, output) in inputs.iter().zip(&mut *outputs) {
                    rows.clone().for_each(|row| output.copy_row(input, row, columns.clone()));
                }
            }
        };
        let (mut start, length, width) = (0, 64 >> self.shifts.0, 8 >> self.shifts.0);
        for blocks in blocks.chunk_by(|a, b| a.column / 16 == b.column / 16) {
            let first = self.column(&blocks[0]) / length * length;
            let end = self.width.min(first + length);
            if self.kind(&blocks[0]) != Kind::None && blocks.len() * width == end - first {
                copy(start..first);
                start = end;
            }
        }
        copy(start..self.width);
    }

    /// Filters the blocks of a row.
    fn apply<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        row: usize,
        blocks: &[Block],
        inputs: &[Grid<T>],
        outputs: &mut [Grid<T, D>],
    ) {
        match (self.shifts.0, inputs, outputs) {
            // Small blocks are filtered in both color planes at once.
            (1, [u, v], [new_u, new_v]) => {
                self.apply_to(row, blocks, [u, v], [new_u, new_v], [(); 4]);
            }
            (_, inputs, outputs) => {
                for (input, output) in inputs.iter().zip(outputs) {
                    self.apply_to(row, blocks, [input], [output], [(); 8]);
                }
            }
        }
    }

    /// The last argument is only there for its size.
    fn apply_to<T: Sample, D: DerefMut<Target = [T]>, const W: usize, const PLANES: usize>(
        &self,
        row: usize,
        blocks: &[Block],
        inputs: [&Grid<T>; PLANES],
        mut outputs: [&mut Grid<T, D>; PLANES],
        size: [(); W],
    ) {
        // Blocks at the edges of the frame are apart from the others, because they need more steps.
        let first = blocks.partition_point(|block| self.column(block) == 0);
        let last = blocks.partition_point(|block| self.column(block) + W < self.width).max(first);
        let (y, height) = ((row * 4) >> self.shifts.1, 8 >> self.shifts.1);
        // Blocks with less columns than rows are filtered in two parts.
        for y in (y..y + height).step_by(W) {
            let (edges, others) = if y == 0 || y + W == self.height {
                ([blocks, &[]], &[][..])
            } else {
                ([&blocks[..first], &blocks[last..]], &blocks[first..last])
            };
            let place = inputs[0].index(y, 0);
            let inputs = inputs.map(|input| (input.data(), input.stride()));
            let mut outputs = outputs.each_mut().map(|output| {
                let stride = output.stride();
                (output.tail_mut(y, 0), stride)
            });
            if edges.iter().any(|blocks| !blocks.is_empty()) {
                let outputs = outputs.each_mut().map(|(output, stride)| (&mut output[..], *stride));
                filter_edges(self, y, edges, inputs, place, outputs, size);
            }
            filter_row(self, others, inputs, place, outputs, size);
        }
    }
}

/// Which samples have an influence in a filter.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    None,
    /// Only those above, below and next to a sample.
    Across,
    /// Only those along the lines in a block.
    Along,
    /// Those along the lines, and those in the directions between these and the ones across them.
    Both,
}

impl Kind {
    fn is_along_lines(self) -> bool {
        matches!(self, Kind::Along | Kind::Both)
    }
}

/// Collects the blocks of 8x8 luma samples in a row that the filter does not leave out. The
/// position is in units of 4 luma samples. The row ends with an area of 64x64 samples, in which all
/// blocks have the same strength.
pub(crate) fn add_blocks(
    frame: &CodedFrame,
    row: usize,
    column: usize,
    strength: usize,
    blocks: &mut Vec<Block>,
) {
    let count = (frame.header.size.mi_cols - column).div_ceil(2).min(8);
    let mut bits = frame.blocks.0[(row / 2, column / 16)] & (0xff >> (8 - count));
    while bits != 0 {
        let column = column + 2 * bits.trailing_zeros() as usize;
        blocks.push(Block::new(row, column, strength));
        bits &= bits - 1;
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
    /// Which of the strengths in the header it has.
    strength: usize,
}

/// One more than the largest value of `Block::clarity`.
pub(crate) const CLARITIES: usize = 14;

impl Block {
    /// A block whose direction is not known yet. The position is in units of 4 luma samples.
    fn new(row: usize, column: usize, strength: usize) -> Self {
        Block { row, column, direction: 0, clarity: 0, strength }
    }

    /// The position in a plane, in samples.
    pub fn place(&self, (shift_x, shift_y): (usize, usize)) -> (usize, usize) {
        ((self.row * 4) >> shift_y, (self.column * 4) >> shift_x)
    }

    /// Its luma samples, and those to the right if there are more columns.
    fn samples<'a, T, const W: usize>(&self, luma: &'a Grid<T>) -> Rows<'a, T, W>
    where
        T: Copy,
    {
        let (y, x) = self.place((0, 0));
        Rows::new((luma.tail(y, x), luma.stride()), 8)
    }
}

/// A filter with some strength in a plane.
pub(crate) struct Filter {
    strength: CdefStrength,
    damping: u8,
    bit_depth: u8,
    is_luma: bool,
    shifts: (usize, usize),
}

impl Filter {
    pub fn new(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        plane: usize,
        strength: CdefStrength,
    ) -> Self {
        Filter {
            strength,
            damping: header.cdef.damping - u8::from(plane > 0),
            bit_depth: sequence.info.bit_depth,
            is_luma: plane == 0,
            shifts: sequence.shifts(plane),
        }
    }

    fn kind(&self) -> Kind {
        match (self.strength.primary, self.strength.secondary) {
            (0, 0) => Kind::None,
            (0, _) => Kind::Across,
            (_, 0) => Kind::Along,
            _ => Kind::Both,
        }
    }

    /// The direction of the filter in a block.
    pub fn direction(&self, block: &Block) -> usize {
        self.directions()[block.direction].into()
    }

    /// The same for each direction of lines in luma. Lines become steeper if only the width of the
    /// plane is smaller. All are 0 if the filter has no strength along the lines.
    fn directions(&self) -> [u8; 8] {
        match self.shifts {
            _ if self.strength.primary == 0 => [0; 8],
            (1, 0) => [7, 0, 2, 4, 5, 6, 6, 6],
            _ => [0, 1, 2, 3, 4, 5, 6, 7],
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
        difference.limit_size(size, limit)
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
}

/// An array, and the distance between its rows.
type Samples<'a, T> = (&'a [T], usize);
type SamplesMut<'a, T> = (&'a mut [T], usize);

dispatch! {
    /// Filters blocks of a row that are not at an edge of the frame. Those with 8 rows and columns are
    /// in one plane, and those with 4 are in both color planes. The row starts at `place` in the
    /// inputs, and at the start of the outputs. The last argument is only there for its size.
    fn filter_row[T: Sample, const W: usize, const PLANES: usize](
        filters: &PlaneFilters,
        blocks: &[Block],
        inputs: [Samples<T>; PLANES],
        place: usize,
        outputs: [SamplesMut<T>; PLANES],
        _size: [(); W],
    ) = blocks_of_row;

    /// The same for blocks at the edges of the frame, in the row at `y`.
    fn filter_edges[T: Sample, const W: usize, const PLANES: usize](
        filters: &PlaneFilters,
        y: usize,
        blocks: [&[Block]; 2],
        inputs: [Samples<T>; PLANES],
        place: usize,
        outputs: [SamplesMut<T>; PLANES],
        _size: [(); W],
    ) = blocks_at_edges;
}

#[inline(always)]
fn blocks_of_row<S: Simd, T: Sample, const W: usize, const PLANES: usize>(
    simd: S,
    filters: &PlaneFilters,
    blocks: &[Block],
    inputs: [Samples<T>; PLANES],
    place: usize,
    outputs: [SamplesMut<T>; PLANES],
    _: [(); W],
) {
    let Some(last) = blocks.last() else { return };
    let width = filters.column(last) + W;
    let mut samples = RowOfSamples::<T, W, PLANES>::new(inputs, place, outputs, width);
    let kind = |block: &Block| filters.kind(block);
    let mut strips = Strips::EMPTY;
    let has_strips = S::HAS_STRIPS && T::IS_BYTE && W == 8 && PLANES == 1;
    let mut rest = blocks;
    while let Some(first) = rest.first() {
        let count = rest.iter().position(|block| kind(block) != kind(first)).unwrap_or(rest.len());
        let blocks;
        (blocks, rest) = rest.split_at(count);
        match kind(first) {
            Kind::None => {}
            // Neighbors are filtered at once, because that needs fewer steps.
            Kind::Across => {
                let is_next =
                    |a: &Block, b: &Block| a.column + 2 == b.column && a.strength == b.strength;
                for blocks in blocks.chunk_by(is_next) {
                    let constraint = filters.kernels[blocks[0].strength & 7][0].secondary;
                    let start = filters.column(&blocks[0]);
                    for plane in 0..PLANES {
                        let columns = start..start + blocks.len() * W;
                        let (input, output) = ((inputs[plane], place), &mut samples.output);
                        lines_of_any_kind(simd, constraint, input, output, plane, columns, W);
                    }
                }
            }
            kind if has_strips => {
                for block in blocks {
                    let column = filters.column(block);
                    let around = strips.around(simd, inputs[0], place, column);
                    let output = &mut samples.output.block::<W>(column);
                    filter_whole(simd, filters, block, kind, around, output);
                }
            }
            Kind::Along => {
                for block in blocks {
                    samples.filter::<_, false, false>(simd, filters, block, [0; 2]);
                }
            }
            Kind::Both => {
                for block in blocks {
                    samples.filter::<_, true, false>(simd, filters, block, [0; 2]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn blocks_at_edges<S: Simd, T: Sample, const W: usize, const PLANES: usize>(
    simd: S,
    filters: &PlaneFilters,
    y: usize,
    blocks: [&[Block]; 2],
    inputs: [Samples<T>; PLANES],
    place: usize,
    outputs: [SamplesMut<T>; PLANES],
    _: [(); W],
) {
    let width = filters.width;
    let mut samples = RowOfSamples::<T, W, PLANES>::new(inputs, place, outputs, width);
    let sides = |start, size| usize::from(start == 0) + 2 * usize::from(start + W == size);
    for blocks in blocks {
        for block in blocks {
            let edges = [sides(y, filters.height), sides(filters.column(block), width)];
            match filters.kind(block) {
                Kind::None => {}
                Kind::Along => samples.filter::<_, false, true>(simd, filters, block, edges),
                _ => samples.filter::<_, true, true>(simd, filters, block, edges),
            }
        }
    }
}

/// The samples of a row of blocks, before and after the filter.
struct RowOfSamples<'a, T, const W: usize, const PLANES: usize> {
    distances: Distances<8, 2>,
    input: Strip<'a, T, PLANES>,
    output: StripMut<'a, T, PLANES>,
}

impl<'a, T: Sample, const W: usize, const PLANES: usize> RowOfSamples<'a, T, W, PLANES> {
    #[inline(always)]
    fn new(
        inputs: [Samples<'a, T>; PLANES],
        place: usize,
        outputs: [SamplesMut<'a, T>; PLANES],
        width: usize,
    ) -> Self {
        RowOfSamples {
            distances: Distances::new(inputs[0].1, &OFFSETS),
            input: Strip::new(inputs, place, width, W),
            output: StripMut::new(outputs, width, W),
        }
    }

    /// Filters a block. The last argument tells at which edges of the frame it is, see [`Inside`].
    #[inline(always)]
    fn filter<S: Simd, const SECONDARY: bool, const AT_EDGE: bool>(
        &mut self,
        simd: S,
        filters: &PlaneFilters,
        block: &Block,
        [rows, columns]: [usize; 2],
    ) {
        let (x, strength) = (filters.column(block), block.strength & 7);
        let (input, mut output) = (self.input.block(x), self.output.block(x));
        let kernel = &filters.kernels[strength][block.clarity & 15];
        let direction = filters.directions[strength][block.direction & 7].into();
        let inside = [&Inside::<W>::ROWS[rows], &Inside::<W>::COLUMNS[columns]];
        macro_rules! filter {
            ($numbers:expr) => {
                filter_block::<_, _, W, PLANES, SECONDARY, AT_EDGE>(
                    $numbers,
                    kernel,
                    (direction, &self.distances),
                    inside,
                    input,
                    &mut output,
                )
            };
        }
        // Larger vectors are slower, because it takes more steps to put rows together.
        if S::IS_PORTABLE {
            filter!(InShorts(simd.four()));
        } else if T::IS_BYTE {
            filter!(InBytes::<_, false>(simd.eight()));
        } else {
            filter!(InShorts(simd.eight()));
        }
    }
}

/// Which samples around a block with `W` rows and columns are inside of the frame: 1 for those that
/// are, and 0 for the others. The first index has a bit for each side where the frame ends: 1 for the
/// first row or column of the block, and 2 for the last one. The second index is how many rows or
/// columns away the samples are, from 0 for -2 to 4 for 2.
struct Inside<const W: usize>;

impl<const W: usize> Inside<W> {
    const COLUMNS: [[[u8; 64]; 8]; 4] = Self::find(false);
    const ROWS: [[[u8; 64]; 8]; 4] = Self::find(true);

    const fn find(is_row: bool) -> [[[u8; 64]; 8]; 4] {
        let mut result = [[[0; 64]; 8]; 4];
        let mut i = 0;
        while i < 4 * 8 * 64 {
            let (sides, distance, sample) = (i / 512, i / 64 % 8, i % 64);
            // Vectors have one row of a block after the other. Small ones have two blocks.
            let place = distance + if is_row { sample / W % W } else { sample % W };
            let is_outside = sides & 1 > 0 && place < 2 || sides & 2 > 0 && place >= W + 2;
            result[sides][distance][sample] = !is_outside as u8;
            i += 1;
        }
        result
    }
}

/// Filters some columns of a plane at once. Only the two closest samples in rows and columns have an
/// influence.
#[inline(always)]
fn lines_of_any_kind<S: Simd, T: Sample, const PLANES: usize>(
    simd: S,
    constraint: Constraint,
    (input, place): (Samples<T>, usize),
    output: &mut StripMut<T, PLANES>,
    plane: usize,
    columns: Range<usize>,
    height: usize,
) {
    let mut start = columns.start;
    macro_rules! filter {
        ($numbers:expr, $length:expr) => {{
            let length = (columns.end - start).min($length);
            let input = LinesAround::new(input, place + start, $length, height);
            let output = output.lines(plane, start, length);
            filter_part($numbers, constraint, input, output, height);
            start += $length;
        }};
    }
    while start < columns.end {
        let rest = columns.end - start;
        if S::IS_PORTABLE {
            filter!(InShorts(simd.four()), 8);
        } else if T::IS_BYTE {
            if rest <= 16 {
                filter!(InBytes::<_, false>(simd.four()), 16);
            } else if S::HAS_STRIPS && constraint.has_table() {
                filter!(InBytes::<_, true>(simd), 64);
            } else {
                filter!(InBytes::<_, false>(simd.eight()), 32);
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
    /// Replaces the other samples for which one of two arrays has a zero by the samples. Then they
    /// have no influence. All other numbers in the arrays are 1.
    fn only_inside(
        self,
        samples: Self::Vector,
        others: Self::Vector,
        inside: [&[u8]; 2],
    ) -> Self::Vector;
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
    fn only_inside(self, samples: S::Shorts, others: S::Shorts, inside: [&[u8]; 2]) -> S::Shorts {
        let a = self.zero() - self.0.load_line(inside[0]);
        let b = self.zero() - self.0.load_line(inside[1]);
        samples + (others - samples).and(a).and(b)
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
/// larger differences than 127 have no influence, and most sums fit. With `TABLES`, the influence
/// comes from tables, see [`Constraint::has_table`].
#[derive(Clone, Copy)]
struct InBytes<S, const TABLES: bool>(S);

impl<S: Simd, const TABLES: bool> Numbers for InBytes<S, TABLES> {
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
    fn only_inside(self, samples: S::Bytes, others: S::Bytes, inside: [&[u8]; 2]) -> S::Bytes {
        let a = self.zero() - self.0.load_bytes(inside[0]);
        let b = self.zero() - self.0.load_bytes(inside[1]);
        samples + (others - samples).and(a).and(b)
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
        if TABLES {
            return difference.look_up_near(constraint.table());
        }
        let size = difference.abs();
        let threshold = self.0.bytes(constraint.threshold as u8);
        let limit = threshold.reduce(size.shift_right_unsigned(constraint.shift));
        difference.limit_size(size, limit)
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
/// the result always stays between them, so their range is not needed. `inside` is only used with
/// `AT_EDGE`, see [`Inside`].
#[inline(always)]
fn filter_block<
    N: Numbers,
    T: Sample,
    const W: usize,
    const PLANES: usize,
    const SECONDARY: bool,
    const AT_EDGE: bool,
>(
    numbers: N,
    kernel: &Kernel,
    (direction, distances): (usize, &Distances<8, 2>),
    inside: [&[[u8; 64]; 8]; 2],
    input: Surroundings<T, W, PLANES>,
    output: &mut RowsMut<T, W, PLANES>,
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
                    let (mut others, mut turned) =
                        (numbers.load_rows(others, y), numbers.load_rows(turned, y));
                    if AT_EDGE {
                        let (direction, number) = $number;
                        let (row, column) = OFFSETS[direction % 8][number % 2].position();
                        let inside = |row: isize, column: isize| {
                            let [rows, columns] = inside;
                            let (row, column) = ((2 + row) as usize, (2 + column) as usize);
                            [&rows[row & 7][y * W..], &columns[column & 7][y * W..]]
                        };
                        others = numbers.only_inside(samples, others, inside(row, column));
                        turned = numbers.only_inside(samples, turned, inside(-row, -column));
                    }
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
            numbers.store_rows(result, output, y);
        };
    }
    if N::LENGTH == 8 {
        // Portable vectors are so small that the code would become too large without a loop.
        for step in 0..W * PLANES / rows {
            filter_rows!(step * rows);
        }
        return;
    }
    // The compiler makes much slower code for a loop, because it wants to count with a pointer for
    // each place.
    macro_rules! repeat {
        ($($step:literal)*) => { $(if $step * rows < W * PLANES { filter_rows!($step * rows); })* };
    }
    repeat!(0 1 2 3);
}

/// Filters a part of [`lines_of_any_kind`] that has room in a vector.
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
    let sum = sum + sum.shift_right(15);
    if S::IS_PORTABLE {
        return (sum + simd.shorts(8)).shift_right(4);
    }
    sum.multiply_high(simd.shorts(1 << 11))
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
    use super::directions::tests::{draw_lines, slow_search};
    use super::*;
    use crate::encode::tests::{headers, Random};
    use crate::header::ChromaLayout;
    use crate::simd::with_each_level;

    /// Filters one sample, like the specification. `samples` gives the one that is some rows and
    /// columns away from it, if that is inside of the frame.
    pub fn slow_filter(
        kernel: &Kernel,
        direction: usize,
        samples: impl Fn(isize, isize) -> Option<u16>,
    ) -> u16 {
        let sample = i32::from(samples(0, 0).unwrap());
        let (mut sum, mut min, mut max) = (0, sample, sample);
        for (k, sign, turn) in (0..12).map(|i| (i % 2, [-1, 1][i / 2 % 2], [0, 2, 6][i / 4])) {
            let (y, x) = OFFSETS[(direction + turn) % 8][k].position();
            let Some(other) = samples(sign * y, sign * x).map(i32::from) else { continue };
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

    /// Filters a frame in the same way.
    fn slow_filter_directions(frame: &CodedFrame, inputs: &[Grid<u16>]) -> Vec<Grid<u16>> {
        let (cdef, size) = (&frame.header.cdef, &frame.header.size);
        let mut outputs = inputs.to_vec();
        let places = (0..size.mi_rows / 2).flat_map(|y| (0..size.mi_cols / 2).map(move |x| (y, x)));
        for (row, column) in places {
            let is_coded = frame.blocks.0[(row, column / 8)] >> (column % 8) & 1 > 0;
            let choice = frame.choices[(row / 8, column / 8)];
            if !is_coded || choice < 0 {
                continue;
            }
            let mut block = Block::new(2 * row, 2 * column, choice as usize);
            (block.direction, block.clarity) =
                slow_search(&inputs[0], (8 * row, 8 * column), frame.sequence.info.bit_depth);
            for (plane, (input, output)) in inputs.iter().zip(&mut outputs).enumerate() {
                let strengths = if plane == 0 { &cdef.luma } else { &cdef.chroma };
                let strength = strengths[block.strength];
                let filter = Filter::new(frame.sequence, frame.header, plane, strength);
                let (kernel, direction) =
                    (filter.kernel_for(block.clarity), filter.direction(&block));
                let (shift_x, shift_y) = frame.shifts(plane);
                let (rows, columns) =
                    ((size.mi_rows * 4) >> shift_y, (size.mi_cols * 4) >> shift_x);
                let ((y, x), width, height) =
                    (block.place((shift_x, shift_y)), 8 >> shift_x, 8 >> shift_y);
                for (y, x) in (y..y + height).flat_map(|y| (x..x + width).map(move |x| (y, x))) {
                    output[(y, x)] = slow_filter(&kernel, direction, |down, right| {
                        let (y, x) = (y.wrapping_add_signed(down), x.wrapping_add_signed(right));
                        (y < rows && x < columns).then(|| input[(y, x)])
                    });
                }
            }
        }
        outputs
    }

    /// Filters a frame in two parts with each level, and compares it with the right samples. The
    /// outputs are other memory at first, and then copies of the inputs.
    fn check<T: Sample>(frame: &CodedFrame, inputs: &[Grid<u16>], expected: &[Grid<u16>]) {
        let convert = |grid: &Grid<u16>| {
            let data = grid.data().iter().map(|&sample| T::new(sample.into())).collect();
            Grid::from_data_with_border(data, grid.stride(), 0, REACH)
        };
        let inputs: Vec<Grid<T>> = inputs.iter().map(convert).collect();
        let (filters, size) =
            (DirectionFilters::new(frame.sequence, frame.header), &frame.header.size);
        let (height, middle) = (size.mi_rows * 4, size.mi_rows / 4 * 8);
        with_each_level(|| {
            for is_copy in [false, true] {
                let mut outputs = inputs.clone();
                if !is_copy {
                    outputs.iter_mut().for_each(|plane| plane.data_mut().fill(T::default()));
                }
                for rows in [0..middle, middle..height] {
                    filter_directions(frame, &filters, rows, &inputs, &mut outputs, is_copy);
                }
                for (plane, (output, expected)) in outputs.iter().zip(expected).enumerate() {
                    let (shift_x, shift_y) = frame.shifts(plane);
                    for row in 0..height >> shift_y {
                        let columns = 0..(size.mi_cols * 4) >> shift_x;
                        let samples = output.row(row, columns.clone()).iter();
                        let samples: Vec<_> = samples.map(|sample| sample.to_u16()).collect();
                        let expected = expected.row(row, columns);
                        assert_eq!(samples, expected, "row {row} of plane {plane}");
                    }
                }
            }
        });
    }

    #[test]
    fn frames_match_formula() {
        let layouts = [ChromaLayout::Yuv420, ChromaLayout::Yuv422, ChromaLayout::Yuv444];
        let mut random = Random::new(1);
        for i in 0..200 {
            let (bit_depth, layout) = ([8, 10, 12][i % 3], layouts[i / 3 % 3]);
            let (columns, rows) = (1 + random.below(18), 1 + random.below(4));
            let (mut sequence, mut header) = headers((8 * columns, 8 * rows), layout);
            sequence.info.bit_depth = bit_depth;
            header.cdef.damping = 3 + random.below(4) as u8;
            for strength in header.cdef.luma.iter_mut().chain(&mut header.cdef.chroma) {
                strength.primary = [0, random.below(16)][random.below(2)] as u8;
                strength.secondary = [0, 1, 2, 4][random.below(4)];
            }
            // Areas with all blocks, with some of them, and some without a filter
            let coded = (0..3 * rows).map(|_| [0xff, random.below(256) as u8][random.below(2)]);
            let blocks = CodedBlocks(Grid::from_data(0..rows, 0..3, coded.collect()));
            let choices = (0..3).map(|_| random.below(9) as i8 - 1).collect();
            let choices = Grid::from_data(0..1, 0..3, choices);
            let (sequence, header) = (&sequence, &header);
            let frame = CodedFrame { sequence, header, blocks: &blocks, choices: &choices };
            // The samples around the frame must not have an influence.
            let planes = (0..3).map(|plane| {
                let (shift_x, shift_y) = frame.shifts(plane);
                let [width, height] =
                    [(8 * columns) >> shift_x, (8 * rows) >> shift_y].map(|size| size + 2 * REACH);
                let data = draw_lines(&mut random, width, height, (1 << bit_depth) - 1);
                Grid::from_data_with_border(data, width, 0, REACH)
            });
            let planes: Vec<_> = planes.collect();
            let expected = slow_filter_directions(&frame, &planes);
            check::<u16>(&frame, &planes, &expected);
            if bit_depth == 8 {
                check::<u8>(&frame, &planes, &expected);
            }
        }
    }
}
