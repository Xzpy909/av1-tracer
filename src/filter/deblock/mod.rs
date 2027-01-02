//! Deblocking: smooths the edges between transforms.
//!
//! [`Edges`] has what is known about the blocks in some rows, in a form that makes it easy to find
//! all edges. Then several of them are smoothed at once.

mod edges;
mod smooth;

use crate::block::{flag, mode, BlockInfo, TxSize};
use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader, INTRA_FRAME};
use crate::sample::Sample;
use edges::{sides, sides_of_block, Layout, Line};
use smooth::{smooth_columns, smooth_rows, Settings};
use std::ops::{DerefMut, Range};

const MAX_LEVEL: i32 = 63;

/// The blocks in some rows, as the filter sees them.
#[derive(Default)]
pub(crate) struct Edges {
    /// For luma and for both color planes.
    layouts: [Layout; 2],
    /// The edges in up to 4 rows.
    found: Vec<u8>,
}

/// The blocks of a frame, if all of them are known before the filter starts.
#[derive(Clone, Copy)]
pub(crate) struct Blocks<'a> {
    pub header: &'a FrameHeader,
    /// The block at each place, and the size of its luma transform there.
    pub blocks: &'a Grid<BlockInfo>,
    pub tx_sizes: &'a Grid<TxSize>,
    /// Changes of the levels for each 64x64 samples, if there are any.
    pub level_changes: Option<&'a Grid<[i8; 4]>>,
}

/// The settings for all edges of a frame.
pub(crate) struct Deblock {
    /// Whether the edges in each plane are smoothed.
    is_used: [bool; 3],
    /// The levels of each kind of block: by the segment, reference frame and kind of mode.
    levels: [[[Levels; 2]; 8]; 8],
    /// How much smaller the color planes are, as powers of two.
    shifts: (usize, usize),
    settings: Settings,
}

/// How strongly the edges of a block are smoothed, from 0 to 63: vertical and horizontal ones of luma,
/// and those of U and V.
type Levels = [u8; 4];

/// Whether the edges in a frame are smoothed at all.
pub(super) fn is_used(header: &FrameHeader) -> bool {
    let levels = &header.loop_filter.levels;
    levels[0] > 0 || levels[1] > 0
}

impl Deblock {
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader) -> Self {
        let filter = &header.loop_filter;
        let is_on = is_used(header);
        let mut is_used = [is_on; 3];
        for plane in 1..3 {
            is_used[plane] &= plane < sequence.planes() && filter.levels[plane + 1] > 0;
        }
        let mut levels = [[[[0; 4]; 2]; 8]; 8];
        if is_on {
            for (segment, levels) in levels.iter_mut().enumerate() {
                for (reference, levels) in levels.iter_mut().enumerate() {
                    for (kind, levels) in levels.iter_mut().enumerate() {
                        let block = (segment as u8, reference, kind);
                        *levels = compute_levels(header, block, [0; 4]);
                    }
                }
            }
        }
        Deblock {
            is_used,
            levels,
            shifts: sequence.shifts(1),
            settings: Settings {
                sharpness: filter.sharpness,
                bit_depth: sequence.info.bit_depth,
                is_color: false,
            },
        }
    }

    /// Whether there is something to do at all.
    pub fn is_used(&self) -> bool {
        self.is_used[0]
    }

    fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            self.shifts
        }
    }

    /// Prepares the search for edges in some rows with `columns` columns, in units of 4 luma samples.
    /// The blocks are still missing, and also the row above.
    pub fn start(&self, edges: &mut Edges, rows: Range<usize>, columns: usize) {
        for (plane, layout) in edges.layouts.iter_mut().enumerate() {
            let (shift_x, shift_y) = self.shifts(plane);
            let first = (rows.start >> shift_y).wrapping_sub(1);
            let count = rows.len().div_ceil(1 << shift_y) + 1;
            layout.start(first, count, columns.div_ceil(1 << shift_x));
        }
    }

    /// The same together with the blocks, and those right above the rows.
    pub fn find_edges(&self, edges: &mut Edges, frame: &Blocks, rows: Range<usize>) {
        let size = &frame.header.size;
        let rows = rows.start..rows.end.min(size.mi_rows);
        self.start(edges, rows.clone(), size.mi_cols);
        for row in rows.start.saturating_sub(1)..rows.end {
            self.add_row(edges, frame, row);
        }
    }

    /// Adds the parts of blocks that are in a row.
    fn add_row(&self, edges: &mut Edges, frame: &Blocks, row: usize) {
        let mut column = 0;
        while column < frame.header.size.mi_cols {
            let (block, size) = (&frame.blocks[(row, column)], frame.tx_sizes[(row, column)]);
            let changes = frame.level_changes.map(|changes| changes[(row / 16, column / 16)]);
            let (rows, changes) = (row..row + 1, changes.unwrap_or_default());
            self.add(edges, frame.header, (block, size), changes, rows.clone(), column);
            let end = column + block.size.width4();
            if !block.is_intra() && !block.has(flag::SKIP) && size.width4() < block.size.width4() {
                // The transforms can have different sizes.
                let end = end.min(frame.header.size.mi_cols);
                while column < end {
                    let size = frame.tx_sizes[(row, column)];
                    self.add_part(edges, rows.clone(), column, size);
                    column += size.width4();
                }
            }
            column = end;
        }
    }

    /// Adds some rows of a block. It comes with the size of any of its luma transforms, and with
    /// changes of the levels. Blocks to the right have to come later.
    pub fn add(
        &self,
        edges: &mut Edges,
        header: &FrameHeader,
        (block, size): (&BlockInfo, TxSize),
        changes: [i8; 4],
        rows: Range<usize>,
        column: usize,
    ) {
        let [vertical, horizontal, u, v] = self.levels(header, block, changes);
        // Within a block there is nothing to smooth if it is only a prediction from another frame.
        let is_whole = block.has(flag::SKIP) && !block.is_intra();
        let [mut x, mut y] = sides(size);
        if is_whole {
            let [width, height] = sides_of_block(block.size);
            (x, y) = (x | width, y | height);
        }
        let values = [x, y, vertical, horizontal];
        edges.layouts[0].fill(rows.clone(), column, block.size.width4(), values);

        if !self.is_used[1] && !self.is_used[2] {
            return;
        }
        let (shift_x, shift_y) = self.shifts;
        // The color samples of several small blocks belong to the last of them.
        let rows = rows.start >> shift_y..rows.end >> shift_y;
        let columns = column >> shift_x..(column + block.size.width4()) >> shift_x;
        if rows.is_empty() || columns.is_empty() {
            return;
        }
        let [mut x, mut y] = [0; 2];
        if let Some(size) = block.size.subsampled(shift_x, shift_y) {
            if !header.lossless[usize::from(block.segment_id)] {
                [x, y] = sides(size.uv_tx_size());
            }
            if is_whole {
                let [width, height] = sides_of_block(size);
                (x, y) = (x | width, y | height);
            }
        }
        edges.layouts[1].fill(rows, columns.start, columns.len(), [x, y, u, v]);
    }

    /// Adds the size of a luma transform, for some rows of a part of a block that was added before.
    /// Parts to the right have to come later.
    pub fn add_part(&self, edges: &mut Edges, rows: Range<usize>, column: usize, size: TxSize) {
        rows.for_each(|row| edges.layouts[0].fill_sizes(row, column, sides(size)));
    }

    /// What the rows below need to know about the blocks at the end of these.
    pub fn end(&self, edges: &Edges) -> Vec<u8> {
        edges.layouts.iter().map(Layout::last_row).collect::<Vec<_>>().concat()
    }

    /// Adds the end of the rows above.
    pub fn add_above(&self, edges: &mut Edges, mut end: &[u8]) {
        for layout in &mut edges.layouts {
            let row = layout.first_row_mut();
            let (first, rest) = end.split_at(row.len());
            row.copy_from_slice(first);
            end = rest;
        }
    }

    fn levels(&self, header: &FrameHeader, block: &BlockInfo, mut changes: [i8; 4]) -> Levels {
        let reference = block.references[0].max(INTRA_FRAME) as usize;
        let is_global = matches!(block.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV);
        let kind = usize::from(block.mode >= mode::NEAREST_MV && !is_global);
        if !header.deltas.loop_filter_multi {
            changes = [changes[0]; 4];
        }
        if changes != [0; 4] {
            return compute_levels(header, (block.segment_id, reference, kind), changes);
        }
        self.levels[usize::from(block.segment_id)][reference][kind]
    }

    /// Smooths the vertical edges in some rows, given in units of 4 luma samples. No edge has an
    /// influence on another one of the same direction, so the order does not matter.
    pub fn smooth_vertical_edges<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        edges: &mut Edges,
        header: &FrameHeader,
        planes: &mut [Grid<T, D>],
        rows: Range<usize>,
    ) {
        for (plane, samples) in planes.iter_mut().enumerate() {
            self.smooth_vertical_in_plane(edges, header, plane, samples, rows.clone());
        }
    }

    /// Smooths the horizontal edges at the top of some rows. Samples on both sides must have gone
    /// through the filter for vertical edges before.
    pub fn smooth_horizontal_edges<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        edges: &mut Edges,
        header: &FrameHeader,
        planes: &mut [Grid<T, D>],
        rows: Range<usize>,
    ) {
        for (plane, samples) in planes.iter_mut().enumerate() {
            self.smooth_horizontal_in_plane(edges, header, plane, samples, rows.clone());
        }
    }

    pub fn smooth_vertical_in_plane<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        edges: &mut Edges,
        header: &FrameHeader,
        plane: usize,
        samples: &mut Grid<T, D>,
        rows: Range<usize>,
    ) {
        if !self.is_used[plane] {
            return;
        }
        let Edges { layouts, found } = edges;
        let (rows, columns) = self.places(header, plane, rows);
        found.resize((4 * columns).max(found.len()), 0);
        let (stride, settings) = (samples.stride(), self.settings(plane));
        for first in rows.clone().step_by(4) {
            let count = (rows.end - first).min(4);
            let found = &mut found[..count * columns];
            for (i, found) in found.chunks_exact_mut(columns).enumerate() {
                let line = if plane == 2 { Line::SecondLevels } else { Line::FirstLevels };
                layouts[plane.min(1)].find_vertical(first + i, line, found);
            }
            smooth_rows(samples.tail_mut(4 * first, 0), stride, found, count, &settings);
        }
    }

    pub fn smooth_horizontal_in_plane<T: Sample, D: DerefMut<Target = [T]>>(
        &self,
        edges: &mut Edges,
        header: &FrameHeader,
        plane: usize,
        samples: &mut Grid<T, D>,
        rows: Range<usize>,
    ) {
        if !self.is_used[plane] {
            return;
        }
        let Edges { layouts, found } = edges;
        let (rows, columns) = self.places(header, plane, rows);
        found.resize(columns.max(found.len()), 0);
        let (stride, settings) = (samples.stride(), self.settings(plane));
        let found = &mut found[..columns];
        for row in rows.start.max(1)..rows.end {
            let line = if plane == 1 { Line::FirstLevels } else { Line::SecondLevels };
            layouts[plane.min(1)].find_horizontal(row, line, found);
            // The filter uses up to 7 lines above, or 3 in the color planes. If there are fewer,
            // the transforms there are small.
            let y = 4 * row;
            let above = samples.rows_above(y).min(y).min(if plane == 0 { 7 } else { 3 });
            let samples = samples.tail_mut(y - above, 0);
            smooth_columns(samples, stride, above, found, &settings);
        }
    }

    /// The rows and the number of columns of a plane that have edges, in units of 4 samples.
    fn places(
        &self,
        header: &FrameHeader,
        plane: usize,
        rows: Range<usize>,
    ) -> (Range<usize>, usize) {
        let (shift_x, shift_y) = self.shifts(plane);
        let end = rows.end.min(header.size.height.div_ceil(4));
        let rows = rows.start.div_ceil(1 << shift_y)..end.div_ceil(1 << shift_y);
        (rows, header.size.width.div_ceil(4).div_ceil(1 << shift_x))
    }

    fn settings(&self, plane: usize) -> Settings {
        Settings { is_color: plane > 0, ..self.settings }
    }
}

/// The levels for blocks of a segment, reference frame and kind of mode. They can come with changes for
/// a part of the frame.
fn compute_levels(
    header: &FrameHeader,
    (segment, reference, kind): (u8, usize, usize),
    changes: [i8; 4],
) -> Levels {
    let filter = &header.loop_filter;
    let mut levels = [0; 4];
    for (i, (result, change)) in levels.iter_mut().zip(changes).enumerate() {
        let level = i32::from(filter.levels[i]) + i32::from(change);
        let mut level = level.clamp(0, MAX_LEVEL);
        if let Some(change) = header.segmentation.loop_filter_delta(segment, i) {
            level = (level + change).clamp(0, MAX_LEVEL);
        }
        if filter.delta_enabled {
            let shift = level >> 5;
            level += i32::from(filter.ref_deltas[reference]) << shift;
            if reference as i8 != INTRA_FRAME {
                level += i32::from(filter.mode_deltas[kind]) << shift;
            }
            level = level.clamp(0, MAX_LEVEL);
        }
        *result = level as u8;
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::BlockSize;
    use crate::encode::tests::{headers, Random};
    use crate::header::{ChromaLayout, LAST_FRAME};
    use edges::{LONG, LONGEST};

    /// The row and column of a transform, and its size.
    type Part = (usize, usize, TxSize);

    /// A frame that is divided into random blocks.
    struct Frame {
        sequence: SequenceHeader,
        header: FrameHeader,
        blocks: Grid<BlockInfo>,
        tx_sizes: Grid<TxSize>,
        level_changes: Grid<[i8; 4]>,
        /// Where the blocks start, in the order in which they are decoded. Those that can have
        /// different transforms come with the places and sizes of these.
        places: Vec<((usize, usize), Vec<Part>)>,
    }

    impl Frame {
        fn new(layout: ChromaLayout, random: &mut Random) -> Self {
            let (sequence, mut header) = headers((340, 205), layout);
            let filter = &mut header.loop_filter;
            filter.levels = [0; 4].map(|_| random.below(40) as u8);
            filter.levels[2] *= random.below(2) as u8;
            filter.delta_enabled = random.below(2) > 0;
            filter.ref_deltas = [0; 8].map(|_| random.below(40) as i8 - 20);
            filter.mode_deltas = [0; 2].map(|_| random.below(40) as i8 - 20);
            header.deltas.loop_filter = random.below(2) > 0;
            header.deltas.loop_filter_multi = random.below(2) > 0;
            header.lossless[1] = true;
            let (rows, columns) = (header.size.mi_rows, header.size.mi_cols);
            // All parts of a superblock have the same changes of the levels.
            let mut level_changes = Grid::new(0..8, 0..8, [0; 4]);
            for (row, column) in squares((0, 0), (8, 8), 2) {
                let changes = [0; 4].map(|_| random.below(20) as i8 - 10);
                level_changes.fill(row..row + 2, column..column + 2, changes);
            }
            let mut frame = Frame {
                sequence,
                header,
                blocks: Grid::new(0..rows, 0..columns, BlockInfo::default()),
                tx_sizes: Grid::new(0..rows, 0..columns, TxSize::T4x4),
                level_changes,
                places: Vec::new(),
            };
            for (row, column) in squares((0, 0), (rows, columns), 32) {
                frame.divide((row, column), 7, random);
            }
            frame
        }

        fn blocks(&self) -> Blocks<'_> {
            Blocks {
                header: &self.header,
                blocks: &self.blocks,
                tx_sizes: &self.tx_sizes,
                level_changes: self.header.deltas.loop_filter.then_some(&self.level_changes),
            }
        }

        /// Divides a square into blocks.
        fn divide(&mut self, (row, column): (usize, usize), size: usize, random: &mut Random) {
            if row >= self.header.size.mi_rows || column >= self.header.size.mi_cols {
                return;
            }
            let half = 1 << size >> 3;
            match random.below(6) {
                0..3 if size > 2 => {
                    for place in squares((row, column), (2 * half, 2 * half), half) {
                        self.divide(place, size - 1, random);
                    }
                }
                3 if size > 2 => {
                    self.add_block((row, column), (size, size - 1), random);
                    self.add_block((row + half, column), (size, size - 1), random);
                }
                4 if size > 2 && self.sequence.info.layout != ChromaLayout::Yuv422 => {
                    self.add_block((row, column), (size - 1, size), random);
                    self.add_block((row, column + half), (size - 1, size), random);
                }
                _ => self.add_block((row, column), (size, size), random),
            }
        }

        fn add_block(
            &mut self,
            (row, column): (usize, usize),
            (width, height): (usize, usize),
            random: &mut Random,
        ) {
            if row >= self.header.size.mi_rows || column >= self.header.size.mi_cols {
                return;
            }
            let size = BlockSize::from_log2(width, height).unwrap();
            let reference = random.below(8) as i8;
            let mode = if reference > 0 { mode::NEAREST_MV + random.below(4) as u8 } else { 0 };
            let mut block = BlockInfo {
                size,
                references: [reference, -1],
                segment_id: u8::from(random.below(20) == 0),
                mode,
                ..Default::default()
            };
            block.set(flag::SKIP, random.below(2) > 0);
            let is_inter = reference >= LAST_FRAME;
            let mut largest = size.max_tx_size();
            if block.segment_id == 1 {
                largest = TxSize::T4x4;
            } else if !is_inter && random.below(2) > 0 {
                largest = largest.split();
            }
            let end = (self.header.size.mi_rows, self.header.size.mi_cols);
            let inside = |(row, column): (usize, usize), (height, width): (usize, usize)| {
                (row..(row + height).min(end.0), column..(column + width).min(end.1))
            };
            let (rows, columns) = inside((row, column), (size.height4(), size.width4()));
            self.blocks.fill(rows.clone(), columns.clone(), block);
            let mut parts = Vec::new();
            for row in rows.step_by(largest.height4()) {
                for column in columns.clone().step_by(largest.width4()) {
                    let is_split = is_inter && !block.has(flag::SKIP) && random.below(3) == 0;
                    let size = if is_split { largest.split() } else { largest };
                    let (rows, columns) =
                        inside((row, column), (largest.height4(), largest.width4()));
                    self.tx_sizes.fill(rows.clone(), columns.clone(), size);
                    for row in rows.step_by(size.height4()) {
                        let columns = columns.clone().step_by(size.width4());
                        parts.extend(columns.map(|column| (row, column, size)));
                    }
                }
            }
            if !is_inter || block.has(flag::SKIP) {
                parts.clear();
            }
            self.places.push(((row, column), parts));
        }

        /// Adds the blocks in some rows one after the other.
        fn add_blocks(&self, deblock: &Deblock, edges: &mut Edges, rows: Range<usize>) {
            let places = self.places.iter().filter(|(place, _)| rows.contains(&place.0));
            for &((row, column), ref parts) in places {
                let (block, size) = (&self.blocks[(row, column)], self.tx_sizes[(row, column)]);
                let rows = row..row + block.size.height4();
                let mut changes = [0; 4];
                if self.header.deltas.loop_filter {
                    changes = self.level_changes[(row / 16, column / 16)];
                }
                deblock.add(edges, &self.header, (block, size), changes, rows, column);
                for &(row, column, size) in parts {
                    deblock.add_part(edges, row..row + size.height4(), column, size);
                }
            }
        }

        /// The edge before a place in a plane, which is found like in the specification.
        fn edge(&self, plane: usize, place: (usize, usize), is_vertical: bool) -> u8 {
            let (shift_x, shift_y) = self.sequence.shifts(plane);
            let at = |row: usize, column: usize| {
                let place = ((row << shift_y) | shift_y, (column << shift_x) | shift_x);
                let block = self.blocks[place];
                let plane_size = block.size.subsampled(shift_x, shift_y).unwrap();
                let size = match plane {
                    0 => self.tx_sizes[place],
                    _ if self.header.lossless[usize::from(block.segment_id)] => TxSize::T4x4,
                    _ => plane_size.uv_tx_size(),
                };
                let (lengths, i) = if is_vertical {
                    ([size.width(), plane_size.width()], usize::from(plane > 0) * (plane + 1))
                } else {
                    ([size.height(), plane_size.height()], if plane > 0 { plane + 1 } else { 1 })
                };
                let mut changes = [0; 4];
                if self.header.deltas.loop_filter {
                    changes = self.level_changes[(place.0 / 16, place.1 / 16)];
                    if !self.header.deltas.loop_filter_multi {
                        changes = [changes[0]; 4];
                    }
                }
                let is_moving = mode::NEAREST_MV..=mode::NEW_MV;
                let kind = is_moving.contains(&block.mode) && block.mode != mode::GLOBAL_MV;
                let kind = (block.segment_id, block.references[0] as usize, usize::from(kind));
                (block, lengths, compute_levels(&self.header, kind, changes)[i])
            };
            let position = 4 * if is_vertical { place.1 } else { place.0 };
            let (block, [length, block_length], level) = at(place.0, place.1);
            if position == 0 || position % length != 0 {
                return 0;
            }
            let is_inside = position % block_length != 0;
            if is_inside && block.has(flag::SKIP) && !block.is_intra() {
                return 0;
            }
            let other = if is_vertical { (0, 1) } else { (1, 0) };
            let (_, [other_length, _], other_level) = at(place.0 - other.0, place.1 - other.1);
            let level = if level > 0 { level } else { other_level };
            let kind = match length.min(other_length) {
                4 => 0,
                8 => LONG,
                _ => LONG | LONGEST,
            };
            if level > 0 {
                level | kind
            } else {
                0
            }
        }

        /// Compares the edges in some rows with those of the specification.
        fn check(&self, edges: &Edges, rows: Range<usize>) {
            let deblock = Deblock::new(&self.sequence, &self.header);
            for plane in (0..self.sequence.planes()).filter(|&plane| deblock.is_used[plane]) {
                let (rows, columns) = deblock.places(&self.header, plane, rows.clone());
                let layout = &edges.layouts[plane.min(1)];
                let lines = [Line::FirstLevels, Line::SecondLevels];
                for row in rows {
                    let mut found = [vec![1; columns], vec![1; columns]];
                    layout.find_vertical(row, lines[plane / 2], &mut found[0]);
                    if row > 0 {
                        let line = lines[usize::from(plane != 1)];
                        layout.find_horizontal(row, line, &mut found[1]);
                    } else {
                        found[1].fill(0);
                    }
                    for (found, is_vertical) in found.iter().zip([true, false]) {
                        for (column, &edge) in found.iter().enumerate() {
                            let expected = self.edge(plane, (row, column), is_vertical);
                            // Without a level, the rest does not matter.
                            let edge = if edge & edges::LEVEL == 0 { 0 } else { edge };
                            let place = (plane, row, column, is_vertical);
                            assert_eq!(edge, expected, "{place:?}");
                        }
                    }
                }
            }
        }
    }

    /// The squares in an area from left to right and from top to bottom.
    fn squares(
        (row, column): (usize, usize),
        (height, width): (usize, usize),
        size: usize,
    ) -> impl Iterator<Item = (usize, usize)> {
        let rows = (row..row + height).step_by(size);
        rows.flat_map(move |row| (column..column + width).step_by(size).map(move |x| (row, x)))
    }

    #[test]
    fn finds_all_edges() {
        let mut random = Random::new(1);
        let layouts = [
            ChromaLayout::Monochrome,
            ChromaLayout::Yuv420,
            ChromaLayout::Yuv422,
            ChromaLayout::Yuv444,
        ];
        for layout in layouts.into_iter().cycle().take(40) {
            let frame = Frame::new(layout, &mut random);
            let size = frame.header.size;
            let deblock = Deblock::new(&frame.sequence, &frame.header);
            let [mut whole, mut edges] = [Edges::default(), Edges::default()];
            let mut above: Option<Vec<u8>> = None;
            for start in (0..size.mi_rows).step_by(32) {
                // The blocks can come from the frame, or one after the other.
                let rows = start..start + 32;
                deblock.find_edges(&mut whole, &frame.blocks(), rows.clone());
                frame.check(&whole, rows.clone());
                deblock.start(&mut edges, rows.clone(), size.mi_cols);
                if let Some(above) = &above {
                    deblock.add_above(&mut edges, above);
                }
                frame.add_blocks(&deblock, &mut edges, rows.clone());
                frame.check(&edges, rows);
                above = Some(deblock.end(&edges));
            }
        }
    }
}
