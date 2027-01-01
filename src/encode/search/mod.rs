//! Deciding how to encode the blocks of a tile.
//!
//! Every part of a superblock is encoded in several ways, and the one with the lowest cost stays.
//! The cost is the squared error of the samples, plus a price for each bit.
//!
//! All positions called `row` and `column` are in units of 4 luma samples and start at the corner
//! of the frame, unless a comment says something else.

mod chroma;
mod contrast;
mod copy;
mod division;
mod draft;
mod inter;
mod keys;
mod large;
mod lossless;
mod luma;
mod memory;
mod motion;
mod palette;
mod prediction;
mod results;
mod samples;
mod shares;
mod transform;
mod worth;

use super::coefficients::LevelRoom;
use super::costs::{BitCounter, LevelCosts, VectorCosts, PART_PRICE};
use super::differences::Samples;
use super::edges::{Edge, Edges, PartEdges};
use super::effort::Effort;
use super::frame::FrameContext;
use super::palette::PartErrors;
use super::plan::{Mark, Plan, PlannedBlock, Square};
use super::quality::Quality;
use super::symbol::Recording;
use super::writer::BlockWriter;
use crate::block::{BlockInfo, BlockSize, TxSize};
use crate::cdf::Cdfs;
use crate::grid::{Grid, GridMut};
use crate::pool::lock;
use crate::predict::cfl::LumaChanges;
use crate::predict::intra::{EdgeFilter, IntraMode, IntraPredictor};
use crate::predict::known::KnownParts;
use crate::tile::Partition;
use contrast::Contrasts;
use draft::Draft;
use inter::InterSearch;
use large::PartResults;
use lossless::AreaCosts;
use luma::Candidate;
use results::Results;
use samples::SampleRoom;
use shares::{shares_after, Shares};
use std::ops::Range;
use std::sync::Mutex;
use transform::TransformCoder;
use worth::Worth;

/// The base 2 logarithm of the size of superblocks, or of each part of a large one.
pub(super) const SUPERBLOCK_LOG2: usize = 6;
/// The size in units of 4 luma samples.
pub(super) const SUPERBLOCK: usize = 1 << (SUPERBLOCK_LOG2 - 2);

/// So many rows of blocks above a superblock can have motion vectors for the ones inside.
const ROWS_ABOVE: usize = 8;

/// What a row of superblocks leaves behind for the next one in the same tile.
#[derive(Default)]
pub(super) struct RowEnd {
    /// The last line of each plane, as far as the superblocks are done.
    lines: Vec<Vec<u16>>,
    /// For every 64 luma samples of the superblocks that are done.
    edges: Vec<Edge>,
    /// The last rows of blocks of each superblock.
    blocks: Vec<BlockInfo>,
    /// The probabilities after the first superblocks.
    cdfs: Option<Box<Cdfs>>,
}

/// Decides how to encode a row of superblocks.
pub(super) struct Search<'a> {
    frame: &'a FrameContext<'a>,
    /// Where the row is, and its tile.
    row: usize,
    tile_rows: Range<usize>,
    columns: Range<usize>,
    /// The number of superblocks that are done.
    finished: usize,
    effort: Effort,

    /// The samples that the decoder will get, before the filters. They start one line above the
    /// row.
    planes: Vec<Grid<u16>>,
    known: KnownParts,
    /// The edges for the current part of the superblock, and those for all parts.
    edges: Edges,
    part_edges: PartEdges,
    cdfs: Box<Cdfs>,
    /// How well the superblock should look.
    quality: Quality,
    costs: LevelCosts,
    vector_costs: VectorCosts,
    plan: Plan,
    /// The symbols of the superblocks so far, if the probabilities adapt.
    recording: Recording,
    /// The blocks that are decided, if there are reference frames. The rows above are there too.
    blocks: Grid<BlockInfo>,

    coder: TransformCoder,
    /// What is known about transforms.
    results: Results,
    level_room: Box<LevelRoom>,
    /// Room for predicting color from luma.
    luma_changes: LumaChanges,
    /// Room for dividing colors into parts.
    part_errors: Box<PartErrors>,
    /// Room for modes to choose from.
    candidates: Vec<Candidate>,
    prediction: Box<[u16; 64 * 64]>,
    inter: InterSearch,
    /// The state after the best way to encode an area, for each kind of area.
    saved: [Saved; 8],
    /// Room for what is known about the parts of a large superblock.
    part_results: Option<Box<PartResults>>,
    /// What the last square costs as a single block, or infinity if this is not known.
    whole_cost: f32,
    draft: Draft,
    contrasts: Contrasts,
    /// What small areas cost if nothing gets lost.
    areas: AreaCosts,
    /// Room for transforms that leave the samples as they are.
    samples: SampleRoom,
}

/// The samples of an area, and the edges after it.
#[derive(Default)]
struct Saved {
    samples: Vec<u16>,
    edges: Edges,
}

/// The entries of `Search::saved` for blocks. The others are for squares.
const LUMA: usize = 4;
const CHROMA: usize = 5;
const WHOLE: usize = 6;
const SUPERBLOCK_SLOT: usize = 7;

/// The samples around an area, and how to smooth them for directional modes.
type Around = (IntraPredictor, Option<EdgeFilter>);

/// A rectangle in one or more planes.
#[derive(Clone)]
struct Area {
    planes: Range<usize>,
    /// The position and the size for luma and color, in units of 4 samples of the plane.
    places: [(usize, usize); 2],
    sizes: [(usize, usize); 2],
}

/// Several ways to encode an area. `T` tells them apart.
struct Comparison<T> {
    area: Area,
    /// Where to save the state.
    slot: usize,
    /// The edges and the end of the plan before the area.
    edges: Edges,
    start: Mark,
    /// The best way so far, if one was good enough.
    best: Option<T>,
    /// Its cost.
    cost: f32,
    /// Whether the best way was also the last one, so that its state has not been saved.
    is_current: bool,
}

/// The ways to split a square that have been tried.
struct Tries {
    square: Square,
    comparison: Comparison<Partition>,
    /// The costs of the parts as single blocks: for the whole square, the horizontal and vertical
    /// halves, and the quarters. Those that are not known are infinite.
    parts: [[f32; 4]; 4],
    /// How the cost is shared between the quarters, if this has been of use yet.
    shares: Option<Shares>,
}

impl<'a> Search<'a> {
    /// Prepares to go through a row of superblocks.
    pub fn new(
        frame: &'a FrameContext<'a>,
        row: usize,
        tile_rows: Range<usize>,
        columns: Range<usize>,
    ) -> Self {
        let mut search = Search {
            planes: vec![Grid::default(); frame.sequence.planes()],
            known: KnownParts::new(frame.shifts(1), &frame.header.size),
            edges: Edges::default(),
            part_edges: PartEdges::default(),
            cdfs: Box::new(frame.cdfs.clone()),
            quality: Quality::new(
                frame.sequence,
                frame.header,
                frame.effort.kind,
                frame.jpeg_share.is_some(),
            ),
            costs: LevelCosts::default(),
            vector_costs: VectorCosts::default(),
            plan: Plan::default(),
            recording: Recording::default(),
            blocks: Grid::default(),
            coder: TransformCoder::default(),
            results: Results::default(),
            level_room: Default::default(),
            luma_changes: LumaChanges::default(),
            part_errors: Default::default(),
            candidates: Vec::new(),
            prediction: Box::new([0; 64 * 64]),
            inter: InterSearch::default(),
            saved: Default::default(),
            part_results: None,
            whole_cost: 0.0,
            draft: Draft::default(),
            contrasts: Contrasts::default(),
            areas: AreaCosts::default(),
            samples: SampleRoom::default(),
            effort: *frame.effort,
            frame,
            row,
            tile_rows,
            columns,
            finished: 0,
        };
        search.move_to(row);
        search
    }

    /// Prepares to go through another row in the same tile.
    pub fn move_to(&mut self, row: usize) {
        (self.row, self.finished, self.part_edges) = (row, 0, PartEdges::default());
        let size = self.frame.superblock();
        let columns = self.columns.start..self.columns.end.next_multiple_of(size);
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let (shift_x, shift_y) = self.frame.shifts(plane);
            let start = (row * 4) >> shift_y;
            let rows = start.saturating_sub(1)..start + ((size * 4) >> shift_y);
            samples.reuse(rows, (columns.start * 4) >> shift_x..(columns.end * 4) >> shift_x, 0);
            if self.frame.is_exact() {
                // The decoder will get the same samples.
                let source = &self.frame.source[plane];
                let columns = until(samples.columns(), source.columns());
                for row in until(samples.rows(), source.rows()) {
                    samples.copy_row(source, row, columns.clone());
                }
            }
        }
        if self.frame.has_vectors() {
            let rows = row.saturating_sub(ROWS_ABOVE)..row + size;
            self.blocks.reuse(rows, columns, BlockInfo::default());
            // None of them has been decided.
            self.blocks.data_mut().fill(BlockInfo::default());
        }
    }

    /// Goes on with the next superblock. `above` is what the row above leaves behind, if there is one
    /// in the tile, and `below` is where to put the same for the next row.
    pub fn search_next(&mut self, above: Option<&Mutex<RowEnd>>, below: &Mutex<RowEnd>) {
        match above {
            Some(above) => self.take_row_above(&mut lock(above)),
            None => self.part_edges.clear_above(),
        }
        let size = self.frame.superblock();
        let square = Square {
            row: self.row,
            column: self.columns.start + self.finished * size,
            log2: size.ilog2() as usize + 2,
        };
        self.search_superblock(square);
        self.leave_row_end(&mut lock(below));
        self.finished += 1;
    }

    /// Whether nothing is left to do.
    pub fn is_finished(&self) -> bool {
        self.finished == self.count()
    }

    /// Copies the samples that the decoder will get before the filters into the planes of the
    /// frame, and returns what has been decided. There are only symbols if the probabilities adapt.
    /// The next row uses the memory of another plan.
    pub fn finish(&mut self, outputs: &mut [GridMut<u16>], mut other: Plan) -> (Plan, Recording) {
        for (plane, (samples, output)) in self.planes.iter().zip(outputs).enumerate() {
            let (shift_x, _) = self.frame.shifts(plane);
            let columns = (self.columns.start * 4) >> shift_x..(self.columns.end * 4) >> shift_x;
            output.rows().for_each(|row| output.copy_row(samples, row, columns.clone()));
        }
        other.clear();
        (std::mem::replace(&mut self.plan, other), self.recording.take())
    }

    /// The number of superblocks in the row.
    fn count(&self) -> usize {
        self.columns.len().div_ceil(self.frame.superblock())
    }

    /// Takes what is known about the superblock above the next one, and the one to the right of
    /// it.
    fn take_row_above(&mut self, end: &mut RowEnd) {
        let i = self.finished;
        let needed = (i + 2).min(self.count());
        let first = if i > 0 { i + 1 } else { 0 };
        let size = self.frame.superblock();
        for part in i * size / SUPERBLOCK..(i + 1) * size / SUPERBLOCK {
            self.part_edges.set_above(self.columns.start + part * SUPERBLOCK, end.edges[part]);
        }
        if i == 0 {
            self.cdfs = end.cdfs.take().expect("the first superblocks are done");
        }
        for (plane, (samples, line)) in self.planes.iter_mut().zip(&end.lines).enumerate() {
            let width = (size * 4) >> self.frame.shifts(plane).0;
            let start = samples.columns().start;
            let columns = start + first.min(needed) * width..start + needed * width;
            let part = &line[columns.start - start..columns.end - start];
            let row = samples.rows().start;
            samples.row_mut(row, columns).copy_from_slice(part);
        }
        if self.frame.has_vectors() {
            for i in first.min(needed)..needed {
                let start = self.columns.start + i * size;
                let blocks = &end.blocks[i * ROWS_ABOVE * size..];
                let rows = blocks.chunks_exact(size).take(ROWS_ABOVE);
                for (row, blocks) in (self.row - ROWS_ABOVE..).zip(rows) {
                    let columns = start..start + size;
                    self.blocks.row_mut(row, columns).copy_from_slice(blocks);
                }
            }
        }
    }

    /// The samples of a superblock, or of a part of a large one, in all planes.
    fn superblock_samples(&self, square: Square) -> Vec<Grid<u16>> {
        let planes = self.planes.iter().enumerate().map(|(plane, samples)| {
            let (shift_x, shift_y) = self.frame.shifts(plane);
            let (row, column) = ((square.row * 4) >> shift_y, (square.column * 4) >> shift_x);
            let (rows, columns) = (row..row + (64 >> shift_y), column..column + (64 >> shift_x));
            let lines = rows.clone().flat_map(|row| samples.row(row, columns.clone()));
            let data = lines.copied().collect();
            Grid::from_data(rows, columns, data)
        });
        planes.collect()
    }

    fn leave_row_end(&self, end: &mut RowEnd) {
        let (i, size) = (self.finished, self.frame.superblock());
        let left = self.count() - i;
        end.lines.resize(self.planes.len(), Vec::new());
        for (plane, (samples, line)) in self.planes.iter().zip(&mut end.lines).enumerate() {
            let width = (size * 4) >> self.frame.shifts(plane).0;
            let start = samples.columns().start + i * width;
            line.reserve_exact(left * width);
            line.extend_from_slice(samples.row(samples.rows().end - 1, start..start + width));
        }
        for part in i * size / SUPERBLOCK..(i + 1) * size / SUPERBLOCK {
            end.edges.push(*self.part_edges.above(self.columns.start + part * SUPERBLOCK));
        }
        if self.frame.has_vectors() {
            let start = self.columns.start + i * size;
            let row_end = self.row + size;
            end.blocks.reserve_exact(left * ROWS_ABOVE * size);
            for row in row_end - ROWS_ABOVE..row_end {
                let blocks = self.blocks.row(row, start..start + size);
                end.blocks.extend_from_slice(blocks);
            }
        }
        if i == 1 || i + 1 == self.count() && i == 0 {
            end.cdfs = Some(self.cdfs.clone());
        }
    }

    fn search_superblock(&mut self, square: Square) {
        let tile_end = (self.tile_rows.end, self.columns.end);
        self.known.start((square.row, square.column), square.length4(), tile_end);
        if self.effort.adapts {
            self.recording.start_superblock(&self.cdfs);
        }
        match square.log2 {
            SUPERBLOCK_LOG2 => {
                self.find_contrasts(square);
                self.search_part(square, true);
            }
            _ => self.search_large(square),
        }
    }

    /// Splits a large superblock into four parts, and searches each of them. Returns the cost.
    fn search_parts(&mut self, square: Square, contrasts: &mut [Contrasts; 4]) -> f32 {
        self.edges = self.part_edges.around((square.row, square.column));
        let mut cost = self.count_bits(|writer| writer.partition(square, Partition::Split));
        self.plan.partitions.push(Partition::Split);
        if self.effort.adapts {
            self.record(false, |writer| writer.partition(square, Partition::Split));
        }
        let parts = square.quarters().into_iter().zip(contrasts).enumerate();
        for (i, (part, contrasts)) in parts {
            if part.is_inside(&self.frame.header.size) {
                std::mem::swap(&mut self.contrasts, contrasts);
                cost += self.search_part(part, i == 0);
                std::mem::swap(&mut self.contrasts, contrasts);
            }
        }
        cost
    }

    /// Lets the costs of all symbols follow the probabilities.
    fn update_costs(&mut self) {
        if self.effort.adapts || self.finished == 0 {
            self.costs.restart(&self.cdfs);
            if self.frame.inter.is_some() {
                self.vector_costs.update(&self.cdfs.modes.mv[0], self.frame.header);
            }
        }
    }

    /// Writes a superblock to the recording.
    fn record_superblock(&mut self, square: Square, start: Mark) {
        let plan = std::mem::take(&mut self.plan);
        let mut edges = std::mem::take(&mut self.part_edges);
        let reader = &mut plan.read_from(start);
        match self.effort.adapts {
            true => self.record(true, |writer| writer.superblock(square, reader, &mut edges)),
            false => {
                self.count_bits(|writer| writer.superblock(square, reader, &mut edges));
            }
        }
        (self.plan, self.part_edges) = (plan, edges);
    }

    /// Measures the contrast in a superblock, or in a part of a large one.
    fn find_contrasts(&mut self, square: Square) {
        let luma = &self.frame.source[0];
        self.contrasts.start((luma.tail(square.row * 4, square.column * 4), luma.stride()));
        if self.effort.intra_differences > 0.0 {
            self.contrasts.find_deviations();
        }
        if self.quality.contrast_weights != [0.0; 2] {
            self.contrasts.find_parts();
        }
    }

    /// Searches a superblock, or a part of a large one.
    fn search_part(&mut self, square: Square, is_first: bool) -> f32 {
        let place = (square.row, square.column);
        self.edges = self.part_edges.around(place);
        let (edges, start) = (self.edges, self.plan.mark());
        self.inter.clear();
        self.update_costs();
        let is_lossless = self.frame.is_exact();
        if is_lossless {
            self.find_area_costs(square);
        }
        if self.frame.inter.is_none() && !is_lossless {
            self.draft = Draft::default();
            self.draw_draft(square);
        }
        let cost = self.search_square(square, f32::INFINITY);
        if is_lossless {
            self.edges = edges;
            let area = self.square_area(square);
            for plane in 0..self.planes.len() {
                self.known.unmark(plane, area.places[plane.min(1)], area.sizes[plane.min(1)]);
            }
            self.add_transforms(start);
        }
        if self.effort.adapts {
            // Lets the probabilities adapt to what has been decided.
            let after = std::mem::replace(&mut self.edges, edges);
            let plan = std::mem::take(&mut self.plan);
            self.record(is_first, |writer| writer.square(square, &mut plan.read_from(start)));
            self.plan = plan;
            // Without any loss, `after` knows nothing about the coefficients.
            debug_assert!(is_lossless || self.edges == after);
        }
        self.part_edges.keep(place, &self.edges);
        if let Some(copies) = self.frame.copies {
            let place = (square.row / SUPERBLOCK, square.column / SUPERBLOCK);
            copies.finished.add(place, self.superblock_samples(square));
        }
        cost
    }

    /// Writes a part of a superblock to the recording, so that the probabilities adapt to it.
    fn record(&mut self, is_first: bool, write: impl FnOnce(&mut BlockWriter<Recording>)) {
        write(&mut BlockWriter {
            frame: self.frame,
            symbols: &mut self.recording,
            cdfs: &mut self.cdfs,
            edges: &mut self.edges,
            surroundings: self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks),
            level_room: &mut self.level_room,
            needs_filter: true,
            needs_level_changes: is_first,
        });
    }

    /// Finds the best way to split a square. Returns its cost, or infinity if all ways cost more
    /// than the limit.
    fn search_square(&mut self, square: Square, limit: f32) -> f32 {
        if !square.is_inside(&self.frame.header.size) {
            self.whole_cost = 0.0;
            return 0.0;
        }
        let slot = SUPERBLOCK_LOG2 - square.log2;
        let comparison = self.compare(self.square_area(square), slot, limit);
        let parts = [[f32::INFINITY; 4]; 4];
        let mut tries = Tries { square, comparison, parts, shares: None };
        self.split(&mut tries);
        self.whole_cost = tries.parts[Partition::None as usize][0];
        let cost = self.settle(&tries.comparison);
        if self.frame.has_vectors() && cost < f32::INFINITY && !tries.comparison.is_current {
            self.fill_blocks(tries.comparison.start);
        }
        cost
    }

    /// Lets others see the blocks of the plan from a mark on.
    fn fill_blocks(&mut self, start: Mark) {
        for block in self.plan.blocks_from(start) {
            let (rows, columns) = block.places();
            self.blocks.fill(rows, columns, block.info());
        }
    }

    /// Tries a square as a single block, and then splits it in all ways that are worth trying.
    fn split(&mut self, tries: &mut Tries) {
        use Partition::{Horizontal, None, Split, Vertical};
        let square = tries.square;
        if self.frame.is_exact() {
            return self.split_lossless(tries);
        }
        if self.effort.kind.is_image() {
            return self.divide(tries);
        }
        let is_inter = self.frame.inter.is_some();
        if is_inter {
            self.expect_all_references(square);
        }
        let signs = (!is_inter).then(|| self.find_signs(square));
        let is_likely = match &signs {
            Some(signs) => square.log2 == 3 || self.is_whole_worth(square, signs),
            Option::None => self.is_whole_worth_inter(square),
        };
        if is_likely {
            self.try_partition(tries, None);
        } else if is_inter && square.log2 < SUPERBLOCK_LOG2 {
            self.expect_references_from_above(square);
        }
        let whole = tries.comparison.cost;
        let worth = match tries.comparison.is_current {
            true => {
                let block = self.plan.blocks_from(tries.comparison.start)[0];
                self.guess_worth(square, signs.as_ref(), &block, whole)
            }
            // The block costs more than the limit. If anything helps, this is most often quarters.
            false if self.allows(square, None) => Worth { quarters: true, others: false },
            // At the edge of an inter frame, large squares are rarely split into halves.
            false => Worth { quarters: true, others: !is_inter || square.log2 < SUPERBLOCK_LOG2 },
        };
        if worth.quarters && square.log2 > 3 {
            self.try_partition(tries, Split);
            if is_inter {
                self.expect_references_of_quarters(square);
            }
        }
        if !worth.others {
            return;
        }
        self.try_partition(tries, Horizontal);
        self.try_partition(tries, Vertical);
        if square.log2 > 3 {
            if self.effort.uneven_parts.allows(tries.comparison.cost, square.length4().pow(2) * 16)
            {
                self.try_uneven_parts(tries);
            }
        } else if tries.comparison.cost < whole {
            // Quarters are only of use if halves are better than the whole block.
            self.try_partition(tries, Split);
        }
    }

    /// Tries to split a square into three or four parts that are not all squares, if what is known
    /// about halves and quarters makes it likely that this is better.
    fn try_uneven_parts(&mut self, tries: &mut Tries) {
        use Partition::*;
        let [_, [upper, lower, ..], [left, right, ..], [a, b, c, d]] = tries.parts;
        let halves = [upper + lower, left + right];
        let estimates = [
            (HorizontalA, a + b + lower),
            (HorizontalB, upper + c + d),
            (VerticalA, a + c + right),
            (VerticalB, left + b + d),
            (Horizontal4, halves[0]),
            (Vertical4, halves[1]),
        ];
        for (partition, estimate) in estimates {
            if estimate < tries.comparison.cost {
                self.try_partition(tries, partition);
            }
        }
    }

    /// Splits a square in a certain way if this is possible, and keeps the result if it costs less
    /// than the best way so far.
    fn try_partition(&mut self, tries: &mut Tries, partition: Partition) {
        let Tries { square, comparison, parts, shares } = tries;
        if !self.allows(*square, partition) {
            return;
        }
        let has_parts = partition != Partition::None && square.log2 > 3;
        if self.effort.reserve > 0.0 && has_parts && comparison.cost < f32::INFINITY {
            shares.get_or_insert_with(|| self.guess_shares(*square));
        }
        let mut ignored = [0.0; 4];
        let parts = parts.get_mut(partition as usize).unwrap_or(&mut ignored);
        if self.frame.has_vectors() {
            // The blocks must not see others from another try.
            let length = square.length4();
            let (rows, columns) =
                (square.row..square.row + length, square.column..square.column + length);
            self.blocks.fill(rows, columns, BlockInfo::default());
        }
        self.attempt(comparison, partition, |s, limit| {
            s.encode_partition(*square, partition, limit, parts, shares)
        });
    }

    /// Whether a square can be split in a certain way.
    fn allows(&self, square: Square, partition: Partition) -> bool {
        let (has_rows, has_columns) = square.has_halves(&self.frame.header.size);
        let (shift_x, shift_y) = self.frame.shifts(1);
        let fits = || {
            partition.parts().iter().all(|part| {
                BlockSize::from_log2(square.log2 - part.width, square.log2 - part.height)
                    .is_some_and(|size| size.subsampled(shift_x, shift_y).is_some())
            })
        };
        match partition {
            Partition::None => has_rows && has_columns,
            Partition::Horizontal => has_columns && fits(),
            Partition::Vertical => has_rows && fits(),
            Partition::Split => true,
            _ => has_rows && has_columns && fits(),
        }
    }

    /// Splits a square in a certain way, and encodes all parts. Returns the cost, or infinity if it
    /// is more than the limit. `parts` gets the costs of the parts as single blocks. If `shares`
    /// tells how the cost is shared between the quarters, this gives up as soon as the parts that
    /// are left will probably cost too much.
    fn encode_partition(
        &mut self,
        square: Square,
        partition: Partition,
        limit: f32,
        parts: &mut [f32; 4],
        shares: &mut Option<Shares>,
    ) -> f32 {
        let mut cost = self.count_bits(|writer| writer.partition(square, partition));
        self.plan.partitions.push(partition);
        // What must be left of the limit after each part.
        let reserves = match shares {
            Some(shares) => {
                shares_after(partition, shares).map(|share| self.effort.reserve * share * limit)
            }
            None => [0.0; 4],
        };
        if cost >= limit {
            return f32::INFINITY;
        }
        if partition == Partition::Split && square.log2 > 3 {
            let mut costs = [0.0; 4];
            for (i, quarter) in square.quarters().into_iter().enumerate() {
                costs[i] = self.search_square(quarter, limit - cost);
                parts[i] = self.whole_cost;
                cost += costs[i];
                if cost + reserves[i] >= limit {
                    return f32::INFINITY;
                }
            }
            *shares = Some(costs.map(|part| part / cost));
            return cost;
        }
        let blocks = square.blocks(partition, &self.frame.header.size);
        for (((row, column, size), part), reserve) in blocks.zip(parts).zip(reserves) {
            *part = self.search_block(row, column, size, limit - cost);
            cost += *part;
            if cost + reserve >= limit {
                return f32::INFINITY;
            }
        }
        cost
    }

    /// Finds the best way to encode a block. Returns its cost, or infinity if that is more than
    /// the limit.
    fn search_block(&mut self, row: usize, column: usize, size: BlockSize, limit: f32) -> f32 {
        let (shift_x, shift_y) = self.frame.shifts(1);
        // Very small blocks share their color samples with the ones to the left and above.
        let shares_x = size.width4() == 1 && shift_x > 0;
        let shares_y = size.height4() == 1 && shift_y > 0;
        let is_last = !(shares_x && column % 2 == 0) && !(shares_y && row % 2 == 0);
        let weights =
            self.frame.quality.average_weights((row, column), (size.width4(), size.height4()));
        self.quality.start_block(weights);
        let is_lossless = self.frame.is_exact();
        let mut block = PlannedBlock {
            row,
            column,
            size,
            has_chroma: self.planes.len() > 1 && is_last,
            uv_size: size.subsampled(shift_x, shift_y).unwrap_or(size),
            tx_size: if is_lossless { TxSize::T4x4 } else { size.max_tx_size() },
            is_lossless,
            luma: IntraMode::default(),
            chroma: IntraMode::default(),
            cfl_alpha: [0; 2],
            palette_sizes: [0; 2],
            skip: false,
            skip_mode: false,
            segment: self.quality.segment,
            inter: None,
            tx_splits: 0,
            is_part: false,
        };
        // Images have so many levels that the bits for the segments do not matter
        if !self.frame.sequence.info.still_picture {
            self.choose_segment(&mut block);
        }
        if is_lossless {
            return self.search_lossless(block, limit);
        }
        if !self.frame.has_vectors() {
            self.rank_luma_modes(&block, f32::INFINITY);
            return self.encode_intra(block, limit);
        }
        let start = self.plan.mark();
        let cost = match self.frame.inter {
            Some(_) => self.search_all_modes(block, limit),
            None => self.search_with_copies(block, limit),
        };
        if cost < f32::INFINITY {
            self.fill_blocks(start);
        }
        cost
    }

    /// Chooses the segment of a block. The one with the best steps can have a number that needs many
    /// bits, and then another one is better.
    fn choose_segment(&mut self, block: &mut PlannedBlock) {
        let count = 16 * block.size.width4() * block.size.height4();
        let mut best = (f32::INFINITY, 0);
        for segment in 0..=self.frame.header.segmentation.last_active_segment {
            block.segment = segment;
            let cost = self.quality.mismatch(segment, count)
                + self.count_bits(|writer| writer.segment(block));
            if cost < best.0 {
                best = (cost, segment);
            }
        }
        block.segment = best.1;
        self.quality.segment = best.1;
    }

    /// What the errors in an area of a plane cost. The position and the size are in units of 4
    /// samples of the plane.
    fn error_cost(&self, plane: usize, place: (usize, usize), size: (usize, usize)) -> f32 {
        let samples = &self.planes[plane];
        let samples = (samples.tail(place.0 * 4, place.1 * 4), samples.stride());
        self.error_cost_of(samples, plane, place, size)
    }

    /// The same for an area whose samples are somewhere else.
    fn error_cost_of(
        &self,
        samples: Samples,
        plane: usize,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) -> f32 {
        let (place, size) = ((row * 4, column * 4), (width * 4, height * 4));
        let source = &self.frame.source[plane];
        let source = (source.tail(place.0, place.1), source.stride());
        let quality = &self.frame.quality;
        let factors = self.quality.contrast_weights;
        let mut error = if plane == 0 && factors != [0.0; 2] {
            let mut small = [0.0; 2];
            let contrasts = self.contrasts.of_parts((row, column), (width, height), &mut small);
            quality.error_with_contrast(place, size, source, samples, contrasts, factors)
        } else {
            quality.error(plane, self.frame.shifts(plane), place, size, source, samples)
        };
        if plane == 0 {
            error *= self.quality.size_weight((width, height));
        }
        error * self.quality.usual_weights[plane]
    }

    /// Encodes a block with the best way to predict it from the samples around it, after
    /// `rank_luma_modes`. Returns its cost, or infinity if that is more than the limit.
    fn encode_intra(&mut self, mut block: PlannedBlock, limit: f32) -> f32 {
        let (start, index) = (self.plan.mark(), self.plan.blocks.len());
        let first_transform = self.plan.transforms.len();
        self.plan.blocks.push(block);
        let mut cost = self.count_bits(|writer| writer.is_inter(&block));
        cost += self.search_luma(&mut block, limit - cost);
        if block.has_chroma && cost < limit {
            cost += self.search_chroma(&mut block, limit - cost);
        }
        if cost >= limit {
            return f32::INFINITY;
        }
        block.skip = self.plan.transforms[first_transform..].iter().all(|t| t.count == 0);
        if block.skip {
            block.segment = self.edges.predict_segment((block.row, block.column)).0;
        }
        cost += self.count_bits(|writer| {
            writer.skip(&block);
            writer.segment(&block);
        });
        self.plan.blocks[index] = block;
        self.edges.finish_block(&block, self.frame.shifts(1));
        let palettes = self.plan.read_from(start).palettes(&block);
        for (plane, palette) in palettes.into_iter().enumerate() {
            if let Some(palette) = palette {
                self.edges.keep_colors(&block, plane, palette);
            }
        }
        cost
    }

    /// Counts the bits for a part of a block, and gives their cost.
    fn count_bits(&mut self, write: impl FnOnce(&mut BlockWriter<BitCounter>)) -> f32 {
        self.count_parts(write) as f32 * PART_PRICE
    }

    /// The same in units of 1/1024 bits, which can be added up without rounding.
    fn count_parts(&mut self, write: impl FnOnce(&mut BlockWriter<BitCounter>)) -> u32 {
        let mut counter = BitCounter::new(&self.vector_costs);
        write(&mut BlockWriter {
            frame: self.frame,
            symbols: &mut counter,
            cdfs: &mut self.cdfs,
            edges: &mut self.edges,
            surroundings: self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks),
            level_room: &mut self.level_room,
            needs_filter: false,
            needs_level_changes: false,
        });
        counter.parts()
    }

    fn square_area(&self, square: Square) -> Area {
        let (shift_x, shift_y) = self.frame.shifts(1);
        let length = square.length4();
        // Without any loss, there are no samples to save.
        let planes = if self.frame.is_exact() { 0 } else { self.planes.len() };
        Area {
            planes: 0..planes,
            places: [
                (square.row, square.column),
                (square.row >> shift_y, square.column >> shift_x),
            ],
            sizes: [(length, length), (length >> shift_x, length >> shift_y)],
        }
    }

    /// The area of a block in some of the planes.
    fn block_area(&self, block: &PlannedBlock, planes: Range<usize>) -> Area {
        let (shift_x, shift_y) = self.frame.shifts(1);
        Area {
            planes,
            places: [(block.row, block.column), (block.row >> shift_y, block.column >> shift_x)],
            sizes: [block.size, block.uv_size].map(|size| (size.width4(), size.height4())),
        }
    }

    /// Starts to compare ways to encode an area. Those that cost more than the limit are of no
    /// use.
    fn compare<T>(&self, area: Area, slot: usize, limit: f32) -> Comparison<T> {
        Comparison {
            area,
            slot,
            edges: self.edges,
            start: self.plan.mark(),
            best: None,
            cost: limit,
            is_current: false,
        }
    }

    /// Encodes an area in another way, and keeps the result if it is the best so far. `encode`
    /// gets the cost of the best one. It returns its own cost, and can stop when this is higher.
    fn attempt<T>(
        &mut self,
        comparison: &mut Comparison<T>,
        way: T,
        encode: impl FnOnce(&mut Self, f32) -> f32,
    ) -> f32 {
        if comparison.is_current {
            self.save(comparison);
            comparison.is_current = false;
        }
        self.edges = comparison.edges;
        let area = &comparison.area;
        for plane in area.planes.clone() {
            self.known.unmark(plane, area.places[plane.min(1)], area.sizes[plane.min(1)]);
        }
        let middle = self.plan.mark();
        let cost = encode(self, comparison.cost);
        if cost < comparison.cost {
            self.plan.remove(comparison.start, middle);
            comparison.best = Some(way);
            comparison.cost = cost;
            comparison.is_current = true;
        } else {
            self.plan.truncate(middle);
        }
        cost
    }

    /// Goes back to the best way to encode an area. Returns its cost, or infinity if none was good
    /// enough.
    fn settle<T>(&mut self, comparison: &Comparison<T>) -> f32 {
        if comparison.best.is_none() {
            return f32::INFINITY;
        }
        let area = &comparison.area;
        for plane in area.planes.clone() {
            self.known.mark(plane, area.places[plane.min(1)], area.sizes[plane.min(1)]);
        }
        if !comparison.is_current {
            self.load(comparison);
        }
        comparison.cost
    }

    fn save<T>(&mut self, comparison: &Comparison<T>) {
        let saved = &mut self.saved[comparison.slot];
        saved.edges = self.edges;
        saved.samples.clear();
        for (plane, row, columns) in comparison.area.lines() {
            saved.samples.extend_from_slice(self.planes[plane].row(row, columns));
        }
    }

    fn load<T>(&mut self, comparison: &Comparison<T>) {
        let saved = &self.saved[comparison.slot];
        self.edges = saved.edges;
        let mut samples = &saved.samples[..];
        for (plane, row, columns) in comparison.area.lines() {
            let (line, rest) = samples.split_at(columns.len());
            self.planes[plane].row_mut(row, columns).copy_from_slice(line);
            samples = rest;
        }
    }
}

impl Area {
    /// The plane, row and columns of each line of samples.
    fn lines(&self) -> impl Iterator<Item = (usize, usize, Range<usize>)> + '_ {
        self.planes.clone().flat_map(|plane| {
            let (row, column) = self.places[plane.min(1)];
            let (width, height) = self.sizes[plane.min(1)];
            let columns = column * 4..(column + width) * 4;
            (row * 4..(row + height) * 4).map(move |row| (plane, row, columns.clone()))
        })
    }
}

/// A range that ends where another one ends, if it is longer.
fn until(range: Range<usize>, other: Range<usize>) -> Range<usize> {
    range.start..range.end.min(other.end)
}
