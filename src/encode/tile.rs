//! Encoding the tiles of a frame, which do not depend on each other.

use super::coefficients::LevelRoom;
use super::edges::{Edge, Edges, PartEdges};
use super::filters::{with_border, BlockGrids, ChosenFilters};
use super::frame::FrameContext;
use super::plan::{Plan, Square};
use super::search::{RowEnd, Search};
use super::symbol::{Gap, Recording, SymbolEncoder, SymbolList, SymbolSink};
use super::writer::BlockWriter;
use crate::cdf::Cdfs;
use crate::grid::{split_into_bands, Grid, GridMut};
use crate::pool::lock;
use crate::threads::Threads;
use crate::tile::restoration::Previous;
use std::ops::Range;
use std::sync::Mutex;

/// A frame whose blocks are decided. Only the filters are still missing.
pub(super) struct SearchedFrame {
    /// The samples that the decoder will get before the filters. The planes have a border.
    pub planes: Vec<Grid<u16>>,
    pub grids: BlockGrids,
    pub tiles: Vec<ListedTile>,
}

/// A tile that is ready to be written.
pub(super) struct ListedTile {
    /// The place in the frame, in units of 4 luma samples.
    rows: Range<usize>,
    columns: Range<usize>,
    symbols: SymbolList,
    /// The probabilities at the end.
    cdfs: Box<Cdfs>,
}

/// Decides how to encode the blocks of a frame.
pub(super) fn search_frame(frame: &FrameContext, threads: &Threads) -> SearchedFrame {
    let starts = [&frame.header.tiles.row_starts, &frame.header.tiles.column_starts];
    let [rows, columns] = starts.map(|starts| starts.windows(2).map(|ends| ends[0]..ends[1]));
    let areas = rows.flat_map(|rows| columns.clone().map(move |columns| (rows.clone(), columns)));
    let mut planes: Vec<Grid<u16>> = frame.source.iter().map(with_border).collect();
    let rows = frame.source[0].rows();
    let size = frame.superblock();
    let bands = split_into_bands(&mut planes, rows, size * 4, |plane| frame.shifts(plane).1);
    // There can be several tiles next to each other.
    let bands: Vec<_> = bands.into_iter().map(Mutex::new).collect();
    let tiles = threads.in_parallel(areas.collect(), |(rows, columns)| {
        let outputs = &bands[rows.start / size..];
        search_tile(frame, rows, columns, outputs, threads)
    });
    let (grids, tiles) = tiles.into_iter().unzip();
    let grids = BlockGrids::join(grids, &frame.header.size, threads);
    SearchedFrame { planes, grids, tiles }
}

/// Decides how to encode the blocks of a tile. `outputs` are the rows of all planes, for each row
/// of superblocks from the first one of the tile on.
fn search_tile(
    frame: &FrameContext,
    rows: Range<usize>,
    columns: Range<usize>,
    outputs: &[Mutex<Vec<GridMut<u16>>>],
    threads: &Threads,
) -> (BlockGrids, ListedTile) {
    let size = frame.superblock();
    let starts: Vec<usize> = rows.clone().step_by(size).collect();
    let ends: Vec<Mutex<RowEnd>> = starts.iter().map(|_| Mutex::default()).collect();
    type Finished = Mutex<Option<(Plan, Recording)>>;
    let finished: Vec<Finished> = starts.iter().map(|_| Mutex::default()).collect();
    let listing = Mutex::new(Listing::new(frame, &rows, &columns));
    // The plans of rows that are listed. Others use their memory again.
    let listed: Mutex<Vec<Plan>> = Mutex::default();
    // Lists the rows that are finished, except if another thread does so already.
    let list_rows = || {
        while let Ok(mut listing) = listing.try_lock() {
            let row = finished.get(listing.finished).and_then(|row| lock(row).take());
            let Some((plan, recording)) = row else { break };
            listing.add_row(&plan, recording);
            lock(&listed).push(plan);
        }
    };
    // Those that have finished a row can go through another one.
    let unused: Mutex<Vec<Box<Search>>> = Mutex::default();
    let searches = starts.iter().map(|_| None).collect();
    let count = columns.len().div_ceil(size);
    // Each row stays two superblocks behind the one above.
    threads.in_rows(searches, count, 2, |i, started: &mut Option<Box<Search>>| {
        let mut search = started.take().unwrap_or_else(|| match lock(&unused).pop() {
            Some(mut search) => {
                search.move_to(starts[i]);
                search
            }
            None => Box::new(Search::new(frame, starts[i], rows.clone(), columns.clone())),
        });
        search.search_next(i.checked_sub(1).map(|above| &ends[above]), &ends[i]);
        if let Some(progress) = frame.progress {
            progress.add_superblock();
        }
        if search.is_finished() {
            let plan = lock(&listed).pop().unwrap_or_default();
            *lock(&finished[i]) = Some(search.finish(&mut lock(&outputs[i]), plan));
            lock(&unused).push(search);
            list_rows();
        } else {
            *started = Some(search);
        }
    });
    // The last rows can be missing if another thread was still busy with the ones before.
    list_rows();
    let Listing { finished, grids, symbols, mut cdfs, all_cdfs, .. } =
        listing.into_inner().expect("a panic would have ended this function");
    assert_eq!(finished, starts.len());
    if let Some(list) = all_cdfs {
        cdfs.take_from(&list);
    }
    (grids, ListedTile { rows, columns, symbols, cdfs })
}

/// Lists the symbols of a tile, one row of superblocks after the other.
struct Listing<'a> {
    frame: &'a FrameContext<'a>,
    rows: &'a Range<usize>,
    columns: &'a Range<usize>,
    /// The number of rows that are done.
    finished: usize,
    grids: BlockGrids,
    symbols: SymbolList,
    cdfs: Box<Cdfs>,
    /// All probabilities as a list, if there are recordings. Then these adapt instead of the ones
    /// above.
    all_cdfs: Option<Vec<u16>>,
    level_room: Box<LevelRoom>,
    /// The lower edges of the last row, for each part of it that is as wide as 64 luma samples.
    above: Vec<Edge>,
}

impl<'a> Listing<'a> {
    fn new(frame: &'a FrameContext, rows: &'a Range<usize>, columns: &'a Range<usize>) -> Self {
        Listing {
            frame,
            rows,
            columns,
            finished: 0,
            grids: BlockGrids::new(rows, columns),
            symbols: SymbolList::default(),
            cdfs: Box::new(frame.cdfs.clone()),
            all_cdfs: frame.effort.adapts.then(|| frame.cdfs.to_list()),
            level_room: Default::default(),
            above: vec![Edge::default(); columns.len().div_ceil(16)],
        }
    }

    /// Adds a row. A recording is the faster way to find its symbols, if there is one.
    fn add_row(&mut self, plan: &Plan, recording: Recording) {
        self.grids.add(plan, &self.frame.header.size);
        if let Some(cdfs) = &mut self.all_cdfs {
            self.symbols.add_recording(recording, cdfs);
            self.finished += 1;
            return;
        }
        let size = self.frame.superblock();
        let row = self.rows.start + self.finished * size;
        let (mut edges, mut part_edges) = (Edges::default(), PartEdges::default());
        let mut plan = plan.read();
        let columns = self.columns.clone().step_by(size).zip(self.above.chunks_mut(size / 16));
        for (column, above) in columns {
            for (i, above) in above.iter().enumerate() {
                part_edges.set_above(column + i * 16, *above);
            }
            self.symbols.leave_gap(Gap::Superblock);
            let blocks = &self.grids.blocks;
            let mut writer = BlockWriter {
                frame: self.frame,
                symbols: &mut self.symbols,
                cdfs: &mut self.cdfs,
                edges: &mut edges,
                surroundings: self.frame.surroundings(self.rows, self.columns, blocks),
                level_room: &mut self.level_room,
                needs_filter: true,
                needs_level_changes: true,
            };
            let square = Square { row, column, log2: size.ilog2() as usize + 2 };
            writer.superblock(square, &mut plan, &mut part_edges);
            for (i, above) in above.iter_mut().enumerate() {
                *above = *part_edges.above(column + i * 16);
            }
        }
        self.finished += 1;
    }
}

impl ListedTile {
    /// Writes the tile. Gives its bytes, and the probabilities at the end.
    pub fn write(mut self, frame: &FrameContext, filters: &ChosenFilters) -> (Vec<u8>, Box<Cdfs>) {
        let size = frame.superblock();
        let (columns, rows) = (self.columns.step_by(size), self.rows.step_by(size));
        let mut places = rows.flat_map(|row| columns.clone().map(move |column| (row, column)));
        let mut place = (0, 0);
        let modes = &mut self.cdfs.modes;
        let mut previous = [Previous::default(); 3];
        let mut last_changes = [0; 4];
        let mut symbols = SymbolEncoder::new();
        symbols.list(&self.symbols, |symbols, gap| match gap {
            Gap::Superblock => {
                place = places.next().expect("each superblock has one of these gaps");
                let units = &filters.restoration;
                let cdf = &mut modes.use_wiener;
                frame.write_restoration_units(place, units, &mut previous, symbols, cdf);
            }
            Gap::DirectionalFilter(part) => {
                let (part, parts) = (usize::from(part), size / 16);
                let index =
                    filters.cdef[(place.0 / 16 + part / parts, place.1 / 16 + part % parts)];
                // If all strengths are zero, there is nothing to choose.
                if let Ok(index) = u32::try_from(index) {
                    symbols.bits(index, u32::from(frame.header.cdef.bits));
                }
            }
            Gap::LevelChanges => {
                if !frame.header.deltas.loop_filter {
                    return;
                }
                let changes = filters.level_changes[(place.0 / 16, place.1 / 16)];
                // The quantizer never changes.
                symbols.symbol(0, &mut modes.delta_q);
                let count = if frame.sequence.planes() > 1 { 4 } else { 2 };
                let shift = frame.header.deltas.loop_filter_shift;
                for (i, cdf) in modes.delta_lf_multi.iter_mut().enumerate().take(count) {
                    let difference = changes[i] - last_changes[i];
                    write_change(difference >> shift, symbols, cdf);
                }
                last_changes = changes;
            }
        });
        (symbols.finish(), self.cdfs)
    }
}

/// Writes the difference between two changes of deblocking levels.
fn write_change(difference: i8, symbols: &mut SymbolEncoder, cdf: &mut [u16; 5]) {
    /// Larger numbers have one more part.
    const LARGE: u32 = 3;
    let size = u32::from(difference.unsigned_abs());
    symbols.symbol(size.min(LARGE) as usize, cdf);
    if size >= LARGE {
        let count = (size - 1).ilog2();
        symbols.bits(count - 1, 3);
        symbols.bits(size - 1 - (1 << count), count);
    }
    if size > 0 {
        symbols.bit(difference < 0);
    }
}
