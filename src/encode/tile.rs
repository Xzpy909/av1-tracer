//! Encoding the tiles of a frame, which do not depend on each other.

use super::edges::{Edge, Edges};
use super::filters::{BlockGrids, ChosenFilters};
use super::frame::FrameContext;
use super::plan::{Plan, Square};
use super::search::{RowEnd, Search, SUPERBLOCK, SUPERBLOCK_LOG2};
use super::symbol::{Gap, SymbolEncoder, SymbolList, SymbolSink};
use super::writer::BlockWriter;
use crate::cdf::Cdfs;
use crate::grid::{split_into_bands, Grid};
use crate::pool::lock;
use crate::threads::Threads;
use crate::tile::coefficients::Levels;
use crate::tile::restoration::Previous;
use std::ops::Range;
use std::sync::Mutex;

/// A frame whose blocks are decided. Only the filters are still missing.
pub(super) struct SearchedFrame {
    /// The samples that the decoder will get before the filters.
    pub planes: Vec<Grid<u16>>,
    pub grids: BlockGrids,
    pub tiles: Vec<ListedTile>,
}

struct SearchedTile {
    /// The planes of each row of superblocks, which also have some lines above it.
    samples: Vec<Vec<Grid<u16>>>,
    grids: BlockGrids,
    symbols: ListedTile,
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
    let tiles = threads
        .in_parallel(areas.collect(), |(rows, columns)| search_tile(frame, rows, columns, threads));

    let grid = |plane: &Grid<u16>| Grid::new(plane.rows(), plane.columns(), 0);
    let mut planes: Vec<Grid<u16>> = frame.source.iter().map(grid).collect();
    let shift = |plane: usize| frame.shifts(plane).1;
    let end = planes[0].rows().end;
    let bands = split_into_bands(&mut planes, 0..end, SUPERBLOCK * 4, shift);
    // There can be several tiles next to each other.
    let mut parts: Vec<Vec<Vec<Grid<u16>>>> = bands.iter().map(|_| Vec::new()).collect();
    let (mut grids, mut lists) = (Vec::new(), Vec::new());
    for tile in tiles {
        let first = tile.symbols.rows.start / SUPERBLOCK;
        parts[first..].iter_mut().zip(tile.samples).for_each(|(parts, new)| parts.push(new));
        grids.push(tile.grids);
        lists.push(tile.symbols);
    }
    let work = bands.into_iter().zip(parts).enumerate().collect();
    threads.in_parallel(work, |(row, (outputs, parts)): (usize, (Vec<_>, _))| {
        for (plane, output) in outputs.into_iter().enumerate() {
            for (y, line) in ((row * SUPERBLOCK * 4) >> shift(plane)..).zip(output) {
                for samples in parts.iter().map(|planes| &planes[plane]) {
                    line[samples.columns()].copy_from_slice(samples.row(y, samples.columns()));
                }
            }
        }
    });
    SearchedFrame {
        planes,
        grids: BlockGrids::join(grids, &frame.header.size, threads),
        tiles: lists,
    }
}

/// Decides how to encode the blocks of a tile.
fn search_tile(
    frame: &FrameContext,
    rows: Range<usize>,
    columns: Range<usize>,
    threads: &Threads,
) -> SearchedTile {
    let starts: Vec<usize> = rows.clone().step_by(SUPERBLOCK).collect();
    let ends: Vec<Mutex<RowEnd>> = starts.iter().map(|_| Mutex::default()).collect();
    let plans: Vec<Mutex<Option<Plan>>> = starts.iter().map(|_| Mutex::default()).collect();
    let listing = Mutex::new(Listing::new(frame, &rows, &columns));
    // Lists the rows that are finished, except if another thread does so already.
    let list_rows = || {
        while let Ok(mut listing) = listing.try_lock() {
            let plan = plans.get(listing.finished).and_then(|plan| lock(plan).take());
            let Some(plan) = plan else { break };
            listing.add_row(&plan);
        }
    };
    let searches = starts.iter().map(|_| (None, Vec::new())).collect();
    let count = columns.len().div_ceil(SUPERBLOCK);
    // Each row stays two superblocks behind the one above.
    let searches = threads.in_rows(searches, count, 2, |i, (started, samples)| {
        let mut search = started.take().unwrap_or_else(|| {
            Box::new(Search::new(frame, starts[i], rows.clone(), columns.clone()))
        });
        search.search_next(i.checked_sub(1).map(|above| &ends[above]), &ends[i]);
        if let Some(progress) = frame.progress {
            progress.add_superblock();
        }
        if search.is_finished() {
            let (planes, plan) = search.finish();
            *samples = planes;
            *lock(&plans[i]) = Some(plan);
            list_rows();
        } else {
            *started = Some(search);
        }
    });
    // The last rows can be missing if another thread was still busy with the ones before.
    list_rows();
    let Listing { finished, grids, symbols, cdfs, .. } =
        listing.into_inner().expect("a panic would have ended this function");
    assert_eq!(finished, starts.len());
    SearchedTile {
        samples: searches.into_iter().map(|(_, samples)| samples).collect(),
        grids,
        symbols: ListedTile { rows, columns, symbols, cdfs },
    }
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
    levels: Box<Levels>,
    /// The lower edges of the last row, for each superblock.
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
            levels: Default::default(),
            above: vec![Edge::default(); columns.len().div_ceil(SUPERBLOCK)],
        }
    }

    fn add_row(&mut self, plan: &Plan) {
        self.grids.add(plan, &self.frame.header.size);
        let row = self.rows.start + self.finished * SUPERBLOCK;
        let mut edges = Edges::default();
        let mut plan = plan.read();
        for (column, above) in self.columns.clone().step_by(SUPERBLOCK).zip(&mut self.above) {
            edges.above = *above;
            self.symbols.leave_gap(Gap::Superblock);
            let blocks = &self.grids.blocks;
            let mut writer = BlockWriter {
                frame: self.frame,
                symbols: &mut self.symbols,
                cdfs: &mut self.cdfs,
                edges: &mut edges,
                surroundings: self.frame.surroundings(self.rows, self.columns, blocks),
                levels: &mut self.levels,
                needs_filter: true,
            };
            writer.square(Square { row, column, log2: SUPERBLOCK_LOG2 }, &mut plan);
            *above = edges.above;
        }
        self.finished += 1;
    }
}

impl ListedTile {
    /// Writes the tile. Gives its bytes, and the probabilities at the end.
    pub fn write(mut self, frame: &FrameContext, filters: &ChosenFilters) -> (Vec<u8>, Box<Cdfs>) {
        let columns = self.columns.step_by(SUPERBLOCK);
        let rows = self.rows.step_by(SUPERBLOCK);
        let mut places = rows.flat_map(|row| columns.clone().map(move |column| (row, column)));
        let mut place = (0, 0);
        let cdf = &mut self.cdfs.modes.use_wiener;
        let mut previous = [Previous::default(); 3];
        let mut symbols = SymbolEncoder::new();
        symbols.list(&self.symbols, |symbols, gap| match gap {
            Gap::Superblock => {
                place = places.next().expect("each superblock has one of these gaps");
                let units = &filters.restoration;
                frame.write_restoration_units(place, units, &mut previous, symbols, cdf);
            }
            Gap::DirectionalFilter => {
                let index = filters.cdef[(place.0 / SUPERBLOCK, place.1 / SUPERBLOCK)];
                // If all strengths are zero, there is nothing to choose.
                if let Ok(index) = u32::try_from(index) {
                    symbols.bits(index, u32::from(frame.header.cdef.bits));
                }
            }
        });
        (symbols.finish(), self.cdfs)
    }
}
