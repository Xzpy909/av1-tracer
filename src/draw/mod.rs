//! Making the samples of a frame, after everything about its blocks has been read.
//!
//! Each row of superblocks is a task of its own, so several threads can work on a frame. A row
//! needs very little from the one above: the last line for predicting intra blocks, and the last
//! few lines for the filters. The rows below can still be missing, because nothing depends on them.
//! The first row of a tile only needs the lines for the filters. It can be drawn before the one above,
//! whose thread filters both then.
//!
//! If blocks can be copied from everywhere above, the rows of a tile are drawn one after the other.

mod blocks;
mod inter;
mod intra;

use crate::filter::cdef::{Region, RegionEnd};
use crate::filter::deblock::Edges;
use crate::filter::{self, FilterBuffers, FrameFilters};
use crate::frame::Picture;
use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader};
use crate::pool::{lock, Queue, Shared, Task};
use crate::predict::inter::Scale;
use crate::predict::warp::Warp;
use crate::sample::Sample;
use crate::tile::Plan;
use crate::transform::Coefficients;
use blocks::Painter;
use inter::Predictions;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// How many lines above a row of superblocks the filters need, in addition to those that they
/// change.
const CONTEXT: usize = 2;
/// The space to the left and right of the frame.
const BORDER: usize = 16;

/// A frame whose samples are being made.
pub(crate) struct Drawing<T> {
    pub sequence: Arc<SequenceHeader>,
    pub header: Arc<FrameHeader>,
    /// The reference frames by their numbers. The first is not used.
    pub references: [Option<Arc<Picture>>; 8],
    pub scales: [Scale; 8],
    /// Motion of the whole frame that is more than a translation.
    pub global_warps: [Option<Warp>; 8],
    pub filters: FrameFilters,
    /// What each row of superblocks leaves behind for the next one.
    handovers: Vec<Shared<Handover<T>>>,
    /// The rows of each row of tiles, if they have to be drawn in their order.
    chains: Vec<Mutex<Chain>>,
    pub picture: Arc<Picture>,
    queue: Arc<Queue>,
}

/// Memory that a thread uses again for each row. Most threads only need one of the two kinds.
#[derive(Default)]
pub(crate) struct Scratch {
    pub bytes: Option<Memory<u8>>,
    pub shorts: Option<Memory<u16>>,
}

pub(crate) struct Memory<T> {
    /// The samples of the row, and some lines above.
    planes: Vec<Grid<T>>,
    /// This is there as soon as a block comes from another frame, or from earlier in the same one.
    predictions: Option<Box<Predictions<T>>>,
    coefficients: Coefficients,
    /// What the filters need to know about the blocks.
    edges: Edges,
    region: Region,
    filters: FilterBuffers<T>,
    /// The finished samples, if the picture does not keep them.
    output: Vec<Grid<T>>,
}

impl<T: Sample> Default for Memory<T> {
    fn default() -> Self {
        Memory {
            planes: Vec::new(),
            predictions: None,
            coefficients: Coefficients::default(),
            edges: Edges::default(),
            region: Region::default(),
            filters: FilterBuffers::default(),
            output: Vec::new(),
        }
    }
}

/// What a row of superblocks leaves behind for the next one.
#[derive(Default)]
struct Handover<T> {
    /// How much of the last line is there, in units of 4 luma samples.
    ready: usize,
    /// How much of it there should be before the next row goes on, if that one waits.
    wanted: usize,
    /// The last line of each plane before the filters.
    line: Vec<Vec<T>>,
    tail: Option<Tail<T>>,
    /// The next row, if it was drawn before and only needs the tail.
    next: Option<Memory<T>>,
}

/// What the filters need from a row of superblocks for the next one.
#[derive(Default)]
struct Tail<T> {
    /// The last lines of each plane, with all edges smoothed except for the one below.
    lines: Vec<Vec<T>>,
    /// What is known about the last blocks, for smoothing edges and for the directional filter.
    edges: Vec<u8>,
    region: RegionEnd,
}

/// Rows of superblocks that need everything above them. Waking up another thread for each one takes
/// longer than drawing it, so a thread goes on with the next row as long as there is one.
struct Chain {
    /// What has been read for the rows that wait.
    plans: BTreeMap<usize, Vec<Plan>>,
    /// The number of the next row.
    next: usize,
    /// Whether a thread draws one.
    is_busy: bool,
}

/// Lets the others know if a thread panics, so that they do not wait forever.
struct FailureGuard<'a, T>(&'a Drawing<T>, usize);

impl<T> Drop for FailureGuard<'_, T> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.handovers[self.1].fail();
            self.0.picture.fail();
        }
    }
}

/// A drawing with any kind of samples.
pub(crate) trait DrawRows: Send + Sync {
    /// Adds a task for the next row of superblocks. It comes with the plans of all tiles from left to
    /// right.
    fn add_row(self: Arc<Self>, row: usize, plans: Vec<Plan>);
}

impl<T: Sample> DrawRows for Drawing<T> {
    fn add_row(self: Arc<Self>, row: usize, plans: Vec<Plan>) {
        self.filters.add_units(plans.iter().flat_map(|plan| &plan.restoration));
        let queue = self.queue.clone();
        let drawing = self.clone();
        let task: Task = Box::new(move |scratch| match self.header.intrabc {
            true => self.draw_in_order(row, plans, T::memory(scratch)),
            false => self.draw_row(row, plans, T::memory(scratch)),
        });
        // The others also need earlier frames, whose rows may not have started yet.
        match drawing.header.frame_type.is_intra() {
            true => queue.add_early(task, Box::new(move || drawing.is_ready(row))),
            false => queue.add(task),
        }
    }
}

impl<T: Sample> Drawing<T> {
    /// Prepares to draw the rows of superblocks.
    pub fn new(
        (sequence, header): (Arc<SequenceHeader>, Arc<FrameHeader>),
        references: [Option<Arc<Picture>>; 8],
        scales: [Scale; 8],
        global_warps: [Option<Warp>; 8],
        picture: Arc<Picture>,
        queue: Arc<Queue>,
    ) -> Self {
        let starts =
            &header.tiles.row_starts[..if header.intrabc { header.tiles.rows() } else { 0 }];
        let chains = starts.iter().map(|start| {
            let next = start * 4 / sequence.superblock_size();
            Mutex::new(Chain { plans: BTreeMap::new(), next, is_busy: false })
        });
        Drawing {
            chains: chains.collect(),
            filters: FrameFilters::new(&sequence, &header),
            handovers: (0..picture.band_count()).map(|_| Shared::default()).collect(),
            sequence,
            header,
            references,
            scales,
            global_warps,
            picture,
            queue,
        }
    }

    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        self.sequence.shifts(plane)
    }

    /// The luma lines of a row of superblocks. The last one can go beyond the frame.
    fn lines(&self, row: usize) -> Range<usize> {
        let size = self.sequence.superblock_size();
        row * size..(row + 1) * size
    }

    /// How many lines above the row belong to its band, or are needed for the filters.
    fn lines_above(&self, shift_y: usize) -> usize {
        (self.picture.band_offset() >> shift_y) + CONTEXT
    }

    /// The part of a plane's width that has blocks.
    fn coded_width(&self, plane: usize) -> usize {
        (self.header.size.mi_cols * 4) >> self.shifts(plane).0
    }

    /// Whether a row is the first one of its tiles.
    fn starts_tiles(&self, row: usize) -> bool {
        self.header.tiles.row_starts.contains(&(self.lines(row).start / 4))
    }

    /// Whether a row of an intra frame does not have to wait. The one above should be so far ahead
    /// that this is unlikely.
    fn is_ready(&self, row: usize) -> bool {
        let enough = self.header.size.mi_cols / 4;
        let is_ahead = || self.handovers[row - 1].look(|handover| handover.ready >= enough);
        self.header.intrabc || self.starts_tiles(row) || is_ahead()
    }

    /// Draws a row as soon as all others above it in its tiles are done. If another thread is at
    /// work on these, it will also draw this one.
    fn draw_in_order(&self, row: usize, plans: Vec<Plan>, memory: &mut Memory<T>) {
        let start = self.lines(row).start / 4;
        let tile = self.header.tiles.row_starts.partition_point(|&first| first <= start) - 1;
        let mut chain = lock(&self.chains[tile]);
        chain.plans.insert(row, plans);
        if std::mem::replace(&mut chain.is_busy, true) {
            return;
        }
        loop {
            let next = chain.next;
            let Some(plans) = chain.plans.remove(&next) else { break };
            drop(chain);
            self.draw_row(next, plans, memory);
            chain = lock(&self.chains[tile]);
            chain.next += 1;
        }
        chain.is_busy = false;
    }

    fn draw_row(&self, row: usize, plans: Vec<Plan>, memory: &mut Memory<T>) {
        let _guard = FailureGuard(self, row);
        let Memory { planes, predictions, coefficients, edges, region, .. } = memory;
        self.make_room(row, planes);
        let lines = self.lines(row);
        let (rows, columns) = (lines.start / 4..lines.end / 4, self.header.size.mi_cols);
        let (deblock, header) = (&self.filters.deblock, &self.header);
        deblock.start(edges, rows.clone(), columns);
        region.start(rows.clone(), columns);

        let marks = (&mut *edges, &mut *region);
        let mut painter = Painter::new(self, row, planes, predictions, coefficients, marks);
        plans.iter().for_each(|plan| painter.draw(plan));
        self.queue.keep_plans(plans, self.handovers.len());

        deblock.smooth_vertical_edges(edges, header, planes, rows.clone());
        deblock.smooth_horizontal_edges(edges, header, planes, rows.start + 1..rows.end);
        // Without filters, the bands are the rows of superblocks.
        let needs_tail = self.picture.band_offset() > 0;
        let mut next = None;
        if needs_tail && row + 1 < self.handovers.len() {
            next = self.hand_over_tail(row, planes, edges, region);
        }
        let mut is_ready = true;
        if needs_tail && row > 0 && self.starts_tiles(row) {
            // The row above may not even be read yet. So whoever draws it goes on with this one.
            self.handovers[row - 1].change(|handover| {
                is_ready = handover.tail.is_some();
                if !is_ready {
                    handover.next = Some(std::mem::take(memory));
                }
            });
        }
        if is_ready {
            self.filter_row(row, memory);
        }
        if let Some(mut memory) = next {
            self.filter_row(row + 1, &mut memory);
        }
    }

    /// Finishes a row that was drawn, as soon as the tail of the one above is there.
    fn filter_row(&self, row: usize, memory: &mut Memory<T>) {
        let Memory { planes, edges, region, filters, output, .. } = memory;
        if self.picture.band_offset() > 0 && row > 0 {
            self.take_tail(row, planes, edges, region);
            let start = self.lines(row).start / 4;
            let (deblock, header) = (&self.filters.deblock, &self.header);
            deblock.smooth_horizontal_edges(edges, header, planes, start..start + 1);
        }
        if self.picture.keeps_samples() {
            let mut band = self.picture.fill(row);
            filter::finish_band(self, region, row, planes, &mut band.planes(), filters);
            self.picture.finish(band);
            if self.picture.taker::<T>().is_some() {
                let picture = self.picture.clone();
                self.queue.add_or_run(Box::new(move |_| picture.show_band::<T>(row)));
            }
            return;
        }
        let taker = self.picture.taker().expect("something takes what is not kept");
        output.resize_with(planes.len(), Grid::default);
        for (plane, output) in output.iter_mut().enumerate() {
            let (shift_x, shift_y) = self.shifts(plane);
            let columns = 0..self.picture.band_width(shift_x);
            output.reuse(self.picture.band_rows(row, shift_y), columns, T::default());
        }
        let mut outputs: Vec<_> = output.iter_mut().map(Grid::view_mut).collect();
        filter::finish_band(self, region, row, planes, &mut outputs, filters);
        taker.take(row, &output.iter().map(Grid::view).collect::<Vec<_>>());
        self.picture.notify();
    }

    /// Prepares the planes for a row.
    fn make_room(&self, row: usize, planes: &mut Vec<Grid<T>>) {
        let count = self.sequence.planes();
        let size = self.sequence.superblock_size();
        planes.truncate(count);
        for plane in 0..count {
            let (shift_x, shift_y) = self.shifts(plane);
            let above = self.lines_above(shift_y);
            let height = above + (size >> shift_y) + CONTEXT;
            // Blocks can reach behind the edge of the frame.
            let width = (self.header.size.mi_cols * 4).next_multiple_of(128) >> shift_x;
            let is_right = planes.get(plane).is_some_and(|grid| {
                grid.stride() == width + 2 * BORDER && grid.data().len() == height * grid.stride()
            });
            if !is_right {
                planes.truncate(plane);
                planes.push(Grid::with_border(height, width, BORDER, T::default()));
            }
            planes[plane].move_to((row * size) >> shift_y, above);
        }
    }

    /// Keeps the last line for the row below, up to a column in units of 4 luma samples. Without
    /// other threads, nobody needs it before it is complete.
    fn hand_over_line(&self, row: usize, planes: &[Grid<T>], end: usize) {
        let (is_last, columns) = (row + 1 == self.handovers.len(), self.header.size.mi_cols);
        let is_alone = self.queue.threads() == 1 || self.header.intrabc;
        if is_last || end < columns && is_alone {
            return;
        }
        let end = end.min(columns);
        self.handovers[row].change_some(|handover| {
            if handover.line.is_empty() {
                let widths = (0..planes.len()).map(|plane| self.coded_width(plane));
                handover.line = widths.map(Vec::with_capacity).collect();
            }
            for (plane, (samples, line)) in planes.iter().zip(&mut handover.line).enumerate() {
                let (shift_x, shift_y) = self.shifts(plane);
                let last = (self.lines(row).end >> shift_y) - 1;
                line.extend_from_slice(samples.row(last, line.len()..(end * 4) >> shift_x));
            }
            handover.ready = end;
            end >= handover.wanted
        });
    }

    /// Copies the last line of the row above, from where it is known to at least `end`. Returns
    /// how much is known now.
    fn take_line(&self, row: usize, planes: &mut [Grid<T>], known: usize, end: usize) -> usize {
        let columns = self.header.size.mi_cols;
        self.handovers[row - 1].wait_for(|handover| {
            if handover.ready < end.max(handover.wanted) {
                // Waiting takes long, so this row should not have to do it again soon.
                handover.wanted = handover.wanted.max((end + columns / 8).min(columns));
                return None;
            }
            handover.wanted = 0;
            for (plane, (samples, line)) in planes.iter_mut().zip(&handover.line).enumerate() {
                let (shift_x, shift_y) = self.shifts(plane);
                let columns = (known * 4) >> shift_x..(handover.ready * 4) >> shift_x;
                let above = (self.lines(row).start >> shift_y) - 1;
                samples.row_mut(above, columns.clone()).copy_from_slice(&line[columns]);
            }
            Some(handover.ready)
        })
    }

    /// Keeps what the filters need for the row below. Gives back that row if it was already drawn.
    fn hand_over_tail(
        &self,
        row: usize,
        planes: &[Grid<T>],
        edges: &Edges,
        region: &Region,
    ) -> Option<Memory<T>> {
        let lines = planes.iter().enumerate().map(|(plane, samples)| {
            let shift_y = self.shifts(plane).1;
            let end = self.lines(row).end >> shift_y;
            let width = self.coded_width(plane);
            let lines = end - self.lines_above(shift_y)..end;
            let mut tail = Vec::with_capacity(lines.len() * width);
            lines.for_each(|y| tail.extend_from_slice(samples.row(y, 0..width)));
            tail
        });
        let (edges, region) = (self.filters.deblock.end(edges), region.end());
        let tail = Tail { lines: lines.collect(), edges, region };
        let mut next = None;
        self.handovers[row].change(|handover| {
            handover.tail = Some(tail);
            next = handover.next.take();
        });
        next
    }

    fn take_tail(
        &self,
        row: usize,
        planes: &mut [Grid<T>],
        edges: &mut Edges,
        region: &mut Region,
    ) {
        let tail = self.handovers[row - 1].wait_for(|handover| {
            let tail = handover.tail.take()?;
            // Nobody needs the line any longer, so the next row can use its memory.
            handover.line = Vec::new();
            Some(tail)
        });
        for (plane, (samples, tail)) in planes.iter_mut().zip(&tail.lines).enumerate() {
            let shift_y = self.shifts(plane).1;
            let start = (self.lines(row).start >> shift_y) - self.lines_above(shift_y);
            let width = self.coded_width(plane);
            for (y, line) in tail.chunks_exact(width).enumerate() {
                samples.row_mut(start + y, 0..width).copy_from_slice(line);
            }
        }
        self.filters.deblock.add_above(edges, &tail.edges);
        region.add_above(&tail.region);
    }
}
