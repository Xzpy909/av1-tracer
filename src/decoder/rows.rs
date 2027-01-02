//! Passing on the rows of superblocks of a frame while its tiles are read.

use super::reading::Setup;
use crate::draw::DrawRows;
use crate::grid::Grid;
use crate::pool::lock;
use crate::tile::Plan;
use std::sync::{Arc, Mutex};

/// The rows of superblocks of a frame. Each one is drawn as soon as all tiles and all rows before it
/// have been read.
pub(super) struct Rows {
    setup: Arc<Setup>,
    drawing: Arc<dyn DrawRows>,
    /// The height of a row in units of 4 luma samples.
    size: usize,
    state: Mutex<State>,
}

struct State {
    /// For each row, what has been read in the tiles from left to right.
    plans: Vec<Vec<Plan>>,
    /// The number of rows that were passed on.
    count: usize,
    /// Whether they may be drawn. All rows of earlier frames have to come first.
    is_open: bool,
    /// Whether a thread is passing them on.
    is_busy: bool,
    /// The segments of the blocks, if they are new in this frame.
    segments: Option<Grid<u8>>,
}

impl Rows {
    /// Without `is_open`, the rows wait for a call of [`open`](Self::open).
    pub fn new(setup: Arc<Setup>, drawing: Arc<dyn DrawRows>, is_open: bool) -> Self {
        let header = &setup.frame.header;
        let (rows, columns) = (header.size.mi_rows, header.size.mi_cols);
        let (segmentation, size) = (&header.segmentation, setup.superblock_size());
        let has_segments = segmentation.enabled && segmentation.update_map;
        let state = State {
            plans: (0..rows.div_ceil(size)).map(|_| Vec::new()).collect(),
            count: 0,
            is_open,
            is_busy: false,
            segments: has_segments.then(|| Grid::new(0..rows, 0..columns, 0)),
        };
        Rows { setup, drawing, size, state: Mutex::new(state) }
    }

    /// Takes over a row that was read in one of the tiles.
    pub fn add(&self, plan: Plan) {
        let header = &self.setup.frame.header;
        let mut state = lock(&self.state);
        let rows = plan.row..(plan.row + self.size).min(header.size.mi_rows);
        if let Some(segments) = &mut state.segments {
            for block in &plan.blocks {
                let ((row, column), size) = (block.place(), block.info.size);
                let (end_row, end_column) = (row + size.height4(), column + size.width4());
                let rows = row..end_row.min(header.size.mi_rows);
                let columns = column..end_column.min(header.size.mi_cols);
                segments.fill(rows, columns, block.info.segment_id);
            }
        }
        let plans = &mut state.plans[rows.start / self.size];
        let place = plans.partition_point(|other| other.columns.start < plan.columns.start);
        plans.insert(place, plan);
        if plans.len() == header.tiles.columns() && header.frame_type.has_references() {
            // Other threads may already be waiting for the motion.
            let motion: Vec<_> = plans.iter().map(|plan| &plan.motion).collect();
            self.setup.frame.motion.add_rows(&motion, rows.start / 2..rows.end / 2);
        }
        drop(state);
        self.pass_on();
    }

    /// Lets the rows be drawn. If everything has been read, all of them are passed on now.
    pub fn open(&self) {
        lock(&self.state).is_open = true;
        self.pass_on();
    }

    /// The segments of the blocks, if they are new in this frame.
    pub fn take_segments(&self) -> Option<Grid<u8>> {
        lock(&self.state).segments.take()
    }

    /// Passes on all rows that are complete. Without other threads, this already draws them.
    fn pass_on(&self) {
        let columns = self.setup.frame.header.tiles.columns();
        let mut state = lock(&self.state);
        if std::mem::replace(&mut state.is_busy, true) {
            // The other thread looks again.
            return;
        }
        while state.is_open {
            let row = state.count;
            let plans = state.plans.get_mut(row).filter(|plans| plans.len() == columns);
            let Some(plans) = plans.map(std::mem::take) else {
                break;
            };
            state.count += 1;
            drop(state);
            self.drawing.clone().add_row(row, plans);
            state = lock(&self.state);
        }
        state.is_busy = false;
    }
}
