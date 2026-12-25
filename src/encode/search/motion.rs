//! Finding out where a block is in another frame.

use super::{Search, SUPERBLOCK};
use crate::block::{mode, Mv};
use crate::encode::motion::Offset;
use crate::encode::plan::{InterMode, ModeContexts, PlannedBlock};
use crate::encode::pyramid::{difference, SmallPlane, BORDER};
use crate::header::NONE;
use crate::tile::candidates::Candidates;

/// The largest number of steps with whole samples.
const MAX_STEPS: usize = 24;

/// A block, and the best place in another frame so far.
struct WholeSamples<'a> {
    /// The position and the size of the block in samples.
    place: (isize, isize),
    size: (usize, usize),
    current: &'a SmallPlane,
    reference: &'a SmallPlane,
    /// New vectors are written as differences from this one.
    predicted: Mv,
    /// The cost of a difference between samples, and of a bit.
    prices: (f32, f32),
    offset: Offset,
    cost: f32,
}

impl WholeSamples<'_> {
    /// Looks at another place, and keeps it if it is better.
    fn attempt(&mut self, offset: Offset) {
        let (offset_y, offset_x) = (offset.0 as isize, offset.1 as isize);
        let (y, x) = (self.place.0 + offset_y, self.place.1 + offset_x);
        // The filters between samples need some more on each side.
        let border = BORDER as isize - 8;
        let (height, width) = (self.size.1 as isize, self.size.0 as isize);
        if y < -border
            || x < -border
            || y + height > self.reference.height as isize + border
            || x + width > self.reference.width as isize + border
        {
            return;
        }
        let samples = (self.current.tail(self.place.0, self.place.1), self.current.stride);
        let other = (self.reference.tail(y, x), self.reference.stride);
        let bits = |offset: i32, predicted: i16| {
            let difference = (offset - i32::from(predicted >> 3)).unsigned_abs();
            (1 + 2 * (difference + 1).ilog2()) as f32
        };
        let bits = bits(offset.0, self.predicted.row) + bits(offset.1, self.predicted.col);
        let cost =
            difference(samples, other, self.size) as f32 * self.prices.0 + bits * self.prices.1;
        if cost < self.cost {
            (self.offset, self.cost) = (offset, cost);
        }
    }

    /// Goes step by step to better places nearby.
    fn improve(&mut self) {
        for _ in 0..MAX_STEPS {
            let (y, x) = self.offset;
            for (step_y, step_x) in [(-1, 0), (0, -1), (0, 1), (1, 0)] {
                self.attempt((y + step_y, x + step_x));
            }
            if self.offset == (y, x) {
                break;
            }
        }
    }
}

impl Search<'_> {
    /// Finds the best motion vector for a block and a reference frame.
    pub(super) fn find_motion(
        &mut self,
        block: &PlannedBlock,
        name: i8,
        candidates: &Candidates,
    ) -> Mv {
        let inter = self.frame.inter.expect("there are reference frames");
        let reference = inter.references[name as usize].as_ref().expect("the frame exists");
        let guesses = inter.guesses[name as usize].as_ref().expect("the frame has been compared");
        let size = (block.size.width(), block.size.height());
        let bit_depth = self.frame.sequence.info.bit_depth;
        let mut search = WholeSamples {
            place: ((block.row * 4) as isize, (block.column * 4) as isize),
            size,
            current: &inter.luma.planes[0],
            reference: &reference.luma.planes[0],
            predicted: candidates.vectors(0)[0],
            prices: (
                self.frame.estimate_prices[0] * (1 << (bit_depth - 8)) as f32,
                self.frame.bit_price,
            ),
            offset: (0, 0),
            cost: f32::INFINITY,
        };
        search.attempt((0, 0));
        for i in 0..candidates.count.clamp(1, 3) {
            let mv = candidates.vectors(i)[0];
            search.attempt(((i32::from(mv.row) + 4) >> 3, (i32::from(mv.col) + 4) >> 3));
        }
        let (rows, columns) = block.places();
        let center = ((rows.start + rows.end) / 2, (columns.start + columns.end) / 2);
        let clamp = |row: usize, column: usize| {
            (row.min(guesses.rows().end - 1), column.min(guesses.columns().end - 1))
        };
        search.attempt(guesses[clamp(rows.start / 4, columns.start / 4)]);
        search.attempt(guesses[clamp(center.0 / 4, center.1 / 4)]);
        let cell =
            |(row, column): (usize, usize)| row % SUPERBLOCK / 2 * 8 + column % SUPERBLOCK / 2;
        let found = &mut self.inter.found[name as usize];
        for place in [(rows.start, columns.start), (rows.end - 1, columns.end - 1)] {
            if let Some(offset) = found[cell(place)] {
                search.attempt(offset);
            }
        }
        search.improve();
        let offset = search.offset;
        for row in rows.step_by(2) {
            let first = cell((row, columns.start));
            found[first..first + columns.len() / 2].fill(Some(offset));
        }
        self.refine_motion(block, name, candidates, Mv::new(offset.0 * 8, offset.1 * 8))
    }

    /// Looks for a better vector between the samples.
    fn refine_motion(
        &mut self,
        block: &PlannedBlock,
        name: i8,
        candidates: &Candidates,
        start: Mv,
    ) -> Mv {
        let way = InterMode {
            mode: mode::NEW_MV,
            references: [name, NONE],
            mv: [start, Mv::ZERO],
            predicted: candidates.vectors(0),
            index: 0,
            filters: [0; 2],
            contexts: ModeContexts::default(),
        };
        let mut best = (self.price_vector(block, way), start);
        let has_eighths = self.frame.header.high_precision_mv;
        for step in [4, 2, 1].into_iter().take(if has_eighths { 3 } else { 2 }) {
            let center = best.1;
            let mut attempt = |row: i16, col: i16| {
                let mv = Mv { row: center.row + row, col: center.col + col };
                let cost = self.price_vector(block, InterMode { mv: [mv, Mv::ZERO], ..way });
                if cost < best.0 {
                    best = (cost, mv);
                }
                cost
            };
            let is_above = attempt(-step, 0) < attempt(step, 0);
            let is_left = attempt(0, -step) < attempt(0, step);
            attempt(if is_above { -step } else { step }, if is_left { -step } else { step });
        }
        best.1
    }

    /// Estimates the cost of a new vector.
    fn price_vector(&mut self, block: &PlannedBlock, way: InterMode) -> f32 {
        let bits = self.count_bits(|writer| writer.new_vector(way.mv[0], way.predicted[0]));
        self.predict_inter_apart(&PlannedBlock { inter: Some(way), ..*block });
        bits + self.estimate_apart(block) * self.frame.estimate_prices[0]
    }
}
