//! Finding out where a block is in another frame.

use super::{Search, SUPERBLOCK};
use crate::block::{mode, Mv};
use crate::encode::motion::{guess_best, refine, WholeSamples};
use crate::encode::plan::{InterMode, ModeContexts, PlannedBlock};
use crate::encode::quality::BIT_PRICE;
use crate::header::NONE;
use crate::tile::candidates::Candidates;
use crate::tile::MotionMode;

impl Search<'_> {
    /// Finds the best motion by whole samples for a block and a reference frame. Returns this
    /// vector, and a guess for the best one between the samples.
    pub(super) fn find_motion(
        &mut self,
        block: &PlannedBlock,
        name: i8,
        candidates: &Candidates,
    ) -> [Mv; 2] {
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
            prices: (self.quality.estimate_prices[0] * (1 << (bit_depth - 8)) as f32, BIT_PRICE),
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
        let costs = search.improve();
        let offset = search.offset;
        for row in rows.step_by(2) {
            let first = cell((row, columns.start));
            found[first..first + columns.len().div_ceil(2)].fill(Some(offset));
        }
        let mv = Mv::new(offset.0 * 8, offset.1 * 8);
        [mv, guess_best(mv, search.cost, 8, costs, self.frame.vector_step())]
    }

    /// Looks for a better vector between the samples. `starts` are those from `find_motion`, and
    /// `rings` the distances for `refine`.
    pub(super) fn refine_motion(
        &mut self,
        block: &PlannedBlock,
        name: i8,
        candidates: &Candidates,
        starts: [Mv; 2],
        rings: &[i16],
    ) -> Mv {
        let way = InterMode {
            mode: mode::NEW_MV,
            references: [name, NONE],
            mv: [starts[0], Mv::ZERO],
            predicted: candidates.vectors(0),
            index: 0,
            filters: [0; 2],
            motion_mode: MotionMode::Simple,
            motion_modes: 1,
            warp: None,
            contexts: ModeContexts::default(),
        };
        refine(starts, rings, self.frame.vector_step(), |mv| {
            self.price_vector(block, InterMode { mv: [mv, Mv::ZERO], ..way })
        })
    }

    /// Estimates the cost of a new vector.
    fn price_vector(&mut self, block: &PlannedBlock, way: InterMode) -> f32 {
        let bits = self.count_bits(|writer| writer.new_vector(way.mv[0], way.predicted[0]));
        bits + self.difference(block, &way) * self.quality.estimate_prices[0]
    }
}
