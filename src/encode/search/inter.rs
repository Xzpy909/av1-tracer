//! Choosing how to predict a block from other frames.

use super::memory::{self, Memory};
use super::motion::FoundMotion;
use super::prediction::{Predictor, Room};
use super::results::Entry;
use super::transform::{SplitGains, Task};
use super::{Search, Square, SUPERBLOCK_LOG2, WHOLE};
use crate::block::{mode, BlockInfo, BlockSize, Mv, TxSize};
use crate::encode::costs::PART_PRICE;
use crate::encode::effort::{Effort, KnownMotion, Rule, SkipMode};
use crate::encode::estimate::{estimate, estimate_squares};
use crate::encode::motion::{refine, Offset};
use crate::encode::plan::{parts, InterMode, Mark, ModeContexts, PlannedBlock};
use crate::header::NONE;
use crate::predict::inter::{SHARP, SMOOTH};
use crate::predict::warp::Warp;
use crate::tile::candidates::{Candidates, Located, Surroundings};
use crate::tile::MotionMode;
use crate::transform::TxType;

/// A way to predict a block, and an estimate of what it costs.
#[derive(Clone, Copy)]
pub(super) struct Way {
    pub mode: InterMode,
    /// The cost of all bits that say how the block is predicted.
    pub bits: f32,
    /// How much the luma samples are off.
    pub difference: f32,
    pub estimate: f32,
    /// What each split of the luma transform saves, as far as this is known.
    pub split_gains: SplitGains,
}

impl Way {
    /// `price` is what a difference of 1 costs.
    pub fn new(mode: InterMode, bits: f32, difference: f32, price: f32) -> Self {
        let estimate = bits + difference * price;
        Way { mode, bits, difference, estimate, split_gains: SplitGains::default() }
    }
}

/// The order of some ways to predict a block. Each entry has the estimate of a way, and its number.
#[derive(Default)]
struct Ranking(Vec<u64>);

impl Ranking {
    /// Costs are never negative, so their bits sort like the costs. Ways that cost the same stay in
    /// their order.
    fn entry(estimate: f32, number: usize) -> u64 {
        u64::from(estimate.to_bits()) << 32 | number as u64
    }

    /// Starts over with ways that have these estimates.
    fn fill(&mut self, estimates: impl Iterator<Item = f32>) {
        self.0.clear();
        self.0.extend(estimates.zip(0..).map(|(estimate, number)| Self::entry(estimate, number)));
        self.0.sort_unstable();
    }

    fn insert(&mut self, estimate: f32, number: usize) {
        let entry = Self::entry(estimate, number);
        let rank = self.0.partition_point(|&other| other < entry);
        self.0.insert(rank, entry);
    }

    fn number(&self, rank: usize) -> usize {
        self.0[rank] as u32 as usize
    }

    /// The numbers of the ways, with the best one first.
    fn numbers(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().map(|&entry| entry as u32 as usize)
    }
}

/// Room for choosing how to predict blocks from other frames.
pub(super) struct InterSearch {
    room: Room,
    /// The best ways to predict a block.
    ways: Vec<Way>,
    /// All ways to predict a block that have an estimate.
    all_ways: Vec<Way>,
    singles: Vec<Single>,
    ranking: Ranking,
    /// The candidates for vectors of the current block, for each choice of reference frames so far.
    candidates: Vec<([i8; 2], Candidates)>,
    /// The motion that was found last for each reference frame and each 8x8 luma samples of the
    /// superblock.
    pub found: Box<[[Option<Offset>; 64]; 8]>,
    /// The reference frames that are likely for the parts of the current square, for each size of
    /// squares.
    likely: [Names; SUPERBLOCK_LOG2 + 1],
    /// What is known about predictions for the superblock.
    pub memory: Memory,
    /// The way to predict the current block that looks best, and its luma samples.
    best: (Option<InterMode>, Box<[u16; 64 * 64]>),
    /// The lowest cost of the color planes of the current block so far.
    color_cost: f32,
}

/// What is known about the predictions of a block from one reference frame.
struct Single {
    candidates: Candidates,
    common: CommonParts,
    /// The way that needs no more bits.
    known: InterMode,
    /// The number of the way with a new vector.
    new: usize,
    /// Where the best new vector could be if it does not have to go to a whole sample.
    guess: Mv,
    /// The lowest estimate of all ways.
    estimate: f32,
}

/// Smaller transforms rarely make the cost lower than this part of it.
const LEAST_SPLIT: f32 = 0.85;
/// If the guess what a split saves is further from zero than this, there is no need to try it.
const CLEAR_GAIN: f32 = 0.05;
/// The color planes rarely cost less than this part of what they have cost with another prediction.
const LEAST_COLOR: f32 = 0.8;

/// Some reference frames, with one bit for each name.
type Names = u8;

/// What it costs to write everything about a way but its motion, in units of 1/1024 bits. This is
/// the same for all ways with the same reference frames and without anything special.
#[derive(Clone, Copy)]
struct CommonParts {
    /// The reference frames, and that the motion mode is simple.
    references: u32,
    /// The usual filters, if the mode has any.
    filters: u32,
}

/// The bits for the reference frames of a block. Blocks without any have names that are not
/// positive.
fn names(references: [i8; 2]) -> Names {
    references.iter().filter(|&&name| name > 0).fold(0, |names, name| names | 1 << name)
}

impl Default for InterSearch {
    fn default() -> Self {
        InterSearch {
            room: Room::default(),
            ways: Vec::new(),
            all_ways: Vec::new(),
            singles: Vec::new(),
            ranking: Ranking::default(),
            candidates: Vec::new(),
            found: Box::new([[None; 64]; 8]),
            likely: Default::default(),
            memory: Memory::default(),
            best: (None, Box::new([0; 64 * 64])),
            color_cost: 0.0,
        }
    }
}

impl InterSearch {
    /// Forgets everything about the last superblock.
    pub fn clear(&mut self) {
        self.found.fill([None; 64]);
        self.memory.clear();
    }

    /// Forgets everything about the last block.
    pub fn start_block(&mut self) {
        self.candidates.clear();
        (self.best.0, self.color_cost) = (None, 0.0);
    }
}

impl ModeContexts {
    fn new(candidates: &Candidates) -> Self {
        ModeContexts {
            new_mv: candidates.new_mv_context as u8,
            zero_mv: candidates.zero_mv_context as u8,
            ref_mv: candidates.ref_mv_context as u8,
            drl: [0, 1, 2].map(|i| candidates.drl_context(i) as u8),
            count: candidates.count as u8,
        }
    }
}

/// Whether two vectors are almost the same.
fn is_close(a: Mv, b: Mv) -> bool {
    a.row.abs_diff(b.row).saturating_add(a.col.abs_diff(b.col)) <= 2
}

impl InterMode {
    /// Takes the motion of the best candidate, and nothing else that needs many bits.
    pub(super) fn nearest(references: [i8; 2], candidates: &Candidates) -> Self {
        let is_pair = references[1] != NONE;
        InterMode {
            mode: if is_pair { mode::NEAREST_NEAREST_MV } else { mode::NEAREST_MV },
            references,
            mv: candidates.vectors(0),
            predicted: [Mv::ZERO; 2],
            index: 0,
            filters: [0; 2],
            motion_mode: MotionMode::Simple,
            motion_modes: 1,
            warp: None,
            contexts: ModeContexts::new(candidates),
        }
    }
}

impl Search<'_> {
    /// Finds the best way to encode a block in a frame that has reference frames. Returns the
    /// cost, or infinity if it is more than the limit.
    pub(super) fn search_all_modes(&mut self, block: PlannedBlock, limit: f32) -> f32 {
        self.inter.start_block();
        let mut ways = std::mem::take(&mut self.inter.ways);
        let samples = block.size.width() * block.size.height();
        let highest = self.effort.blocks.limit(0, limit, samples);
        let estimate = self.rank_ways(&block, &mut ways, highest);
        if ways[0].estimate > highest {
            self.inter.ways = ways;
            return f32::INFINITY;
        }
        let intra_limit = self.effort.intra.limit(0, estimate, samples);
        let is_intra_likely = self.has_differences(&block, estimate)
            && self.rank_luma_modes(&block, intra_limit).is_finite();
        let area = self.block_area(&block, 0..self.planes.len());
        let mut comparison = self.compare(area, WHOLE, limit);
        if self.is_skip_mode_likely(&block, ways[0].estimate) {
            self.attempt(&mut comparison, (), |s, limit| s.encode_without_details(block, limit));
        }
        for (rank, way) in ways.iter().enumerate() {
            let limit = self.effort.tried_ways.limit(rank, ways[0].estimate, samples);
            if rank > 0 && way.estimate > limit {
                break;
            }
            self.attempt(&mut comparison, (), |s, limit| s.encode_inter(block, way, limit));
        }
        self.inter.ways = ways;
        if is_intra_likely {
            self.attempt(&mut comparison, (), |s, limit| s.encode_intra(block, limit));
        }
        self.settle(&comparison)
    }

    /// Finds the best ways to predict a block, starting with the very best. Returns the lowest
    /// estimate of the costs before looking closer. This does not happen if it is far higher than
    /// `highest`.
    fn rank_ways(&mut self, block: &PlannedBlock, ways: &mut Vec<Way>, highest: f32) -> f32 {
        let samples = block.size.width() * block.size.height();
        let mut all = std::mem::take(&mut self.inter.all_ways);
        let mut ranking = std::mem::take(&mut self.inter.ranking);
        self.find_ways(block, &mut all, &mut ranking);
        let effort = self.effort;
        let estimate = all[ranking.number(0)].estimate;
        let is_far_off = estimate > 1.5 * highest;
        let is_worth = |rule: Rule, rank: usize, way: &Way| {
            way.estimate <= rule.limit(rank, estimate, samples)
        };
        let ranks = ranking.numbers().map(|number| all[number]).enumerate();
        let best = ranks.take_while(|(rank, way)| {
            *rank == 0 || !is_far_off && is_worth(effort.measured_ways, *rank, way)
        });
        ways.clear();
        ways.extend(best.map(|(_, way)| way));
        (self.inter.all_ways, self.inter.ranking) = (all, ranking);
        if is_far_off {
            return estimate;
        }

        let mut lowest = f32::INFINITY;
        for (rank, way) in ways.iter_mut().enumerate() {
            let choices =
                [effort.filters, effort.motion_modes].map(|rule| is_worth(rule, rank, way));
            if choices[0] {
                self.choose_filters(block, way);
            }
            if choices[1] {
                self.choose_motion_mode(block, way);
            }
            let block = PlannedBlock { inter: Some(way.mode), ..*block };
            self.predict_inter_apart(&block, 0);
            let cost = match self.guess_splits(&block) {
                Some((cost, gains)) => {
                    way.split_gains = gains;
                    cost
                }
                None => self.measure_transforms(&block),
            };
            way.estimate = way.bits + cost;
            if way.estimate < lowest {
                lowest = way.estimate;
                self.inter.best.0 = block.inter;
                std::mem::swap(&mut self.inter.best.1, &mut self.prediction);
            }
        }
        ways.sort_by(|a, b| a.estimate.total_cmp(&b.estimate));
        estimate
    }

    /// Finds ways to predict a block, and ranks them by an estimate of their costs.
    fn find_ways(&mut self, block: &PlannedBlock, ways: &mut Vec<Way>, ranking: &mut Ranking) {
        ways.clear();
        let samples = block.size.width() * block.size.height();
        let mut vectors = [Mv::ZERO; 8];
        let mut singles = std::mem::take(&mut self.inter.singles);
        self.find_whole_motion(block, ways, &mut singles);
        ranking.fill(singles.iter().map(|single| single.estimate));
        // Then between the samples, where this is worth it
        let mut lowest = singles[ranking.number(0)].estimate;
        for (rank, number) in ranking.numbers().enumerate() {
            let single = &mut singles[number];
            let name = single.known.references[0];
            let whole = ways[single.new].mode.mv;
            vectors[name as usize] = whole[0];
            if single.estimate > self.effort.motion.limit(rank, lowest, samples) {
                continue;
            }
            let rings = self.effort.motion_rings[rank.min(1)];
            let starts = [whole[0], single.guess];
            let mv = self.refine_motion(block, name, &single.candidates, starts, rings);
            vectors[name as usize] = mv;
            if mv != whole[0] {
                let way = InterMode { mv: [mv, Mv::ZERO], ..single.known };
                let way = self.new_way(block, single.common, &single.candidates, way, ways);
                ways[single.new] = way;
                single.estimate = single.estimate.min(way.estimate);
                lowest = lowest.min(way.estimate);
            }
        }
        // The reference frames that are good enough for something
        ranking.fill(singles.iter().map(|single| single.estimate));
        let choose = |rule: Rule| {
            let ranks = ranking.numbers().map(|number| &singles[number]).enumerate();
            let good = ranks
                .take_while(|(rank, single)| single.estimate <= rule.limit(*rank, lowest, samples));
            good.fold(0, |all, (_, single)| all | names(single.known.references))
        };
        let combined = choose(self.effort.combined_references);
        let likely = choose(self.effort.likely_references);
        self.inter.singles = singles;

        let is_small = block.size.width().min(block.size.height()) < 8;
        let is_likely = |pair: &&[i8; 2]| !is_small && names(**pair) & !combined == 0;
        let inter = self.frame.inter.expect("there are reference frames");
        for &references in inter.pairs.iter().filter(is_likely) {
            let candidates = self.find_candidates(block, references);
            let known = InterMode::nearest(references, &candidates);
            let common = self.count_common_parts(block, &known);
            self.add_way(block, common, known, ways);
            for index in (1..4).filter(|&i| i == 1 || candidates.count > i) {
                let mv = candidates.vectors(index);
                let way = InterMode { mode: mode::NEAR_NEAR_MV, mv, index: index as u8, ..known };
                self.add_way(block, common, way, ways);
            }
            if references.iter().any(|&name| inter.warps[name as usize].is_some()) {
                let mv = candidates.global;
                let way = InterMode { mode: mode::GLOBAL_GLOBAL_MV, mv, ..known };
                self.add_way(block, common, way, ways);
            }
            let mv = references.map(|name| vectors[name as usize]);
            let way = InterMode { mv, ..known };
            ways.push(self.new_way(block, common, &candidates, way, ways));
            if !self.effort.mixed_pairs {
                continue;
            }
            for (mode, new) in [(mode::NEAREST_NEW_MV, 1), (mode::NEW_NEAREST_MV, 0)] {
                let predicted = candidates.vectors(0);
                let mut mixed = predicted;
                mixed[new] = mv[new];
                let way = InterMode { mode, mv: mixed, predicted, ..known };
                self.add_way(block, common, way, ways);
            }
            for (mode, new) in [(mode::NEAR_NEW_MV, 1), (mode::NEW_NEAR_MV, 0)] {
                let predicted = candidates.vectors(1);
                let mut mixed = predicted;
                mixed[new] = mv[new];
                let way = InterMode { mode, mv: mixed, predicted, index: 1, ..known };
                self.add_way(block, common, way, ways);
            }
        }
        ranking.fill(ways.iter().map(|way| way.estimate));
        let best = ways[ranking.number(0)];
        if block.size.width() == block.size.height() {
            self.inter.likely[block.size.width_log2()] = likely | names(best.mode.references);
        }
        let is_pair = |number: usize| ways[number].mode.references[1] != NONE;
        let Some(rank) = ranking.numbers().position(is_pair) else { return };
        let pair = ways[ranking.number(rank)];
        if pair.estimate <= self.effort.pair_motion.limit(rank, best.estimate, samples) {
            if let Some(better) = self.refine_pair(block, pair, ways) {
                ranking.insert(better.estimate, ways.len());
                ways.push(better);
            }
        }
    }

    /// Finds ways to predict a block from each of the likely reference frames, with motion by whole
    /// samples if it is new.
    fn find_whole_motion(
        &mut self,
        block: &PlannedBlock,
        ways: &mut Vec<Way>,
        found: &mut Vec<Single>,
    ) {
        found.clear();
        let inter = self.frame.inter.expect("there are reference frames");
        let likely = self.likely_references(block);
        let motion_modes = self.count_motion_modes(block);
        for &name in inter.names.iter().filter(|&&name| likely >> name & 1 == 1) {
            let first = ways.len();
            let references = [name, NONE];
            let candidates = self.find_candidates(block, references);
            let known = InterMode {
                motion_modes: motion_modes[name as usize],
                ..InterMode::nearest(references, &candidates)
            };
            let common = self.count_common_parts(block, &known);
            self.add_way(block, common, known, ways);
            let known_motion = self.effort.known_motion;
            let (all_vectors, few) =
                (known_motion == KnownMotion::All, known_motion == KnownMotion::Few);
            let is_new = |ways: &[Way], mv: Mv| {
                all_vectors || ways[first..].iter().all(|way| !is_close(way.mode.mv[0], mv))
            };
            let end = if few { 2 } else { 4 };
            for index in (1..end).filter(|&i| i == 1 || candidates.count > i) {
                let mv = candidates.vectors(index);
                if is_new(ways, mv[0]) {
                    let way = InterMode { mode: mode::NEAR_MV, mv, index: index as u8, ..known };
                    self.add_way(block, common, way, ways);
                }
            }
            let motion = self.find_motion(block, name, &candidates);
            let mv = candidates.global;
            let is_large = block.size.width().min(block.size.height()) >= 8;
            if is_large && inter.warps[name as usize].is_some() {
                let way = InterMode { mode: mode::GLOBAL_MV, mv, motion_modes: 1, ..known };
                let common = self.count_common_parts(block, &way);
                self.add_way(block, common, way, ways);
            } else if !few {
                let is_wrong = !all_vectors && mv[0] == Mv::ZERO && motion.is_moving();
                if !is_wrong && is_new(ways, mv[0]) {
                    let way = InterMode { mode: mode::GLOBAL_MV, mv, ..known };
                    self.add_way(block, common, way, ways);
                }
            }
            let FoundMotion { mv, guess, .. } = motion;
            let way = InterMode { mv: [mv, Mv::ZERO], ..known };
            let way = self.new_way(block, common, &candidates, way, ways);
            let new = ways.len();
            ways.push(way);
            let estimates = ways[first..].iter().map(|way| way.estimate);
            let estimate = estimates.fold(f32::INFINITY, f32::min);
            found.push(Single { candidates, common, known, new, guess, estimate });
        }
    }

    /// Whether the best estimate for predictions from other frames leaves enough differences for
    /// predictions from the same frame.
    fn has_differences(&self, block: &PlannedBlock, estimate: f32) -> bool {
        let share = self.effort.intra_differences;
        if share == 0.0 {
            return true;
        }
        let samples = (block.size.width() * block.size.height()) as f32;
        // There is always some noise.
        let deviation = self.contrasts.deviation((block.row, block.column), block.size) + 0.5;
        estimate >= share * samples * deviation * self.quality.estimate_prices[0]
    }

    /// Whether to try skip mode for a block, after others have had this estimate at best.
    fn is_skip_mode_likely(&mut self, block: &PlannedBlock, lowest: f32) -> bool {
        if !self.frame.allows_skip_mode(block.size) {
            return false;
        }
        match self.effort.skip_mode {
            SkipMode::Always => true,
            SkipMode::IfBest => {
                let mode = self.skip_mode(block);
                self.difference(block, &mode) * self.quality.estimate_prices[0] < lowest
            }
            SkipMode::Never => false,
        }
    }

    /// How to predict a block with skip mode.
    pub(super) fn skip_mode(&mut self, block: &PlannedBlock) -> InterMode {
        let references = self.frame.header.skip_mode.expect("the frame allows this");
        InterMode::nearest(references, &self.find_candidates(block, references))
    }

    /// The reference frames to compare for a block: the best ones for the square around it, and
    /// those of the blocks next to it.
    fn likely_references(&self, block: &PlannedBlock) -> Names {
        let (width, height) = (block.size.width_log2(), block.size.height_log2());
        let square = if width == height { width + 1 } else { width.max(height) };
        let Some(&likely) = self.inter.likely.get(square) else { return Names::MAX };
        let neighbors = [
            (block.row.checked_sub(1), Some(block.column)),
            (Some(block.row), block.column.checked_sub(1)),
        ];
        neighbors.into_iter().fold(likely, |all, (row, column)| {
            let neighbor = self.surroundings().block_at(row, column);
            all | neighbor.map_or(0, |neighbor| names(neighbor.references))
        })
    }

    /// Prepares to split a square after it has not been tried as a single block.
    pub(super) fn expect_all_references(&mut self, square: Square) {
        self.inter.likely[square.log2] = Names::MAX;
    }

    /// The same for a square that will not be tried as a single block. The reference frames that
    /// are likely are those for the larger square around it.
    pub(super) fn expect_references_from_above(&mut self, square: Square) {
        self.inter.likely[square.log2] = self.inter.likely[square.log2 + 1];
    }

    /// Lets halves of a square use the same reference frames as its quarters.
    pub(super) fn expect_references_of_quarters(&mut self, square: Square) {
        let length = square.length4();
        for row in square.row..square.row + length {
            for block in self.blocks.row(row, square.column..square.column + length) {
                self.inter.likely[square.log2] |= names(block.references);
            }
        }
    }

    /// Looks for better vectors for a block with two reference frames. Each one is improved while
    /// the other one stays the same.
    fn refine_pair(&mut self, block: &PlannedBlock, way: Way, ways: &[Way]) -> Option<Way> {
        let candidates = self.find_candidates(block, way.mode.references);
        let mut mode = InterMode { filters: [0; 2], ..way.mode };
        let predicted = candidates.vectors(0);
        let Effort { pair_rounds, pair_rings, .. } = self.effort;
        for round in 0..2 * pair_rounds {
            let list = round % 2;
            let start = mode.mv[list];
            mode.mv[list] = refine([start; 2], pair_rings, self.frame.vector_step(), |mv| {
                mode.mv[list] = mv;
                let bits = self.count_bits(|writer| writer.new_vector(mv, predicted[list]));
                bits + self.difference(block, &mode) * self.quality.estimate_prices[0]
            });
        }
        (mode.mv != way.mode.mv).then(|| {
            let common = self.count_common_parts(block, &mode);
            self.new_way(block, common, &candidates, mode, ways)
        })
    }

    /// Finds the best interpolation filters for a way to predict a block.
    fn choose_filters(&mut self, block: &PlannedBlock, way: &mut Way) {
        if self.frame.header.interpolation.is_some() || !way.mode.has_filters(block.size) {
            return;
        }
        let count_bits = |s: &mut Self, mode: InterMode| {
            s.count_bits(|writer| {
                let neighbors = writer.neighbors(block);
                writer.filters(block.size, &mode, &neighbors);
            })
        };
        let other_bits = way.bits - count_bits(self, way.mode);
        let lists = if way.mode.references[1] == NONE { 1 } else { 2 };
        for direction in 0..2 {
            // Between whole samples there is nothing to filter.
            let is_whole =
                way.mode.mv[..lists].iter().all(|mv| [mv.row, mv.col][direction] & 7 == 0);
            for filter in [SMOOTH, SHARP] {
                let mut mode = way.mode;
                mode.filters[direction] = filter;
                let bits = other_bits + count_bits(self, mode);
                let difference =
                    if is_whole { way.difference } else { self.difference(block, &mode) };
                let other = Way::new(mode, bits, difference, self.quality.estimate_prices[0]);
                if other.estimate < way.estimate {
                    *way = other;
                }
            }
        }
    }

    /// Finds candidates for the vectors of the current block, or remembers them.
    pub(super) fn find_candidates(
        &mut self,
        block: &PlannedBlock,
        references: [i8; 2],
    ) -> Candidates {
        let known = self.inter.candidates.iter().find(|(others, _)| *others == references);
        if let Some((_, candidates)) = known {
            return *candidates;
        }
        let info = BlockInfo { size: block.size, references, ..BlockInfo::default() };
        let located = Located { row: block.row, column: block.column, info: &info };
        let candidates = self.surroundings().find_candidates(located);
        self.inter.candidates.push((references, candidates));
        candidates
    }

    /// The blocks that are already decided.
    fn surroundings(&self) -> Surroundings<'_> {
        self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks)
    }

    /// How many motion modes there are for a block with one of the reference frames, for each name.
    pub(super) fn count_motion_modes(&self, block: &PlannedBlock) -> [u8; 8] {
        let info = BlockInfo { size: block.size, ..BlockInfo::default() };
        let located = Located { row: block.row, column: block.column, info: &info };
        let surroundings = self.surroundings();
        let header = self.frame.header;
        if !header.motion_mode_switchable
            || block.size.width().min(block.size.height()) < 8
            || !surroundings.has_inter_neighbors(located)
        {
            return [1; 8];
        }
        let names =
            if header.warped_motion { surroundings.names_with_warp_samples(located) } else { 0 };
        std::array::from_fn(|name| 2 + (names >> name & 1))
    }

    /// Finds the best motion mode for a way to predict a block.
    fn choose_motion_mode(&mut self, block: &PlannedBlock, way: &mut Way) {
        let simple = way.mode;
        for motion_mode in [MotionMode::Overlapped, MotionMode::Warped] {
            if motion_mode as u8 >= simple.motion_modes {
                break;
            }
            let mut mode = InterMode { motion_mode, ..simple };
            if motion_mode == MotionMode::Warped {
                let block = PlannedBlock { inter: Some(mode), ..*block };
                let info = block.info();
                let located = Located { row: block.row, column: block.column, info: &info };
                let samples = self.surroundings().find_warp_samples(located);
                let center = (
                    block.row * 4 + block.size.height() / 2 - 1,
                    block.column * 4 + block.size.width() / 2 - 1,
                );
                mode.warp = Warp::estimate(center, mode.mv[0], samples.as_slice());
                if mode.warp.is_none() {
                    break;
                }
                mode.filters = [0; 2];
            }
            let block = PlannedBlock { inter: Some(mode), ..*block };
            let bits = self.count_bits(|writer| {
                writer.is_inter(&block);
                writer.inter_mode(&block, &mode);
            });
            self.predict_inter_apart(&block, 0);
            let difference = self.estimate_apart(&block);
            let other = Way::new(mode, bits, difference, self.quality.estimate_prices[0]);
            if other.estimate < way.estimate {
                *way = other;
            }
        }
    }

    /// Counts everything about a way but its motion. The mode must be one that has filters.
    fn count_common_parts(&mut self, block: &PlannedBlock, mode: &InterMode) -> CommonParts {
        let block = PlannedBlock { inter: Some(*mode), ..*block };
        let references = self.count_parts(|writer| {
            writer.is_inter(&block);
            writer.references(block.size, mode.references, &writer.neighbors(&block));
            writer.motion_mode(block.size, mode);
        });
        let filters = self.count_parts(|writer| {
            writer.filters(block.size, mode, &writer.neighbors(&block));
        });
        CommonParts { references, filters }
    }

    /// A way with new vectors. The candidate for which they need the fewest bits is chosen. `ways`
    /// are those that are known already.
    fn new_way(
        &mut self,
        block: &PlannedBlock,
        common: CommonParts,
        candidates: &Candidates,
        way: InterMode,
        ways: &[Way],
    ) -> Way {
        let mode = if way.references[1] == NONE { mode::NEW_MV } else { mode::NEW_NEW_MV };
        let choices = (0..3).filter(|&i| i == 0 || candidates.count > i).map(|i| {
            let predicted = candidates.vectors(i);
            let way = InterMode { mode, predicted, index: i as u8, ..way };
            (self.count_parts(|writer| writer.motion(&way)), way)
        });
        let best = choices.min_by_key(|&(parts, _)| parts);
        let (_, best) = best.expect("there is at least one candidate");
        self.estimate_way(block, common, best, ways)
    }

    /// Adds a way to predict a block.
    fn add_way(
        &mut self,
        block: &PlannedBlock,
        common: CommonParts,
        mode: InterMode,
        ways: &mut Vec<Way>,
    ) {
        ways.push(self.estimate_way(block, common, mode, ways));
    }

    /// Estimates what it costs to predict a block in a certain way. `ways` are those that are
    /// known already.
    fn estimate_way(
        &mut self,
        block: &PlannedBlock,
        common: CommonParts,
        mode: InterMode,
        ways: &[Way],
    ) -> Way {
        let filters = if mode.has_filters(block.size) { common.filters } else { 0 };
        let motion = self.count_parts(|writer| writer.motion(&mode));
        let bits = (common.references + motion + filters) as f32 * PART_PRICE;
        let is_warped = |mode: &InterMode| self.follows_camera(mode);
        let is_same = |way: &&Way| {
            way.mode.references == mode.references
                && way.mode.mv == mode.mv
                && is_warped(&way.mode) == is_warped(&mode)
        };
        let known = ways.iter().find(is_same).map(|way| way.difference);
        let difference = known.unwrap_or_else(|| self.difference(block, &mode));
        Way::new(mode, bits, difference, self.quality.estimate_prices[0])
    }

    /// Whether a block is distorted like the whole frame.
    pub(super) fn follows_camera(&self, mode: &InterMode) -> bool {
        let mut names = mode.references.iter().filter(|&&name| name > 0);
        names.any(|&name| self.frame.camera_warp(mode.mode, name).is_some())
    }

    /// Estimates how much the luma samples are off if a block is predicted in a certain way. The
    /// motion mode must be simple.
    pub(super) fn difference(&mut self, block: &PlannedBlock, mode: &InterMode) -> f32 {
        if block.size.width().min(block.size.height()) < 8 {
            let block = PlannedBlock { inter: Some(*mode), ..*block };
            self.predict_inter_apart(&block, 0);
            return self.estimate_apart(&block);
        }
        let motion = match self.follows_camera(mode) {
            true => (mode.references, [Mv::ZERO; 2], [memory::CAMERA; 2]),
            false => (mode.references, mode.mv, mode.filters),
        };
        let ((rows, columns), size) = memory::parts(block.size);
        let mut sum = 0.0;
        for row in 0..rows {
            for column in 0..columns {
                let row = block.row + row * size.height4();
                let column = block.column + column * size.width4();
                sum += self.difference_of_part((row, column), size, motion);
            }
        }
        sum
    }

    /// The same for a part of a block, which comes from the memory if this has been tried before.
    fn difference_of_part(
        &mut self,
        place: (usize, usize),
        size: BlockSize,
        motion: memory::Motion,
    ) -> f32 {
        let number = self.inter.memory.find(place, motion);
        if let Some(known) = self.inter.memory.sum(number, place, size) {
            return known;
        }
        let mut predictor = Predictor {
            frame: self.frame,
            surroundings: self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks),
            room: &mut self.inter.room,
        };
        let predicted = predictor.predict_luma(motion, place, size, &mut self.prediction[..]);
        let mut squares = [0.0; 16];
        let squares = &mut squares[..size.width() * size.height() / 64];
        let bit_depth = self.frame.sequence.info.bit_depth;
        let source = &self.frame.source[0];
        let samples = (source.tail(place.0 * 4, place.1 * 4), source.stride());
        estimate_squares(samples, predicted, size.width(), bit_depth, squares);
        self.inter.memory.add(number, place, size, squares);
        squares.iter().sum()
    }

    /// Estimates how much the luma samples in `self.prediction` are off.
    pub(super) fn estimate_apart(&self, block: &PlannedBlock) -> f32 {
        let size = (block.size.width(), block.size.height());
        let [samples, predicted] = self.samples_apart(block);
        estimate(samples, predicted, size, self.frame.sequence.info.bit_depth)
    }

    /// The luma samples of a block, and those in `self.prediction`, with the distances of the rows.
    fn samples_apart(&self, block: &PlannedBlock) -> [(&[u16], usize); 2] {
        let source = &self.frame.source[0];
        let samples = source.tail(block.row * 4, block.column * 4);
        [(samples, source.stride()), (&self.prediction[..], block.size.width())]
    }

    /// Predicts the samples of a block in a plane into `self.prediction`.
    pub(super) fn predict_inter_apart(&mut self, block: &PlannedBlock, plane: usize) {
        let mut predictor = Predictor {
            frame: self.frame,
            surroundings: self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks),
            room: &mut self.inter.room,
        };
        let width = block.plane_size(plane).width();
        predictor.predict_plane(block, plane, &mut self.prediction[..], width);
    }

    /// Predicts the samples of a block in a plane into some other place without gaps.
    pub(super) fn predict_inter_into(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        output: &mut [u16],
    ) {
        let mut predictor = Predictor {
            frame: self.frame,
            surroundings: self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks),
            room: &mut self.inter.room,
        };
        predictor.predict_plane(block, plane, output, block.plane_size(plane).width());
    }

    /// Encodes a block that is predicted from other frames in a certain way. Returns the cost, or
    /// infinity if it is more than the limit.
    pub(super) fn encode_inter(&mut self, block: PlannedBlock, way: &Way, limit: f32) -> f32 {
        let mut block = PlannedBlock { inter: Some(way.mode), ..block };
        let (start, edges) = (self.plan.mark(), self.edges);
        let planes = block.planes(self.planes.len());
        let skip_bits = [false, true].map(|skip| {
            let block = PlannedBlock { skip, ..block };
            self.count_bits(|writer| {
                writer.skip(&block);
                writer.segment(&block);
            })
        });

        self.predict_inter(&block, 0);
        let (place, size) = ((block.row, block.column), block.size.max_tx_size());
        let luma_limit = self.limit_for_transforms(limit - way.bits - skip_bits[0]);
        let gains = &way.split_gains;
        let mut outcome = self.encode_tree(&mut block, place, size, (0, gains), luma_limit);
        let costs = |outcome: &Outcome| {
            [outcome.cost() + skip_bits[0], outcome.first_error + skip_bits[1]]
                .map(|cost| way.bits + cost)
        };
        let luma = outcome;
        for plane in 1..planes {
            // The color planes only add to the costs.
            let least = if plane == 1 { LEAST_COLOR * self.inter.color_cost } else { 0.0 };
            if costs(&outcome).iter().all(|&cost| cost + least >= limit) {
                return f32::INFINITY;
            }
            self.predict_inter(&block, plane);
            outcome.add(self.encode_color(&block, plane, start));
        }
        let color = (outcome.cost() - luma.cost()).min(outcome.first_error - luma.first_error);
        let known = self.inter.color_cost;
        self.inter.color_cost = if known > 0.0 { known.min(color) } else { color };
        let [cost, skip_cost] = costs(&outcome);
        if cost.min(skip_cost) >= limit {
            return f32::INFINITY;
        }
        if cost < skip_cost {
            self.rebuild(&block, start);
        } else {
            self.plan.truncate(start);
            self.edges = edges;
            (block.skip, block.tx_splits) = (true, 0);
        }
        self.finish_inter(block);
        cost.min(skip_cost)
    }

    /// Encodes a block as the average of the two closest frames, without any further details.
    /// Returns the cost, or infinity if it is more than the limit.
    fn encode_without_details(&mut self, block: PlannedBlock, limit: f32) -> f32 {
        let inter = Some(self.skip_mode(&block));
        let block = PlannedBlock { skip: true, skip_mode: true, inter, ..block };
        let mut cost = self.count_bits(|writer| writer.skip(&block));
        for plane in 0..block.planes(self.planes.len()) {
            self.predict_inter(&block, plane);
            cost += self.error(&block, plane);
            if cost >= limit {
                return f32::INFINITY;
            }
        }
        self.finish_inter(block);
        cost
    }

    /// Adds a block to the plan after everything about it has been decided.
    fn finish_inter(&mut self, mut block: PlannedBlock) {
        if block.skip {
            block.segment = self.edges.predict_segment((block.row, block.column)).0;
            self.edges.clear_coefficients(&block, self.frame.shifts(1));
        }
        for plane in 0..block.planes(self.planes.len()) {
            let size = block.plane_size(plane);
            let place = self.place_in(plane, &block);
            self.known.mark(plane, place, (size.width4(), size.height4()));
        }
        self.plan.blocks.push(block);
        self.edges.finish_block(&block, self.frame.shifts(1));
    }

    /// Predicts a plane of a block from other frames.
    fn predict_inter(&mut self, block: &PlannedBlock, plane: usize) {
        let (row, column) = self.place_in(plane, block);
        let samples = &mut self.planes[plane];
        let stride = samples.stride();
        let output = samples.tail_mut(row * 4, column * 4);
        if plane == 0 && block.inter == self.inter.best.0 {
            let width = block.size.width();
            let rows = self.inter.best.1.chunks_exact(width).take(block.size.height());
            for (output, row) in output.chunks_mut(stride).zip(rows) {
                output[..width].copy_from_slice(row);
            }
            return;
        }
        let mut predictor = Predictor {
            frame: self.frame,
            surroundings: self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks),
            room: &mut self.inter.room,
        };
        predictor.predict_plane(block, plane, output, stride);
    }

    /// The position of a block in units of 4 samples of a plane.
    fn place_in(&self, plane: usize, block: &PlannedBlock) -> (usize, usize) {
        let (shift_x, shift_y) = self.frame.shifts(plane);
        (block.row >> shift_y, block.column >> shift_x)
    }

    /// What the errors in a plane of a block cost, as far as it is inside of the frame.
    fn error(&self, block: &PlannedBlock, plane: usize) -> f32 {
        let (row, column) = self.place_in(plane, block);
        let end = self.frame.plane_end4(plane);
        let size = block.plane_size(plane);
        let size = (size.width4().min(end.1 - column), size.height4().min(end.0 - row));
        self.error_cost(plane, (row, column), size)
    }

    /// The limit for the cost of transforms. Above it, not all ways to encode them are tried.
    /// Copies have none, because small transforms and rare types can save a lot in screenshots.
    fn limit_for_transforms(&self, limit: f32) -> f32 {
        match self.frame.copies {
            Some(_) => f32::INFINITY,
            None => limit,
        }
    }

    /// Finds the best way to split a luma transform of an inter block, and adds the result to the
    /// plan. `number` is 0 for the largest transform, and 1 to 4 for the parts of it. `gains` is what
    /// it probably saves to split each of them. If the cost is clearly more than the limit, it can
    /// be higher than necessary.
    pub(super) fn encode_tree(
        &mut self,
        block: &mut PlannedBlock,
        place: (usize, usize),
        size: TxSize,
        (number, gains): (usize, &SplitGains),
        limit: f32,
    ) -> Outcome {
        let end = self.frame.plane_end4(0);
        if place.0 >= end.0 || place.1 >= end.1 {
            return Outcome::default();
        }
        let gain = if size == TxSize::T4x4 { f32::NEG_INFINITY } else { gains[number] };
        if gain > CLEAR_GAIN {
            block.tx_splits |= 1 << number;
            return self.encode_parts(block, place, size, (number, gains), (limit, f32::INFINITY));
        }
        let depth = usize::from(number > 0);
        let (edges, start) = (self.edges, self.plan.mark());
        let (mut whole, count) = self.encode_rest(block, 0, place, size, TxType::DctDct, limit);
        whole.bits += self.count_bits(|writer| writer.tx_split(block, place, size, depth, false));
        // Large transforms have only the lower half of the frequencies.
        let is_cut = size.longer() == 4;
        let samples = size.width() * size.height();
        let can_split =
            gain >= -CLEAR_GAIN && self.effort.splits[depth].allows(whole.cost(), samples);
        if !can_split || count == 0 && !is_cut || whole.cost() * LEAST_SPLIT > limit {
            return whole;
        }

        let (edges_after, middle) = (self.edges, self.plan.mark());
        self.edges = edges;
        let limits = (limit.min(whole.cost()), whole.cost());
        let split = self.encode_parts(block, place, size, (number, gains), limits);
        if split.cost() < whole.cost() {
            block.tx_splits |= 1 << number;
            self.plan.remove(start, middle);
            return split;
        }
        if depth == 0 {
            block.tx_splits = 0;
        }
        self.plan.truncate(middle);
        self.edges = edges_after;
        whole
    }

    /// The same for a transform that is split. This stops if the cost reaches the second limit.
    fn encode_parts(
        &mut self,
        block: &mut PlannedBlock,
        place: (usize, usize),
        size: TxSize,
        (number, gains): (usize, &SplitGains),
        (limit, end): (f32, f32),
    ) -> Outcome {
        let depth = usize::from(number > 0);
        let bits = self.count_bits(|writer| writer.tx_split(block, place, size, depth, true));
        let mut split = Outcome { bits, ..Outcome::default() };
        for (i, (place, part)) in parts(place, size).enumerate() {
            let limit = self.limit_for_transforms(limit - split.cost());
            split.add(match depth {
                0 => self.encode_tree(block, place, part, (i + 1, gains), limit),
                _ => self.encode_part(block, place, part, limit),
            });
            if split.cost() >= end {
                break;
            }
        }
        split
    }

    /// Encodes a luma transform that cannot be split any further.
    fn encode_part(
        &mut self,
        block: &PlannedBlock,
        place: (usize, usize),
        size: TxSize,
        limit: f32,
    ) -> Outcome {
        let frame_size = &self.frame.header.size;
        if place.0 >= frame_size.mi_rows || place.1 >= frame_size.mi_cols {
            return Outcome::default();
        }
        self.encode_rest(block, 0, place, size, TxType::DctDct, limit).0
    }

    /// Encodes the transforms of a color plane. `start` is where those of the block start in the
    /// plan.
    pub(super) fn encode_color(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        start: Mark,
    ) -> Outcome {
        let shifts = self.frame.shifts(plane);
        let mut outcome = Outcome::default();
        for (place, size) in block.transforms(plane, shifts, &self.frame.header.size) {
            let luma_place = |i: usize, first: usize, shift: usize| (i << shift).max(first);
            let row = luma_place(place.0, block.row, shifts.1);
            let column = luma_place(place.1, block.column, shifts.0);
            let kind = self.type_of_luma(block, (row, column), start);
            outcome.add(self.encode_rest(block, plane, place, size, kind, f32::INFINITY).0);
        }
        outcome
    }

    /// The type of the luma transform at a place, which the color planes have too.
    fn type_of_luma(&self, block: &PlannedBlock, place: (usize, usize), start: Mark) -> TxType {
        let mut plan = self.plan.read_from(start);
        for ((row, column), size) in block.transforms(0, (0, 0), &self.frame.header.size) {
            let (kind, levels) = plan.transform();
            let rows = row..row + size.height4();
            if rows.contains(&place.0) && (column..column + size.width4()).contains(&place.1) {
                return if levels.is_empty() { TxType::DctDct } else { kind };
            }
        }
        TxType::DctDct
    }

    /// Finds the best levels for what is left of an area after the prediction, and adds them to
    /// the plan. Returns the number of levels too.
    fn encode_rest(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        color_type: TxType,
        limit: f32,
    ) -> (Outcome, usize) {
        let (y, x) = (place.0 * 4, place.1 * 4);
        let (source, predicted) = (&self.frame.source[plane], &self.planes[plane]);
        let samples = (source.tail(y, x), source.stride());
        self.coder.subtract(samples, (predicted.tail(y, x), predicted.stride()), size);
        let task = self.task(block, plane, place, size, color_type);
        let number = self.choose_levels(&task, Effort::MAX_TYPES, limit);
        self.add_levels(&task, number);
        let Entry { best: coded, errors, .. } = *self.results.entry(number);
        let [first_error, error] = errors.unwrap_or_else(|| {
            let area = (size.width4(), size.height4());
            let first_error = self.error_cost(plane, place, area) * coded.visibility[0];
            let error = if coded.count == 0 {
                first_error
            } else if self.effort.exact_errors {
                self.error_with_levels(&task, number) * coded.visibility[1]
            } else {
                // The error of the coefficients has the average weight of the area, but errors are
                // often larger where they count less. This matters where the levels do not change
                // much. What they leave elsewhere is about the same everywhere.
                let share = coded.error / coded.first_error.max(1e-6);
                coded.error + share * share * (first_error - coded.first_error)
            };
            self.results.entry(number).errors = Some([first_error, error]);
            [first_error, error]
        });
        (Outcome { bits: coded.bits, first_error, error }, coded.count)
    }

    /// What the errors in the area of a transform cost with its best levels. This does not change
    /// the samples yet. `number` is that of the result.
    fn error_with_levels(&mut self, task: &Task, number: usize) -> f32 {
        let &Task { plane, place, size, .. } = task;
        let width = size.width();
        let samples = &self.planes[plane];
        let rows = samples.tail(place.0 * 4, place.1 * 4).chunks(samples.stride());
        for (output, row) in self.prediction.chunks_exact_mut(width).zip(rows).take(size.height()) {
            output.copy_from_slice(&row[..width]);
        }
        let kind = self.results.entry(number).best.kind;
        let levels = self.results.levels(number);
        let quantizer = &self.quality.quantizers()[plane];
        let matrix = self.quality.matrices(plane).get(size, kind);
        let output = &mut self.prediction[..];
        self.coder.rebuild(kind, size, (quantizer, matrix), levels, output, width);
        let samples = (&self.prediction[..], width);
        self.error_cost_of(samples, plane, place, (size.width4(), size.height4()))
    }

    /// Adds the levels of a block to its prediction.
    pub(super) fn rebuild(&mut self, block: &PlannedBlock, start: Mark) {
        let mut plan = self.plan.read_from(start);
        let planes = block.planes(self.planes.len());
        for (block, plane) in block.parts().flat_map(|part| (0..planes).map(move |i| (part, i))) {
            let samples = &mut self.planes[plane];
            let stride = samples.stride();
            let shifts = self.frame.shifts(plane);
            for ((row, column), size) in block.transforms(plane, shifts, &self.frame.header.size) {
                let (kind, levels) = plan.transform();
                let output = samples.tail_mut(row * 4, column * 4);
                let quantizer = &self.quality.quantizers()[plane];
                let matrix = self.quality.matrices(plane).get(size, kind);
                self.coder.rebuild(kind, size, (quantizer, matrix), levels, output, stride);
            }
        }
    }
}

/// What the levels of a block bring.
#[derive(Clone, Copy, Default)]
pub(super) struct Outcome {
    /// The cost of all bits.
    bits: f32,
    /// What the error of the prediction would cost without any levels.
    first_error: f32,
    /// What the rest of the error costs.
    error: f32,
}

impl Outcome {
    pub fn add(&mut self, other: Self) {
        self.bits += other.bits;
        self.first_error += other.first_error;
        self.error += other.error;
    }

    pub fn cost(&self) -> f32 {
        self.bits + self.error
    }
}
