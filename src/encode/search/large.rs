//! Blocks that are larger than the parts of a superblock.
//!
//! Superblocks with 128x128 luma samples are searched in four parts with 64x64. Where not much
//! happens, blocks that join two or all of these parts save most of the bits for the motion. They
//! only get motion that blocks inside of them have, or that needs hardly any bits. So there is no
//! need to look for more.

use super::memory::{Motion, CAMERA};
use super::{Contrasts, Search, SUPERBLOCK, SUPERBLOCK_SLOT};
use crate::block::{flag, mode, BlockInfo, BlockSize, Mv};
use crate::cdf::Cdfs;
use crate::encode::coefficients::summary;
use crate::encode::edges::PartEdges;
use crate::encode::plan::{InterMode, Mark, Plan, PlannedBlock, Square};
use crate::header::NONE;
use crate::tile::Partition;
use std::cmp::Reverse;

/// So many kinds of motion of the blocks inside are tried, beginning with those of the largest area.
const MOTIONS: usize = 6;
/// So many kinds of motion are tried with coefficients, beginning with those with the lowest cost.
const MOTIONS_WITH_LEVELS: usize = 2;
/// Each block needs about so many bits, even if its motion is easy to describe.
const BLOCK_BITS: f32 = 2.0;

/// The ways to split a superblock into blocks that are larger than its parts.
const LARGE_PARTITIONS: [Partition; 7] = [
    Partition::None,
    Partition::Horizontal,
    Partition::Vertical,
    Partition::HorizontalA,
    Partition::HorizontalB,
    Partition::VerticalA,
    Partition::VerticalB,
];

/// The state before a superblock.
struct Before {
    start: Mark,
    edges: PartEdges,
    cdfs: Box<Cdfs>,
    recording: usize,
}

/// What is known about the parts of a superblock, for all kinds of motion that have been tried.
#[derive(Default)]
pub(super) struct PartResults {
    contrasts: [Contrasts; 4],
    /// Parts without coefficients.
    predicted: Vec<PredictedPart>,
    /// The samples of these, with all planes of a part one after the other.
    samples: Vec<u16>,
    /// Parts with coefficients. Their transforms are all in the same plan.
    coded: Vec<CodedPart>,
    plan: Plan,
}

/// A part of a superblock that is predicted in a certain way.
#[derive(Clone, Copy)]
struct PredictedPart {
    number: usize,
    motion: Motion,
    /// What the errors cost without coefficients.
    cost: f32,
    /// Where the samples start.
    start: usize,
}

/// A part of a superblock with coefficients.
struct CodedPart {
    number: usize,
    motion: Motion,
    segment: u8,
    cost: f32,
    tx_splits: u32,
    /// Where the transforms are.
    start: Mark,
    end: Mark,
}

/// A large block. If it has coefficients, there is an entry in `PartResults::coded` for each part.
struct LargeBlock {
    block: PlannedBlock,
    coded: [usize; 4],
    cost: f32,
}

/// A way to predict a large block.
struct Way {
    mode: InterMode,
    skip_mode: bool,
    bits: f32,
    /// The bits, and what the errors cost without coefficients.
    cost: f32,
}

impl PartResults {
    fn clear(&mut self) {
        self.predicted.clear();
        self.samples.clear();
        self.coded.clear();
        self.plan.clear();
    }

    /// Finds a part that has been predicted before.
    fn find(&self, number: usize, motion: Motion) -> Option<PredictedPart> {
        let is_same = |known: &&PredictedPart| known.number == number && known.motion == motion;
        self.predicted.iter().find(is_same).copied()
    }
}

impl Search<'_> {
    /// Searches a superblock with 128x128 samples.
    pub(super) fn search_large(&mut self, square: Square) {
        let mut results = self.part_results.take().unwrap_or_default();
        results.clear();
        for (part, contrasts) in square.quarters().into_iter().zip(&mut results.contrasts) {
            if part.is_inside(&self.frame.header.size) {
                self.find_contrasts(part);
                std::mem::swap(&mut self.contrasts, contrasts);
            }
        }
        if self.frame.inter.is_none() || self.frame.is_exact() {
            self.search_parts(square, &mut results.contrasts);
        } else if let Some(block) = self.look_first(square, &mut results) {
            self.use_large_blocks(square, Partition::None, &[block], &results);
        } else {
            self.search_all_sizes(square, &mut results);
        }
        self.part_results = Some(results);
    }

    /// Takes the whole superblock as a single block if this is good enough without coefficients, and
    /// with the motion of the blocks around it.
    fn look_first(&mut self, square: Square, results: &mut PartResults) -> Option<LargeBlock> {
        let has_all = square.has_halves(&self.frame.header.size) == (true, true);
        if self.effort.enough == 0.0 || !has_all {
            return None;
        }
        self.update_costs();
        self.edges = self.part_edges.around((square.row, square.column));
        let bits = self.count_bits(|writer| writer.partition(square, Partition::None));
        let motions = self.frequent_motions(self.motions_around(square));
        let block = self.large_block((square.row, square.column, BlockSize::B128x128));
        let way = self.compare_ways(&block, &motions, results).into_iter().next()?;
        (bits + way.cost < self.effort.enough).then(|| way.without_levels(&block))
    }

    /// Searches the parts of a superblock, and then larger blocks that join them.
    fn search_all_sizes(&mut self, square: Square, results: &mut PartResults) {
        let mut before = Before {
            start: self.plan.mark(),
            edges: self.part_edges,
            cdfs: self.cdfs.clone(),
            recording: self.recording.len(),
        };
        let cost = self.search_parts(square, &mut results.contrasts);
        let blocks = self.plan.blocks_from(before.start).to_vec();
        let after = self.compare::<()>(self.square_area(square), SUPERBLOCK_SLOT, cost);
        self.save(&after);
        // The recording needs the probabilities to stay at the same place in memory.
        std::mem::swap(&mut *self.cdfs, &mut *before.cdfs);
        let edges = std::mem::replace(&mut self.part_edges, before.edges);
        self.update_costs();
        match self.find_large_blocks(square, &blocks, results, cost) {
            Some((partition, blocks)) => {
                self.recording.truncate(before.recording);
                self.plan.truncate(before.start);
                self.use_large_blocks(square, partition, &blocks, results);
            }
            None => {
                self.fill_blocks(before.start);
                self.load(&after);
                self.part_edges = edges;
                std::mem::swap(&mut *self.cdfs, &mut *before.cdfs);
            }
        }
    }

    /// Finds the best way to split a superblock into large blocks with the motion of smaller ones.
    /// Returns nothing if all ways cost more than the limit. The samples and blocks of the
    /// superblock are not valid after this.
    fn find_large_blocks(
        &mut self,
        square: Square,
        blocks: &[PlannedBlock],
        results: &mut PartResults,
        limit: f32,
    ) -> Option<(Partition, Vec<LargeBlock>)> {
        let edges = self.part_edges;
        let length = square.length4();
        let (rows, columns) =
            (square.row..square.row + length, square.column..square.column + length);
        let (mut best, mut lowest) = (None, limit);
        let mut whole = None;
        for partition in LARGE_PARTITIONS {
            let is_worth = |motion| self.is_worth_splitting(square, partition, motion, results);
            if !self.allows(square, partition) || !whole.is_none_or(is_worth) {
                continue;
            }
            // The blocks must not see others from another try.
            self.blocks.fill(rows.clone(), columns.clone(), BlockInfo::default());
            self.part_edges = edges;
            self.edges = edges.around((square.row, square.column));
            let mut cost = self.count_bits(|writer| writer.partition(square, partition));
            let mut large = Vec::new();
            for place in square.blocks(partition, &self.frame.header.size) {
                let Some(next) = self.join(place, blocks, results, lowest - cost) else {
                    cost = f32::INFINITY;
                    break;
                };
                cost += next.cost;
                self.finish_large(&next, results);
                large.push(next);
            }
            if cost < lowest {
                if partition == Partition::None {
                    whole = Some(self.motion_of(&large[0].block));
                }
                (best, lowest) = (Some((partition, large)), cost);
            }
        }
        self.part_edges = edges;
        best
    }

    /// Whether the blocks could need less than a single one for the whole superblock with a certain
    /// motion, if it is split in some way. Other motion for some of them must be worth its bits.
    fn is_worth_splitting(
        &self,
        square: Square,
        partition: Partition,
        motion: Motion,
        results: &PartResults,
    ) -> bool {
        let mut gain = BLOCK_BITS;
        for place in square.blocks(partition, &self.frame.header.size) {
            let parts: Vec<usize> = self.large_block(place).parts().map(number_of).collect();
            let cost = |motion: Motion| {
                let costs = parts.iter().map(|&number| Some(results.find(number, motion)?.cost));
                costs.sum::<Option<f32>>()
            };
            let others = results.predicted.iter().filter(|part| part.number == parts[0]);
            let lowest = others.filter_map(|part| cost(part.motion)).fold(f32::INFINITY, f32::min);
            gain += cost(motion).unwrap_or(f32::INFINITY) - lowest - BLOCK_BITS;
        }
        gain > 0.0
    }

    /// Fills a superblock with large blocks.
    fn use_large_blocks(
        &mut self,
        square: Square,
        partition: Partition,
        blocks: &[LargeBlock],
        results: &PartResults,
    ) {
        let start = self.plan.mark();
        self.plan.partitions.push(partition);
        for LargeBlock { block, coded, .. } in blocks {
            let (rows, columns) = block.places();
            self.blocks.fill(rows, columns, block.info());
            let start = self.plan.mark();
            for (i, part) in self.parts_inside(block) {
                self.use_prediction(&part, results);
                if !block.skip {
                    let CodedPart { start, end, .. } = results.coded[coded[i]];
                    self.plan.add_transforms(&results.plan, start, end);
                }
            }
            if !block.skip {
                self.quality.segment = block.segment;
                self.rebuild(block, start);
            }
            self.plan.blocks.push(*block);
        }
        self.record_superblock(square, start);
    }

    /// Finds the best way to encode a large block with the motion of the ones inside. Returns
    /// nothing if all ways cost more than the limit.
    fn join(
        &mut self,
        place: (usize, usize, BlockSize),
        blocks: &[PlannedBlock],
        results: &mut PartResults,
        limit: f32,
    ) -> Option<LargeBlock> {
        self.edges = self.part_edges.around((place.0, place.1));
        let mut block = self.large_block(place);
        let (rows, columns) = block.places();
        let is_inside =
            |other: &&PlannedBlock| rows.contains(&other.row) && columns.contains(&other.column);
        let blocks = blocks.iter().filter(is_inside);
        let motions = blocks
            .clone()
            .filter_map(|other| Some((other.inter?, other.size.width4() * other.size.height4())));
        let motions = self.frequent_motions(motions);
        let ways = self.compare_ways(&block, &motions, results);
        let first = ways.first().map(|way| way.without_levels(&block));
        let mut best = first.filter(|large| large.cost < limit);
        if blocks.clone().all(|other| other.skip) {
            return best;
        }

        // The same with coefficients
        let skip_bits = self.count_bits(|writer| writer.skip(&block));
        block.skip = false;
        self.choose_large_segment(&mut block);
        let more_bits = self.count_bits(|writer| {
            writer.skip(&block);
            writer.segment(&block);
        }) - skip_bits;
        let mut lowest = best.as_ref().map_or(limit, |large| large.cost);
        let mut tried: Vec<Motion> = Vec::new();
        for way in ways.iter().filter(|way| !way.skip_mode) {
            block.inter = Some(way.mode);
            let motion = self.motion_of(&block);
            if tried.contains(&motion) {
                continue;
            }
            if tried.len() == MOTIONS_WITH_LEVELS {
                break;
            }
            tried.push(motion);
            let mut next = LargeBlock { block, coded: [0; 4], cost: way.bits + more_bits };
            for (i, part) in self.parts_inside(&block) {
                if next.cost < lowest {
                    let number = self.encode_large_part(part, results);
                    let coded = &results.coded[number];
                    next.cost += coded.cost;
                    next.coded[i] = number;
                    next.block.tx_splits |= coded.tx_splits << (8 * i);
                }
            }
            if next.cost < lowest {
                lowest = next.cost;
                best = Some(next);
            }
        }
        best
    }

    /// The ways to predict a large block that are worth trying, if other blocks move like this. The
    /// one with the lowest cost without coefficients comes first.
    fn compare_ways(
        &mut self,
        block: &PlannedBlock,
        motions: &[InterMode],
        results: &mut PartResults,
    ) -> Vec<Way> {
        self.inter.start_block();
        let mut pairs: Vec<[i8; 2]> = Vec::new();
        for mode in motions {
            if !pairs.contains(&mode.references) {
                pairs.push(mode.references);
            }
        }
        let skip_mode = self.frame.allows_skip_mode(block.size).then(|| self.skip_mode(block));
        let mut modes: Vec<(InterMode, bool)> =
            skip_mode.map(|mode| (mode, true)).into_iter().collect();
        for references in pairs {
            let others = motions.iter().filter(|other| other.references == references);
            modes.extend(
                self.cheap_modes(block, references, others).into_iter().map(|mode| (mode, false)),
            );
        }
        let ways = modes.into_iter().map(|(mode, skip_mode)| {
            let block = PlannedBlock { skip_mode, inter: Some(mode), ..*block };
            let bits = self.count_bits(|writer| {
                writer.skip(&block);
                if !skip_mode {
                    writer.is_inter(&block);
                    writer.inter_mode(&block, &mode);
                }
            });
            let parts = self.parts_inside(&block);
            let cost =
                parts.fold(bits, |cost, (_, part)| cost + self.predict_part(&part, results).cost);
            Way { mode, skip_mode, bits, cost }
        });
        let mut ways: Vec<Way> = ways.collect();
        ways.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        ways
    }

    /// The modes of a large block with certain reference frames that take their motion from other
    /// blocks.
    fn cheap_modes<'m>(
        &mut self,
        block: &PlannedBlock,
        references: [i8; 2],
        motions: impl Iterator<Item = &'m InterMode>,
    ) -> Vec<InterMode> {
        let is_pair = references[1] != NONE;
        let candidates = self.find_candidates(block, references);
        let mut nearest = InterMode::nearest(references, &candidates);
        if !is_pair {
            nearest.motion_modes = self.count_motion_modes(block)[references[0] as usize];
        }
        let [near, global, new] = match is_pair {
            true => [mode::NEAR_NEAR_MV, mode::GLOBAL_GLOBAL_MV, mode::NEW_NEW_MV],
            false => [mode::NEAR_MV, mode::GLOBAL_MV, mode::NEW_MV],
        };
        let mut modes = vec![nearest];
        for index in (1..4).filter(|&i| i == 1 || candidates.count > i) {
            let mv = candidates.vectors(index);
            modes.push(InterMode { mode: near, mv, index: index as u8, ..nearest });
        }
        let known = modes.clone();
        let mut camera = InterMode { mode: global, mv: candidates.global, ..nearest };
        if self.follows_camera(&camera) {
            camera.motion_modes = 1;
        }
        modes.push(camera);
        for &InterMode { mv, filters, .. } in motions.filter(|other| !self.follows_camera(other)) {
            if filters != [0; 2] {
                let same = known.iter().filter(|mode| mode.mv == mv);
                modes.extend(same.map(|mode| InterMode { filters, ..*mode }));
            }
            for index in (0..3).filter(|&i| i == 0 || candidates.count > i) {
                let (predicted, index) = (candidates.vectors(index), index as u8);
                modes.push(InterMode { mode: new, mv, predicted, index, filters, ..nearest });
            }
        }
        modes
    }

    /// The most frequent kinds of motion of some blocks, without the details that are only for the
    /// blocks themselves. `blocks` has the area of each of them. Motion with the camera counts once
    /// for each reference frame.
    fn frequent_motions(&self, blocks: impl Iterator<Item = (InterMode, usize)>) -> Vec<InterMode> {
        let mut motions: Vec<(Motion, InterMode, usize)> = Vec::new();
        for (mode, area) in blocks {
            let motion = self.motion(&mode);
            match motions.iter_mut().find(|(known, ..)| *known == motion) {
                Some((.., sum)) => *sum += area,
                None => motions.push((motion, mode, area)),
            }
        }
        motions.sort_by_key(|&(.., area)| Reverse(area));
        motions.into_iter().take(MOTIONS).map(|(_, mode, _)| mode).collect()
    }

    /// The motion of the blocks directly above and to the left of a superblock, in steps of 4
    /// samples.
    fn motions_around(&self, square: Square) -> impl Iterator<Item = (InterMode, usize)> + '_ {
        let (row, column, length) = (square.row, square.column, square.length4());
        let above = (row > self.tile_rows.start)
            .then(|| self.blocks.row(row - 1, column..column + length).iter());
        let left = (column > self.columns.start)
            .then(|| (row..row + length).map(move |row| &self.blocks[(row, column - 1)]));
        let blocks = above.into_iter().flatten().chain(left.into_iter().flatten());
        let blocks = blocks.filter(|info| info.has(flag::DECODED) && !info.is_intra());
        blocks.map(|info| {
            let simple = InterMode::nearest(info.references, &Default::default());
            (InterMode { mode: info.mode, mv: info.mv, filters: info.filters(), ..simple }, 1)
        })
    }

    /// Chooses the segment of a large block, for the weights of all of its parts.
    fn choose_large_segment(&mut self, block: &mut PlannedBlock) {
        let frame = self.frame;
        let size = (SUPERBLOCK, SUPERBLOCK);
        let mut best = (f32::INFINITY, 0);
        for segment in 0..=frame.header.segmentation.last_active_segment {
            block.segment = segment;
            let mut cost = self.count_bits(|writer| writer.segment(block));
            for (_, part) in self.parts_inside(block) {
                let weights = frame.quality.average_weights((part.row, part.column), size);
                self.quality.start_block(weights);
                cost += self.quality.mismatch(segment, 16 * size.0 * size.1);
            }
            if cost < best.0 {
                best = (cost, segment);
            }
        }
        block.segment = best.1;
    }

    /// Predicts a part of a large block, if this is not known yet.
    fn predict_part(&mut self, part: &PlannedBlock, results: &mut PartResults) -> PredictedPart {
        let (number, motion) = (number_of(*part), self.motion_of(part));
        if let Some(known) = results.find(number, motion) {
            return known;
        }
        let mut predicted =
            PredictedPart { number, motion, cost: 0.0, start: results.samples.len() };
        std::mem::swap(&mut self.contrasts, &mut results.contrasts[number]);
        for plane in 0..self.planes.len() {
            let (size, start) = (part.plane_size(plane), results.samples.len());
            results.samples.resize(start + size.width() * size.height(), 0);
            let samples = &mut results.samples[start..];
            self.predict_inter_into(part, plane, samples);
            let (shift_x, shift_y) = self.frame.shifts(plane);
            let (row, column) = (part.row >> shift_y, part.column >> shift_x);
            let end = self.frame.plane_end4(plane);
            let area = (size.width4().min(end.1 - column), size.height4().min(end.0 - row));
            let samples = (&*samples, size.width());
            predicted.cost += self.error_cost_of(samples, plane, (row, column), area);
        }
        std::mem::swap(&mut self.contrasts, &mut results.contrasts[number]);
        results.predicted.push(predicted);
        predicted
    }

    /// Takes the samples of a part that has been predicted before.
    fn use_prediction(&mut self, part: &PlannedBlock, results: &PartResults) {
        let known = results.find(number_of(*part), self.motion_of(part));
        let mut samples = &results.samples[known.expect("it has been predicted").start..];
        for (plane, output) in self.planes.iter_mut().enumerate() {
            let ((shift_x, shift_y), size) = (self.frame.shifts(plane), part.plane_size(plane));
            let (row, column) = ((part.row * 4) >> shift_y, (part.column * 4) >> shift_x);
            for row in row..row + size.height() {
                let (line, rest) = samples.split_at(size.width());
                output.row_mut(row, column..column + size.width()).copy_from_slice(line);
                samples = rest;
            }
        }
    }

    /// Encodes a part of a large block with coefficients, if this is not known yet. Returns the
    /// number of the result.
    fn encode_large_part(&mut self, mut part: PlannedBlock, results: &mut PartResults) -> usize {
        let (motion, place) = (self.motion_of(&part), (part.row, part.column));
        let (number, segment) = (number_of(part), part.segment);
        let is_same = |known: &CodedPart| {
            known.number == number && known.segment == segment && known.motion == motion
        };
        if let Some(known) = results.coded.iter().position(is_same) {
            return known;
        }
        // Coefficients that cost more than the errors are of no use.
        let PredictedPart { cost: limit, start: samples, .. } = self.predict_part(&part, results);
        self.prediction.copy_from_slice(&results.samples[samples..][..64 * 64]);
        self.use_prediction(&part, results);
        let weights = self.frame.quality.average_weights(place, (SUPERBLOCK, SUPERBLOCK));
        self.quality.start_block(weights);
        self.quality.segment = segment;
        self.edges = self.part_edges.around(place);
        std::mem::swap(&mut self.contrasts, &mut results.contrasts[number]);
        std::mem::swap(&mut self.plan, &mut results.plan);
        let start = self.plan.mark();
        let gains = self.guess_splits(&part).map_or_else(Default::default, |(_, gains)| gains);
        part.tx_splits = 0;
        let size = part.size.max_tx_size();
        let mut outcome = self.encode_tree(&mut part, place, size, (0, &gains), limit);
        for plane in 1..self.planes.len() {
            outcome.add(self.encode_color(&part, plane, start));
        }
        let end = self.plan.mark();
        std::mem::swap(&mut self.plan, &mut results.plan);
        std::mem::swap(&mut self.contrasts, &mut results.contrasts[number]);
        self.part_edges.keep(place, &self.edges);
        let (cost, tx_splits) = (outcome.cost(), part.tx_splits);
        results.coded.push(CodedPart { number, motion, segment, cost, tx_splits, start, end });
        results.coded.len() - 1
    }

    /// Lets the next blocks see a large one.
    fn finish_large(&mut self, large: &LargeBlock, results: &PartResults) {
        let (block, size) = (&large.block, self.frame.header.size);
        let (rows, columns) = block.places();
        self.blocks.fill(rows, columns, block.info());
        for (i, part) in self.parts_inside(block).filter(|_| !block.skip) {
            let mut plan = results.plan.read_from(results.coded[large.coded[i]].start);
            let mut edges = self.part_edges.around((part.row, part.column));
            for (place, size) in part.transforms(0, (0, 0), &size) {
                edges.set_tx_size(place, size);
            }
            for plane in 0..self.planes.len() {
                let end = self.frame.plane_end4(plane);
                for (place, size) in part.transforms(plane, self.frame.shifts(plane), &size) {
                    edges.set_coefficients(plane, place, size, end, summary(plan.transform().1));
                }
            }
            self.part_edges.keep((part.row, part.column), &edges);
        }
        self.part_edges.finish_large(block, self.frame.shifts(1));
    }

    /// Reference frames, vectors and filters of a prediction.
    fn motion(&self, mode: &InterMode) -> Motion {
        match self.follows_camera(mode) {
            true => (mode.references, [Mv::ZERO; 2], [CAMERA; 2]),
            false => (mode.references, mode.mv, mode.filters),
        }
    }

    fn motion_of(&self, block: &PlannedBlock) -> Motion {
        self.motion(block.inter.as_ref().expect("large blocks have motion"))
    }

    /// A large block without coefficients. Its motion is still missing.
    fn large_block(&self, (row, column, size): (usize, usize, BlockSize)) -> PlannedBlock {
        let (shift_x, shift_y) = self.frame.shifts(1);
        PlannedBlock {
            row,
            column,
            size,
            has_chroma: self.planes.len() > 1,
            uv_size: size.subsampled(shift_x, shift_y).unwrap_or(size),
            tx_size: size.max_tx_size(),
            is_lossless: false,
            luma: Default::default(),
            chroma: Default::default(),
            cfl_alpha: [0; 2],
            palette_sizes: [0; 2],
            skip: true,
            skip_mode: false,
            segment: self.edges.predict_segment((row, column)).0,
            inter: None,
            tx_splits: 0,
            is_part: false,
        }
    }

    /// The parts of a large block that are at least partly inside of the frame.
    fn parts_inside<'b>(
        &self,
        block: &'b PlannedBlock,
    ) -> impl Iterator<Item = (usize, PlannedBlock)> + 'b {
        let size = &self.frame.header.size;
        let (rows, columns) = (size.mi_rows, size.mi_cols);
        block.parts().enumerate().filter(move |(_, part)| part.row < rows && part.column < columns)
    }
}

impl Way {
    /// A block that is predicted in this way, and has no coefficients.
    fn without_levels(&self, block: &PlannedBlock) -> LargeBlock {
        let block = PlannedBlock { skip_mode: self.skip_mode, inter: Some(self.mode), ..*block };
        LargeBlock { block, coded: [0; 4], cost: self.cost }
    }
}

/// The number of a part in its superblock.
fn number_of(part: PlannedBlock) -> usize {
    part.row / SUPERBLOCK % 2 * 2 + part.column / SUPERBLOCK % 2
}
