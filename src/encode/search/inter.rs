//! Choosing how to predict a block from other frames.

use super::transform::{squared_error, TRIED_TYPES};
use super::{Search, WHOLE};
use crate::block::{mode, BlockInfo, Mv, TxSize};
use crate::encode::estimate::estimate;
use crate::encode::frame::FrameContext;
use crate::encode::motion::Offset;
use crate::encode::plan::{parts, InterMode, Mark, ModeContexts, PlannedBlock};
use crate::header::NONE;
use crate::predict::blend;
use crate::predict::inter::{predict, Buffers, Motion, Scale, Source, ToPrediction, ToSamples};
use crate::tile::candidates::{Candidates, Located};
use crate::transform::TxType;

/// So many ways to predict a block are tried after looking at the estimates.
const TRIED_WAYS: usize = 2;
/// So many ways get a closer look before that.
const MEASURED_WAYS: usize = 4;

/// A way to predict a block, and an estimate of what it costs.
#[derive(Clone, Copy)]
pub(super) struct Way {
    mode: InterMode,
    /// The cost of all bits that say how the block is predicted.
    bits: f32,
    /// How much the luma samples are off.
    difference: f32,
    estimate: f32,
}

/// Room for choosing how to predict blocks from other frames.
pub(super) struct InterSearch {
    pub buffers: Buffers,
    /// Two predictions with more precision than samples.
    parts: [Vec<i16>; 2],
    ways: Vec<Way>,
    /// The motion that was found last for each reference frame and each 8x8 luma samples of the
    /// superblock.
    pub found: Box<[[Option<Offset>; 64]; 8]>,
}

impl Default for InterSearch {
    fn default() -> Self {
        InterSearch {
            buffers: Buffers::default(),
            parts: [vec![0; 64 * 64], vec![0; 64 * 64]],
            ways: Vec::new(),
            found: Box::new([[None; 64]; 8]),
        }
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

impl Search<'_> {
    /// Finds the best way to encode a block in a frame that has reference frames. Returns the
    /// cost, or infinity if it is more than the limit.
    pub(super) fn search_all_modes(&mut self, block: PlannedBlock, limit: f32) -> f32 {
        let mut ways = std::mem::take(&mut self.inter.ways);
        self.rank_ways(&block, &mut ways);
        let area = self.block_area(&block, 0..self.planes.len());
        let mut comparison = self.compare(area, WHOLE, limit);
        for way in ways.iter().take(TRIED_WAYS) {
            let block = PlannedBlock { inter: Some(way.mode), ..block };
            self.attempt(&mut comparison, (), |s, limit| s.encode_inter(block, way.bits, limit));
        }
        let estimate = ways[0].estimate;
        self.inter.ways = ways;
        if self.is_intra_likely(&block, estimate) {
            self.attempt(&mut comparison, (), |s, limit| s.encode_intra(block, limit));
        }
        self.settle(&comparison)
    }

    /// Finds ways to predict a block, with the best ones first.
    fn rank_ways(&mut self, block: &PlannedBlock, ways: &mut Vec<Way>) {
        ways.clear();
        let inter = self.frame.inter.expect("there are reference frames");
        let mut vectors = [Mv::ZERO; 8];
        for &name in &inter.names {
            let references = [name, NONE];
            let candidates = self.find_candidates(block, references);
            let contexts = ModeContexts::new(&candidates);
            let known = InterMode {
                mode: mode::NEAREST_MV,
                references,
                mv: candidates.vectors(0),
                predicted: [Mv::ZERO; 2],
                index: 0,
                filters: [0; 2],
                contexts,
            };
            self.add_way(block, known, ways);
            for index in (1..4).filter(|&i| i == 1 || candidates.count > i) {
                let mv = candidates.vectors(index);
                let index = index as u8;
                self.add_way(block, InterMode { mode: mode::NEAR_MV, mv, index, ..known }, ways);
            }
            let mv = candidates.global;
            self.add_way(block, InterMode { mode: mode::GLOBAL_MV, mv, ..known }, ways);
            let mv = self.find_motion(block, name, &candidates);
            vectors[name as usize] = mv;
            self.add_new_way(block, &candidates, InterMode { mv: [mv, Mv::ZERO], ..known }, ways);
        }
        for &references in &inter.pairs {
            let candidates = self.find_candidates(block, references);
            let contexts = ModeContexts::new(&candidates);
            let known = InterMode {
                mode: mode::NEAREST_NEAREST_MV,
                references,
                mv: candidates.vectors(0),
                predicted: [Mv::ZERO; 2],
                index: 0,
                filters: [0; 2],
                contexts,
            };
            self.add_way(block, known, ways);
            for index in (1..4).filter(|&i| i == 1 || candidates.count > i) {
                let mv = candidates.vectors(index);
                let index = index as u8;
                let mode = mode::NEAR_NEAR_MV;
                self.add_way(block, InterMode { mode, mv, index, ..known }, ways);
            }
            let mv = references.map(|name| vectors[name as usize]);
            self.add_new_way(block, &candidates, InterMode { mv, ..known }, ways);
            for (mode, new) in [(mode::NEAREST_NEW_MV, 1), (mode::NEW_NEAREST_MV, 0)] {
                let predicted = candidates.vectors(0);
                let mut mixed = predicted;
                mixed[new] = mv[new];
                self.add_way(block, InterMode { mode, mv: mixed, predicted, ..known }, ways);
            }
            for (mode, new) in [(mode::NEAR_NEW_MV, 1), (mode::NEW_NEAR_MV, 0)] {
                let predicted = candidates.vectors(1);
                let mut mixed = predicted;
                mixed[new] = mv[new];
                let index = 1;
                self.add_way(block, InterMode { mode, mv: mixed, predicted, index, ..known }, ways);
            }
        }
        ways.sort_by(|a, b| a.estimate.total_cmp(&b.estimate));

        // Looks closer at the best ones.
        ways.truncate(MEASURED_WAYS);
        for way in ways.iter_mut() {
            let block = PlannedBlock { inter: Some(way.mode), ..*block };
            self.predict_inter_apart(&block);
            let size = block.size.max_tx_size();
            let place = (block.row, block.column);
            way.estimate = way.bits + self.measure_transform(&block, 0, place, size);
        }
        ways.sort_by(|a, b| a.estimate.total_cmp(&b.estimate));
    }

    fn find_candidates(&self, block: &PlannedBlock, references: [i8; 2]) -> Candidates {
        let info = BlockInfo { size: block.size, references, ..BlockInfo::default() };
        let located = Located { row: block.row, column: block.column, info: &info };
        let (rows, columns) = (&self.tile_rows, &self.columns);
        self.frame.surroundings(rows, columns, &self.blocks).find_candidates(located)
    }

    /// Adds a way with new vectors. The candidate for which they need the fewest bits is chosen.
    fn add_new_way(
        &mut self,
        block: &PlannedBlock,
        candidates: &Candidates,
        way: InterMode,
        ways: &mut Vec<Way>,
    ) {
        let mode = if way.references[1] == NONE { mode::NEW_MV } else { mode::NEW_NEW_MV };
        let choices = (0..3).filter(|&i| i == 0 || candidates.count > i).map(|i| {
            let predicted = candidates.vectors(i);
            let way = InterMode { mode, predicted, index: i as u8, ..way };
            (self.count_bits(|writer| writer.motion(&way)), way)
        });
        let best = choices.min_by(|a, b| a.0.total_cmp(&b.0));
        let (_, best) = best.expect("there is at least one candidate");
        self.add_way(block, best, ways);
    }

    /// Adds a way to predict a block, with an estimate of its cost.
    fn add_way(&mut self, block: &PlannedBlock, mode: InterMode, ways: &mut Vec<Way>) {
        let block = PlannedBlock { inter: Some(mode), ..*block };
        let bits = self.count_bits(|writer| {
            writer.is_inter(&block);
            writer.inter_mode(&block, &mode);
        });
        let is_same = |way: &&Way| way.mode.references == mode.references && way.mode.mv == mode.mv;
        let known = ways.iter().find(is_same).map(|way| way.difference);
        let difference = known.unwrap_or_else(|| {
            self.predict_inter_apart(&block);
            self.estimate_apart(&block)
        });
        let estimate = bits + difference * self.frame.estimate_prices[0];
        ways.push(Way { mode, bits, difference, estimate });
    }

    /// Estimates how much the luma samples in `self.prediction` are off.
    pub(super) fn estimate_apart(&self, block: &PlannedBlock) -> f32 {
        let (width, height) = (block.size.width(), block.size.height());
        let source = &self.frame.source[0];
        let samples = (source.tail(block.row * 4, block.column * 4), source.stride());
        let predicted = (&self.prediction[..], width);
        estimate(samples, predicted, (width, height), self.frame.sequence.info.bit_depth)
    }

    /// Whether it makes sense to try to predict a block from the samples around it.
    fn is_intra_likely(&mut self, block: &PlannedBlock, estimate: f32) -> bool {
        let mut candidates = std::mem::take(&mut self.candidates);
        self.rank_luma_modes(block, &mut candidates);
        let best = candidates[0].estimate;
        self.candidates = candidates;
        best < 1.5 * estimate
    }

    /// Predicts the luma samples of a block into `self.prediction`.
    pub(super) fn predict_inter_apart(&mut self, block: &PlannedBlock) {
        let width = block.size.width();
        let output = &mut self.prediction[..];
        predict_plane(self.frame, &mut self.inter, block, 0, output, width);
    }

    /// Encodes a block that is predicted from other frames. `mode_bits` is the cost of the mode.
    /// Returns the cost, or infinity if it is more than the limit.
    fn encode_inter(&mut self, mut block: PlannedBlock, mode_bits: f32, limit: f32) -> f32 {
        let index = self.plan.blocks.len();
        self.plan.blocks.push(block);
        let (start, edges) = (self.plan.mark(), self.edges);
        let planes = block.planes(self.planes.len());
        let skip_bits = [false, true]
            .map(|skip| self.count_bits(|writer| writer.skip(&PlannedBlock { skip, ..block })));

        for plane in 0..planes {
            let (row, column) = self.place_in(plane, &block);
            let samples = &mut self.planes[plane];
            let stride = samples.stride();
            let output = samples.tail_mut(row * 4, column * 4);
            predict_plane(self.frame, &mut self.inter, &block, plane, output, stride);
        }
        let error_without = self.error(&block);
        let (place, size) = ((block.row, block.column), block.size.max_tx_size());
        let mut outcome = self.encode_tree(&mut block, place, size, 0);
        for plane in 1..planes {
            outcome.add(self.encode_color(&block, plane, start));
        }
        let mut cost = mode_bits;
        if outcome.bits - outcome.gain + skip_bits[0] < skip_bits[1] {
            self.rebuild(&block, start);
            cost += skip_bits[0] + outcome.bits + self.error(&block);
        } else {
            self.plan.truncate(start);
            self.edges = edges;
            (block.skip, block.tx_splits) = (true, 0);
            self.edges.clear_coefficients(&block, self.frame.shifts(1));
            cost += skip_bits[1] + error_without;
        }
        if cost >= limit {
            return f32::INFINITY;
        }
        for plane in 0..planes {
            let size = block.plane_size(plane);
            let place = self.place_in(plane, &block);
            self.known.mark(plane, place, (size.width4(), size.height4()));
        }
        self.plan.blocks[index] = block;
        self.edges.finish_block(&block, self.frame.shifts(1));
        cost
    }

    /// The position of a block in units of 4 samples of a plane.
    fn place_in(&self, plane: usize, block: &PlannedBlock) -> (usize, usize) {
        let (shift_x, shift_y) = self.frame.shifts(plane);
        (block.row >> shift_y, block.column >> shift_x)
    }

    /// The squared error of a block as far as it is inside of the frame.
    fn error(&self, block: &PlannedBlock) -> f32 {
        let mut total = 0.0;
        for plane in 0..block.planes(self.planes.len()) {
            let (row, column) = self.place_in(plane, block);
            let end = self.frame.plane_end4(plane);
            let size = block.plane_size(plane);
            let rows = row * 4..(row + size.height4()).min(end.0) * 4;
            let columns = column * 4..(column + size.width4()).min(end.1) * 4;
            let (source, samples) = (&self.frame.source[plane], &self.planes[plane]);
            let error: u64 = rows
                .map(|y| {
                    squared_error(source.row(y, columns.clone()), samples.row(y, columns.clone()))
                })
                .sum();
            total += error as f32 * self.frame.weights[plane.min(1)];
        }
        total
    }

    /// Finds the best way to split a luma transform of an inter block, and adds the result to the
    /// plan. `number` is 0 for the largest transform, and 1 to 4 for the parts of it.
    fn encode_tree(
        &mut self,
        block: &mut PlannedBlock,
        place: (usize, usize),
        size: TxSize,
        number: usize,
    ) -> Outcome {
        let frame_size = &self.frame.header.size;
        if place.0 >= frame_size.mi_rows || place.1 >= frame_size.mi_cols {
            return Outcome::default();
        }
        let depth = usize::from(number > 0);
        let (edges, start) = (self.edges, self.plan.mark());
        let (mut whole, count) = self.encode_rest(block, 0, place, size, TxType::DctDct);
        whole.bits += self.count_bits(|writer| writer.tx_split(block, place, size, depth, false));
        // Large transforms have only the lower half of the frequencies.
        let is_cut = size.longer() == 4;
        if size == TxSize::T4x4 || count == 0 && !is_cut {
            return whole;
        }

        let (edges_after, middle) = (self.edges, self.plan.mark());
        self.edges = edges;
        let bits = self.count_bits(|writer| writer.tx_split(block, place, size, depth, true));
        let mut split = Outcome { bits, gain: 0.0 };
        for (i, (place, part)) in parts(place, size).enumerate() {
            split.add(match depth {
                0 => self.encode_tree(block, place, part, i + 1),
                _ => self.encode_part(block, place, part),
            });
        }
        if split.bits - split.gain < whole.bits - whole.gain {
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

    /// Encodes a luma transform that cannot be split any further.
    fn encode_part(
        &mut self,
        block: &PlannedBlock,
        place: (usize, usize),
        size: TxSize,
    ) -> Outcome {
        let frame_size = &self.frame.header.size;
        if place.0 >= frame_size.mi_rows || place.1 >= frame_size.mi_cols {
            return Outcome::default();
        }
        self.encode_rest(block, 0, place, size, TxType::DctDct).0
    }

    /// Encodes the transforms of a color plane. `start` is where those of the block start in the
    /// plan.
    fn encode_color(&mut self, block: &PlannedBlock, plane: usize, start: Mark) -> Outcome {
        let shifts = self.frame.shifts(plane);
        let mut outcome = Outcome::default();
        for (place, size) in block.transforms(plane, shifts, &self.frame.header.size) {
            let kind = self.type_of_luma(block, (place.0 << shifts.1, place.1 << shifts.0), start);
            outcome.add(self.encode_rest(block, plane, place, size, kind).0);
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
    ) -> (Outcome, usize) {
        let (y, x) = (place.0 * 4, place.1 * 4);
        let (source, predicted) = (&self.frame.source[plane], &self.planes[plane]);
        let samples = (source.tail(y, x), source.stride());
        self.coder.subtract(samples, (predicted.tail(y, x), predicted.stride()), size);
        let coded = self.choose_levels(block, plane, place, size, color_type, TRIED_TYPES);
        let count = self.add_levels(plane, place, size, coded.kind);
        let weight = self.frame.weights[plane.min(1)];
        (Outcome { bits: coded.bits * weight, gain: coded.gain * weight }, count)
    }

    /// Adds the levels of a block to its prediction.
    fn rebuild(&mut self, block: &PlannedBlock, start: Mark) {
        let mut plan = self.plan.read_from(start);
        for plane in 0..block.planes(self.planes.len()) {
            let samples = &mut self.planes[plane];
            let stride = samples.stride();
            let shifts = self.frame.shifts(plane);
            for ((row, column), size) in block.transforms(plane, shifts, &self.frame.header.size) {
                let (kind, levels) = plan.transform();
                let output = samples.tail_mut(row * 4, column * 4);
                let quantizer = &self.frame.quantizers[plane];
                self.coder.rebuild(kind, size, quantizer, levels, output, stride);
            }
        }
    }
}

/// What the levels of a block bring.
#[derive(Clone, Copy, Default)]
struct Outcome {
    /// The cost of all bits.
    bits: f32,
    /// By how much the levels make the squared error smaller.
    gain: f32,
}

impl Outcome {
    fn add(&mut self, other: Self) {
        self.bits += other.bits;
        self.gain += other.gain;
    }
}

/// Predicts a plane of a block from one or two other frames.
fn predict_plane(
    frame: &FrameContext,
    search: &mut InterSearch,
    block: &PlannedBlock,
    plane: usize,
    output: &mut [u16],
    stride: usize,
) {
    let (Some(context), Some(inter)) = (frame.inter, &block.inter) else { return };
    let (shift_x, shift_y) = frame.shifts(plane);
    let size = block.plane_size(plane);
    let (width, height) = (size.width(), size.height());
    let motion = Motion {
        row: (block.row >> shift_y) * 4,
        column: (block.column >> shift_x) * 4,
        width,
        height,
        mv: inter.mv[0],
        shift_x,
        shift_y,
        scale: Scale::NONE,
        filters: inter.filters,
    };
    let picture = |list: usize| {
        let reference = context.references[inter.references[list] as usize].as_ref();
        &*reference.expect("blocks only use frames that exist").reference.picture
    };
    let bit_depth = frame.sequence.info.bit_depth;
    let buffers = &mut search.buffers;
    if inter.references[1] == NONE {
        let source = Source::new(picture(0), plane);
        let rounding = ToSamples::new(bit_depth);
        predict(&source, &motion, bit_depth, buffers, rounding, output, stride);
        return;
    }
    for (list, part) in search.parts.iter_mut().enumerate() {
        let source = Source::new(picture(list), plane);
        let motion = Motion { mv: inter.mv[list], ..motion };
        predict(&source, &motion, bit_depth, buffers, ToPrediction, part, width);
    }
    let parts = [&search.parts[0], &search.parts[1]].map(|part| &part[..width * height]);
    blend::mix(parts, [8, 8], bit_depth, output, stride, width);
}
