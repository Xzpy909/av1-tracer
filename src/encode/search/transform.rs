//! Encoding a transform: from the prediction to the samples that the decoder will get.

use super::luma::jpeg_sizes;
use super::{Around, Search};
use crate::block::{mode, TxSize};
use crate::encode::coefficients::{summary, TypeContext};
use crate::encode::costs::{LevelCosts, TypeCosts};
use crate::encode::differences::subtract;
use crate::encode::effort::{logarithm, Effort};
use crate::encode::levels::{Choice, LevelChooser};
use crate::encode::matrix::{Matrices, Matrix};
use crate::encode::places::{Places, Spot};
use crate::encode::plan::{PlannedBlock, PlannedTransform};
use crate::encode::quality::BIT_PRICE;
use crate::encode::quantizer::{Quantizer, DIGITS, SCALE};
use crate::encode::transform::{ForPairs, ForwardTransform, KernelSet, KINDS};
use crate::predict::cfl::luma_end;
use crate::predict::intra::{EdgeFilter, IntraPredictor};
use crate::simd::Aligned;
use crate::tile::coefficients::{type_for_mode, Class};
use crate::transform::{Coefficients, Transform, TxType};
use std::f32::consts::LN_2;
use std::ops::Range;

/// Room for the steps of a transform.
pub(super) struct TransformCoder {
    differences: Box<Aligned<[i16; 64 * 64]>>,
    /// The sum of their squares.
    energy: f32,
    forward: ForwardTransform,
    /// For which types it has transformed these differences.
    transformed: Transformed,
    chooser: LevelChooser,
    coefficients: Coefficients,
}

/// Another type than the first ones rarely makes the cost lower than this part of it.
const LEAST_SHARE: f32 = 0.9;

/// What it probably saves to split the luma transform of a block, and each quarter of it. These are
/// logarithms of the cost without the split compared with the cost with it, or 0 if nothing is
/// known.
pub(super) type SplitGains = [f32; 5];

/// How to find these from the estimates of the DCT, for transforms with 8, 16, 32 and 64 rows. The
/// second rule is for the parts of a split transform. The numbers come from the real costs in many
/// videos.
const SPLIT_RULES: [[SplitRule; 2]; 4] = [
    [[-0.162, 0.015, -0.577], [-0.589, 0.075, -0.702]],
    [[-0.036, 0.004, -0.533], [-0.316, 0.038, -0.627]],
    [[-0.106, 0.014, -0.508], [-0.066, 0.008, -0.554]],
    [[-0.106, 0.014, -0.508]; 2],
];

/// A number, and the factors for the logarithms of the estimate for a transform, and of how the
/// estimate for its parts compares with that.
type SplitRule = [f32; 3];

/// The usual cost of transforms with an estimate of 0, and how much it rises with that.
const GUESSED_COST: [f32; 2] = [0.5, 0.1];

/// The types with which the forward transform has been done.
#[derive(Clone, Copy)]
enum Transformed {
    No,
    /// All types of the task at once.
    Together,
    /// One type of the task after the other, which are the first results.
    Separately,
}

/// What the best type and levels of a transform depend on, besides the differences.
#[derive(Clone, Copy)]
pub(super) struct Task {
    pub plane: usize,
    /// The position in units of 4 samples of the plane.
    pub place: (usize, usize),
    pub size: TxSize,
    /// See `Edges::coefficient_contexts`.
    contexts: (usize, usize),
    /// Selects the types for luma.
    type_context: TypeContext,
    /// Whether to try only the DCT for luma.
    is_dct: bool,
    /// The only type for color, if the size allows it.
    color_type: TxType,
    segment: u8,
}

/// Finds the types of transforms with the lowest costs.
#[derive(Clone, Copy)]
pub(super) struct Ranking([u64; Effort::MAX_TYPES]);

/// The best type of a transform. Its levels are in `Results`.
#[derive(Clone, Copy)]
pub(super) struct Coded {
    pub kind: TxType,
    /// The number of levels.
    pub count: usize,
    /// The cost of all bits.
    pub bits: f32,
    /// What the error costs without the levels.
    pub first_error: f32,
    /// What the rest of the error costs.
    pub error: f32,
    /// How well people see the error because of its frequencies, without the levels and with them.
    pub visibility: [f32; 2],
}

impl Default for Coded {
    /// This is worse than anything else.
    fn default() -> Self {
        let (kind, error) = (TxType::DctDct, f32::INFINITY);
        Coded { kind, count: 0, bits: 0.0, first_error: error, error, visibility: [1.0; 2] }
    }
}

impl Default for Ranking {
    fn default() -> Self {
        Ranking([u64::MAX; Effort::MAX_TYPES])
    }
}

impl Default for TransformCoder {
    fn default() -> Self {
        TransformCoder {
            differences: Box::new(Aligned([0; 64 * 64])),
            energy: 0.0,
            forward: ForwardTransform::default(),
            transformed: Transformed::No,
            chooser: LevelChooser::default(),
            coefficients: Coefficients::default(),
        }
    }
}

impl Search<'_> {
    /// Encodes one plane of a block. Returns the cost, or infinity if it is more than the limit.
    pub(super) fn encode_plane(&mut self, block: &PlannedBlock, plane: usize, limit: f32) -> f32 {
        let shifts = self.frame.shifts(plane);
        let mut cost = 0.0;
        for (place, size) in block.transforms(plane, shifts, &self.frame.header.size) {
            cost += self.encode_transform(block, plane, place, size, limit - cost);
            if cost >= limit {
                return f32::INFINITY;
            }
        }
        cost
    }

    /// Prepares to predict an area of a block from the samples around it. The position is in units
    /// of 4 samples of the plane.
    pub(super) fn predictor(
        &self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) -> Around {
        let (shift_x, shift_y) = self.frame.shifts(plane);
        let have_above = row > self.tile_rows.start >> shift_y;
        let have_left = column > self.columns.start >> shift_x;
        let (above, left) =
            self.known.samples_around(plane, (row, column), size, (have_above, have_left));
        let bit_depth = self.frame.sequence.info.bit_depth;
        let mut predictor = IntraPredictor::new(size.width_log2(), size.height_log2(), bit_depth);
        let place = (row * 4, column * 4);
        predictor.load_edges(&self.planes[plane], place, above, left);
        let is_smooth =
            self.edges.is_smooth(plane, (block.row >> shift_y, block.column >> shift_x));
        let filter = EdgeFilter::new(is_smooth, place, size, self.known.plane_end(plane));
        (predictor, self.frame.sequence.intra_edge_filter.then_some(filter))
    }

    /// Predicts the area of a transform.
    fn predict(&mut self, block: &PlannedBlock, plane: usize, place: (usize, usize), size: TxSize) {
        if block.palette_sizes[plane.min(1)] > 0 {
            return self.draw_palette(block, plane, place, size);
        }
        let mode = if plane > 0 { block.chroma } else { block.luma };
        let (predictor, filter) = self.predictor(block, plane, place, size);
        let is_cfl = plane > 0 && mode.mode == mode::CFL;
        if is_cfl {
            self.update_luma_changes(block, place, size);
        }
        let samples = &mut self.planes[plane];
        let stride = samples.stride();
        let output = samples.tail_mut(place.0 * 4, place.1 * 4);
        predictor.run(mode, || filter, output, stride);
        if is_cfl {
            let bit_depth = self.frame.sequence.info.bit_depth;
            self.luma_changes.add(block.cfl_alpha[plane - 1], output, stride, bit_depth);
        }
    }

    /// Looks at the luma samples of a block for an area of the color planes, whose position is in
    /// units of 4 samples of these planes.
    pub(super) fn update_luma_changes(
        &mut self,
        block: &PlannedBlock,
        place: (usize, usize),
        size: TxSize,
    ) {
        let frame_size = &self.frame.header.size;
        let end = luma_end((block.row, block.column), block.size, block.tx_size, frame_size);
        self.luma_changes.update(&self.planes[0], place, size, self.frame.shifts(1), end);
    }

    /// Predicts the area of a transform, and finds the best levels for what is left. Adds them to
    /// the plan, and rebuilds the samples. Returns the cost. If it is clearly more than the limit,
    /// it can be higher than necessary.
    fn encode_transform(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        limit: f32,
    ) -> f32 {
        self.predict(block, plane, place, size);

        let (y, x) = (place.0 * 4, place.1 * 4);
        let stride = self.planes[plane].stride();
        let source = &self.frame.source[plane];
        let predicted = self.planes[plane].tail(y, x);
        self.coder.subtract((source.tail(y, x), source.stride()), (predicted, stride), size);
        let task = self.task(block, plane, place, size, type_for_mode(block.chroma.mode));
        let number = self.choose_levels(&task, Effort::MAX_TYPES, limit);

        let coded = self.results.entry(number).best;
        let levels = self.results.levels(number);
        let output = self.planes[plane].tail_mut(y, x);
        let quantizer = &self.quality.quantizers()[plane];
        let matrix = self.quality.matrices(plane).get(size, coded.kind);
        self.coder.rebuild(coded.kind, size, (quantizer, matrix), levels, output, stride);
        self.add_levels(&task, number);
        let area = (size.width4(), size.height4());
        self.known.mark(plane, place, area);
        self.error_cost(plane, place, area) * coded.visibility[1] + coded.bits
    }

    /// Adds the best levels of a transform to the plan. `number` is that of the result.
    pub(super) fn add_levels(&mut self, task: &Task, number: usize) {
        let Coded { kind, count, .. } = self.results.entry(number).best;
        let levels = self.results.levels(number);
        self.plan.levels.extend_from_slice(levels);
        self.plan.transforms.push(PlannedTransform { kind, count: count as u16 });
        let end = self.frame.plane_end4(task.plane);
        self.edges.set_coefficients(task.plane, task.place, task.size, end, summary(levels));
    }

    /// Finds out what the luma transforms of a block cost if they have the first size that will be
    /// tried. The prediction for all of them is in `self.prediction`. This changes nothing else.
    pub(super) fn measure_transforms(&mut self, block: &PlannedBlock) -> f32 {
        let largest = block.size.max_tx_size();
        let width = largest.width();
        let tx_size = match self.frame.jpeg_share {
            Some(_) => jpeg_sizes(block.size).next().unwrap_or(largest),
            None => largest,
        };
        let block = PlannedBlock { tx_size, ..*block };
        let mut sum = 0.0;
        for (place, size) in block.transforms(0, (0, 0), &self.frame.header.size) {
            let source = &self.frame.source[0];
            let source = (source.tail(place.0 * 4, place.1 * 4), source.stride());
            let start = ((place.0 - block.row) * width + place.1 - block.column) * 4;
            self.coder.subtract(source, (&self.prediction[start..], width), size);
            let task = self.task(&block, 0, place, size, TxType::DctDct);
            let number = self.choose_levels(&task, self.effort.measured_types, f32::INFINITY);
            sum += self.results.entry(number).measured;
        }
        sum
    }

    /// Guesses how to split the luma transform of a block that is predicted from other frames, with
    /// quick estimates of what the DCT costs. The prediction is in `self.prediction`. Returns the
    /// cost, and what each split saves. This is only possible for squares inside of the frame.
    pub(super) fn guess_splits(&mut self, block: &PlannedBlock) -> Option<(f32, SplitGains)> {
        let size = block.size.max_tx_size();
        let (width, end) = (size.width(), self.frame.plane_end4(0));
        let is_square = block.size.width() == block.size.height();
        let is_inside =
            block.row + size.height4() <= end.0 && block.column + size.width4() <= end.1;
        if !self.effort.guesses_splits || width == 4 || !is_square || !is_inside {
            return None;
        }
        let source = &self.frame.source[0];
        let source = (source.tail(block.row * 4, block.column * 4), source.stride());
        self.coder.subtract(source, (&self.prediction[..], width), size);
        let quantizer = &self.quality.quantizers()[0];
        let [[whole, ..], quarters, small] =
            [0, 1, 2].map(|depth| self.coder.estimate_squares(size, depth, quantizer));

        let log2 = size.width_log2();
        let mut gains = [0.0; 5];
        let mut parts = 0.0;
        for (i, quarter) in quarters[..4].iter().enumerate() {
            let first = i / 2 * 8 + i % 2 * 2;
            let split = [0, 1, 4, 5].iter().map(|place| small[first + place]).sum();
            if width > 8 {
                gains[i + 1] = split_gain(SPLIT_RULES[log2 - 4][1], *quarter, split);
            }
            parts += if gains[i + 1] > 0.0 { split } else { *quarter };
        }
        gains[0] = split_gain(SPLIT_RULES[log2 - 3][0], whole, parts);
        let bits = if gains[0] > 0.0 { parts } else { whole };
        Some((GUESSED_COST[0] + GUESSED_COST[1] * bits, gains))
    }

    /// Prepares to find the best type and levels for a transform. The color planes have a certain
    /// type if the size allows it.
    pub(super) fn task(
        &self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        color_type: TxType,
    ) -> Task {
        let contexts = self.edges.coefficient_contexts(block, plane, place, size);
        let (type_context, segment) = (TypeContext::new(block), self.quality.segment);
        let is_dct = block.inter.is_some() && !self.effort.inter_types;
        Task { plane, place, size, contexts, type_context, is_dct, color_type, segment }
    }

    /// Finds the best type and levels for the differences of a transform, with a limited number of
    /// types. Those after the first are left out if the cost will probably stay above the limit.
    /// Returns the number of the result.
    pub(super) fn choose_levels(&mut self, task: &Task, count: usize, limit: f32) -> usize {
        let samples = task.size.width() * task.size.height();
        let number = self.results.find(task.number(), &self.coder.differences[..samples]);
        let known = self.results.entry(number).tried;
        let count = count.min(task.types().len());
        if known < count {
            self.try_types(task, number, known..count, limit);
        }
        number
    }

    /// Tries the types with some of the lowest estimates, after those with lower ones. Keeps the
    /// result if it is better.
    fn try_types(&mut self, task: &Task, number: usize, ranks: Range<usize>, limit: f32) {
        let &Task { plane, place, size, contexts: (zero_context, sign_context), .. } = task;
        let weight = self.transform_weight(plane, place, size);
        let average_weight = self.quality.average_weights[plane];
        let types = task.has_choice().then_some(task.type_context);
        self.costs.prepare(&mut self.cdfs, size, plane, types);
        let (coder, entry) = (&mut self.coder, self.results.entry(number));
        let quantizer = &self.quality.quantizers()[plane];
        let matrices = self.quality.matrices(plane);
        if ranks.start == 0 {
            coder.rank_types(task, quantizer, matrices, &self.costs, &mut entry.ranking);
        }
        let empty = self.costs.all_zero(size, zero_context, true);
        let error = coder.energy;
        let price = BIT_PRICE / (1 << DIGITS) as f32;
        let lowest = entry.ranking.cost(0) as f32 * price;
        // What types without a matrix share, and the class and the coefficients of the best type
        let (mut share_without, mut best) = (None, None);
        entry.tried = ranks.end;
        for rank in ranks {
            let estimate = entry.ranking.cost(rank) as f32 * price;
            let samples = size.width() * size.height();
            if rank > 0 && estimate > self.effort.tried_types.limit(rank, lowest, samples) {
                // The others are even worse.
                entry.tried = task.types().len();
                break;
            }
            if rank > 0 && entry.best.cost() * LEAST_SHARE > limit {
                entry.tried = rank;
                break;
            }
            let (columns, rows) = entry.ranking.best(rank);
            let kind = KINDS[columns][rows];
            let result = coder.transform(task, kind, matrices, rank);
            let (visible, share) = match matrices.get(size, kind) {
                Some(matrix) => {
                    (matrix.visible_error(error, coder.forward.results(result)), matrix.weight)
                }
                None => {
                    let share =
                        share_without.get_or_insert_with(|| coder.share_of_dct(task, matrices));
                    (error * *share, *share)
                }
            };
            let class = Class::new(kind);
            let coefficients = coder.forward.results(result);
            let more = average_weight - 1.0;
            let visible = visible + more * share * coefficients[0].powi(2) / SCALE;
            let choice = coder.chooser.choose(
                coefficients,
                (size, class),
                quantizer,
                [weight * share * average_weight, weight * share],
                &self.costs.for_transform(size, plane, class),
                sign_context,
            );
            let visibility = visible / error.max(1.0);
            let first_error = visible * weight;
            let mut zero_bits = self.costs.all_zero(size, zero_context, false);
            if task.has_choice() {
                let costs = self.costs.for_types(size, task.type_context);
                zero_bits += costs.costs[columns][rows] as f32 * price;
            }
            let choice = choice.filter(|choice| choice.bits + zero_bits - choice.gain < empty);
            let coded = match choice {
                Some(Choice { bits, gain, count }) => Coded {
                    kind,
                    count,
                    bits: bits + zero_bits,
                    first_error,
                    error: first_error - gain,
                    // What is left is about the same for all frequencies.
                    visibility: [visibility, matrices.average()],
                },
                None => Coded {
                    kind: TxType::DctDct,
                    count: 0,
                    bits: empty,
                    first_error,
                    error: first_error,
                    visibility: [visibility; 2],
                },
            };
            if coded.cost() < entry.best.cost() {
                entry.best = coded;
                best = Some((class, result));
                coder.chooser.keep();
            }
            if rank < self.effort.measured_types {
                entry.measured = entry.best.cost();
            }
        }
        if let Some((class, result)) = best {
            let levels = self.results.new_levels(number);
            coder.chooser.read(coder.forward.results(result), (size, class), levels);
        }
    }

    /// How much squared errors count in the area of a transform.
    fn transform_weight(&self, plane: usize, place: (usize, usize), size: TxSize) -> f32 {
        let (shift_x, shift_y) = self.frame.shifts(plane);
        let place = (place.0 << shift_y, place.1 << shift_x);
        let size = (size.width4() << shift_x, size.height4() << shift_y);
        self.frame.quality.average_weight(plane, place, size) * self.quality.usual_weights[plane]
    }
}

impl Task {
    /// Whether the type has to be written.
    fn has_choice(&self) -> bool {
        self.plane == 0 && self.type_context.types(self.size).len() > 1
    }

    /// The types to try.
    fn types(&self) -> &[TxType] {
        let types = self.type_context.types(self.size);
        match self.plane {
            0 if self.is_dct => &[TxType::DctDct],
            0 => types,
            _ if types.contains(&self.color_type) => std::slice::from_ref(&self.color_type),
            _ => &[TxType::DctDct],
        }
    }

    /// A number that stands for all of this.
    fn number(&self) -> u64 {
        let types = match self.plane {
            0 => self.type_context.index(),
            _ => TypeContext::COUNT + self.types()[0] as usize,
        };
        let parts = [
            (self.place.0, 16),
            (self.place.1, 16),
            (self.plane, 2),
            (self.size as usize, 5),
            (self.contexts.0, 4),
            (self.contexts.1, 2),
            (types, 5),
            (usize::from(self.segment), 3),
        ];
        parts.iter().fold(0, |number, &(part, bits)| {
            debug_assert!(part < 1 << bits, "{parts:?}");
            number << bits | part as u64
        })
    }
}

impl Coded {
    fn cost(&self) -> f32 {
        self.bits + self.error
    }
}

impl Ranking {
    /// Adds a type, which is given by its kernels for the columns and for the rows.
    fn add(&mut self, cost: i32, columns: usize, rows: usize) {
        let mut new = (cost as u64) << 4 | (rows * 4 + columns) as u64;
        for place in &mut self.0 {
            (*place, new) = (new.min(*place), new.max(*place));
        }
    }

    /// Adds all wanted types: for each kernel for the rows, these are the ones for the columns.
    fn add_all(
        &mut self,
        wanted: [KernelSet; 4],
        estimates: &ForPairs<i32>,
        costs: &ForPairs<i32>,
    ) {
        for (rows, wanted) in wanted.into_iter().enumerate() {
            for columns in (0..4).filter(|columns| wanted >> columns & 1 == 1) {
                self.add(estimates[columns][rows] + costs[columns][rows], columns, rows);
            }
        }
    }

    /// The estimate for the type in a certain place.
    fn cost(&self, place: usize) -> u64 {
        self.0[place] >> 4
    }

    /// The kernels of the type in a certain place, for the columns and for the rows.
    fn best(&self, place: usize) -> (usize, usize) {
        let kernels = self.0[place] as usize;
        (kernels & 3, kernels >> 2 & 3)
    }
}

/// What it probably saves to split a transform, given the estimates for it and for its parts.
fn split_gain([base, whole_factor, change_factor]: SplitRule, whole: f32, parts: f32) -> f32 {
    let [whole, parts] = [whole, parts].map(|estimate| logarithm(estimate + 1.0));
    base + whole_factor * whole + change_factor * (parts - whole)
}

/// The sum of the squares of some values, whose number can be divided by 16. All processors add
/// them up in the same order.
fn add_up_squares(values: &[f32]) -> f32 {
    let mut sums = [0.0; 16];
    for values in values.chunks_exact(16) {
        sums.iter_mut().zip(values).for_each(|(sum, value)| *sum += value * value);
    }
    sums.iter().sum()
}

impl TransformCoder {
    /// Finds the differences between an area and its prediction.
    pub(super) fn subtract(
        &mut self,
        samples: (&[u16], usize),
        predicted: (&[u16], usize),
        size: TxSize,
    ) {
        let size = (size.width(), size.height());
        self.energy = subtract(samples, predicted, size, &mut self.differences[..]);
        self.transformed = Transformed::No;
    }

    /// Estimates what the DCT of the differences in a square costs, in bits. `depth` tells how often
    /// it is split into quarters. Gives the estimates for all parts, row after row.
    fn estimate_squares(&mut self, size: TxSize, depth: usize, quantizer: &Quantizer) -> [f32; 16] {
        let differences = &self.differences[..size.width() * size.height()];
        let factor = quantizer.estimate_factor();
        let mut estimates = [0; 16];
        let mut lost = 0.0;
        match size.width() >> depth {
            64 => {
                // This has only the coefficients for low frequencies. The others count as if they
                // were small.
                self.forward.start(size);
                let coefficients = self.forward.run(TxType::DctDct, differences, 0);
                let kept = add_up_squares(coefficients);
                lost = (SCALE * self.energy - kept).max(0.0) * factor * factor / LN_2;
                estimates[0] = quantizer.estimate(coefficients);
            }
            width @ 4.. => {
                let size = (size.width(), size.height());
                self.forward.estimate_squares(differences, size, width, factor, &mut estimates);
            }
            _ => {}
        }
        estimates.map(|estimate| estimate as f32 / (1 << DIGITS) as f32 + lost)
    }

    /// Transforms the differences with all types that could be good, and finds the best ones with
    /// estimates of their costs.
    fn rank_types(
        &mut self,
        task: &Task,
        quantizer: &Quantizer,
        matrices: &Matrices,
        costs: &LevelCosts,
        ranking: &mut Ranking,
    ) {
        let (size, types) = (task.size, task.types());
        *ranking = Ranking::default();
        if types.len() == 1 || size.longer() == 3 {
            for (number, &kind) in types.iter().enumerate() {
                self.run(task, kind, matrices, number);
            }
            self.transformed = Transformed::Separately;
        }
        if types.len() == 1 {
            // There is no choice.
            let (columns, rows) = types[0].kernels();
            ranking.add(0, columns as usize, rows as usize);
            return;
        }
        let TypeCosts { costs, allowed } = costs.for_types(size, task.type_context);
        if size.longer() == 3 {
            for (number, kind) in types.iter().enumerate() {
                let (columns, rows) = kind.kernels();
                let (columns, rows) = (columns as usize, rows as usize);
                let estimate = quantizer.estimate(self.forward.results(number));
                ranking.add(estimate + costs[columns][rows], columns, rows);
            }
        } else {
            let mut estimates = [[0; 4]; 4];
            let matrix = matrices.for_size(size).map(|matrix| &matrix.all_ways[..]);
            let factor = quantizer.estimate_factor();
            let kernels = allowed.iter().fold(0, |all, set| all | set);
            self.forward.start(size);
            self.forward.start_all(kernels, &self.differences[..size.width() * size.height()]);
            self.forward.finish_all(*allowed, matrix, factor, &mut estimates);
            self.transformed = Transformed::Together;
            ranking.add_all(*allowed, &estimates, costs);
        }
    }

    /// Transforms the differences with a type if this has not been done yet. Returns the number of
    /// the results, for which `number` is still free.
    fn transform(
        &mut self,
        task: &Task,
        kind: TxType,
        matrices: &Matrices,
        number: usize,
    ) -> usize {
        match self.transformed {
            Transformed::No => self.run(task, kind, matrices, number),
            Transformed::Together => self.forward.take(kind, number),
            Transformed::Separately => {
                return task.types().iter().position(|&other| other == kind).unwrap_or(0);
            }
        }
        number
    }

    fn run(&mut self, task: &Task, kind: TxType, matrices: &Matrices, number: usize) {
        let differences = &self.differences[..task.size.width() * task.size.height()];
        self.forward.start(task.size);
        let coefficients = self.forward.run(kind, differences, number);
        if let Some(matrix) = matrices.get(task.size, kind) {
            matrix.scale(coefficients);
        }
    }

    /// How well people see the error if its type has no matrix. Most of what is left has low
    /// frequencies, which people see better than the average. The DCT knows more about this than
    /// types without a matrix.
    fn share_of_dct(&mut self, task: &Task, matrices: &Matrices) -> f32 {
        let matrix = matrices.get(task.size, TxType::DctDct).filter(|_| task.plane == 0);
        let Some(matrix) = matrix else { return matrices.average() };
        let number = self.transform(task, TxType::DctDct, matrices, Effort::MAX_TYPES);
        matrix.visible_error(self.energy, self.forward.results(number)) / self.energy.max(1.0)
    }

    /// Finds levels that change samples by certain differences with steps of one sample. Rounding can
    /// make this impossible, so the result has to be checked. The levels must not be all zero.
    pub(super) fn find_exact_levels(
        &mut self,
        kind: TxType,
        size: TxSize,
        differences: &[i16],
        levels: &mut Vec<i32>,
    ) {
        /// The size of the coefficients for a step of one sample.
        const STEP: f32 = 8.0;
        self.forward.start(size);
        let coefficients = self.forward.run(kind, differences, 0);
        let spots = Places::new(size, Class::new(kind)).spots;
        let level = |spot: &Spot| (coefficients[usize::from(spot.index)] / STEP).round() as i32;
        levels.extend(spots.iter().map(level));
        let last = levels.iter().rposition(|&level| level != 0);
        levels.truncate(last.map_or(0, |last| last + 1));
    }

    /// Adds what the decoder gets from the levels to the prediction.
    pub(super) fn rebuild(
        &mut self,
        kind: TxType,
        size: TxSize,
        (quantizer, matrix): (&Quantizer, Option<&Matrix>),
        levels: &[i32],
        output: &mut [u16],
        stride: usize,
    ) {
        if levels.is_empty() {
            return;
        }
        let spots = Places::new(size, Class::new(kind)).spots;
        let values = &mut self.coefficients.values[..];
        // The bits that are set in the place of any level that is not zero. This does not give the
        // exact number of rows and columns, but never less.
        let mut places = 0;
        for (&level, spot) in levels.iter().zip(spots) {
            let index = usize::from(spot.index);
            // Processors cannot predict which levels are zero, so there is no branch for that.
            places |= index & usize::from(level == 0).wrapping_sub(1);
            values[index] = level;
        }
        let height_log2 = size.height_log2().min(5);
        let (columns, rows) = ((places >> height_log2) + 1, places % (1 << height_log2) + 1);
        let count = (columns << height_log2).next_multiple_of(8);
        let steps = matrix.map(|matrix| &matrix.steps[..]);
        quantizer.inverse(size).run(&mut values[..count], steps);
        let bit_depth = quantizer.bit_depth;
        let transform = Transform { size, kind, lossless: false, columns, rows, bit_depth };
        transform.add(&mut self.coefficients, output, stride);
    }
}
