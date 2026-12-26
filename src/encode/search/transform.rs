//! Encoding a transform: from the prediction to the samples that the decoder will get.

use super::{Around, Search};
use crate::block::{mode, TxSize};
use crate::encode::coefficients::{summary, Order, TypeContext};
use crate::encode::costs::TypeCosts;
use crate::encode::differences::subtract;
use crate::encode::levels::{Choice, LevelChooser};
use crate::encode::matrix::Matrix;
use crate::encode::plan::{PlannedBlock, PlannedTransform};
use crate::encode::quality::BIT_PRICE;
use crate::encode::quantizer::{Quantizer, DIGITS};
use crate::encode::transform::{ForPairs, ForwardTransform, KernelSet, KINDS};
use crate::predict::cfl::{luma_end, LumaChanges};
use crate::predict::intra::{EdgeFilter, IntraPredictor};
use crate::simd::Aligned;
use crate::tile::coefficients::{type_for_mode, Class};
use crate::transform::{Coefficients, Kernel, Transform, TxType};

/// So many types of transforms are tried for the final choice after looking at the estimates.
pub(super) const TRIED_TYPES: usize = 2;

/// Room for the steps of a transform.
pub(super) struct TransformCoder {
    differences: Box<Aligned<[i16; 64 * 64]>>,
    /// The sum of their squares.
    energy: f32,
    forward: ForwardTransform,
    chooser: LevelChooser,
    coefficients: Coefficients,
}

/// A type of transform that is worth trying.
#[derive(Clone, Copy, Default)]
struct RankedType {
    kind: TxType,
    /// Which of the results of the forward transform it has.
    result: usize,
    /// What it costs to write the type.
    bits: f32,
}

/// Finds the types of transforms with the lowest costs.
struct Ranking([u64; TRIED_TYPES]);

/// A transform with its levels, which the chooser remembers.
pub(super) struct Coded {
    pub kind: TxType,
    /// The number of levels.
    pub count: usize,
    /// Which of the results of the forward transform they are for.
    result: usize,
    /// The cost of all bits.
    pub bits: f32,
    /// What the rest of the error costs.
    pub error: f32,
    /// How well people see the error because of its frequencies, without the levels and with them.
    pub visibility: [f32; 2],
}

impl Default for Coded {
    /// This is worse than anything else.
    fn default() -> Self {
        let (kind, error) = (TxType::DctDct, f32::INFINITY);
        Coded { kind, count: 0, result: 0, bits: 0.0, error, visibility: [1.0; 2] }
    }
}

impl Default for TransformCoder {
    fn default() -> Self {
        TransformCoder {
            differences: Box::new(Aligned([0; 64 * 64])),
            energy: 0.0,
            forward: ForwardTransform::default(),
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
            cost += self.encode_transform(block, plane, place, size);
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
        let changes = is_cfl.then(|| self.luma_changes(block, place, size));
        let samples = &mut self.planes[plane];
        let stride = samples.stride();
        let output = samples.tail_mut(place.0 * 4, place.1 * 4);
        predictor.run(mode, || filter, output, stride);
        if let Some(changes) = changes {
            let bit_depth = self.frame.sequence.info.bit_depth;
            changes.add(block.cfl_alpha[plane - 1], output, stride, bit_depth);
        }
    }

    /// The luma samples of a block for an area of the color planes, whose position is in units of
    /// 4 samples of these planes.
    pub(super) fn luma_changes(
        &self,
        block: &PlannedBlock,
        place: (usize, usize),
        size: TxSize,
    ) -> LumaChanges {
        let frame_size = &self.frame.header.size;
        let end = luma_end((block.row, block.column), block.size, block.tx_size, frame_size);
        LumaChanges::new(&self.planes[0], place, size, self.frame.shifts(1), end)
    }

    /// Predicts the area of a transform, and finds the best levels for what is left. Adds them to
    /// the plan, and rebuilds the samples. Returns the cost.
    fn encode_transform(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
    ) -> f32 {
        self.predict(block, plane, place, size);

        let (y, x) = (place.0 * 4, place.1 * 4);
        let stride = self.planes[plane].stride();
        let source = &self.frame.source[plane];
        let predicted = self.planes[plane].tail(y, x);
        self.coder.subtract((source.tail(y, x), source.stride()), (predicted, stride), size);
        let color_type = type_for_mode(block.chroma.mode);
        let coded = self.choose_levels(block, plane, place, size, color_type, TRIED_TYPES);
        self.add_levels(plane, place, size, &coded);

        let levels = &self.plan.levels[self.plan.levels.len() - coded.count..];
        let output = self.planes[plane].tail_mut(y, x);
        let quantizer = &self.quality.quantizers()[plane];
        let matrix = self.quality.matrices(plane).get(size, coded.kind);
        self.coder.rebuild(coded.kind, size, (quantizer, matrix), levels, output, stride);
        let area = (size.width4(), size.height4());
        self.known.mark(plane, place, area);
        self.error_cost(plane, place, area) * coded.visibility[1] + coded.bits
    }

    /// Adds the levels of a transform to the plan. They are the last ones that were chosen.
    pub(super) fn add_levels(
        &mut self,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        coded: &Coded,
    ) {
        let &Coded { kind, count, result, .. } = coded;
        let start = self.plan.levels.len();
        if count > 0 {
            let coefficients = self.coder.forward.results(result);
            let output = &mut self.plan.levels;
            self.coder.chooser.read(count, Order::new(size, kind), coefficients, output);
        }
        self.plan.transforms.push(PlannedTransform { kind, count: count as u16 });
        let end = self.frame.plane_end4(plane);
        let summary = summary(&self.plan.levels[start..]);
        self.edges.set_coefficients(plane, place, size, end, summary);
    }

    /// Finds out what a transform costs for an area that is predicted in a certain way. The
    /// prediction is in `self.prediction`. This changes nothing else.
    pub(super) fn measure_transform(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
    ) -> f32 {
        let source = &self.frame.source[plane];
        let source = (source.tail(place.0 * 4, place.1 * 4), source.stride());
        self.coder.subtract(source, (&self.prediction[..], size.width()), size);
        let color_type = type_for_mode(block.chroma.mode);
        let coded = self.choose_levels(block, plane, place, size, color_type, 1);
        coded.error + coded.bits
    }

    /// Finds the best type and levels for the differences of a transform. The color planes have a
    /// certain type if the size allows it.
    pub(super) fn choose_levels(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        color_type: TxType,
        tried_types: usize,
    ) -> Coded {
        let (zero_context, sign_context) =
            self.edges.coefficient_contexts(block, plane, place, size);
        let context = TypeContext::new(block);
        let types = context.types(size);
        let only = [color_type];
        let types = match plane {
            0 => types,
            _ if types.contains(&only[0]) => &only,
            _ => &[TxType::DctDct],
        };
        let ranking = self.rank_types(plane, size, types, context, tried_types);
        let weight = self.transform_weight(plane, place, size);
        let coder = &mut self.coder;
        let quantizer = &self.quality.quantizers()[plane];
        let matrices = self.quality.matrices(plane);
        let empty = self.costs.for_transform(size, plane, 0).all_zero(zero_context, true);
        let error = coder.energy;
        let mut best = Coded::default();
        for RankedType { kind, result, bits: type_bits } in
            ranking.into_iter().take(tried_types.min(types.len()))
        {
            let coefficients = coder.forward.results(result);
            let order = Order::new(size, kind);
            let class = usize::from(order.class != Class::Both);
            let costs = self.costs.for_transform(size, plane, class);
            let average = matrices.average(size);
            let (visible, share) = match matrices.get(size, kind) {
                Some(matrix) => (matrix.visible_error(error, coefficients), 1.0),
                None => (error * average, average),
            };
            let choice = coder.chooser.choose(
                coefficients,
                order,
                quantizer,
                weight * share,
                &costs,
                sign_context,
            );
            let visibility = visible / error.max(1.0);
            let zero_bits = costs.all_zero(zero_context, false) + type_bits;
            let choice = choice.filter(|choice| choice.bits + zero_bits - choice.gain < empty);
            let coded = match choice {
                Some(Choice { bits, gain, count }) => Coded {
                    kind,
                    count,
                    result,
                    bits: bits + zero_bits,
                    error: visible * weight - gain,
                    // What is left is about the same for all frequencies.
                    visibility: [visibility, average],
                },
                None => Coded {
                    kind: TxType::DctDct,
                    count: 0,
                    result,
                    bits: empty,
                    error: visible * weight,
                    visibility: [visibility; 2],
                },
            };
            if coded.bits + coded.error < best.bits + best.error {
                best = coded;
                coder.chooser.keep();
            }
        }
        best
    }

    /// How much squared errors count in the area of a transform.
    fn transform_weight(&self, plane: usize, place: (usize, usize), size: TxSize) -> f32 {
        let (shift_x, shift_y) = self.frame.shifts(plane);
        let place = (place.0 << shift_y, place.1 << shift_x);
        let size = (size.width4() << shift_x, size.height4() << shift_y);
        self.frame.quality.average_weight(place, size) * self.quality.usual_weights[plane]
    }

    /// Transforms the differences with all types that could be good, and finds the best ones with
    /// estimates of their costs. `count` is the number of types whose results are needed.
    fn rank_types(
        &mut self,
        plane: usize,
        size: TxSize,
        types: &[TxType],
        context: TypeContext,
        count: usize,
    ) -> [RankedType; TRIED_TYPES] {
        let coder = &mut self.coder;
        let quantizer = &self.quality.quantizers()[plane];
        let matrices = self.quality.matrices(plane);
        let differences = &coder.differences[..size.width() * size.height()];
        coder.forward.start(size);
        let mut run = |kind: TxType, result: usize| {
            let coefficients = coder.forward.run(kind, differences, result);
            if let Some(matrix) = matrices.get(size, kind) {
                matrix.scale(coefficients);
            }
        };
        let mut best = [RankedType::default(); TRIED_TYPES];
        if plane > 0 || types.len() == 1 {
            // There is no choice.
            run(types[0], 0);
            best[0].kind = types[0];
            return best;
        }

        let TypeCosts { costs, allowed } = self.costs.for_types(size, context);
        let mut ranking = Ranking([u64::MAX; TRIED_TYPES]);
        let is_large = size.longer() == 3;
        if is_large {
            for (result, &kind) in types.iter().enumerate() {
                run(kind, result);
            }
            for (result, kind) in types.iter().enumerate() {
                let (columns, rows) = kind.kernels();
                let (columns, rows) = (columns as usize, rows as usize);
                let estimate = quantizer.estimate(coder.forward.results(result));
                ranking.add(estimate + costs[columns][rows], columns, rows);
            }
        } else {
            let mut estimates = [[0; 4]; 4];
            let matrix = matrices.for_size(size).map(|matrix| &matrix.all_ways[..]);
            let factor = quantizer.estimate_factor();
            coder.forward.start_all(allowed.iter().fold(0, |all, set| all | set), differences);
            let mut wanted = *allowed;
            if types.len() >= 12 {
                // First the best way to transform the columns, and then the one for the rows
                wanted = [allowed[0], 0, 0, 0];
                coder.forward.finish_all(wanted, matrix, factor, &mut estimates);
                ranking.add_all(wanted, &estimates, costs);
                let columns = 1 << ranking.best(0).0;
                let identity = 1 << Kernel::Identity as u8;
                wanted = [0, columns, columns, columns | identity];
                for (wanted, allowed) in wanted.iter_mut().zip(allowed) {
                    *wanted &= allowed;
                }
            }
            coder.forward.finish_all(wanted, matrix, factor, &mut estimates);
            ranking.add_all(wanted, &estimates, costs);
        }
        for (place, best) in best.iter_mut().enumerate().take(count) {
            let (columns, rows) = ranking.best(place);
            best.kind = KINDS[columns][rows];
            best.bits = costs[columns][rows] as f32 * (BIT_PRICE / (1 << DIGITS) as f32);
            if is_large {
                best.result = types.iter().position(|&kind| kind == best.kind).unwrap_or(0);
            } else {
                best.result = place;
                coder.forward.take(best.kind, place);
            }
        }
        best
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

    /// The kernels of the type in a certain place, for the columns and for the rows.
    fn best(&self, place: usize) -> (usize, usize) {
        let kernels = self.0[place] as usize;
        (kernels & 3, kernels >> 2 & 3)
    }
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
        let order = Order::new(size, kind);
        let bit_depth = quantizer.bit_depth;
        let quantizer = quantizer.inverse(size);
        let (mut columns, mut rows) = (0, 0);
        for (i, &level) in levels.iter().enumerate() {
            if level != 0 {
                let index = order.index_of(i);
                let (x, y) = order.position(index);
                (columns, rows) = (columns.max(x + 1), rows.max(y + 1));
                let factor = matrix.map_or(32, |matrix| matrix.factor(index));
                self.coefficients.values[index] = quantizer.run(level, i == 0, factor);
            }
        }
        let transform = Transform { size, kind, lossless: false, columns, rows, bit_depth };
        transform.add(&mut self.coefficients, output, stride);
    }
}
