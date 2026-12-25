//! Encoding a transform: from the prediction to the samples that the decoder will get.

use super::{Around, Search};
use crate::block::{mode, TxSize};
use crate::encode::coefficients::{summary, write_tx_type, Order, TypeContext};
use crate::encode::costs::BitCounter;
use crate::encode::plan::{PlannedBlock, PlannedTransform};
use crate::encode::quantizer::{LevelChooser, Quantizer};
use crate::encode::transform::ForwardTransform;
use crate::predict::cfl::{luma_end, LumaChanges};
use crate::predict::intra::{EdgeFilter, IntraPredictor};
use crate::tile::coefficients::{type_for_mode, Class};
use crate::transform::{Coefficients, Kernel, Transform, TxType};

/// So many types of transforms are tried for the final choice after looking at the estimates.
pub(super) const TRIED_TYPES: usize = 2;

/// Room for the steps of a transform.
pub(super) struct TransformCoder {
    differences: Box<[i16; 64 * 64]>,
    forward: ForwardTransform,
    chooser: LevelChooser,
    /// For each type of transform: an estimate of its cost, the cost of the type itself, and its
    /// index.
    ranking: Vec<(f32, f32, usize)>,
    /// The best levels so far.
    levels: Vec<i32>,
    coefficients: Coefficients,
}

/// A transform with its levels, which are in `TransformCoder::levels`.
pub(super) struct Coded {
    pub kind: TxType,
    /// The cost of all bits.
    pub bits: f32,
    /// By how much the levels make the squared error smaller.
    pub gain: f32,
}

impl Default for TransformCoder {
    fn default() -> Self {
        TransformCoder {
            differences: Box::new([0; 64 * 64]),
            forward: ForwardTransform::default(),
            chooser: LevelChooser::default(),
            ranking: Vec::new(),
            levels: Vec::new(),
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
        let mode = if plane > 0 { block.chroma } else { block.luma };
        let (mut predictor, filter) = self.predictor(block, plane, place, size);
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

        let (width, height) = (size.width(), size.height());
        let (y, x) = (place.0 * 4, place.1 * 4);
        let stride = self.planes[plane].stride();
        let source = &self.frame.source[plane];
        let predicted = self.planes[plane].tail(y, x);
        self.coder.subtract((source.tail(y, x), source.stride()), (predicted, stride), size);
        let color_type = type_for_mode(block.chroma.mode);
        let coded = self.choose_levels(block, plane, place, size, color_type, TRIED_TYPES);
        let count = self.add_levels(plane, place, size, coded.kind);

        let levels = &self.plan.levels[self.plan.levels.len() - count..];
        let output = self.planes[plane].tail_mut(y, x);
        let quantizer = &self.quality.quantizers[plane];
        self.coder.rebuild(coded.kind, size, quantizer, levels, output, stride);
        let mut error = 0;
        for i in 0..height {
            let source = source.row(y + i, x..x + width);
            error += squared_error(source, &output[i * stride..][..width]);
        }
        self.known.mark(plane, place, (size.width4(), size.height4()));
        (error as f32 + coded.bits) * self.quality.weights[plane.min(1)]
    }

    /// Adds the levels that were chosen last to the plan. Returns how many there are.
    pub(super) fn add_levels(
        &mut self,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        kind: TxType,
    ) -> usize {
        let levels = &self.coder.levels;
        let count = levels.len();
        self.plan.transforms.push(PlannedTransform { kind, count: count as u16 });
        self.plan.levels.extend_from_slice(levels);
        let end = self.frame.plane_end4(plane);
        self.edges.set_coefficients(plane, place, size, end, summary(levels));
        count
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
        let differences = &self.coder.differences[..size.width() * size.height()];
        let energy: i64 = differences.iter().map(|&v| i64::from(i32::from(v) * i32::from(v))).sum();
        let color_type = type_for_mode(block.chroma.mode);
        let coded = self.choose_levels(block, plane, place, size, color_type, 1);
        energy as f32 - coded.gain + coded.bits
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
        let coder = &mut self.coder;
        let quantizer = &self.quality.quantizers[plane];
        coder.levels.clear();
        let empty = self.costs.for_transform(size, plane, 0).all_zero[zero_context][1];
        let mut best = Coded { kind: TxType::DctDct, bits: empty, gain: 0.0 };
        let differences = &coder.differences[..size.width() * size.height()];
        coder.forward.start(size);
        // Looks closer only at the types that seem to be the best ones.
        let has_choice = plane == 0 && types.len() > 1;
        coder.ranking.clear();
        let mut rank = |i: usize| {
            let coefficients = coder.forward.run(types[i], differences, i);
            let (mut estimate, mut type_bits) = (0.0, 0.0);
            if has_choice {
                let mut counter = BitCounter::default();
                write_tx_type(&mut counter, &mut self.cdfs, size, types[i], context);
                type_bits = counter.bits() * self.quality.bit_price;
                estimate = quantizer.estimate(coefficients) * self.quality.bit_price + type_bits;
            }
            coder.ranking.push((estimate, type_bits, i));
            estimate
        };
        let kernels = |i: usize| types[i].kernels();
        if types.len() < 12 {
            (0..types.len()).for_each(|i| {
                rank(i);
            });
        } else {
            // First the best way to transform the columns, and then the one for the rows
            let mut best = (f32::INFINITY, 0);
            for i in (0..types.len()).filter(|&i| kernels(i).1 == Kernel::Dct) {
                let estimate = rank(i);
                if estimate < best.0 {
                    best = (estimate, i);
                }
            }
            let columns = kernels(best.1).0;
            let is_open = |&i: &usize| {
                kernels(i).0 == columns && kernels(i).1 != Kernel::Dct
                    || types[i] == TxType::Identity
            };
            for i in (0..types.len()).filter(is_open) {
                rank(i);
            }
        }
        coder.ranking.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, type_bits, i) in coder.ranking.iter().take(tried_types) {
            let kind = types[i];
            let coefficients = coder.forward.results(i);
            let order = Order::new(size, kind);
            let class = usize::from(order.class != Class::Both);
            let costs = self.costs.for_transform(size, plane, class);
            let choice = coder.chooser.choose(coefficients, order, quantizer, &costs, sign_context);
            let Some(choice) = choice else { continue };
            let bits = choice.bits + costs.all_zero[zero_context][0] + type_bits;
            if bits - choice.gain < best.bits - best.gain {
                best = Coded { kind, bits, gain: choice.gain };
                coder.levels.clear();
                coder.levels.extend_from_slice(coder.chooser.levels(choice));
            }
        }
        best
    }
}

impl TransformCoder {
    /// Finds the differences between an area and its prediction.
    pub(super) fn subtract(
        &mut self,
        (samples, stride): (&[u16], usize),
        (predicted, predicted_stride): (&[u16], usize),
        size: TxSize,
    ) {
        let width = size.width();
        let rows = samples.chunks(stride).zip(predicted.chunks(predicted_stride));
        let differences = &mut self.differences[..width * size.height()];
        for (output, (samples, predicted)) in differences.chunks_exact_mut(width).zip(rows) {
            for (difference, (&a, &b)) in output.iter_mut().zip(samples.iter().zip(predicted)) {
                *difference = a as i16 - b as i16;
            }
        }
    }

    /// Adds what the decoder gets from the levels to the prediction.
    pub(super) fn rebuild(
        &mut self,
        kind: TxType,
        size: TxSize,
        quantizer: &Quantizer,
        levels: &[i32],
        output: &mut [u16],
        stride: usize,
    ) {
        if levels.is_empty() {
            return;
        }
        let order = Order::new(size, kind);
        let (mut columns, mut rows) = (0, 0);
        for (i, &level) in levels.iter().enumerate() {
            if level != 0 {
                let place = order.place(i);
                (columns, rows) = (columns.max(place.x + 1), rows.max(place.y + 1));
                self.coefficients.values[order.index(place)] =
                    quantizer.dequantize(level, i == 0, size);
            }
        }
        let bit_depth = quantizer.bit_depth;
        let transform = Transform { size, kind, lossless: false, columns, rows, bit_depth };
        transform.add(&mut self.coefficients, output, stride);
    }
}

/// The sum of the squared differences between two rows of samples.
pub(in crate::encode) fn squared_error(a: &[u16], b: &[u16]) -> u64 {
    let sum = |a: &[u16], b: &[u16]| {
        let square = |(&a, &b): (&u16, &u16)| {
            let difference = i32::from(a as i16 - b as i16);
            (difference * difference) as u32
        };
        // Up to 64 squares of 12-bit numbers fit.
        u64::from(a.iter().zip(b).map(square).sum::<u32>())
    };
    a.chunks(64).zip(b.chunks(64)).map(|(a, b)| sum(a, b)).sum()
}
