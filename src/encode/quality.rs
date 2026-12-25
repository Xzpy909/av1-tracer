//! How well the parts of a frame should look, and what bits may cost for that.

use super::quantizer::Quantizer;
use crate::grid::Grid;
use crate::header::{
    BlockDeltas, ChromaLayout, FrameHeader, Quantization, SequenceHeader, StreamInfo,
};
use crate::tables::quantizer::AC;

/// By how much the squared error has to go down for each bit, if the steps between two levels have
/// the size 1.
const BIT_PRICE: f32 = 0.086;
/// The same for each unit of `estimate`.
const ESTIMATE_PRICE: f32 = 0.4;

/// The base 2 logarithm of the smallest difference between the quantizers of two superblocks.
const QUANTIZER_SHIFT: u8 = 2;

/// How well a frame or a superblock should look.
pub(super) struct Quality {
    /// One for each plane.
    pub quantizers: Vec<Quantizer>,
    /// By how much the squared error of luma samples has to go down for each bit.
    pub bit_price: f32,
    /// The same for each unit of `estimate`, which is about how much a prediction is off. For
    /// luma and color.
    pub estimate_prices: [f32; 2],
    /// How much a squared error counts, for luma and color.
    pub weights: [f32; 2],
}

impl Quality {
    /// The quality of a frame whose superblocks are all the same.
    pub fn of_frame(sequence: &SequenceHeader, header: &FrameHeader) -> Self {
        Self::of_superblock(sequence, header, header.quantization.base_index)
    }

    /// The quality of a superblock with its own quantizer.
    pub fn of_superblock(sequence: &SequenceHeader, header: &FrameHeader, quantizer: u8) -> Self {
        let (planes, bit_depth) = (sequence.planes(), sequence.info.bit_depth);
        let quantization = Quantization { base_index: quantizer, ..header.quantization };
        let quantizers: Vec<Quantizer> =
            (0..planes).map(|plane| Quantizer::new(&quantization, plane, bit_depth)).collect();
        let steps = [0, planes - 1].map(|plane| quantizers[plane].step());
        Quality {
            quantizers,
            bit_price: BIT_PRICE * steps[0].powi(2),
            estimate_prices: steps.map(|step| ESTIMATE_PRICE * steps[0].powi(2) / step),
            // A bit has to bring as much for the color planes, whose steps can be smaller.
            weights: [1.0, (steps[0] / steps[1]).powi(2)],
        }
    }

    /// What a bit costs for luma and color, compared with the squared error of the same plane.
    pub fn bit_prices(&self) -> [f32; 2] {
        self.weights.map(|weight| self.bit_price / weight)
    }
}

/// The quantizers for the luma planes of a frame.
pub(super) struct ChosenQuantizers {
    /// The one in the header.
    pub base: u8,
    /// One for each superblock, if they are not all the same.
    pub superblocks: Option<Grid<u8>>,
}

impl ChosenQuantizers {
    /// Finds the best ones for the size of the steps in each superblock, in samples with 8 bits.
    pub fn new(steps: &Grid<f32>, bit_depth: u8) -> Self {
        let logarithms: f32 = steps.data().iter().map(|step| step.ln()).sum();
        let average = (logarithms / steps.data().len() as f32).exp();
        let base = nearest_quantizer(average, bit_depth);
        let choose = |&step: &f32| {
            let change = i32::from(nearest_quantizer(step, bit_depth)) - i32::from(base);
            let rounded = (change + (1 << QUANTIZER_SHIFT >> 1)) >> QUANTIZER_SHIFT;
            let index = i32::from(base) + (rounded << QUANTIZER_SHIFT);
            match index {
                ..=0 => (index + (1 << QUANTIZER_SHIFT)) as u8,
                1..=255 => index as u8,
                _ => (index - (1 << QUANTIZER_SHIFT)) as u8,
            }
        };
        let indices: Vec<u8> = steps.data().iter().map(choose).collect();
        let is_same = indices.iter().all(|&index| index == base);
        let superblocks = Grid::from_data(steps.rows(), steps.columns(), indices);
        ChosenQuantizers { base, superblocks: (!is_same).then_some(superblocks) }
    }

    /// What the header says about quantizers that change.
    pub fn deltas(&self) -> BlockDeltas {
        BlockDeltas {
            quantizer: self.superblocks.is_some(),
            quantizer_shift: QUANTIZER_SHIFT,
            ..BlockDeltas::default()
        }
    }
}

/// The size of the steps for a quantizer, in samples with 8 bits.
pub(super) fn step_size(quantizer: u8, bit_depth: u8) -> f32 {
    f32::from(AC[usize::from(bit_depth - 8) / 2][usize::from(quantizer)]) / unit(bit_depth)
}

/// Finds the quantizer whose steps are the closest to a size, in samples with 8 bits.
fn nearest_quantizer(step: f32, bit_depth: u8) -> u8 {
    let wanted = step * unit(bit_depth);
    let steps = &AC[usize::from(bit_depth - 8) / 2];
    let distance = |index: &u8| (f32::from(steps[usize::from(*index)]) - wanted).abs();
    let nearest = (1..=255).min_by(|a, b| distance(a).total_cmp(&distance(b)));
    nearest.expect("there are 255 of them")
}

/// So much in the tables stands for one sample with 8 bits.
fn unit(bit_depth: u8) -> f32 {
    f32::from(8u16 << (bit_depth - 8))
}

/// Chooses the steps for color, which are smaller if there are fewer samples than for luma, because
/// each of them is seen in a larger area.
pub(super) fn quantization(sequence: &SequenceHeader, base_index: u8) -> Quantization {
    let StreamInfo { layout, color, bit_depth, .. } = sequence.info;
    // The square of the steps compared with those of luma
    let ratio = match layout {
        ChromaLayout::Yuv420 => 0.6f32,
        ChromaLayout::Yuv422 => 0.83,
        // In RGB, all planes matter.
        _ if color.matrix == 0 => 1.0,
        _ => 1.15,
    };
    let wanted = step_size(base_index, bit_depth) * ratio.sqrt();
    let delta = i16::from(nearest_quantizer(wanted, bit_depth)) - i16::from(base_index);
    let delta = delta.clamp(-64, 63) as i8;
    let deltas = [0, delta, delta];
    Quantization { base_index, dc_delta: deltas, ac_delta: deltas, matrix_levels: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizers_of_superblocks() {
        for bit_depth in [8, 10, 12] {
            let steps = [0.1, 1.0, 9.0, 10.0, 11.0, 300.0];
            let steps = Grid::from_data(0..2, 0..3, steps.to_vec());
            let chosen = ChosenQuantizers::new(&steps, bit_depth);
            let superblocks = chosen.superblocks.expect("they are different");
            for (&step, &index) in steps.data().iter().zip(superblocks.data()) {
                assert_eq!((i32::from(index) - i32::from(chosen.base)) % 4, 0);
                let nearest = nearest_quantizer(step, bit_depth);
                assert!(index > 0 && index.abs_diff(nearest) <= 3, "{index} for a step of {step}");
            }
            assert!(ChosenQuantizers::new(&Grid::new(0..2, 0..3, 7.0), bit_depth)
                .superblocks
                .is_none());
        }
    }

    #[test]
    fn step_sizes() {
        for bit_depth in [8, 10, 12] {
            for quantizer in [1, 20, 150, 255] {
                assert_eq!(
                    nearest_quantizer(step_size(quantizer, bit_depth), bit_depth),
                    quantizer
                );
            }
        }
        // The same quantizer means about the same for all bit depths.
        assert!((step_size(100, 8) / step_size(100, 12) - 1.0).abs() < 0.3);
    }
}
