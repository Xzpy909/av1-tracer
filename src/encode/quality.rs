//! How well the parts of a frame should look, and what bits may cost for that.

use super::matrix::Matrices;
use super::quantizer::Quantizer;
use crate::grid::Grid;
use crate::header::{
    ChromaLayout, FrameHeader, Quantization, Segmentation, SequenceHeader, StreamInfo, MAX_SEGMENTS,
};
use crate::tables::quantizer::AC;

/// By how much the squared error has to go down for each bit, if the steps between two levels have
/// the size 1.
pub(super) const BIT_PRICE: f32 = 0.086;
/// The same for each unit of `estimate`.
const ESTIMATE_PRICE: f32 = 0.4;

/// So many luma samples on each side of a square have the same weight.
pub(super) const WEIGHT_SIZE: usize = 8;

/// How well the parts of a frame should look.
pub(super) struct FrameQuality {
    /// The quantizer in the header.
    pub base: u8,
    /// How much the squared error counts in each 8x8 luma samples. A weight of 1 goes with the
    /// steps of the quantizer in the header.
    pub weights: Grid<f32>,
}

impl FrameQuality {
    /// Chooses the quantizer. In a part with the weight 1, the steps would have a certain size in
    /// samples with 8 bits.
    pub fn new(step: f32, mut weights: Grid<f32>, bit_depth: u8) -> Self {
        let base = nearest_quantizer(step / geometric_average(&weights).sqrt(), bit_depth);
        let factor = (step_size(base, bit_depth) / step).powi(2);
        weights.data_mut().iter_mut().for_each(|weight| *weight *= factor);
        FrameQuality { base, weights }
    }

    /// How much errors in some luma samples count on average. The position and the size are in
    /// units of 4 samples.
    pub fn average_weight(
        &self,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) -> f32 {
        let end = (self.weights.rows().end, self.weights.columns().end);
        let rows = row / 2..(row + height).div_ceil(2).min(end.0);
        let columns = column / 2..(column + width).div_ceil(2).min(end.1);
        let count = rows.len() * columns.len();
        let weights = rows.flat_map(|row| self.weights.row(row, columns.clone()));
        weights.sum::<f32>() / count as f32
    }

    /// The squared error of a part of a line, where each difference counts as much as its weight
    /// says. The part starts at the position of a weight, or it is shorter than what has the same
    /// weight. `shifts` says how much smaller the plane is than luma. What is outside of the frame
    /// does not count.
    pub fn line_error(
        &self,
        (shift_x, shift_y): (usize, usize),
        (row, column): (usize, usize),
        source: &[u16],
        samples: &[u16],
    ) -> f32 {
        let (rows, columns) = (self.weights.rows(), self.weights.columns());
        let (row, column) = ((row << shift_y) / WEIGHT_SIZE, (column << shift_x) / WEIGHT_SIZE);
        if row >= rows.end || column >= columns.end {
            return 0.0;
        }
        let weights = self.weights.row(row, column..columns.end);
        match shift_x {
            0 => weighted_error::<WEIGHT_SIZE>(source, samples, weights),
            _ => weighted_error::<{ WEIGHT_SIZE / 2 }>(source, samples, weights),
        }
    }
}

/// The squared error of samples, where there is a weight for every `N` of them.
fn weighted_error<const N: usize>(a: &[u16], b: &[u16], weights: &[f32]) -> f32 {
    let parts = a.chunks(N).zip(b.chunks(N)).zip(weights);
    let errors = parts.map(|((a, b), weight)| {
        let error = match (a.first_chunk::<N>(), b.first_chunk::<N>()) {
            // This is faster, because the compiler knows the length.
            (Some(a), Some(b)) => squared_error(a, b),
            _ => squared_error(a, b),
        };
        error as f32 * weight
    });
    errors.sum()
}

pub(super) fn geometric_average(values: &Grid<f32>) -> f32 {
    let logarithms: f32 = values.data().iter().map(|value| value.ln()).sum();
    (logarithms / values.data().len() as f32).exp()
}

/// The sum of the squared differences between at most 256 samples.
#[inline(always)]
pub(super) fn squared_error(a: &[u16], b: &[u16]) -> u32 {
    let square = |(&a, &b): (&u16, &u16)| {
        let difference = i32::from(a as i16 - b as i16);
        (difference * difference) as u32
    };
    a.iter().zip(b).map(square).sum()
}

/// The quantizers of a frame, and how much errors count in the current block.
pub(super) struct Quality {
    /// One for each plane, for each segment.
    quantizers: Vec<Vec<Quantizer>>,
    /// The segment of a block is the number of these that are above its weight.
    limits: Vec<f32>,
    pub segment: u8,
    /// The matrices for luma and color.
    matrices: [Matrices; 2],
    /// How much a squared error counts in each plane, if the weight is 1.
    pub usual_weights: [f32; 3],
    /// The same for the current block. The price of a bit is always `BIT_PRICE`.
    pub weights: [f32; 3],
    /// How much each unit of `estimate` counts, which is about how much a prediction is off.
    pub estimate_prices: [f32; 3],
}

impl Quality {
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader) -> Self {
        let (segmentation, quantization) = (&header.segmentation, header.quantization);
        let quantizers = (0..=segmentation.last_active_segment).map(|segment| {
            let base_index = segmentation.quantizer_index(segment, quantization.base_index);
            quantizers(sequence, &Quantization { base_index, ..quantization })
        });
        let quantizers: Vec<_> = quantizers.collect();
        let usual_weights = usual_weights(sequence, header);
        // The weight between two segments, whose steps are both as far away from the best ones
        let step = |segment: usize| quantizers[segment][0].step();
        let limit = |i: usize| 1.0 / (step(i) * step(i + 1) * usual_weights[0]);
        let limits = (0..quantizers.len() - 1).map(limit).collect();
        let mut quality = Quality {
            quantizers,
            limits,
            segment: 0,
            matrices: [0, 1].map(|plane| {
                Matrices::new(quantization.matrix_levels.map_or(15, |levels| levels[plane]), plane)
            }),
            usual_weights,
            weights: [0.0; 3],
            estimate_prices: [0.0; 3],
        };
        quality.start_block(1.0);
        quality
    }

    /// Finds the segment for a block with a certain weight.
    pub fn start_block(&mut self, weight: f32) {
        self.segment = self.limits.iter().filter(|&&limit| weight < limit).count() as u8;
        self.weights = self.usual_weights.map(|usual| usual * weight);
        self.estimate_prices = self.weights.map(|weight| ESTIMATE_PRICE * weight.sqrt());
    }

    pub fn matrices(&self, plane: usize) -> &Matrices {
        &self.matrices[plane.min(1)]
    }

    /// The quantizers of the current block, one for each plane.
    pub fn quantizers(&self) -> &[Quantizer] {
        &self.quantizers[usize::from(self.segment)]
    }
}

fn quantizers(sequence: &SequenceHeader, quantization: &Quantization) -> Vec<Quantizer> {
    let bit_depth = sequence.info.bit_depth;
    (0..sequence.planes()).map(|plane| Quantizer::new(quantization, plane, bit_depth)).collect()
}

/// How much a squared error counts for luma and color. A bit has to bring as much for the color
/// planes, whose steps can be smaller.
pub(super) fn usual_weights(sequence: &SequenceHeader, header: &FrameHeader) -> [f32; 3] {
    let quantizers = quantizers(sequence, &header.quantization);
    [0, 1, 2].map(|plane| quantizers[plane.min(quantizers.len() - 1)].step().powi(-2))
}

/// Segments with smaller and larger steps than those of a certain quantizer. `base` is the one in the
/// header of the frame.
pub(super) fn segmentation(quantizer: u8, base: u8, bit_depth: u8) -> Segmentation {
    /// How much larger the steps of each segment are than those of the one before.
    const RATIO: f32 = 1.4;
    /// The segment with the same quantizer as the header.
    const USUAL: i32 = 3;
    let step = step_size(quantizer, bit_depth);
    let changes: [i16; MAX_SEGMENTS] = std::array::from_fn(|segment| {
        let wanted = step * RATIO.powi(segment as i32 - USUAL);
        let change = i16::from(nearest_quantizer(wanted, bit_depth)) - i16::from(quantizer);
        // An index of 0 could mean that nothing is lost.
        change.max(1 - i16::from(base))
    });
    Segmentation::with_quantizers(&changes)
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

/// Chooses the quantizer matrices of an image. They would do harm in frames that others are
/// predicted from. `has_repeats` tells whether parts of the image come again in other places.
pub(super) fn matrix_levels(info: &StreamInfo, has_repeats: bool) -> [u8; 3] {
    let has_fine_color = info.layout == ChromaLayout::Yuv444 && info.color.matrix != 0;
    let color = match has_fine_color {
        // These are most often letters and symbols, and their color has hard edges.
        _ if has_repeats => 15,
        // People see less detail in color. Without some of the samples, most of that is lost
        // anyway, and in RGB, all planes matter.
        true => 6,
        false => 10,
    };
    [10, color, color]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{key_frame_header, sequence_header};
    use crate::header::{ColorInfo, FrameSize};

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
    /// A frame with 37x21 samples, where some parts matter more.
    fn frame_quality(bit_depth: u8) -> FrameQuality {
        let weights = [4.0, 1.0, 1.0, 1.0, 0.25].repeat(3);
        FrameQuality::new(10.0, Grid::from_data(0..3, 0..5, weights), bit_depth)
    }

    #[test]
    fn weights_go_with_the_quantizer() {
        for bit_depth in [8, 10, 12] {
            let quality = frame_quality(bit_depth);
            let step = step_size(quality.base, bit_depth);
            assert!((step - 10.0).abs() < 0.5, "{step}");
            assert!((quality.weights[(2, 1)] * 100.0 - step * step).abs() < 0.01);
            assert!(
                (quality.average_weight((0, 2), (2, 2)) - quality.weights[(0, 1)]).abs() < 1e-6
            );
            let average = quality.average_weight((0, 0), (16, 16));
            assert!((average - quality.weights[(0, 1)] * 1.45).abs() < 1e-3);

            // Parts that matter more often have smaller steps.
            let more = quality.weights.data().iter().map(|weight| weight * 4.0).collect();
            let more = FrameQuality::new(10.0, Grid::from_data(0..3, 0..5, more), bit_depth);
            assert!((step_size(more.base, bit_depth) - 5.0).abs() < 0.5);
        }
    }

    #[test]
    fn errors_are_weighted() {
        let quality = frame_quality(8);
        let source: Vec<u16> = (0..48).map(|i| i * i % 100).collect();
        let samples: Vec<u16> = (0..48).map(|i| i * 7 % 90).collect();
        for shifts in [(0, 0), (1, 0), (1, 1)] {
            for (column, count) in [(0, 40), (0, 4), (4, 4), (8, 16), (0, 48), (0, 37), (40, 8)] {
                let error = quality.line_error(shifts, (9, column), &source[..count], &samples);
                let wanted = (0..count).map(|i| {
                    let place = ((9 << shifts.1) / 8, ((column + i) << shifts.0) / 8);
                    let weight = if place.1 < 5 { quality.weights[place] } else { 0.0 };
                    f32::from(source[i].abs_diff(samples[i])).powi(2) * weight
                });
                let wanted: f32 = wanted.sum();
                assert!((error - wanted).abs() <= wanted * 1e-5, "{error} instead of {wanted}");
            }
        }
        assert_eq!(quality.line_error((0, 0), (24, 0), &source, &samples), 0.0);
    }

    #[test]
    fn segments_go_with_weights() {
        let size = FrameSize::new(64, 64);
        let sequence = sequence_header(&size, 10, ChromaLayout::Yuv420, ColorInfo::default());
        let mut header = key_frame_header(&sequence, size, 120);
        header.segmentation = segmentation(120, 120, 10);
        let mut quality = Quality::new(&sequence, &header);
        let step = quality.quantizers()[0].step();
        assert_eq!(quality.segment, 3);
        for (weight, segment) in [(100.0, 0), (1.9, 2), (0.51, 4), (0.26, 5), (0.01, 7)] {
            quality.start_block(weight);
            assert_eq!(quality.segment, segment);
            if (1..7).contains(&segment) {
                let ratio = quality.quantizers()[0].step() / step * weight.sqrt();
                assert!((0.84..1.2).contains(&ratio), "{ratio}");
            }
        }
        // Errors count more if the steps are smaller.
        quality.start_block(1.0);
        let weights = quality.weights;
        assert!((weights[0] * step * step - 1.0).abs() < 1e-3);
        assert!(weights[1] > 1.3 * weights[0] && weights[1] == weights[2]);

        for (quantizer, base) in (1..=255u8).flat_map(|i| [(i, i), (i, i.div_ceil(3)), (i, 255)]) {
            let segmentation = segmentation(quantizer, base, 8);
            let indices = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| segmentation.quantizer_index(i, base));
            assert!(indices[0] > 0 && indices[3] == base);
            assert!(indices.windows(2).all(|pair| pair[0] <= pair[1]));
        }
    }
}
