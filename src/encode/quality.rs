//! How well the parts of a frame should look, and what bits may cost for that.

use super::color::ColorQuality;
use super::differences::{weighted_error, weighted_error_with_contrast, Samples};
use super::effort::Kind;
use super::estimate::estimate;
use super::grain::Noise;
use super::logarithm::log2;
use super::matrix::Matrices;
use super::quantizer::Quantizer;
use crate::grid::Grid;
use crate::header::{
    ChromaLayout, FrameHeader, Quantization, Segmentation, SequenceHeader, MAX_SEGMENTS,
};
use crate::tables::quantizer::AC;
use crate::threads::Threads;
use std::cell::OnceCell;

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
    /// The same for color, if it is not the same as for luma.
    pub color: Option<ColorQuality>,
    /// The noise of a key frame that decoders should add again, as far as it gets lost.
    pub noise: Option<Noise>,
    /// The areas of 64x64 luma samples that have weak lines. This is only known for the frames of
    /// videos that many others depend on.
    pub with_lines: Option<Grid<bool>>,
}

impl FrameQuality {
    /// Chooses the quantizer. In a part with the weight 1, the steps would have a certain size in
    /// samples with 8 bits.
    pub fn new(step: f32, mut weights: Grid<f32>, bit_depth: u8) -> Self {
        let base = nearest_quantizer(step / geometric_average(&weights).sqrt(), bit_depth);
        let factor = (step_size(base, bit_depth) / step).powi(2);
        weights.data_mut().iter_mut().for_each(|weight| *weight *= factor);
        FrameQuality { base, weights, color: None, noise: None, with_lines: None }
    }

    /// Whether there are weak lines in an area of 64x64 luma samples that filters should not remove.
    pub fn has_lines(&self, area: (usize, usize)) -> bool {
        self.with_lines.as_ref().is_some_and(|areas| areas[area])
    }

    /// Takes other weights, but keeps the quantizer. The average of the weights goes up by a
    /// factor.
    pub fn change_weights(&mut self, mut weights: Grid<f32>, factor: f32) {
        let factor = factor * geometric_average(&self.weights) / geometric_average(&weights);
        weights.data_mut().iter_mut().for_each(|weight| *weight *= factor);
        self.weights = weights;
    }

    /// The steps for all planes.
    pub fn quantization(&self, sequence: &SequenceHeader) -> Quantization {
        match &self.color {
            Some(color) => with_color_steps(sequence, self.base, color.steps),
            None => quantization(sequence, self.base),
        }
    }

    /// The weights for a plane.
    pub fn weights_of(&self, plane: usize) -> &Grid<f32> {
        match &self.color {
            Some(color) if plane > 0 => &color.weights[plane - 1],
            _ => &self.weights,
        }
    }

    /// How much errors in a part of a plane count on average. The position and the size are those of
    /// the same part of luma, in units of 4 samples.
    pub fn average_weight(
        &self,
        plane: usize,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) -> f32 {
        let weights = self.weights_of(plane);
        let end = (weights.rows().end, weights.columns().end);
        let rows = row / 2..(row + height).div_ceil(2).min(end.0);
        let columns = column / 2..(column + width).div_ceil(2).min(end.1);
        let count = rows.len() * columns.len();
        let weights = rows.flat_map(|row| weights.row(row, columns.clone()));
        weights.sum::<f32>() / count as f32
    }

    /// The same for all planes.
    pub fn average_weights(&self, place: (usize, usize), size: (usize, usize)) -> [f32; 3] {
        let luma = self.average_weight(0, place, size);
        match self.color {
            Some(_) => {
                [luma, self.average_weight(1, place, size), self.average_weight(2, place, size)]
            }
            None => [luma; 3],
        }
    }

    /// The squared error of an area of a plane, where each difference counts as much as its weight
    /// says. The area starts at the position of a weight, or it is smaller than what has the same
    /// weight. `shifts` says how much smaller the plane is than luma. What is outside of the frame
    /// does not count.
    pub fn error(
        &self,
        plane: usize,
        (shift_x, shift_y): (usize, usize),
        (row, column): (usize, usize),
        (width, height): (usize, usize),
        source: Samples,
        samples: Samples,
    ) -> f32 {
        let weights = self.weights_of(plane);
        let part_size = (WEIGHT_SIZE >> shift_x, WEIGHT_SIZE >> shift_y);
        let rows = weights.rows().end * part_size.1;
        let columns = weights.columns().end * part_size.0;
        if row >= rows || column >= columns {
            return 0.0;
        }
        let size = (width.min(columns - column), height.min(rows - row));
        let weights = (weights.tail(row / part_size.1, column / part_size.0), weights.stride());
        weighted_error(source, samples, size, weights, part_size)
    }

    /// The same for an area of luma, where changes of the contrast count too, as the factors say.
    /// `contrasts` are those of the source in each 8x8 samples of the area.
    pub fn error_with_contrast(
        &self,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
        source: Samples,
        samples: Samples,
        contrasts: (&[f32], usize),
        factors: [f32; 2],
    ) -> f32 {
        let rows = self.weights.rows().end * WEIGHT_SIZE;
        let columns = self.weights.columns().end * WEIGHT_SIZE;
        if row >= rows || column >= columns {
            return 0.0;
        }
        let size = (width.min(columns - column), height.min(rows - row));
        let weights = self.weights.tail(row / WEIGHT_SIZE, column / WEIGHT_SIZE);
        let weights = (weights, self.weights.stride());
        weighted_error_with_contrast(source, samples, size, weights, contrasts, factors)
    }

    /// Estimates what each luma sample costs on average if nothing helps to predict it but the
    /// average of the samples around it. `usual_weight` says how much squared errors count where the
    /// weight is 1.
    pub fn usual_cost(
        &self,
        luma: &Grid<u16>,
        usual_weight: f32,
        bit_depth: u8,
        threads: &Threads,
    ) -> f32 {
        const SIZE: usize = WEIGHT_SIZE;
        let row_cost = |row: usize| -> f32 {
            let weights = self.weights.row(row, self.weights.columns());
            let squares = weights.iter().enumerate().map(|(column, weight)| {
                let samples = (luma.tail(row * SIZE, column * SIZE), luma.stride());
                let rows = samples.0.chunks(samples.1).take(SIZE);
                let sum: u32 = rows.flat_map(|row| &row[..SIZE]).map(|&v| u32::from(v)).sum();
                let average = [(sum / (SIZE * SIZE) as u32) as u16; SIZE * SIZE];
                estimate(samples, (&average, SIZE), (SIZE, SIZE), bit_depth) * weight.sqrt()
            });
            squares.sum()
        };
        // Each thread looks at 8 rows of weights at once.
        let sums = threads.in_parts(self.weights.rows(), 8, |rows| rows.map(row_cost).sum::<f32>());
        let sum: f32 = sums.iter().sum();
        let count = self.weights.data().len() * SIZE * SIZE;
        sum * ESTIMATE_PRICE * usual_weight.sqrt() / count as f32
    }
}

/// Guesses what each luma sample of an image will really cost on average, given
/// `FrameQuality::usual_cost`. This is a base 2 logarithm.
pub(super) fn guess_cost(kind: Kind, was_jpeg: bool, usual_cost: f32) -> f32 {
    let (growth, change) = match kind {
        _ if was_jpeg => (0.83, -1.7),
        Kind::Drawing => (0.88, -1.5),
        // Letters and symbols cost nearly the same with all qualities.
        Kind::Screenshot => (0.47, -3.6),
        _ => (1.0, -1.0),
    };
    // Images with only one color cost nothing.
    growth * log2(usual_cost.max(1e-3)) + change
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
    /// The matrices that go with them. Most images use only some of the segments, so they are not
    /// made before that.
    matrices: Vec<[OnceCell<Matrices>; 3]>,
    /// The level of the matrices for each plane.
    matrix_levels: [u8; 3],
    /// The segment of a block is the number of these that are above its weight.
    limits: Vec<f32>,
    pub segment: u8,
    /// How much a squared error counts in each plane, if the weight is 1.
    pub usual_weights: [f32; 3],
    /// How much more it counts there if the average of a transform is wrong than if its details are.
    pub average_weights: [f32; 3],
    /// What counts more or less than the size of the steps says.
    preferences: Preferences,
    /// How much it counts on top of that if parts of luma lose contrast, and if they get more.
    pub contrast_weights: [f32; 2],
    /// The same for the current block. The price of a bit is always `BIT_PRICE`.
    pub weights: [f32; 3],
    /// How much each unit of `estimate` counts, which is about how much a prediction is off.
    pub estimate_prices: [f32; 3],
}

impl Quality {
    /// `was_jpeg` is for images that were a JPEG file before.
    pub fn new(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        kind: Kind,
        was_jpeg: bool,
    ) -> Self {
        let (segmentation, quantization) = (&header.segmentation, header.quantization);
        let quantizers = (0..=segmentation.last_active_segment).map(|segment| {
            let base_index = segmentation.quantizer_index(segment, quantization.base_index);
            quantizers(sequence, &Quantization { base_index, ..quantization })
        });
        let quantizers: Vec<_> = quantizers.collect();
        let usual_weights = usual_weights(sequence, header);
        let preferences = match kind.is_image() {
            true if header.intrabc => TEXT,
            true if was_jpeg => FORMER_JPEG,
            _ => USUAL,
        };
        let Preferences { luma, color, .. } = preferences;
        // The weight between two segments, whose steps are both as far away from the best ones
        let step = |segment: usize| quantizers[segment][0].step();
        let limit = |i: usize| 1.0 / (step(i) * step(i + 1) * usual_weights[0]);
        let limits = (0..quantizers.len() - 1).map(limit).collect();
        let mut quality = Quality {
            matrices: quantizers.iter().map(|_| Default::default()).collect(),
            matrix_levels: quantization.matrix_levels.unwrap_or([15; 3]),
            quantizers,
            limits,
            segment: 0,
            usual_weights: [0, 1, 2].map(|i| usual_weights[i] * if i == 0 { luma } else { color }),
            average_weights: average_weights(kind),
            preferences,
            contrast_weights: contrast_weights(kind),
            weights: [0.0; 3],
            estimate_prices: [0.0; 3],
        };
        quality.start_block([1.0; 3]);
        quality
    }

    /// Finds the segment for a block with certain weights for all planes.
    pub fn start_block(&mut self, weights: [f32; 3]) {
        self.segment = self.limits.iter().filter(|&&limit| weights[0] < limit).count() as u8;
        self.weights = [0, 1, 2].map(|plane| self.usual_weights[plane] * weights[plane]);
        self.estimate_prices = self.weights.map(|weight| ESTIMATE_PRICE * weight.sqrt());
    }

    /// What it costs on average if the current block is in a certain segment, and not in one with
    /// the best steps for its weight. `count` is the number of luma samples.
    pub fn mismatch(&self, segment: u8, count: usize) -> f32 {
        /// How much of the squared step the squared error of a sample is. This is much less than in
        /// theory, because most levels are zero anyway.
        const ERROR: f32 = 0.0186;
        let step = self.quantizers[usize::from(segment)][0].step();
        // The squared step, compared with the best one. The error grows with it, and the number of
        // bits goes down with its logarithm.
        let ratio = step * step * self.weights[0] / self.preferences.luma;
        ERROR * count as f32 * (ratio - 1.0 - ratio.ln())
    }

    /// How much more errors count in an area of luma than in one with 8x8 samples, because of its
    /// size. This is in units of 4 samples.
    pub fn size_weight(&self, (width, height): (usize, usize)) -> f32 {
        self.preferences.sizes[(width * height).ilog2() as usize]
    }

    /// The matrices for a plane of the current block.
    pub fn matrices(&self, plane: usize) -> &Matrices {
        let steps = self.quantizers()[plane].steps;
        self.matrices[usize::from(self.segment)][plane]
            .get_or_init(|| Matrices::new(self.matrix_levels[plane], plane, steps))
    }

    /// The quantizers of the current block, one for each plane.
    pub fn quantizers(&self) -> &[Quantizer] {
        &self.quantizers[usize::from(self.segment)]
    }
}

/// What counts more or less in a kind of images than the size of the steps says.
#[derive(Clone, Copy)]
struct Preferences {
    /// How much more errors in luma and in color count.
    luma: f32,
    color: f32,
    /// How much more errors count in areas of luma with 16, 32, 64 … samples.
    sizes: [f32; 9],
}

const USUAL: Preferences = Preferences { luma: 1.0, color: 1.0, sizes: [1.0; 9] };
/// For images with letters and symbols. If errors count more, it is better to have larger steps, and
/// to choose the levels with more care.
const TEXT: Preferences = Preferences { luma: 1.15, color: 0.93, ..USUAL };
/// For photos that were a JPEG file before. Small blocks keep more of what is left of the texture.
const FORMER_JPEG: Preferences =
    Preferences { sizes: [0.85, 0.92, 1.0, 1.08, 1.15, 1.23, 1.3, 1.5, 1.6], ..USUAL };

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

/// How much more errors count in the averages of the planes than in their details.
///
/// People do not see well where exactly a color changes. But they see if a large area is a bit too
/// green, and measures that compare single samples do not tell the difference.
fn average_weights(kind: Kind) -> [f32; 3] {
    let color = if kind.is_image() { 2.8 } else { 1.0 };
    [1.0, color, color]
}

/// How much it counts if parts of luma have less contrast than in the source, and if they have more.
///
/// People see both, but the squared error is the same if a part has lost its texture, or if its
/// samples are off in any other way.
fn contrast_weights(kind: Kind) -> [f32; 2] {
    match kind {
        Kind::Image => [0.4, 0.0],
        Kind::InterFrame | Kind::LeafFrame => [0.3, 0.8],
        _ => [0.0; 2],
    }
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
pub(crate) fn step_size(quantizer: u8, bit_depth: u8) -> f32 {
    f32::from(AC[usize::from(bit_depth - 8) / 2][usize::from(quantizer)]) / unit(bit_depth)
}

/// Finds the quantizer whose steps are the closest to a size, in samples with 8 bits.
pub(super) fn nearest_quantizer(step: f32, bit_depth: u8) -> u8 {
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

/// Chooses the steps for color.
pub(super) fn quantization(sequence: &SequenceHeader, base_index: u8) -> Quantization {
    with_color_steps(sequence, base_index, usual_color_steps(sequence))
}

/// Compares the squares of the usual steps for both color planes with those for luma.
pub(super) fn usual_color_steps(sequence: &SequenceHeader) -> [f32; 2] {
    let ratios = match sequence.info.layout {
        _ if is_rgb(sequence) => RGB_RATIOS,
        // If there are fewer samples than for luma, each of them is seen in a larger area.
        ChromaLayout::Yuv420 => [0.6; 2],
        ChromaLayout::Yuv422 => [0.83; 2],
        _ => [1.15; 2],
    };
    finer_for_hdr(sequence, ratios)
}

/// Changes the squares of the steps for color in HDR. Usual colors are only a part of what BT.2020
/// has, so there are fewer levels for them.
fn finer_for_hdr(sequence: &SequenceHeader, [u, v]: [f32; 2]) -> [f32; 2] {
    let has_fewer_levels = sequence.info.color.is_hdr() && !is_rgb(sequence);
    if has_fewer_levels {
        [0.6 * u, 0.45 * v]
    } else {
        [u, v]
    }
}

/// `ratios` compare the squares of the steps for both color planes with those for luma.
fn with_color_steps(sequence: &SequenceHeader, base_index: u8, ratios: [f32; 2]) -> Quantization {
    let bit_depth = sequence.info.bit_depth;
    let [u, v] = [0, 1].map(|i| {
        let wanted = step_size(base_index, bit_depth) * ratios[i].sqrt();
        let delta = i16::from(nearest_quantizer(wanted, bit_depth)) - i16::from(base_index);
        delta.clamp(-64, 63) as i8
    });
    let deltas = [0, u, v];
    Quantization { base_index, dc_delta: deltas, ac_delta: deltas, matrix_levels: None }
}

/// By how much the level of the luma matrix is higher than usual in an image. This depends on the
/// strength of its `fine_texture`.
///
/// Lower levels have larger steps for high frequencies. That saves a lot of bits if there is much
/// texture, which hides the errors. In smooth images only the edges have high frequencies, and it is
/// easy to see if something is wrong with them.
pub(super) fn matrix_change(fine_texture: f32) -> f32 {
    (-3.0 * (fine_texture / 1.4).log2()).clamp(-3.0, 3.0)
}

/// Chooses the steps for color and the quantizer matrices of an image. Matrices would do harm in
/// frames that others are predicted from. `matrix_change` is nothing if parts of the image come
/// again in other places.
pub(super) fn image_quantization(
    sequence: &SequenceHeader,
    base_index: u8,
    matrix_change: Option<f32>,
) -> Quantization {
    let Some(matrix_change) = matrix_change else {
        // These parts are most often letters and symbols, and their color has hard edges.
        let ratios = usual_color_steps(sequence).map(|ratio| 1.07 * ratio);
        let usual = with_color_steps(sequence, base_index, ratios);
        return Quantization { matrix_levels: Some([13, 15, 15]), ..usual };
    };
    // The larger the steps are, the more it matters that at least the coarse structures are right.
    let luma = 16.0 - 2.0 * step_size(base_index, sequence.info.bit_depth).log2();
    let luma = (luma + matrix_change).round().clamp(1.0, 15.0) as u8;
    // People see less detail in color, above all between blue and yellow.
    let (ratios, color) = match sequence.info.layout {
        _ if is_rgb(sequence) => (RGB_RATIOS, luma),
        // Without some of the samples, most of the detail is lost anyway.
        ChromaLayout::Yuv420 => ([0.6, 0.42], 10),
        ChromaLayout::Yuv422 => ([0.83; 2], 10),
        _ => ([2.15, 1.7], 6),
    };
    let matrix_levels = Some([luma, color, color]);
    let ratios = finer_for_hdr(sequence, ratios);
    Quantization { matrix_levels, ..with_color_steps(sequence, base_index, ratios) }
}

/// Compares the squares of the steps for blue and red with those for green, which takes the place of
/// luma in RGB. Green is by far the brightest of them, and blue the darkest.
const RGB_RATIOS: [f32; 2] = [3.6, 2.0];

fn is_rgb(sequence: &SequenceHeader) -> bool {
    sequence.info.color.matrix == 0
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

    /// Images that look more expensive are guessed to cost more, and those with only one color are
    /// no problem.
    #[test]
    fn guessed_costs_rise() {
        for kind in [Kind::Image, Kind::Drawing, Kind::Screenshot] {
            for was_jpeg in [false, true] {
                let costs = [0.0, 0.01, 1.0, 30.0].map(|cost| guess_cost(kind, was_jpeg, cost));
                assert!(costs[0].is_finite());
                assert!(costs.windows(2).all(|pair| pair[0] < pair[1]), "{costs:?}");
            }
        }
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
                (quality.average_weight(0, (0, 2), (2, 2)) - quality.weights[(0, 1)]).abs() < 1e-6
            );
            let average = quality.average_weight(0, (0, 0), (16, 16));
            assert!((average - quality.weights[(0, 1)] * 1.45).abs() < 1e-3);

            // Parts that matter more often have smaller steps.
            let more = quality.weights.data().iter().map(|weight| weight * 4.0).collect();
            let more = Grid::from_data(0..3, 0..5, more);
            let finer = FrameQuality::new(10.0, more.clone(), bit_depth);
            assert!((step_size(finer.base, bit_depth) - 5.0).abs() < 0.5);
            // This is not so if the weights change later.
            let mut changed = frame_quality(bit_depth);
            changed.change_weights(more, 1.1);
            assert_eq!(changed.base, quality.base);
            assert!((changed.weights[(2, 1)] / quality.weights[(2, 1)] - 1.1).abs() < 1e-5);
        }
    }

    /// Texture and finer steps cost more, and a single color costs nothing.
    #[test]
    fn costs_depend_on_texture() {
        for bit_depth in [8, 10, 12] {
            let quality = frame_quality(bit_depth);
            let cost = |strength: usize, weight| {
                let sample = |i: usize| ((100 + i * 13 % 7 * strength) << (bit_depth - 8)) as u16;
                let luma = Grid::from_data(0..64, 0..64, (0..64 * 64).map(sample).collect());
                quality.usual_cost(&luma, weight, bit_depth, &Threads::new(2))
            };
            assert_eq!(cost(0, 1.0), 0.0);
            assert!((cost(4, 1.0) / cost(2, 1.0) - 2.0).abs() < 0.1);
            assert!((cost(4, 4.0) / cost(4, 1.0) - 2.0).abs() < 0.01);
        }
    }

    /// Color can have other weights and steps than luma. Without them, all weights are the same.
    #[test]
    fn color_has_its_own_weights() {
        let mut quality = frame_quality(10);
        let sequence =
            sequence_header(&FrameSize::new(37, 21), 10, ChromaLayout::Yuv420, ColorInfo::HDR);
        let usual = quality.quantization(&sequence);
        assert_eq!(usual, quantization(&sequence, quality.base));
        let (place, size) = ((2, 2), (4, 2));
        let luma = quality.average_weight(0, place, size);
        assert_eq!(quality.average_weights(place, size), [luma; 3]);

        let weights = [3.0, 5.0].map(|weight| Grid::new(0..3, 0..5, weight));
        quality.color = Some(ColorQuality { weights, steps: [0.1, 2.0] });
        assert_eq!(quality.average_weights(place, size), [luma, 3.0, 5.0]);
        let (source, samples) = (([1; 64].as_slice(), 8), ([3; 64].as_slice(), 8));
        let errors =
            [1, 2].map(|plane| quality.error(plane, (1, 1), (4, 4), (4, 4), source, samples));
        assert_eq!(errors, [3.0 * 64.0, 5.0 * 64.0]);
        let Quantization { base_index, ac_delta, .. } = quality.quantization(&sequence);
        assert_eq!((base_index, ac_delta[0]), (quality.base, 0));
        for (delta, wanted) in ac_delta[1..].iter().zip([0.1, 2.0]) {
            let index = base_index.saturating_add_signed(*delta);
            let ratio = (step_size(index, 10) / step_size(base_index, 10)).powi(2);
            assert!((ratio / wanted - 1.0).abs() < 0.1, "{ratio} instead of {wanted}");
        }
    }

    #[test]
    fn errors_are_weighted() {
        let quality = frame_quality(8);
        let samples = |factor| (0..64 * 48).map(|i| (i * factor % 101) as u16).collect::<Vec<_>>();
        let (source, samples) = ((&samples(13)[..], 64), (&samples(5)[..], 60));
        for shifts in [(0, 0), (1, 0), (1, 1)] {
            for (column, width) in [(0, 40), (0, 4), (4, 4), (8, 16), (0, 48), (0, 37), (40, 8)] {
                for (row, height) in [(8, 8), (12, 4), (0, 24), (0, 32), (16, 5), (24, 8)] {
                    let place = (row, column);
                    let error = quality.error(0, shifts, place, (width, height), source, samples);
                    let mut wanted = 0.0;
                    for (y, x) in (0..height).flat_map(|y| (0..width).map(move |x| (y, x))) {
                        let place = ((row + y) << shifts.1, (column + x) << shifts.0);
                        if place.0 < 24 && place.1 < 40 {
                            let weight = quality.weights[(place.0 / 8, place.1 / 8)];
                            let [a, b] =
                                [source, samples].map(|(data, stride)| data[y * stride + x]);
                            wanted += f32::from(a.abs_diff(b)).powi(2) * weight;
                        }
                    }
                    assert!((error - wanted).abs() <= wanted * 1e-5, "{error} instead of {wanted}");
                }
            }
        }
    }

    #[test]
    fn images_have_matrices() {
        let choose = |matrix, quantizer, change| {
            let color = ColorInfo { matrix, ..ColorInfo::default() };
            let size = FrameSize::new(64, 64);
            let sequence = sequence_header(&size, 8, ChromaLayout::Yuv444, color);
            image_quantization(&sequence, quantizer, change)
        };
        let level = |quantizer, texture| {
            let change = Some(matrix_change(texture));
            choose(1, quantizer, change).matrix_levels.expect("there are some")[0]
        };
        // The steps for fine structures grow faster than those for coarse ones.
        let levels = [1, 30, 60, 120, 190, 255].map(|quantizer| level(quantizer, 1.4));
        assert_eq!(levels, [15, 12, 10, 8, 4, 1]);
        // More so if there are many of them.
        assert_eq!(
            [0.0, 0.1, 1.2, 2.2, 100.0].map(|texture| level(60, texture)),
            [13, 13, 11, 8, 7]
        );
        let [photo, letters, rgb] = [(1, Some(0.0)), (1, None), (0, Some(0.0))]
            .map(|(matrix, change)| choose(matrix, 100, change).ac_delta);
        // Color needs the smallest steps in letters. In RGB, green matters by far the most.
        assert!(photo[1] > photo[2] && photo[2] > letters[2] && letters[2] == letters[1]);
        assert!(rgb[1] > rgb[2] && rgb[2] > photo[2]);
    }

    #[test]
    fn color_has_finer_steps_in_hdr() {
        let steps = |color, layout| {
            let sequence = sequence_header(&FrameSize::new(64, 64), 10, layout, color);
            let usual = quantization(&sequence, 100);
            let image = image_quantization(&sequence, 100, Some(0.0));
            [usual, image].map(|quantization| quantization.ac_delta)
        };
        for layout in [ChromaLayout::Yuv420, ChromaLayout::Yuv422, ChromaLayout::Yuv444] {
            let sdr = steps(ColorInfo::SRGB, layout);
            let hdr = steps(ColorInfo::HDR, layout);
            for (sdr, hdr) in sdr.iter().zip(&hdr) {
                assert!(hdr[0] == sdr[0] && hdr[1] < sdr[1] && hdr[2] < sdr[2], "{layout:?}");
            }
        }
    }

    #[test]
    fn segments_go_with_weights() {
        let size = FrameSize::new(64, 64);
        let sequence = sequence_header(&size, 10, ChromaLayout::Yuv420, ColorInfo::default());
        let mut header = key_frame_header(&sequence, size, 120);
        header.segmentation = segmentation(120, 120, 10);
        let mut quality = Quality::new(&sequence, &header, Kind::Image, false);
        let step = quality.quantizers()[0].step();
        assert_eq!(quality.segment, 3);
        for (weight, segment) in [(100.0, 0), (1.9, 2), (0.51, 4), (0.26, 5), (0.01, 7)] {
            quality.start_block([weight; 3]);
            assert_eq!(quality.segment, segment);
            if (1..7).contains(&segment) {
                let ratio = quality.quantizers()[0].step() / step * weight.sqrt();
                assert!((0.84..1.2).contains(&ratio), "{ratio}");
            }
            // Other segments cost more, above all those that are far away.
            let costs = [0, 1, 2, 3, 4, 5, 6, 7].map(|segment| quality.mismatch(segment, 64));
            let (finer, coarser) = costs.split_at(usize::from(segment));
            assert!(finer.windows(2).all(|pair| pair[0] > pair[1]), "{costs:?}");
            assert!(coarser.windows(2).all(|pair| pair[0] < pair[1]), "{costs:?}");
            assert!(finer.last().is_none_or(|cost| cost > &coarser[0]), "{costs:?}");
            assert_eq!(quality.mismatch(segment, 128), 2.0 * coarser[0]);
        }
        // Errors count more if the steps are smaller.
        quality.start_block([1.0; 3]);
        let weights = quality.weights;
        assert!((weights[0] * step * step - 1.0).abs() < 1e-3);
        assert!(weights[1] > 1.3 * weights[0] && weights[1] == weights[2]);
        // They count even more in text, which does not change what the best segments are.
        header.intrabc = true;
        let text = Quality::new(&sequence, &header, Kind::Screenshot, false);
        assert!(text.weights[0] > 1.1 * weights[0] && text.weights[1] < weights[1]);
        assert_eq!((text.segment, &text.limits), (quality.segment, &quality.limits));
        assert!((text.mismatch(4, 64) / quality.mismatch(4, 64) - 1.0).abs() < 1e-3);
        // The size of blocks only matters in former JPEG files.
        header.intrabc = false;
        let former_jpeg = Quality::new(&sequence, &header, Kind::Image, true);
        assert_eq!(former_jpeg.weights, weights);
        assert_eq!([1, 4, 16].map(|size| quality.size_weight((size, size))), [1.0; 3]);
        let sizes = [(1, 1), (1, 2), (2, 2), (4, 1), (4, 8), (8, 8), (16, 16)];
        let sizes = sizes.map(|size| former_jpeg.size_weight(size));
        assert!(sizes[2] == 1.0 && sizes.windows(2).all(|pair| pair[0] <= pair[1]), "{sizes:?}");

        for (quantizer, base) in (1..=255u8).flat_map(|i| [(i, i), (i, i.div_ceil(3)), (i, 255)]) {
            let segmentation = segmentation(quantizer, base, 8);
            let indices = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| segmentation.quantizer_index(i, base));
            assert!(indices[0] > 0 && indices[3] == base);
            assert!(indices.windows(2).all(|pair| pair[0] <= pair[1]));
        }
    }
}
