//! Film grain, which is added to frames when they are shown.
//!
//! Noise costs many bits, so encoders can remove it and describe it with a few numbers instead.
//! From these, the decoder makes noise that looks alike. Later frames are predicted from the
//! frames without it.

use crate::frame::Picture;
use crate::grid::{Grid, GridMut};
use crate::header::{ChromaMix, FilmGrain, ScalingCurve};
use crate::pool::Pool;
use crate::predict::inter::to_i16;
use crate::sample::Sample;
use crate::tables::noise::GAUSSIAN;
use std::sync::{Arc, OnceLock};

/// The width and height of the noise patterns.
const PATTERN_WIDTH: usize = 82;
const PATTERN_HEIGHT: usize = 73;

/// The pattern is cut into blocks of this many luma samples, plus 2 that overlap with the next.
const BLOCK_SIZE: usize = 32;

/// The number of the color matrix of RGB video, where all planes have the same range.
const MATRIX_IDENTITY: u8 = 0;

/// Gives a copy of the picture with film grain, which is made by tasks for the pool.
pub(crate) fn add_grain(picture: &Arc<Picture>, grain: &FilmGrain, pool: &Pool) -> Arc<Picture> {
    let output = Arc::new(picture.new_like(pool.queue()));
    let job = Arc::new(Job {
        source: picture.clone(),
        output: output.clone(),
        grain: *grain,
        planes: OnceLock::new(),
    });
    for band in 0..output.band_count() {
        let job = job.clone();
        pool.add(Box::new(move |_| match job.source.bit_depth {
            8 => job.fill_band::<u8>(band),
            _ => job.fill_band::<u16>(band),
        }));
    }
    output
}

/// Gives a copy of a picture that has only one band, with film grain.
pub(crate) fn with_grain(picture: &Picture, grain: &FilmGrain) -> Picture {
    let mut planes = picture.planes().to_vec();
    for (plane, noise) in make_noise(picture, grain).iter().enumerate() {
        if let Some(noise) = noise {
            noise.add_to_rows(picture, grain, (plane, 0), &mut planes[plane].view_mut());
        }
    }
    let &Picture { size, bit_depth, layout, color, .. } = picture;
    Picture::from_planes(size, bit_depth, layout, color, planes)
}

/// Grain where the samples have nothing to do with each other.
pub(crate) fn white_grain() -> FilmGrain {
    let curve = ScalingCurve::new(&[(0, 1)]);
    FilmGrain {
        luma_curve: curve,
        chroma_curves: [curve; 2],
        coefficient_shift: 6,
        ..FilmGrain::default()
    }
}

/// The standard deviation of the noise for a plane in samples with 8 bits, before it is scaled.
/// This is the average for some seeds.
pub(crate) fn pattern_deviation(
    grain: &FilmGrain,
    plane: usize,
    shifts: (usize, usize),
    bit_depth: u8,
) -> f32 {
    const SEEDS: [u16; 4] = [1234, 23456, 34567, 45678];
    let range = NoiseRange::new(bit_depth);
    let (mut sum, mut count) = (0.0, 0);
    for seed in SEEDS {
        let grain = FilmGrain { seed, ..*grain };
        let mut pattern = make_luma_pattern(&grain, range);
        if plane > 0 {
            pattern = make_chroma_pattern(&grain, plane - 1, &pattern, shifts, range);
        }
        for y in 2 * BORDER..pattern.rows().end {
            for &value in pattern.row(y, 2 * BORDER..pattern.columns().end - BORDER) {
                sum += f32::from(value).powi(2);
                count += 1;
            }
        }
    }
    (sum / count as f32).sqrt() / f32::from(1u16 << (bit_depth - 8))
}

/// A picture that gets film grain.
struct Job {
    source: Arc<Picture>,
    output: Arc<Picture>,
    grain: FilmGrain,
    /// What to add to each plane, as soon as the first task has made it.
    planes: OnceLock<Vec<Option<PlaneNoise>>>,
}

/// The number of values that a sample with 12 bits can have.
const MAX_VALUES: usize = 4096;

/// The noise for a plane.
struct PlaneNoise {
    noise: Noise,
    /// How strong it is for each value of a sample.
    scaling: Box<[u8; MAX_VALUES]>,
    max: i16,
}

impl Drop for Job {
    fn drop(&mut self) {
        // Without a panic, all bands are finished now.
        self.output.fail();
    }
}

/// Makes the noise for each plane that gets some.
fn make_noise(source: &Picture, grain: &FilmGrain) -> Vec<Option<PlaneNoise>> {
    let bit_depth = source.bit_depth;
    let range = NoiseRange::new(bit_depth);
    let luma_pattern = make_luma_pattern(grain, range);
    let offsets = random_offsets(grain.seed, source.size.upscaled_width, source.size.height);
    let make = |plane: usize| {
        let has_own_curve = plane == 0 || !grain.chroma_from_luma;
        let curve = match plane {
            0 => &grain.luma_curve,
            _ if grain.chroma_from_luma => &grain.luma_curve,
            _ => &grain.chroma_curves[plane - 1],
        };
        if curve.is_empty() && has_own_curve {
            return None;
        }
        let shifts = source.shifts(plane);
        let pattern = match plane {
            0 => luma_pattern.clone(),
            _ => make_chroma_pattern(grain, plane - 1, &luma_pattern, shifts, range),
        };
        let max = match (grain.limited_range, plane) {
            (false, _) => (256 << (bit_depth - 8)) - 1,
            (true, 1..) if source.color.matrix != MATRIX_IDENTITY => 240 << (bit_depth - 8),
            _ => 235 << (bit_depth - 8),
        };
        let offsets = offsets.clone();
        Some(PlaneNoise {
            noise: Noise { pattern, offsets, shifts, overlap: grain.overlap, range },
            scaling: scaling_table(curve, bit_depth),
            max,
        })
    };
    (0..source.layout.planes()).map(make).collect()
}

impl Job {
    fn fill_band<T: Sample>(&self, band: usize) {
        let Job { source, output, grain, .. } = self;
        let planes = self.planes.get_or_init(|| make_noise(source, grain));
        let mut result = output.fill::<T>(band);
        for (plane, (noise, samples)) in planes.iter().zip(&mut result.planes()).enumerate() {
            match noise {
                Some(noise) => noise.add_to_rows(source, grain, (plane, band), samples),
                None => {
                    samples.data_mut().copy_from_slice(source.bands(plane, band, band).data());
                }
            }
        }
        output.finish(result);
    }
}

impl PlaneNoise {
    /// Fills the rows of a plane that belong to a band with those of the source and the noise.
    fn add_to_rows<T: Sample>(
        &self,
        source: &Picture,
        grain: &FilmGrain,
        (plane, band): (usize, usize),
        samples: &mut GridMut<T>,
    ) {
        let PlaneNoise { noise, scaling, max } = self;
        let [input, luma] = [plane, 0].map(|plane| source.bands::<T>(plane, band, band));
        let min = if grain.limited_range { 16 << (source.bit_depth - 8) } else { 0 };
        let shift = u32::from(grain.scaling_shift);
        let (shift_x, shift_y) = source.shifts(plane);
        let (width, height) = source.size.plane_size(shift_x, shift_y);
        let rows = source.band_rows(band, shift_y);
        let mut noise_row = vec![0; width + BLOCK_SIZE];
        let mut brightness = vec![0; width];
        for y in rows.start..rows.end.min(height) {
            noise.fill_row(y, &mut noise_row);
            let row = input.row(y, 0..width);
            if plane > 0 {
                let luma = luma.row(y << shift_y, 0..source.size.upscaled_width);
                average_luma(luma, shift_x, &mut brightness);
                if !grain.chroma_from_luma {
                    let mix = &grain.chroma_mix[plane - 1];
                    mix_brightness(&mut brightness, row, mix, source.bit_depth);
                }
            } else {
                average_luma(row, 0, &mut brightness);
            }
            for value in &mut brightness {
                *value = u16::from(scaling[usize::from(*value) % MAX_VALUES]);
            }
            let output = samples.row_mut(y, 0..width);
            add_noise(row, output, &noise_row, &brightness, shift, (min, *max));
        }
    }
}

/// The smallest and the largest value of the noise.
#[derive(Clone, Copy)]
struct NoiseRange {
    min: i32,
    max: i32,
    bit_depth: u8,
}

impl NoiseRange {
    fn new(bit_depth: u8) -> Self {
        let half = 1 << (bit_depth - 1);
        NoiseRange { min: -half, max: half - 1, bit_depth }
    }

    fn clamp(&self, value: i32) -> i16 {
        value.clamp(self.min, self.max) as i16
    }
}

/// A shift register that gives numbers which look random.
struct Random(u16);

impl Random {
    fn bits(&mut self, count: u32) -> usize {
        let r = self.0;
        let bit = (r ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1;
        self.0 = r >> 1 | bit << 15;
        usize::from(self.0 >> (16 - count))
    }
}

/// Fills an array with noise in which the samples have nothing to do with each other.
fn white_noise(width: usize, height: usize, seed: u16, shift: u32) -> Grid<i16> {
    let mut random = Random(seed);
    let mut pattern = Grid::new(0..height, 0..width, 0);
    for y in 0..height {
        for value in pattern.row_mut(y, 0..width) {
            *value = round(i32::from(GAUSSIAN[random.bits(11)]), shift) as i16;
        }
    }
    pattern
}

/// How far the filter stays away from the left, right and upper edge of the patterns.
const BORDER: usize = 3;

/// Makes each sample depend on the ones before it. `extra` gives another number to add at each
/// position.
fn filter_noise(
    pattern: &mut Grid<i16>,
    grain: &FilmGrain,
    coefficients: &[i8],
    range: NoiseRange,
    extra: impl Fn(usize, usize) -> i32,
) {
    let lag = grain.lag;
    let (width, height) = (pattern.columns().end, pattern.rows().end);
    for y in BORDER..height {
        for x in BORDER..width - BORDER {
            let mut sum = extra(y, x);
            let mut coefficients = coefficients.iter();
            for row in y - lag..=y {
                let end = if row == y { x } else { x + lag + 1 };
                let values = pattern.row(row, x - lag..end);
                for (&value, &coefficient) in values.iter().zip(&mut coefficients) {
                    sum += i32::from(value) * i32::from(coefficient);
                }
            }
            let value = i32::from(pattern[(y, x)]);
            pattern[(y, x)] = range.clamp(value + round(sum, u32::from(grain.coefficient_shift)));
        }
    }
}

fn make_luma_pattern(grain: &FilmGrain, range: NoiseRange) -> Grid<i16> {
    if grain.luma_curve.is_empty() {
        return Grid::new(0..PATTERN_HEIGHT, 0..PATTERN_WIDTH, 0);
    }
    let shift = u32::from(12 - range.bit_depth + grain.grain_shift);
    let mut pattern = white_noise(PATTERN_WIDTH, PATTERN_HEIGHT, grain.seed, shift);
    filter_noise(&mut pattern, grain, &grain.luma_coefficients, range, |_, _| 0);
    pattern
}

fn make_chroma_pattern(
    grain: &FilmGrain,
    index: usize,
    luma_pattern: &Grid<i16>,
    (shift_x, shift_y): (usize, usize),
    range: NoiseRange,
) -> Grid<i16> {
    let width = if shift_x > 0 { 44 } else { PATTERN_WIDTH };
    let height = if shift_y > 0 { 38 } else { PATTERN_HEIGHT };
    let shift = u32::from(12 - range.bit_depth + grain.grain_shift);
    let seed = grain.seed ^ [0xb524, 0x49d8][index];
    let mut pattern = white_noise(width, height, seed, shift);

    // The last coefficient is for the luma noise at the same place.
    let count = 2 * grain.lag * (grain.lag + 1);
    let coefficients = &grain.chroma_coefficients[index];
    let luma_coefficient = i32::from(coefficients[count]);
    let has_luma = !grain.luma_curve.is_empty();
    filter_noise(&mut pattern, grain, &coefficients[..count], range, |y, x| {
        if !has_luma {
            return 0;
        }
        let x = ((x - BORDER) << shift_x) + BORDER;
        let y = ((y - BORDER) << shift_y) + BORDER;
        let mut sum = 0;
        for row in y..=y + shift_y {
            sum += luma_pattern
                .row(row, x..x + shift_x + 1)
                .iter()
                .map(|&v| i32::from(v))
                .sum::<i32>();
        }
        round(sum, (shift_x + shift_y) as u32) * luma_coefficient
    });
    pattern
}

/// Which part of the pattern each block uses. There is a list for every row of blocks.
fn random_offsets(seed: u16, width: usize, height: usize) -> Vec<Vec<(usize, usize)>> {
    let row_offsets = |row: usize| {
        let high = (row * 37 + 178) as u16 & 255;
        let low = (row * 173 + 105) as u16 & 255;
        let mut random = Random(seed ^ high << 8 ^ low);
        let count = width.div_ceil(BLOCK_SIZE);
        (0..count).map(|_| random.bits(8)).map(|bits| (bits >> 4, bits & 15)).collect()
    };
    (0..height.div_ceil(BLOCK_SIZE)).map(row_offsets).collect()
}

/// The noise for a whole plane, put together from parts of a pattern.
struct Noise {
    pattern: Grid<i16>,
    offsets: Vec<Vec<(usize, usize)>>,
    shifts: (usize, usize),
    /// Whether blocks are blended at their edges.
    overlap: bool,
    range: NoiseRange,
}

impl Noise {
    /// The noise for a row of the plane. The output has room for a whole block at the end.
    fn fill_row(&self, y: usize, output: &mut [i16]) {
        let block_height = BLOCK_SIZE >> self.shifts.1;
        let (block, y) = (y / block_height, y % block_height);
        self.fill_row_of_block(&self.offsets[block], y, output);
        if self.overlap && block > 0 && y < 2 >> self.shifts.1 {
            let mut above = vec![0; output.len()];
            self.fill_row_of_block(&self.offsets[block - 1], y + block_height, &mut above);
            let weights = blend_weights(self.shifts.1, y);
            for (value, &above) in output.iter_mut().zip(&above) {
                *value = self.blend(above, *value, weights);
            }
        }
    }

    /// Row `y` of a row of blocks, which can also be one of the rows that overlap with the next.
    fn fill_row_of_block(&self, offsets: &[(usize, usize)], y: usize, output: &mut [i16]) {
        let (shift_x, shift_y) = self.shifts;
        let width = BLOCK_SIZE >> shift_x;
        let overlap = 2 >> shift_x;
        let start =
            |offset: usize, shift: usize| if shift > 0 { 6 + offset } else { 9 + 2 * offset };
        let mut before: &[i16] = &[];
        for (output, &(x_offset, y_offset)) in output.chunks_exact_mut(width).zip(offsets) {
            let x = start(x_offset, shift_x);
            let values = self.pattern.row(start(y_offset, shift_y) + y, x..x + width + overlap);
            let (values, after) = values.split_at(width);
            output.copy_from_slice(values);
            if self.overlap {
                for (x, (value, &before)) in output.iter_mut().zip(before).enumerate() {
                    *value = self.blend(before, *value, blend_weights(shift_x, x));
                }
            }
            before = after;
        }
    }

    fn blend(&self, before: i16, value: i16, weights: (i32, i32)) -> i16 {
        self.range.clamp(round(i32::from(before) * weights.0 + i32::from(value) * weights.1, 5))
    }
}

/// The weights of two overlapping blocks, at a distance from the edge.
fn blend_weights(shift: usize, distance: usize) -> (i32, i32) {
    match (shift, distance) {
        (0, 0) => (27, 17),
        (0, _) => (17, 27),
        _ => (23, 22),
    }
}

/// How strong the noise is for each value of a sample.
fn scaling_table(curve: &ScalingCurve, bit_depth: u8) -> Box<[u8; MAX_VALUES]> {
    let points = curve.points();
    let mut table = [0; 257];
    if let (Some(first), Some(last)) = (points.first(), points.last()) {
        table[..usize::from(first.0)].fill(first.1);
        table[usize::from(last.0)..].fill(last.1);
    }
    for pair in points.windows(2) {
        let (start, end) = (pair[0], pair[1]);
        let width = i32::from(end.0) - i32::from(start.0);
        let height = i32::from(end.1) - i32::from(start.1);
        let slope = height * ((65536 + (width >> 1)) / width);
        let part = &mut table[usize::from(start.0)..usize::from(end.0)];
        for (x, value) in (0..).zip(part) {
            *value = (i32::from(start.1) + round(x * slope, 16)) as u8;
        }
    }
    // More values lie between those for 8-bit samples.
    let shift = u32::from(bit_depth - 8);
    let between = |value: usize| {
        let (index, rest) = (value >> shift, (value & ((1 << shift) - 1)) as i32);
        let (start, end) = (i32::from(table[index]), i32::from(table[index + 1]));
        (start + round((end - start) * rest, shift)) as u8
    };
    let mut values = Box::new([0; MAX_VALUES]);
    for (value, output) in values[..256 << shift].iter_mut().enumerate() {
        *output = between(value);
    }
    values
}

/// Adds the noise to a row of samples, and limits them.
fn add_noise<T: Sample>(
    samples: &[T],
    output: &mut [T],
    noise: &[i16],
    strengths: &[u16],
    shift: u32,
    (min, max): (i16, i16),
) {
    let half = 1 << shift >> 1;
    let noise = noise.iter().zip(strengths);
    for ((output, &sample), (&noise, &strength)) in output.iter_mut().zip(samples).zip(noise) {
        let product = i32::from(strength as i16) * i32::from(noise);
        let noise = to_i16((product + half) >> (shift & 15));
        *output = T::from_i16((sample.to_i16() + noise).max(min).min(max));
    }
}

/// The luma samples at the places of the color samples.
fn average_luma<T: Sample>(luma: &[T], shift_x: usize, output: &mut [u16]) {
    if shift_x == 0 {
        for (output, sample) in output.iter_mut().zip(luma) {
            *output = sample.to_u16();
        }
        return;
    }
    let pairs = luma.chunks_exact(2);
    if let ([last], Some(output)) = (pairs.remainder(), output.last_mut()) {
        *output = last.to_u16();
    }
    for (output, pair) in output.iter_mut().zip(pairs) {
        *output = (pair[0].to_u16() + pair[1].to_u16() + 1) >> 1;
    }
}

/// Mixes a row of color samples into the luma samples.
fn mix_brightness<T: Sample>(
    brightness: &mut [u16],
    samples: &[T],
    mix: &ChromaMix,
    bit_depth: u8,
) {
    let max = (1 << bit_depth) - 1;
    let offset = mix.offset << (bit_depth - 8);
    let (luma, chroma) = (mix.luma as i16, mix.chroma as i16);
    for (brightness, &sample) in brightness.iter_mut().zip(samples) {
        let sum =
            i32::from(*brightness as i16) * i32::from(luma) + sample.to_i32() * i32::from(chroma);
        *brightness = to_i16((sum >> 6) + offset).clamp(0, max) as u16;
    }
}

/// Divides by a power of two and rounds to the nearest number.
fn round(value: i32, shift: u32) -> i32 {
    (value + (1 << shift >> 1)) >> shift
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_numbers() {
        let mut random = Random(1);
        // The lowest bit moves to the top.
        assert_eq!(random.bits(8), 0x80);
        assert_eq!(random.0, 0x8000);
        assert_eq!(random.bits(4), 4);
    }

    #[test]
    fn blocks_overlap() {
        let mut pattern = Grid::new(0..PATTERN_HEIGHT, 0..PATTERN_WIDTH, 0);
        for y in 0..PATTERN_HEIGHT {
            for (x, value) in pattern.row_mut(y, 0..PATTERN_WIDTH).iter_mut().enumerate() {
                *value = x as i16;
            }
        }
        let offsets = vec![vec![(0, 0), (15, 3)]];
        let range = NoiseRange::new(8);
        let noise = Noise { pattern, offsets, shifts: (0, 0), overlap: true, range };
        let mut row = [0; 64];
        noise.fill_row(5, &mut row);
        assert_eq!(row[..3], [9, 10, 11]);
        // The pattern of the first block goes on with 41 and 42, the second starts with 39.
        assert_eq!(
            row[31..36],
            [40, (41 * 27 + 39 * 17 + 16) >> 5, (42 * 17 + 40 * 27 + 16) >> 5, 41, 42]
        );
    }
}
