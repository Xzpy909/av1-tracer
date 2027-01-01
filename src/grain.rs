//! Film grain, which is added to frames when they are shown.
//!
//! Noise costs many bits, so encoders can remove it and describe it with a few numbers instead.
//! From these, the decoder makes noise that looks alike. Later frames are predicted from the
//! frames without it.

use crate::frame::Picture;
use crate::grid::{Grid, GridMut};
use crate::header::{ChromaMix, FilmGrain, ScalingCurve};
use crate::pool::Queue;
use crate::sample::Sample;
use crate::simd::{dispatch, Ints, Short, Shorts, Simd};
use crate::tables::noise::GAUSSIAN;
use std::sync::{Arc, OnceLock};

/// The width and height of the noise patterns.
const PATTERN_WIDTH: usize = 82;
const PATTERN_HEIGHT: usize = 73;

/// The pattern is cut into blocks of this many luma samples, plus 2 that overlap with the next.
const BLOCK_SIZE: usize = 32;

/// The number of the color matrix of RGB video, where all planes have the same range.
const MATRIX_IDENTITY: u8 = 0;

/// Gives a copy of the picture with film grain, which is made by new tasks.
pub(crate) fn add_grain(
    picture: &Arc<Picture>,
    grain: &FilmGrain,
    queue: &Arc<Queue>,
) -> Arc<Picture> {
    let output = Arc::new(picture.new_like(queue));
    let job = Arc::new(Job {
        source: picture.clone(),
        output: output.clone(),
        grain: *grain,
        planes: OnceLock::new(),
    });
    for band in 0..output.band_count() {
        let job = job.clone();
        queue.add(Box::new(move |_| match job.source.bit_depth {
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
            noise.add_to_rows(picture, (plane, 0), &mut planes[plane].view_mut());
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

/// The noise for a plane.
struct PlaneNoise {
    noise: Noise,
    strength: Strength,
    brightness: Brightness,
}

/// What the strength of the noise depends on.
#[derive(Clone, Copy)]
enum Brightness {
    /// The samples that get the noise.
    Samples,
    /// The luma samples at the same place, for color planes.
    Luma,
    /// Both of them.
    Mix(ChromaMix),
}

/// The number of values that a sample with 12 bits can have.
const MAX_VALUES: usize = 4096;

/// How strong the noise is, depending on the brightness.
struct Strength {
    /// For samples with 8 bits. The last one is there twice.
    table: [u8; 257],
    /// For all samples.
    large_table: Box<[u8; MAX_VALUES]>,
    /// How many bits samples have in addition to 8.
    more_bits: u32,
    /// The products of noise and strength are divided by this power of two.
    shift: u32,
    /// The smallest and the largest sample.
    limits: (i16, i16),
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
        let limits = match (grain.limited_range, plane) {
            (false, _) => (0, (256 << (bit_depth - 8)) - 1),
            (true, 1..) if source.color.matrix != MATRIX_IDENTITY => {
                (16 << (bit_depth - 8), 240 << (bit_depth - 8))
            }
            _ => (16 << (bit_depth - 8), 235 << (bit_depth - 8)),
        };
        let brightness = match plane {
            0 => Brightness::Samples,
            _ if grain.chroma_from_luma => Brightness::Luma,
            _ => Brightness::Mix(grain.chroma_mix[plane - 1]),
        };
        let strength = Strength::new(curve, grain.scaling_shift, bit_depth, limits);
        let noise = Noise::new(pattern, &offsets, shifts, grain.overlap, range);
        Some(PlaneNoise { noise, strength, brightness })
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
                Some(noise) => noise.add_to_rows(source, (plane, band), samples),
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
        (plane, band): (usize, usize),
        samples: &mut GridMut<T>,
    ) {
        let [input, luma] = [plane, 0].map(|plane| source.bands::<T>(plane, band, band));
        let (shift_x, shift_y) = source.shifts(plane);
        let (width, height) = source.size.plane_size(shift_x, shift_y);
        let luma_width = source.size.upscaled_width;
        let rows = source.band_rows(band, shift_y);
        // There are only whole blocks in these arrays.
        let [mut noise, mut above] = [(); 2].map(|_| vec![0; width.next_multiple_of(BLOCK_SIZE)]);
        let mut scratch = [(); 2].map(|_| vec![0; width.next_multiple_of(BLOCK_SIZE)]);
        for y in rows.start..rows.end.min(height) {
            self.noise.fill_row(y, &mut noise, &mut above);
            let row = input.row(y, 0..width);
            let luma = luma.row(y << shift_y, 0..luma_width);
            let output = samples.row_mut(y, 0..width);

            let whole = (luma_width >> shift_x) / BLOCK_SIZE * BLOCK_SIZE;
            let (output, rest) = output.split_at_mut(whole);
            let luma_end = whole << shift_x;
            self.add_to_blocks(&row[..whole], &luma[..luma_end], &noise, &mut scratch, output);
            if !rest.is_empty() {
                let row: [T; BLOCK_SIZE] = fill_up(&row[whole..]);
                let luma: [T; 2 * BLOCK_SIZE] = fill_up(&luma[luma_end..]);
                let luma = &luma[..BLOCK_SIZE << shift_x];
                let mut block = row;
                self.add_to_blocks(&row, luma, &noise[whole..], &mut scratch, &mut block);
                rest.copy_from_slice(&block[..rest.len()]);
            }
        }
    }

    /// Adds noise to some whole blocks next to each other.
    fn add_to_blocks<T: Sample>(
        &self,
        samples: &[T],
        luma: &[T],
        noise: &[i16],
        scratch: &mut [Vec<u16>; 2],
        output: &mut [T],
    ) {
        let [brightness, strengths] = scratch.each_mut().map(|row| &mut row[..samples.len()]);
        if let Brightness::Samples = self.brightness {
            find_strengths(&self.strength, samples, strengths);
        } else {
            if luma.len() > samples.len() {
                average_pairs(luma, brightness);
            } else {
                for (output, sample) in brightness.iter_mut().zip(luma) {
                    *output = sample.to_u16();
                }
            }
            if let Brightness::Mix(mix) = &self.brightness {
                mix_brightness(brightness, samples, mix, self.strength.more_bits);
            }
            find_strengths(&self.strength, brightness, strengths);
        }
        add_noise(samples, strengths, noise, &self.strength, output);
    }
}

/// An array that starts with these values. The last one is repeated.
fn fill_up<T: Copy, const N: usize>(values: &[T]) -> [T; N] {
    let mut result = [values[values.len() - 1]; N];
    result[..values.len()].copy_from_slice(values);
    result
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

    #[inline(always)]
    fn limit<S: Shorts>(&self, values: S) -> S {
        values.clamp(self.min as i16, self.max as i16)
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

/// Makes each sample depend on the ones before it. `add_more` adds other numbers to the sums for a
/// row, which start at column `BORDER`.
fn filter_noise(
    pattern: &mut Grid<i16>,
    grain: &FilmGrain,
    coefficients: &[i8],
    range: NoiseRange,
    add_more: impl Fn(usize, &mut [i32]),
) {
    let lag = grain.lag;
    let (width, height) = (pattern.columns().end, pattern.rows().end);
    let (above, before) = coefficients.split_at(lag * (2 * lag + 1));
    let mut factors = [0; BORDER];
    for (factor, &coefficient) in factors[BORDER - lag..].iter_mut().zip(before) {
        *factor = i32::from(coefficient);
    }
    let shift = u32::from(grain.coefficient_shift);
    let mut sums = vec![0; width - 2 * BORDER];
    for y in BORDER..height {
        sums.fill(1 << shift >> 1);
        add_more(y, &mut sums);
        for (row, coefficients) in (y - lag..y).zip(above.chunks_exact(2 * lag + 1)) {
            for (x, &coefficient) in (BORDER - lag..).zip(coefficients) {
                let values = pattern.row(row, x..x + sums.len());
                for (sum, &value) in sums.iter_mut().zip(values) {
                    *sum += i32::from(value) * i32::from(coefficient);
                }
            }
        }
        // In the same row, each sample needs the one before it.
        let (start, values) = pattern.row_mut(y, 0..width).split_at_mut(BORDER);
        let [mut a, mut b, mut c] = [0, 1, 2].map(|x| i32::from(start[x]));
        for (value, sum) in values.iter_mut().zip(&sums) {
            let sum = sum + a * factors[0] + b * factors[1] + c * factors[2];
            *value = range.clamp(i32::from(*value) + (sum >> shift));
            (a, b, c) = (b, c, i32::from(*value));
        }
    }
}

fn make_luma_pattern(grain: &FilmGrain, range: NoiseRange) -> Grid<i16> {
    if grain.luma_curve.is_empty() {
        return Grid::new(0..PATTERN_HEIGHT, 0..PATTERN_WIDTH, 0);
    }
    let shift = u32::from(12 - range.bit_depth + grain.grain_shift);
    let mut pattern = white_noise(PATTERN_WIDTH, PATTERN_HEIGHT, grain.seed, shift);
    filter_noise(&mut pattern, grain, &grain.luma_coefficients, range, |_, _| {});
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
    filter_noise(&mut pattern, grain, &coefficients[..count], range, |y, sums| {
        if !has_luma {
            return;
        }
        let y = ((y - BORDER) << shift_y) + BORDER;
        let columns = BORDER..BORDER + (sums.len() << shift_x);
        let rows = [y, y + shift_y].map(|y| luma_pattern.row(y, columns.clone()));
        let rows = rows.map(|row| row.chunks_exact(1 << shift_x));
        let [first, second] = rows;
        for ((sum, first), second) in sums.iter_mut().zip(first).zip(second) {
            let values = first.iter().chain(if shift_y > 0 { second } else { &[] });
            let luma = values.map(|&value| i32::from(value)).sum();
            *sum += round(luma, (shift_x + shift_y) as u32) * luma_coefficient;
        }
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

/// The noise for a whole plane, put together from blocks of a pattern.
struct Noise {
    pattern: Grid<i16>,
    /// Where each block starts in the pattern. There is a list for every row of blocks.
    starts: Vec<Vec<usize>>,
    shifts: (usize, usize),
    /// Whether blocks are blended at their edges.
    overlap: bool,
    range: NoiseRange,
}

impl Noise {
    fn new(
        pattern: Grid<i16>,
        offsets: &[Vec<(usize, usize)>],
        shifts: (usize, usize),
        overlap: bool,
        range: NoiseRange,
    ) -> Self {
        let start =
            |offset: usize, shift: usize| if shift > 0 { 6 + offset } else { 9 + 2 * offset };
        let start =
            |&(x, y): &(usize, usize)| pattern.index(start(y, shifts.1), start(x, shifts.0));
        let starts = offsets.iter().map(|row| row.iter().map(start).collect()).collect();
        Noise { pattern, starts, shifts, overlap, range }
    }

    /// The noise for a row of the plane. Both arrays have room for whole blocks. The second one is
    /// only used in here.
    fn fill_row(&self, y: usize, output: &mut [i16], above: &mut [i16]) {
        let block_height = BLOCK_SIZE >> self.shifts.1;
        let (block, y) = (y / block_height, y % block_height);
        fill_row_of_blocks(self, block, y, output);
        if self.overlap && block > 0 && y < 2 >> self.shifts.1 {
            fill_row_of_blocks(self, block - 1, y + block_height, above);
            blend_rows(above, output, blend_weights(self.shifts.1)[y], self.range);
        }
    }
}

/// The weights of two blocks that overlap, for each distance from the edge.
fn blend_weights(shift: usize) -> [[i16; 2]; 4] {
    match shift {
        0 => [[27, 17], [17, 27], [0, 32], [0, 32]],
        _ => [[23, 22], [0, 32], [0, 32], [0, 32]],
    }
}

// All rows for these functions consist of whole blocks.
dispatch! {
    /// Puts together row `y` of a row of blocks. It can also be one of the rows that overlap with
    /// the next.
    fn fill_row_of_blocks(noise: &Noise, block: usize, y: usize, output: &mut [i16])
        = fill_row_of_blocks_with;

    /// Blends two rows of noise into the second one.
    fn blend_rows(above: &[i16], row: &mut [i16], weights: [i16; 2], range: NoiseRange)
        = blend_rows_with;

    /// The average of two luma samples for each color sample.
    fn average_pairs[T: Sample](luma: &[T], output: &mut [u16]) = average_pairs_with;

    /// Mixes a row of color samples into the luma samples.
    fn mix_brightness[T: Sample](
        brightness: &mut [u16],
        samples: &[T],
        mix: &ChromaMix,
        more_bits: u32,
    ) = mix_brightness_with;

    /// How strong the noise is for each brightness.
    fn find_strengths[T: Short](strength: &Strength, brightness: &[T], output: &mut [u16])
        = find_strengths_with;

    /// Adds the noise to a row of samples, and limits them.
    fn add_noise[T: Sample](
        samples: &[T],
        strengths: &[u16],
        noise: &[i16],
        strength: &Strength,
        output: &mut [T],
    ) = add_noise_with;
}

#[inline(always)]
fn fill_row_of_blocks_with<S: Simd>(
    simd: S,
    noise: &Noise,
    block: usize,
    y: usize,
    output: &mut [i16],
) {
    if noise.shifts.0 > 0 {
        fill_blocks::<_, { BLOCK_SIZE / 2 }>(simd.eight(), noise, block, y, output);
    } else {
        fill_blocks::<_, BLOCK_SIZE>(simd, noise, block, y, output);
    }
}

/// The same for blocks that are `W` samples wide.
#[inline(always)]
fn fill_blocks<S: Simd, const W: usize>(
    simd: S,
    noise: &Noise,
    block: usize,
    y: usize,
    output: &mut [i16],
) {
    let four = simd.four();
    let weights = four.load_line(blend_weights(noise.shifts.0).as_flattened());
    let rows = &noise.pattern.data()[y * noise.pattern.stride()..];
    let starts = &noise.starts[block][..];
    let mut before = four.shorts(0);
    for (output, &start) in output.chunks_exact_mut(W).zip(starts) {
        let values = &rows[start..][..W + 4];
        for x in (0..W).step_by(2 * S::LANES) {
            simd.load_line(&values[x..]).store_line(&mut output[x..]);
        }
        if noise.overlap {
            // No more than the first 2 change.
            let pairs = before.interleave(four.load_shorts::<_, 4>(values))[0];
            let sums = pairs.multiply_pairs(weights).offset(16).shift_right(5);
            noise.range.limit(sums.pack(sums)).store::<_, 4>(output);
            before = four.load_shorts::<_, 4>(&values[W..]);
        }
    }
    // There is no block before the first one.
    output[..4].copy_from_slice(&rows[starts[0]..][..4]);
}

#[inline(always)]
fn blend_rows_with<S: Simd>(
    simd: S,
    above: &[i16],
    row: &mut [i16],
    weights: [i16; 2],
    range: NoiseRange,
) {
    let weights = simd.short_pairs(weights[0], weights[1]);
    let step = 2 * S::LANES;
    for (row, above) in row.chunks_exact_mut(step).zip(above.chunks_exact(step)) {
        let [low, high] = simd.load_line(above).interleave(simd.load_line(row));
        let low = low.multiply_pairs(weights).offset(16).shift_right(5);
        let high = high.multiply_pairs(weights).offset(16).shift_right(5);
        range.limit(low.pack(high)).store_line(row);
    }
}

impl Strength {
    fn new(curve: &ScalingCurve, shift: u8, bit_depth: u8, limits: (i16, i16)) -> Self {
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
        let more_bits = u32::from(bit_depth - 8);
        let mut large_table = Box::new([0; MAX_VALUES]);
        for (pair, values) in table.windows(2).zip(large_table.chunks_exact_mut(1 << more_bits)) {
            let (start, end) = (i32::from(pair[0]), i32::from(pair[1]));
            for (distance, value) in (0..).zip(values) {
                *value = (start + round((end - start) * distance, more_bits)) as u8;
            }
        }
        Strength { table, large_table, more_bits, shift: shift.into(), limits }
    }
}

#[inline(always)]
fn find_strengths_with<S: Simd, T: Short>(
    simd: S,
    strength: &Strength,
    brightness: &[T],
    output: &mut [u16],
) {
    if !S::CAN_LOOK_UP {
        for (output, brightness) in output.iter_mut().zip(brightness) {
            let value = brightness.to_i16() as usize % MAX_VALUES;
            *output = strength.large_table[value].into();
        }
        return;
    }
    let more_bits = strength.more_bits;
    let step = 2 * S::LANES;
    for (output, brightness) in output.chunks_exact_mut(step).zip(brightness.chunks_exact(step)) {
        let brightness = simd.load_line(brightness);
        let pairs = simd.look_up(&strength.table, brightness.shift_right_unsigned(more_bits));
        let mut result = pairs.and(simd.shorts(0xFF));
        if more_bits > 0 {
            let distance = brightness.and(simd.shorts((1 << more_bits) - 1));
            let sum = (pairs.shift_right_unsigned(8) - result).multiply(distance);
            result = result + (sum + simd.shorts(1 << more_bits >> 1)).shift_right(more_bits);
        }
        result.store_line(output);
    }
}

#[inline(always)]
fn add_noise_with<S: Simd, T: Sample>(
    simd: S,
    samples: &[T],
    strengths: &[u16],
    noise: &[i16],
    strength: &Strength,
    output: &mut [T],
) {
    let &Strength { shift, limits: (min, max), .. } = strength;
    let factor = simd.shorts(1 << (15 - shift));
    let step = 2 * S::LANES;
    let noise = noise.chunks_exact(step).zip(strengths.chunks_exact(step));
    let input = samples.chunks_exact(step).zip(noise);
    for (output, (samples, (noise, strengths))) in output.chunks_exact_mut(step).zip(input) {
        let strengths = simd.load_line(strengths).multiply(factor);
        let noise = simd.load_line(noise).multiply_high(strengths);
        (simd.load_line(samples) + noise).clamp(min, max).store_line(output);
    }
}

#[inline(always)]
fn average_pairs_with<S: Simd, T: Sample>(simd: S, luma: &[T], output: &mut [u16]) {
    for (output, luma) in output.chunks_exact_mut(S::LANES).zip(luma.chunks_exact(2 * S::LANES)) {
        let sums = simd.load_line(luma).multiply_pairs(simd.shorts(1));
        sums.offset(1).shift_right(1).store_samples(output);
    }
}

#[inline(always)]
fn mix_brightness_with<S: Simd, T: Sample>(
    simd: S,
    brightness: &mut [u16],
    samples: &[T],
    mix: &ChromaMix,
    more_bits: u32,
) {
    let factors = simd.short_pairs(mix.luma as i16, mix.chroma as i16);
    let offset = simd.shorts((mix.offset << more_bits) as i16);
    let max = (256 << more_bits) - 1;
    let step = 2 * S::LANES;
    for (brightness, samples) in brightness.chunks_exact_mut(step).zip(samples.chunks_exact(step)) {
        let [low, high] = simd.load_line(brightness).interleave(simd.load_line(samples));
        let low = low.multiply_pairs(factors).shift_right(6);
        let high = high.multiply_pairs(factors).shift_right(6);
        (low.pack(high) + offset).clamp(0, max).store_line(brightness);
    }
}

/// Divides by a power of two and rounds to the nearest number.
fn round(value: i32, shift: u32) -> i32 {
    (value + (1 << shift >> 1)) >> shift
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random as TestRandom;
    use crate::simd::with_each_level;
    use std::array::from_fn;

    #[test]
    fn random_numbers() {
        let mut random = Random(1);
        // The lowest bit moves to the top.
        assert_eq!(random.bits(8), 0x80);
        assert_eq!(random.0, 0x8000);
        assert_eq!(random.bits(4), 4);
    }

    /// A pattern with random numbers.
    fn random_pattern(
        random: &mut TestRandom,
        shifts: (usize, usize),
        range: NoiseRange,
    ) -> Grid<i16> {
        let width = if shifts.0 > 0 { 44 } else { PATTERN_WIDTH };
        let height = if shifts.1 > 0 { 38 } else { PATTERN_HEIGHT };
        let count = (range.max - range.min + 1) as usize;
        let mut pattern = Grid::new(0..height, 0..width, 0);
        pattern.data_mut().fill_with(|| (range.min + random.below(count) as i32) as i16);
        pattern
    }

    #[test]
    fn blocks_overlap() {
        let mut random = TestRandom::new(1);
        let offsets = [[(0, 15), (15, 3), (7, 0)], [(3, 8), (0, 0), (15, 15)]].map(Vec::from);
        for (shifts, overlap) in [((0, 0), true), ((1, 0), true), ((1, 1), true), ((1, 1), false)] {
            let range = NoiseRange::new(10);
            let pattern = random_pattern(&mut random, shifts, range);
            let (block_width, block_height) = (32 >> shifts.0, 32 >> shifts.1);
            let start = |offset: usize, shift| [9 + 2 * offset, 6 + offset][shift];
            // The noise of a block, also where it overlaps with others.
            let value = |x: usize, y: usize, block: (usize, usize)| {
                let (x_offset, y_offset) = offsets[block.1][block.0];
                let (x, y) = (x - block.0 * block_width, y - block.1 * block_height);
                i32::from(pattern[(start(y_offset, shifts.1) + y, start(x_offset, shifts.0) + x)])
            };
            let blend = |before: i32, value: i32, distance: usize, shift: usize| {
                let weights = [[(27, 17), (17, 27)], [(23, 22), (0, 32)]][shift][distance];
                i32::from(range.clamp((before * weights.0 + value * weights.1 + 16) >> 5))
            };
            let row_of_blocks = |x: usize, y: usize, block_y: usize| {
                let (block_x, distance) = (x / block_width, x % block_width);
                let result = value(x, y, (block_x, block_y));
                if overlap && block_x > 0 && distance < 2 >> shifts.0 {
                    return blend(value(x, y, (block_x - 1, block_y)), result, distance, shifts.0);
                }
                result
            };
            let expected = |x: usize, y: usize| {
                let (block_y, distance) = (y / block_height, y % block_height);
                let result = row_of_blocks(x, y, block_y);
                if overlap && block_y > 0 && distance < 2 >> shifts.1 {
                    return blend(row_of_blocks(x, y, block_y - 1), result, distance, shifts.1);
                }
                result
            };
            let noise = Noise::new(pattern.clone(), &offsets, shifts, overlap, range);
            with_each_level(|| {
                for y in 0..2 * block_height {
                    let [mut row, mut above] = [[0; 96]; 2];
                    noise.fill_row(y, &mut row, &mut above);
                    for (x, &value) in row[..3 * block_width].iter().enumerate() {
                        assert_eq!(i32::from(value), expected(x, y), "{shifts:?} {x} {y}");
                    }
                }
            });
        }
    }

    /// Checks everything that happens to a row of samples, which may be one of a color plane.
    fn check_row<T: Sample>(bit_depth: u8, limits: (i16, i16), brightness: Brightness) {
        const WIDTH: usize = 3 * BLOCK_SIZE;
        let mut random = TestRandom::new(bit_depth.into());
        let range = NoiseRange::new(bit_depth);
        let curve = ScalingCurve::new(&[(20, 7), (33, 250), (34, 0), (100, 90), (251, 255)]);
        for shift in 8..=11 {
            let plane = PlaneNoise {
                noise: Noise::new(Grid::default(), &[], (1, 1), false, range),
                strength: Strength::new(&curve, shift, bit_depth, limits),
                brightness,
            };
            let values = 1 << bit_depth;
            let samples: [T; WIDTH] = from_fn(|_| T::new(random.below(values) as i32));
            let luma: [T; 2 * WIDTH] = from_fn(|_| T::new(random.below(values) as i32));
            let noise: [i16; WIDTH] = from_fn(|_| (range.min + random.below(values) as i32) as i16);
            let expected = |x: usize| {
                let average = (luma[2 * x].to_i32() + luma[2 * x + 1].to_i32() + 1) >> 1;
                let sample = samples[x].to_i32();
                let brightness = match brightness {
                    Brightness::Samples => sample,
                    Brightness::Luma => average,
                    Brightness::Mix(mix) => {
                        let sum = (average * mix.luma + sample * mix.chroma) >> 6;
                        (sum + (mix.offset << (bit_depth - 8))).clamp(0, values as i32 - 1)
                    }
                };
                // Between two entries of the table, the strength lies on a line.
                let more_bits = u32::from(bit_depth - 8);
                let (place, rest) = (brightness >> more_bits, brightness & ((1 << more_bits) - 1));
                let [start, end] =
                    [0, 1].map(|i| i32::from(plane.strength.table[place as usize + i]));
                let strength = start + round((end - start) * rest, more_bits);
                let noise = round(i32::from(noise[x]) * strength, shift.into());
                (sample + noise).clamp(limits.0.into(), limits.1.into())
            };
            with_each_level(|| {
                let mut output = [T::default(); WIDTH];
                let mut scratch = [(); 2].map(|_| vec![0; WIDTH]);
                plane.add_to_blocks(&samples, &luma, &noise, &mut scratch, &mut output);
                for (x, output) in output.iter().enumerate() {
                    assert_eq!(output.to_i32(), expected(x), "{bit_depth} {shift} {x}");
                }
            });
        }
    }
    #[test]
    fn samples_get_noise() {
        let mix = Brightness::Mix(ChromaMix { chroma: 90, luma: -77, offset: 130 });
        let other_mix = Brightness::Mix(ChromaMix { chroma: -128, luma: 127, offset: -256 });
        for brightness in [Brightness::Samples, Brightness::Luma, mix, other_mix] {
            check_row::<u8>(8, (0, 255), brightness);
            check_row::<u16>(8, (16, 240), brightness);
            check_row::<u16>(10, (64, 940), brightness);
            check_row::<u16>(12, (0, 4095), brightness);
        }
    }

    #[test]
    fn noise_depends_on_neighbors() {
        let mut random = TestRandom::new(1);
        let range = NoiseRange::new(8);
        for lag in 0..=3 {
            let grain = FilmGrain { lag, coefficient_shift: 7, ..white_grain() };
            let count = 2 * lag * (lag + 1);
            let coefficients: Vec<_> = (0..count).map(|_| random.below(41) as i8 - 20).collect();
            let start = random_pattern(&mut random, (1, 1), range);
            let mut pattern = start.clone();
            let more = |y: usize, x: usize| (y * x) as i32;
            filter_noise(&mut pattern, &grain, &coefficients, range, |y, sums| {
                for (x, sum) in (BORDER..).zip(sums) {
                    *sum += more(y, x);
                }
            });
            for y in 0..38 {
                for x in 0..44 {
                    let mut expected = start[(y, x)];
                    if y >= BORDER && (BORDER..44 - BORDER).contains(&x) {
                        let mut places = (y - lag..=y)
                            .flat_map(|row| (x - lag..=x + lag).map(move |column| (row, column)));
                        let products = coefficients.iter().map(|&coefficient| {
                            i32::from(coefficient) * i32::from(pattern[places.next().unwrap()])
                        });
                        let sum = products.sum::<i32>() + more(y, x);
                        expected = range.clamp(i32::from(expected) + round(sum, 7));
                    }
                    assert_eq!(pattern[(y, x)], expected, "{lag} {y} {x}");
                }
            }
        }
    }
}
