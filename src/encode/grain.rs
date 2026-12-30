//! Finds out how much noise a video or an image loses, so that decoders can add new noise that looks
//! alike.
//!
//! Noise is hard to tell from fine details, except where there is nothing else to see. So this
//! looks at the smoothest squares for each brightness.

use super::frame::Original;
use crate::frame::Picture;
use crate::grain::{pattern_deviation, white_grain};
use crate::grid::Grid;
use crate::header::{ChromaMix, FilmGrain, ScalingCurve};
use crate::threads::Threads;
use std::f32::consts::PI;

/// The width and height of the squares, in samples of each plane.
const SIZE: usize = 16;
const AREA: usize = SIZE * SIZE;

/// Where each range of brightness ends, in luma samples with 8 bits. Dark parts have more ranges,
/// because noise is easier to see there and depends more on the brightness. A curve for a color plane
/// has room for one more point.
const RANGES: [f32; 9] = [20.0, 26.0, 36.0, 52.0, 76.0, 108.0, 148.0, 196.0, 256.0];

/// One of so many squares in a range counts as smooth, but at least `MIN_SMOOTH` do. Ranges with less
/// than twice as many squares tell too little.
const SMOOTH_SHARE: usize = 20;
const MIN_SMOOTH: usize = 6;

/// How much smaller the average variance of the smoothest squares is than that of all of them, if
/// they show nothing but noise.
const SMOOTH_FACTOR: f32 = 0.8;

/// The same for the variance that got lost. It is closer to 1, because in many images, the smoothest
/// squares are not those that have the least noise by chance.
const LOST_FACTOR: f32 = 0.9;

/// Squares with more variance than this, compared with their fine details and with the purest noise
/// in the frame, have something else in them.
const MAX_RATIO: f32 = 1.5;

/// Nobody sees noise with a smaller standard deviation, in samples with 8 bits.
const MIN_DEVIATION: f32 = 0.2;

/// How many rows and columns before a sample tell something about its noise.
const LAG: usize = 3;
const COEFFICIENTS: usize = 2 * LAG * (LAG + 1);

/// How much noise a scene has.
#[derive(Clone, Debug)]
pub(super) struct Noise {
    planes: Vec<PlaneNoise>,
    /// The share of the lost noise that should come back.
    amount: f32,
}

#[derive(Clone, Debug)]
struct PlaneNoise {
    /// What is known about the ranges of brightness with enough squares.
    levels: Vec<Level>,
    /// How much samples have in common with those around them, on average for squares with a variance
    /// of 1.
    products: Products,
}

/// What is missing in a plane.
struct LostNoise {
    /// The brightness of each range, and the variance.
    levels: Vec<(f32, f32)>,
    /// The same as for `PlaneNoise`.
    products: Products,
}

/// The noise in a range of brightness.
#[derive(Clone, Debug)]
struct Level {
    brightness: f32,
    variance: f32,
    /// The smooth squares in the first frame.
    smooth: Vec<Smooth>,
    /// Whether they show nothing but noise.
    is_pure: bool,
}

/// What is known about a smooth square.
#[derive(Clone, Copy, Debug)]
struct Smooth {
    place: (usize, usize),
    variance: f32,
    details: f32,
}

/// A part of a plane, without its average and slope.
struct Square {
    place: (usize, usize),
    /// The average of the luma samples.
    brightness: f32,
    variance: f32,
    /// See `fine_details`.
    details: f32,
    rest: [f32; AREA],
}

impl Noise {
    /// Measures the noise in some frames of a scene. The one that is encoded comes first. `amount`
    /// is how much of it should come back, in percent.
    pub fn find(frames: &[&Original], amount: u8, threads: &Threads) -> Self {
        let measure = |plane: usize| PlaneNoise::find(frames, plane, threads);
        let planes = (0..frames[0].planes().len()).map(measure).collect();
        Noise { planes, amount: f32::from(amount) / 100.0 }
    }

    /// Describes the noise that is missing in the first frame after it was encoded. `planes` are
    /// what the decoder gets.
    pub fn missing_in(&self, planes: &[Grid<u16>], original: &Picture) -> FilmGrain {
        let mut grain = FilmGrain {
            // With chroma curves only, there would be noise in colors, but not in luma.
            luma_curve: ScalingCurve::new(&[(0, 0)]),
            chroma_curves: [ScalingCurve::new(&[(0, 0)]); 2],
            scaling_shift: 11,
            lag: LAG,
            coefficient_shift: 7,
            chroma_mix: [ChromaMix { chroma: 0, luma: 64, offset: 0 }; 2],
            overlap: true,
            limited_range: !original.color.full_range,
            ..FilmGrain::default()
        };
        let bit_depth = original.bit_depth;
        for (index, noise) in self.planes.iter().enumerate() {
            let lost = noise.lost_in(&planes[index], bit_depth);
            let strength = |&(brightness, variance): &(f32, f32)| {
                (brightness, before_rounding(variance.sqrt() * self.amount, bit_depth))
            };
            let strengths: Vec<(f32, f32)> = lost.levels.iter().map(strength).collect();
            if strengths.iter().all(|&(_, strength)| strength < MIN_DEVIATION) {
                continue;
            }
            // Where most of the noise is still there, what is missing can be too different from noise
            // for a filter. And if the noise was measured badly, it can grow without end.
            let filters = [&lost.products, &noise.products, &Products::default()];
            let shifts = original.shifts(index);
            let white = pattern_deviation(&white_grain(), index, shifts, bit_depth);
            let mut deviation = white;
            for products in filters {
                let coefficients = to_integers(&products.coefficients(), grain.coefficient_shift);
                match index {
                    0 => grain.luma_coefficients = coefficients,
                    _ => grain.chroma_coefficients[index - 1][..COEFFICIENTS]
                        .copy_from_slice(&coefficients),
                }
                deviation = pattern_deviation(&grain, index, shifts, bit_depth);
                if (0.5 * white..3.0 * white).contains(&deviation) {
                    break;
                }
            }
            let unit = f32::from(1u16 << grain.scaling_shift) / deviation;
            let curve = strength_curve(&strengths, unit, grain.limited_range);
            match index {
                0 => grain.luma_curve = curve,
                _ => grain.chroma_curves[index - 1] = curve,
            }
            grain.apply = true;
        }
        if original.layout.planes() == 1 {
            grain.chroma_curves = Default::default();
            grain.chroma_mix = Default::default();
        }
        if grain.apply {
            grain
        } else {
            FilmGrain::default()
        }
    }
}

/// The points of a curve. Black has no noise, so that it does not appear in black bars.
fn strength_curve(strengths: &[(f32, f32)], unit: f32, limited_range: bool) -> ScalingCurve {
    let black = if limited_range { 16 } else { 0 };
    let mut points = vec![(black, 0)];
    for &(place, strength) in strengths {
        let place = (place as u8).max(black + 2);
        if points.last().is_some_and(|last| last.0 < place) {
            points.push((place, (strength * unit).round().min(255.0) as u8));
        }
    }
    ScalingCurve::new(&points)
}

/// Grain is rounded to whole samples. This makes it a bit stronger, but very weak grain disappears.
/// Gives the standard deviation that leads to the wanted one, both in samples with 8 bits.
fn before_rounding(wanted: f32, bit_depth: u8) -> f32 {
    let wanted = wanted * unit(bit_depth);
    // The variance of rounded noise with a normal distribution, from the first terms of a series
    let after = |deviation: f32| {
        let variance = deviation * deviation;
        let term = |number: f32| {
            let factor = 2.0 * (PI * number).powi(2);
            (4.0 * variance + 2.0 / factor) * (-factor * variance).exp()
        };
        variance + 1.0 / 12.0 - term(1.0) + term(2.0) - term(3.0)
    };
    let (mut low, mut high) = (0.0, wanted.max(0.5));
    for _ in 0..12 {
        let middle = (low + high) / 2.0;
        match after(middle) < wanted * wanted {
            true => low = middle,
            false => high = middle,
        }
    }
    low / unit(bit_depth)
}

/// Rounds the coefficients of a filter. They have to fit into 8 bits.
fn to_integers(coefficients: &[f32; COEFFICIENTS], shift: u8) -> [i8; COEFFICIENTS] {
    let unit = f32::from(1u16 << shift);
    coefficients.map(|value| (value * unit).round().clamp(-127.0, 127.0) as i8)
}

impl PlaneNoise {
    fn find(frames: &[&Original], plane: usize, threads: &Threads) -> Self {
        let height = {
            let shift = frames[0].picture.shifts(plane).1;
            frames[0].picture.size.height >> shift
        };
        let places = (0..frames.len()).flat_map(|f| (0..height / SIZE).map(move |row| (f, row)));
        let squares = threads.in_parallel(places.collect(), |(frame, row)| {
            let squares = squares_in_row(frames[frame], plane, row);
            squares.map(|square| (frame, square)).collect::<Vec<_>>()
        });
        let mut ranges: Vec<Vec<(usize, Square)>> = RANGES.iter().map(|_| Vec::new()).collect();
        for (frame, square) in squares.into_iter().flatten() {
            let range = RANGES.iter().position(|&end| square.brightness < end);
            ranges[range.unwrap_or(RANGES.len() - 1)].push((frame, square));
        }
        ranges.retain(|squares| squares.len() >= 2 * MIN_SMOOTH);
        for squares in &mut ranges {
            squares.sort_by(|a, b| a.1.variance.total_cmp(&b.1.variance));
            squares.truncate((squares.len() / SMOOTH_SHARE).max(MIN_SMOOTH));
        }
        // Noise has about the same pattern everywhere, so its variance is always the same multiple
        // of its fine details. Texture and blurred shapes have fewer of those.
        let ratio = |squares: &Vec<(usize, Square)>| {
            average(squares, |square| square.variance) / average(squares, |square| square.details)
        };
        let lowest = ranges.iter().map(ratio).fold(f32::MAX, f32::min);
        let mut products = Products::default();
        let mut levels = Vec::new();
        for squares in &ranges {
            let is_pure = ratio(squares) < MAX_RATIO * lowest;
            if is_pure {
                squares.iter().for_each(|(_, square)| products.add(&square.rest, square.variance));
            }
            let in_first = squares.iter().filter(|(frame, _)| *frame == 0);
            let smooth = in_first.map(|(_, square)| {
                let &Square { place, variance, details, .. } = square;
                Smooth { place, variance, details }
            });
            levels.push(Level {
                brightness: average(squares, |square| square.brightness),
                variance: average(squares, |square| square.details) * lowest / SMOOTH_FACTOR,
                smooth: smooth.collect(),
                is_pure,
            });
        }
        PlaneNoise { levels, products }
    }

    /// Compares the first frame with what it is after encoding.
    fn lost_in(&self, samples: &Grid<u16>, bit_depth: u8) -> LostNoise {
        let mut kept = Products::default();
        let level = |level: &Level| {
            let (mut before, mut details_before) = (0.0, 0.0);
            let (mut after, mut details_after) = (0.0, 0.0);
            for square in &level.smooth {
                let (rest, variance) = rest_of(samples, square.place, bit_depth);
                before += square.variance;
                details_before += square.details;
                after += variance;
                details_after += fine_details(&rest);
                if level.is_pure {
                    kept.add(&rest, square.variance);
                }
            }
            if level.smooth.is_empty() {
                return (level.brightness, level.variance);
            }
            // Coarse noise survives more often than fine noise. And where there is something else than
            // noise, not everything that gets lost should be replaced by noise.
            let lost = (before - after) / level.smooth.len() as f32 / LOST_FACTOR;
            let lost_noise = level.variance * (1.0 - details_after / details_before);
            (level.brightness, lost.min(lost_noise).max(0.0))
        };
        let levels = self.levels.iter().map(level).collect();
        LostNoise { levels, products: self.products.without(&kept) }
    }
}

/// The average of a value of some squares.
fn average(squares: &[(usize, Square)], value: impl Fn(&Square) -> f32) -> f32 {
    squares.iter().map(|(_, square)| value(square)).sum::<f32>() / squares.len() as f32
}

/// The size of a step between samples with 8 bits.
fn unit(bit_depth: u8) -> f32 {
    f32::from(1u16 << (bit_depth - 8))
}

/// The squares in a row of a plane, except for those that are completely flat. Those are drawn or
/// black, so they tell nothing about the noise elsewhere.
fn squares_in_row(
    original: &Original,
    plane: usize,
    row: usize,
) -> impl Iterator<Item = Square> + '_ {
    let picture = &original.picture;
    let (shift_x, shift_y) = picture.shifts(plane);
    let columns = (picture.size.width >> shift_x) / SIZE;
    (0..columns).filter_map(move |column| {
        let place = (row * SIZE, column * SIZE);
        let (rest, variance) = rest_of(&original.planes()[plane], place, picture.bit_depth);
        let luma = &original.planes()[0];
        let columns = place.1 << shift_x..(place.1 + SIZE) << shift_x;
        let rows = place.0 << shift_y..(place.0 + SIZE) << shift_y;
        let sum: u32 = rows
            .map(|y| luma.row(y, columns.clone()).iter().map(|&s| u32::from(s)).sum::<u32>())
            .sum();
        let brightness =
            sum as f32 / (AREA << (shift_x + shift_y)) as f32 / unit(picture.bit_depth);
        let details = fine_details(&rest);
        (details > 0.001).then_some(Square { place, brightness, variance, details, rest })
    })
}

/// What is left of a square without its average and slope, and the variance of this. All values are
/// for samples with 8 bits.
fn rest_of(samples: &Grid<u16>, (y, x): (usize, usize), bit_depth: u8) -> ([f32; AREA], f32) {
    let mut rest = [0.0; AREA];
    for (row, output) in rest.chunks_exact_mut(SIZE).enumerate() {
        for (output, &sample) in output.iter_mut().zip(samples.row(y + row, x..x + SIZE)) {
            *output = f32::from(sample) / unit(bit_depth);
        }
    }
    let middle = (SIZE - 1) as f32 / 2.0;
    let position = |i: usize| ((i % SIZE) as f32 - middle, (i / SIZE) as f32 - middle);
    let (mut sum, mut slope_x, mut slope_y) = (0.0, 0.0, 0.0);
    for (i, &value) in rest.iter().enumerate() {
        let (x, y) = position(i);
        sum += value;
        slope_x += value * x;
        slope_y += value * y;
    }
    // The sum of the squares of all positions
    let scale = (AREA * (AREA - 1)) as f32 / 12.0;
    let (average, slope_x, slope_y) = (sum / AREA as f32, slope_x / scale, slope_y / scale);
    let mut squares = 0.0;
    for (i, value) in rest.iter_mut().enumerate() {
        let (x, y) = position(i);
        *value -= average + slope_x * x + slope_y * y;
        squares += value.powi(2);
    }
    // Three numbers have been taken out.
    (rest, squares / (AREA - 3) as f32)
}

/// How much the samples of a square differ from what those around them suggest. For noise where they
/// have nothing to do with each other, this is the variance.
fn fine_details(rest: &[f32; AREA]) -> f32 {
    let mut sum = 0.0;
    for rows in rest.windows(2 * SIZE + 3).enumerate().filter(|(i, _)| i % SIZE < SIZE - 2) {
        let sides = |i: usize| rows.1[i] - 2.0 * rows.1[i + 1] + rows.1[i + 2];
        sum += (sides(0) - 2.0 * sides(SIZE) + sides(2 * SIZE)).powi(2);
    }
    sum / (36 * (SIZE - 2) * (SIZE - 2)) as f32
}

/// The places that a sample can depend on: rows above, and then those before it in the same row.
fn neighbors() -> impl Iterator<Item = (usize, isize)> {
    let lag = LAG as isize;
    let above = (1..=LAG).rev().flat_map(move |up| (-lag..=lag).map(move |x| (up, x)));
    above.chain((-lag..0).map(|x| (0, x)))
}

/// How much samples have in common with others at each distance: down by up to `LAG` rows, and up to
/// `2 * LAG` columns to each side. These are sums for some squares.
#[derive(Clone, Debug, Default)]
struct Products {
    sums: [[f32; 4 * LAG + 1]; LAG + 1],
    count: usize,
}

impl Products {
    /// Adds a square without its average and slope, as if the original had a variance of 1.
    fn add(&mut self, rest: &[f32; AREA], variance: f32) {
        self.count += 1;
        for (down, products) in self.sums.iter_mut().enumerate() {
            for (x, product) in products.iter_mut().enumerate() {
                let right = x as isize - 2 * LAG as isize;
                let start = right.min(0).unsigned_abs();
                let length = SIZE - right.unsigned_abs();
                let mut sum = 0.0;
                for row in 0..SIZE - down {
                    let from = &rest[row * SIZE + start..][..length];
                    let to = (row + down) * SIZE + start.wrapping_add_signed(right);
                    let to = &rest[to..][..length];
                    sum += from.iter().zip(to).map(|(a, b)| a * b).sum::<f32>();
                }
                *product += sum / ((SIZE - down) * length) as f32 / variance;
            }
        }
    }

    /// What is left without the average of others.
    fn without(&self, others: &Products) -> Products {
        let mut left = self.clone();
        let share = self.count as f32 / others.count.max(1) as f32;
        for (sum, other) in left.sums.iter_mut().flatten().zip(others.sums.iter().flatten()) {
            *sum -= other * share;
        }
        left
    }

    fn at(&self, down: isize, right: isize) -> f32 {
        let (down, right) = if down < 0 { (-down, -right) } else { (down, right) };
        self.sums[down as usize][(right + 2 * LAG as isize) as usize]
    }

    /// Finds the filter that predicts samples best from the ones before them.
    fn coefficients(&self) -> [f32; COEFFICIENTS] {
        let places: Vec<(usize, isize)> = neighbors().collect();
        let mut rows = [[0.0; COEFFICIENTS + 1]; COEFFICIENTS];
        for (i, (row, a)) in rows.iter_mut().zip(&places).enumerate() {
            for (value, b) in row.iter_mut().zip(&places) {
                *value = self.at(a.0 as isize - b.0 as isize, b.1 - a.1);
            }
            // This keeps the filter from growing out of small differences.
            row[i] = row[i] * 1.02 + f32::MIN_POSITIVE;
            row[COEFFICIENTS] = self.at(a.0 as isize, -a.1);
        }
        solve(rows)
    }
}

/// Solves linear equations. Each row has the factors, and then the result.
fn solve<const N: usize, const M: usize>(mut rows: [[f32; M]; N]) -> [f32; N] {
    for i in 0..N {
        let size = |&row: &usize| rows[row][i].abs();
        let largest = (i..N).max_by(|a, b| size(a).total_cmp(&size(b))).unwrap_or(i);
        rows.swap(i, largest);
        if rows[i][i].abs() < 1e-6 {
            return [0.0; N];
        }
        let pivot = rows[i];
        for (other, row) in rows.iter_mut().enumerate() {
            let factor = row[i] / pivot[i];
            if other != i {
                row.iter_mut().zip(&pivot).for_each(|(value, &p)| *value -= factor * p);
            }
        }
    }
    std::array::from_fn(|i| rows[i][N] / rows[i][i])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::frame::Frame;
    use crate::header::{ChromaLayout, ColorInfo};

    /// A frame that gets brighter from the left to the right, with noise that is stronger in the
    /// dark half. Its color planes have weaker noise.
    fn noisy_frame(strengths: [f32; 2]) -> Frame {
        let (width, height) = (512, 256);
        let mut random = Random::new(1);
        let mut noise = |strength: f32| {
            let sum: usize = (0..12).map(|_| random.below(1001)).sum();
            (sum as f32 / 1000.0 - 6.0) * strength
        };
        let luma: Vec<u16> = (0..width * height)
            .map(|i| {
                let x = i % width;
                let value = 60.0 + x as f32 / 4.0 + noise(strengths[usize::from(x >= width / 2)]);
                (4.0 * value).round() as u16
            })
            .collect();
        let mut color = || -> Vec<u16> {
            (0..width * height / 4)
                .map(|_| (4.0 * (128.0 + noise(strengths[0] / 2.0))).round() as u16)
                .collect()
        };
        let planes = [luma, color(), color()];
        let planes = planes.each_ref().map(Vec::as_slice);
        let (layout, color) = (ChromaLayout::Yuv420, ColorInfo::default());
        Frame::new(width, height, 10, layout, color, &planes).unwrap()
    }

    fn missing_noise(frame: &Frame, left: &Frame, amount: u8) -> FilmGrain {
        let threads = &Threads::new(2);
        let [frame, left] = [frame, left].map(|frame| Original::new(frame, threads));
        Noise::find(&[&frame], amount, threads).missing_in(left.planes(), &frame.picture)
    }

    /// The standard deviation of the grain at a brightness.
    fn strength(grain: &FilmGrain, plane: usize, brightness: u8) -> f32 {
        let curve = if plane == 0 { &grain.luma_curve } else { &grain.chroma_curves[plane - 1] };
        let distance = |point: &&(u8, u8)| point.0.abs_diff(brightness);
        let nearest = curve.points().iter().min_by_key(distance).unwrap();
        let shifts = if plane == 0 { (0, 0) } else { (1, 1) };
        let deviation = pattern_deviation(grain, plane, shifts, 10);
        f32::from(nearest.1) * deviation / f32::from(1u16 << grain.scaling_shift)
    }

    #[test]
    fn grain_is_as_strong_as_the_lost_noise() {
        let (noisy, smooth) = (noisy_frame([2.0, 1.0]), noisy_frame([0.0; 2]));
        for amount in [100, 50] {
            let grain = missing_noise(&noisy, &smooth, amount);
            assert!(grain.apply);
            for (plane, brightness, expected) in [(0, 80, 2.0), (0, 170, 1.0), (1, 90, 1.0)] {
                let expected = expected * f32::from(amount) / 100.0;
                let found = strength(&grain, plane, brightness);
                assert!((found / expected - 1.0).abs() < 0.15, "{found} instead of {expected}");
            }
        }
    }

    /// Weak grain of 8-bit frames would be too strong, because it is rounded.
    #[test]
    fn rounding_changes_the_strength() {
        let mut random = Random::new(1);
        let normal: Vec<f32> = (0..40_000)
            .map(|_| (0..12).map(|_| random.below(1001)).sum::<usize>() as f32 / 1000.0 - 6.0)
            .collect();
        for wanted in [0.2, 0.3, 0.5, 1.0, 3.0] {
            for bit_depth in [8, 10] {
                let (deviation, unit) = (before_rounding(wanted, bit_depth), unit(bit_depth));
                let rounded = normal.iter().map(|value| (value * deviation * unit).round() / unit);
                let variance = rounded.map(|value| value * value).sum::<f32>();
                let found = (variance / normal.len() as f32).sqrt();
                assert!((found / wanted - 1.0).abs() < 0.05, "{found} instead of {wanted}");
            }
        }
        assert!(before_rounding(0.0, 8) < 0.15);
    }

    /// Encoding often removes only fine noise. The rest must not be added again.
    #[test]
    fn coarse_noise_that_is_left_is_not_added() {
        let mut random = Random::new(1);
        // Each number is for 4x4 samples, or 1 brightness level with 8 bits.
        let coarse: Vec<u16> = (0..64 * 128).map(|_| 4 * random.below(6) as u16).collect();
        let [noisy, left] = [1.0, 0.0].map(|strength| {
            let frame = noisy_frame([strength; 2]);
            let mut planes: Vec<Vec<u16>> =
                frame.planes().map(|plane| plane.rows().flatten().copied().collect()).collect();
            for (i, sample) in planes[0].iter_mut().enumerate() {
                *sample += coarse[i / 512 / 4 * 128 + i % 512 / 4];
            }
            let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
            let (layout, color) = (ChromaLayout::Yuv420, ColorInfo::default());
            Frame::new(512, 256, 10, layout, color, &planes).unwrap()
        });
        let found = strength(&missing_noise(&noisy, &left, 100), 0, 110);
        assert!((found - 1.0).abs() < 0.15, "{found} instead of 1");
    }

    #[test]
    fn nothing_is_added_without_a_loss() {
        let (noisy, smooth) = (noisy_frame([2.0, 1.0]), noisy_frame([0.0; 2]));
        assert!(!missing_noise(&noisy, &noisy, 100).apply);
        assert!(!missing_noise(&smooth, &smooth, 100).apply);
    }

    /// Noise that depends on the sample to the left gives a filter that does the same.
    #[test]
    fn filters_are_found() {
        let mut random = Random::new(1);
        let mut products = Products::default();
        for _ in 0..400 {
            let mut rest = [0.0; AREA];
            for row in rest.chunks_exact_mut(SIZE) {
                let mut last = 0.0;
                // The first ones let the noise reach its usual strength.
                for i in 0..3 * SIZE {
                    last = 0.5 * last + random.below(1001) as f32 / 500.0 - 1.0;
                    row[i % SIZE] = last;
                }
            }
            let variance = rest.iter().map(|value| value * value).sum::<f32>() / AREA as f32;
            products.add(&rest, variance);
        }
        let coefficients = products.coefficients();
        assert!((coefficients[COEFFICIENTS - 1] - 0.5).abs() < 0.05, "{coefficients:?}");
        assert!(coefficients[..COEFFICIENTS - 1].iter().all(|c| c.abs() < 0.05));
    }
}
