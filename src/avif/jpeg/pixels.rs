//! Turning the coefficients of a JPEG file into pixels.

use super::headers::Frame;
use super::scan::{Block, Coefficients, Plane};
use crate::avif::{Options, Upsampling};
use crate::threads::Threads;

/// Makes the pixels, with 1 or 3 channels.
///
/// All numbers are rounded as in libjpeg, so that the result is the same as in most programs.
pub(super) fn draw(
    coefficients: &Coefficients,
    frame: &Frame,
    is_rgb: bool,
    options: &Options,
) -> Vec<u8> {
    let threads = &Threads::new(options.threads);
    let planes: Vec<_> =
        coefficients.planes.iter().map(|plane| transform(plane, threads)).collect();
    let mut planes: Vec<_> = planes
        .into_iter()
        .zip(&coefficients.planes)
        .zip(&frame.components)
        .map(|((samples, plane), component)| {
            let factors = [0, 1].map(|i| frame.max_blocks[i] / component.blocks[i]);
            Samples {
                samples,
                stride: plane.stride * 8,
                size: [plane.width, plane.height],
                factors,
            }
        })
        .collect();
    if let [plane] = &mut planes[..] {
        let mut output = vec![0; frame.width * frame.height];
        for (output, row) in
            output.chunks_exact_mut(frame.width).zip(plane.samples.chunks_exact(plane.stride))
        {
            output.copy_from_slice(&row[..frame.width]);
        }
        return output;
    }

    let mut output = vec![0; frame.width * frame.height * 3];
    threads.fill_rows(&mut output, frame.width * 3, 16, |y, output| {
        let rows = [0, 1, 2].map(|i| planes[i].row(y, frame.width, options.upsampling));
        let pixels = output.chunks_exact_mut(3).zip(&rows[0]).zip(&rows[1]).zip(&rows[2]);
        for (((pixel, &a), &b), &c) in pixels {
            pixel.copy_from_slice(&if is_rgb { [a, b, c] } else { to_rgb(a, b, c) });
        }
    });
    output
}

/// Turns luma and color differences into red, green and blue.
#[inline]
fn to_rgb(luma: u8, blue: u8, red: u8) -> [u8; 3] {
    let (luma, blue, red) = (i32::from(luma), i32::from(blue) - 128, i32::from(red) - 128);
    // The factors 1.402, 0.34414, 0.71414 and 1.772, multiplied by 65536
    let to_red = (91881 * red + 32768) >> 16;
    let to_green = (-22554 * blue - 46802 * red + 32768) >> 16;
    let to_blue = (116_130 * blue + 32768) >> 16;
    [to_red, to_green, to_blue].map(|difference| (luma + difference).clamp(0, 255) as u8)
}

/// The samples of a plane, and how much smaller it is than the image.
struct Samples {
    samples: Vec<u8>,
    stride: usize,
    size: [usize; 2],
    factors: [usize; 2],
}

impl Samples {
    /// Makes a row with as many samples as the image has.
    fn row(&self, y: usize, width: usize, upsampling: Upsampling) -> Vec<u8> {
        let [factor_x, factor_y] = self.factors;
        let row = |y: usize| &self.samples[y * self.stride..][..self.size[0]];
        let center = row(y / factor_y);
        let is_smooth = upsampling == Upsampling::Bilinear && factor_x.max(factor_y) == 2;
        // A sample counts three times as much as the next one on the other side.
        let is_mixed = [factor_x, factor_y].map(|factor| factor == 2 && is_smooth);
        let is_upper = y % 2 == 0;
        let sums: Vec<i32> = if is_mixed[1] {
            let other = if is_upper { (y / 2).saturating_sub(1) } else { y / 2 + 1 };
            let other = row(other.min(self.size[1] - 1));
            center.iter().zip(other).map(|(&a, &b)| 3 * i32::from(a) + i32::from(b)).collect()
        } else {
            center.iter().map(|&a| a.into()).collect()
        };
        // Halves are rounded up and down in turns.
        let (shift, halves) = match is_mixed {
            [false, false] => (0, [0, 0]),
            [true, false] => (2, [1, 2]),
            [false, true] => (2, if is_upper { [1, 1] } else { [2, 2] }),
            [true, true] => (4, [8, 7]),
        };
        if !is_mixed[0] {
            let samples = sums.iter().map(|sum| ((sum + halves[0]) >> shift) as u8);
            return match factor_x {
                1 => samples.collect(),
                _ => samples
                    .flat_map(|sample| std::iter::repeat_n(sample, factor_x))
                    .take(width)
                    .collect(),
            };
        }
        let mut output = Vec::with_capacity(sums.len() * 2);
        for (i, &sum) in sums.iter().enumerate() {
            let left = sums[i.saturating_sub(1)];
            let right = sums[(i + 1).min(sums.len() - 1)];
            output.push(((3 * sum + left + halves[0]) >> shift) as u8);
            output.push(((3 * sum + right + halves[1]) >> shift) as u8);
        }
        output.truncate(width);
        output
    }
}

/// Makes the samples of all blocks of a plane.
fn transform(plane: &Plane, threads: &Threads) -> Vec<u8> {
    let quantization = plane.quantization.unwrap_or([1; 64]).map(i32::from);
    let mut samples = vec![0; plane.blocks.len() * 64];
    threads.fill_rows(&mut samples, plane.stride * 64, 1, |y, output| {
        let blocks = &plane.blocks[y * plane.stride..][..plane.stride];
        for (x, block) in blocks.iter().enumerate() {
            let block = transform_block(block, &quantization);
            for (row, line) in block.chunks_exact(8).zip(output.chunks_exact_mut(plane.stride * 8))
            {
                line[x * 8..][..8].copy_from_slice(row);
            }
        }
    });
    samples
}

/// The bits after the point of the factors, and those that are kept between the two steps.
const FACTOR_BITS: u32 = 13;
const KEPT_BITS: u32 = 2;

/// The inverse transform of a block, exactly as in the slow and precise version of libjpeg.
fn transform_block(block: &Block, quantization: &[i32; 64]) -> [u8; 64] {
    // Files without damage never reach these limits. They only prevent overflows.
    const LIMITS: [i32; 2] = [16383, 20000];
    if block[1..].iter().all(|&coefficient| coefficient == 0) {
        let average = (i32::from(block[0]) * quantization[0]).clamp(-LIMITS[0], LIMITS[0]);
        return [(((average + 4) >> 3) + 128).clamp(0, 255) as u8; 64];
    }
    let mut values = [0; 64];
    for x in 0..8 {
        let column = [0, 1, 2, 3, 4, 5, 6, 7].map(|y| {
            let i = y * 8 + x;
            (i32::from(block[i]) * quantization[i]).clamp(-LIMITS[0], LIMITS[0])
        });
        for (y, value) in transform_line(column, FACTOR_BITS - KEPT_BITS).into_iter().enumerate() {
            values[y * 8 + x] = value.clamp(-LIMITS[1], LIMITS[1]);
        }
    }
    let mut output = [0; 64];
    for (output, row) in output.as_chunks_mut::<8>().0.iter_mut().zip(values.as_chunks::<8>().0) {
        let row = transform_line(*row, FACTOR_BITS + KEPT_BITS + 3);
        *output = row.map(|value| (value + 128).clamp(0, 255) as u8);
    }
    output
}

/// The inverse transform of 8 values. The results are divided by a power of two.
#[inline(always)]
fn transform_line(v: [i32; 8], shift: u32) -> [i32; 8] {
    /// Turns a factor into a whole number.
    const fn factor(value: f64) -> i32 {
        (value * (1 << FACTOR_BITS) as f64 + 0.5) as i32
    }
    let sum = (v[2] + v[6]) * const { factor(0.541_196_100) };
    let low = sum - v[6] * const { factor(1.847_759_065) };
    let high = sum + v[2] * const { factor(0.765_366_865) };
    let [plus, minus] = [v[0] + v[4], v[0] - v[4]].map(|value| value << FACTOR_BITS);
    let even = [plus + high, minus + low, minus - low, plus - high];

    let all = (v[7] + v[3] + v[5] + v[1]) * const { factor(1.175_875_602) };
    let a = (v[7] + v[1]) * const { factor(0.899_976_223) };
    let b = (v[5] + v[3]) * const { factor(2.562_915_447) };
    let c = all - (v[7] + v[3]) * const { factor(1.961_570_560) };
    let d = all - (v[5] + v[1]) * const { factor(0.390_180_644) };
    let odd = [
        v[1] * const { factor(1.501_321_110) } - a + d,
        v[3] * const { factor(3.072_711_026) } - b + c,
        v[5] * const { factor(2.053_119_869) } - b + d,
        v[7] * const { factor(0.298_631_336) } - a + c,
    ];
    let half = 1 << (shift - 1);
    std::array::from_fn(|i| match i {
        0..4 => (even[i] + odd[i] + half) >> shift,
        _ => (even[7 - i] - odd[7 - i] + half) >> shift,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compares with the formula.
    #[test]
    fn transform_is_precise() {
        let mut block = [0; 64];
        for (i, value) in [(0, 300), (1, -80), (8, 45), (18, 60), (35, -25), (63, 40)] {
            block[i] = value;
        }
        let cosine = |x: usize, u: usize| {
            let scale = if u == 0 { 0.5f64.sqrt() } else { 1.0 };
            scale * (std::f64::consts::PI * ((2 * x + 1) * u) as f64 / 16.0).cos() / 2.0
        };
        for (i, sample) in transform_block(&block, &[2; 64]).into_iter().enumerate() {
            let parts = (0..64)
                .map(|j| f64::from(block[j]) * 2.0 * cosine(i % 8, j % 8) * cosine(i / 8, j / 8));
            let expected = (parts.sum::<f64>() + 128.0).clamp(0.0, 255.0);
            assert!((f64::from(sample) - expected).abs() < 0.52, "{i}: {sample} {expected}");
        }
    }

    #[test]
    fn extreme_blocks() {
        for value in [i16::MIN, i16::MAX] {
            transform_block(&[value; 64], &[65535; 64].map(|q: i32| q / 2));
            let mixed = std::array::from_fn(|i| if i % 3 == 0 { value } else { !value });
            transform_block(&mixed, &[60000; 64]);
        }
    }

    #[test]
    fn enlarged_planes() {
        let plane =
            |factors| Samples { samples: vec![0, 100, 40, 40], stride: 2, size: [2, 2], factors };
        let row = |factors, y, upsampling| plane(factors).row(y, 2 * factors[0], upsampling);
        assert_eq!(row([2, 1], 0, Upsampling::Nearest), [0, 0, 100, 100]);
        assert_eq!(row([2, 1], 0, Upsampling::Bilinear), [0, 25, 75, 100]);
        assert_eq!(row([1, 2], 1, Upsampling::Bilinear), [10, 85]);
        assert_eq!(row([2, 2], 0, Upsampling::Bilinear), [0, 25, 75, 100]);
        assert_eq!(row([2, 2], 3, Upsampling::Bilinear), [40, 40, 40, 40]);
        assert_eq!(row([4, 1], 1, Upsampling::Bilinear), [40; 8]);
    }
}
