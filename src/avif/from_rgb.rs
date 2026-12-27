//! Turning red, green and blue into luma and color differences.

use super::color::luma_weights;
use super::Image;
use crate::grid::{split_into_bands, Grid, GridMut};
use crate::header::{ChromaLayout, ColorInfo};
use crate::simd::{dispatch, Simd};
use crate::threads::Threads;

/// How to store an image as planes.
pub(super) struct Format {
    pub layout: ChromaLayout,
    pub bit_depth: u8,
    pub color: ColorInfo,
}

impl Format {
    /// The largest value of a sample.
    fn max(&self) -> f32 {
        f32::from((1u16 << self.bit_depth) - 1)
    }

    /// What the samples of an image have to be multiplied by.
    fn scale(&self, image: &Image) -> f32 {
        self.max() / ((1u32 << image.bit_depth) - 1) as f32
    }
}

/// The colors to store an image with. The matrix can be chosen freely, because the pixels are RGB.
pub(super) fn stored_color(color: &ColorInfo) -> ColorInfo {
    let is_usable = color.matrix != 2 && luma_weights(color).is_ok();
    let matrix = if is_usable { color.matrix } else { ColorInfo::SRGB.matrix };
    ColorInfo { primaries: color.primaries, transfer: color.transfer, matrix, ..ColorInfo::SRGB }
}

/// The colors to store an image with if nothing may get lost. Then the planes are green, blue and
/// red, unless there is only gray, which is the same as luma.
pub(super) fn exact_color(color: &ColorInfo, is_gray: bool) -> ColorInfo {
    let matrix = if is_gray { ColorInfo::SRGB.matrix } else { 0 };
    ColorInfo { matrix, ..stored_color(color) }
}

/// Whether all pixels are gray.
pub(super) fn is_gray<T: Copy + PartialEq>(samples: &[T], channels: usize) -> bool {
    let is_same = |pixel: &[T]| pixel[0] == pixel[1] && pixel[1] == pixel[2];
    channels < 3 || samples.chunks_exact(channels).all(is_same)
}

/// Each thread converts so many rows at once.
const ROWS: usize = 64;

/// Makes the planes for the colors of an image. A smaller color plane gets the average of the
/// pixels that share a sample.
pub(super) fn to_planes<T: Copy + Into<f32> + Sync>(
    samples: &[T],
    image: &Image,
    format: &Format,
    threads: &Threads,
) -> Vec<Grid<u16>> {
    if format.color.matrix == 0 {
        return copy_planes(samples, image, format, threads);
    }
    let (width, height) = (image.width as usize, image.height as usize);
    let channels = image.channels as usize;
    let (red, blue) = luma_weights(&format.color).unwrap_or((0.299, 0.114));
    let (red, blue) = (red as f32, blue as f32);
    let colors = Colors {
        weights: [red, 1.0 - red - blue, blue],
        scale: format.scale(image),
        max: format.max(),
    };
    let middle = f32::from(1u16 << (format.bit_depth - 1));
    let shifts = |plane: usize| if plane > 0 { format.layout.shifts() } else { (0, 0) };
    let new_plane = |plane: usize| {
        let (shift_x, shift_y) = shifts(plane);
        Grid::new(0..(height + shift_y) >> shift_y, 0..(width + shift_x) >> shift_x, 0)
    };
    let mut planes: Vec<Grid<u16>> = (0..format.layout.planes()).map(new_plane).collect();

    let (shift_x, shift_y) = shifts(planes.len() - 1);
    let bands = split_into_bands(&mut planes, 0..height, ROWS, |plane| shifts(plane).1);
    let work = samples.chunks(ROWS * width * channels).zip(bands).collect();
    threads.in_parallel(work, |(samples, mut planes): (&[T], Vec<GridMut<u16>>)| {
        let mut lines: Vec<_> = planes.iter_mut().map(GridMut::lines_mut).collect();
        let mut differences = [(); 2].map(|_| vec![0.0; width]);
        let mut sums = [(); 2].map(|_| vec![0.0; (width + shift_x) >> shift_x]);
        for rows in samples.chunks((width * channels) << shift_y) {
            sums.iter_mut().for_each(|sums| sums.fill(0.0));
            for (row, luma) in rows.chunks_exact(width * channels).zip(lines[0].by_ref()) {
                split_colors(&colors, row, channels, luma, &mut differences);
                for (sums, differences) in sums.iter_mut().zip(&differences) {
                    add_differences(differences, 1 << shift_x, sums);
                }
            }
            let count = (rows.len() / (width * channels)) << shift_x;
            let factors = [blue, red].map(|weight| 0.5 / (1.0 - weight) / count as f32);
            for ((lines, sums), factor) in lines[1..].iter_mut().zip(&mut sums).zip(factors) {
                if width % (1 << shift_x) > 0 {
                    // The last one has only half as many pixels.
                    sums[width >> shift_x] *= 2.0;
                }
                let line = lines.next().expect("there is a row for every other one");
                store_differences(sums, factor, middle, colors.max, line);
            }
        }
    });
    planes
}

/// Makes planes with green, blue and red. No two values of a sample become the same if the format has
/// as many bits as the image, or more.
fn copy_planes<T: Copy + Into<f32> + Sync>(
    samples: &[T],
    image: &Image,
    format: &Format,
    threads: &Threads,
) -> Vec<Grid<u16>> {
    let (width, channels) = (image.width as usize, image.channels as usize);
    let (scale, max) = (format.scale(image), format.max());
    let plane = |channel: usize| {
        let mut plane = Grid::new(0..image.height as usize, 0..width, 0);
        threads.fill_rows(plane.data_mut(), width, ROWS, |y, line| {
            let pixels = samples[y * width * channels..].chunks_exact(channels);
            for (output, pixel) in line.iter_mut().zip(pixels) {
                *output = round(pixel[channel].into() * scale, max);
            }
        });
        plane
    };
    [1, 2, 0].map(plane).into()
}

/// How to turn pixels into samples.
struct Colors {
    /// How much red, green and blue there is in luma.
    weights: [f32; 3],
    /// What the samples of the image have to be multiplied by.
    scale: f32,
    /// The largest value of a sample.
    max: f32,
}

dispatch! {
    /// Finds the luma samples for a row of pixels, and how much more blue and red there is.
    fn split_colors[T: Copy + Into<f32>](
        colors: &Colors,
        pixels: &[T],
        channels: usize,
        luma: &mut [u16],
        differences: &mut [Vec<f32>; 2],
    ) = split_any_colors;

    /// Adds all differences to the sums. One or two of them belong to the same sum.
    fn add_differences(
        differences: &[f32],
        count: usize,
        sums: &mut [f32],
    ) = add_with_vectors;

    /// Turns differences into color samples.
    fn store_differences(
        differences: &[f32],
        factor: f32,
        middle: f32,
        max: f32,
        output: &mut [u16],
    ) = store_with_vectors;
}

#[inline(always)]
fn split_any_colors<S: Simd, T: Copy + Into<f32>>(
    _: S,
    colors: &Colors,
    pixels: &[T],
    channels: usize,
    luma: &mut [u16],
    differences: &mut [Vec<f32>; 2],
) {
    match channels {
        1 => split_with_vectors::<T, 1>(colors, pixels, luma, differences),
        2 => split_with_vectors::<T, 2>(colors, pixels, luma, differences),
        3 => split_with_vectors::<T, 3>(colors, pixels, luma, differences),
        _ => split_with_vectors::<T, 4>(colors, pixels, luma, differences),
    }
}

/// The compiler turns this loop into vector instructions, and those below.
#[inline(always)]
fn split_with_vectors<T: Copy + Into<f32>, const CHANNELS: usize>(
    colors: &Colors,
    pixels: &[T],
    luma: &mut [u16],
    [to_blue, to_red]: &mut [Vec<f32>; 2],
) {
    let &Colors { weights: [red, green, blue], scale, max } = colors;
    let pixels = pixels.chunks_exact(CHANNELS);
    for (((pixel, luma), to_blue), to_red) in pixels.zip(luma).zip(to_blue).zip(to_red) {
        let rgb = if CHANNELS < 3 { [pixel[0]; 3] } else { [pixel[0], pixel[1], pixel[2]] };
        let [r, g, b] = rgb.map(|sample| sample.into() * scale);
        let sum = red * r + green * g + blue * b;
        *luma = round(sum, max);
        *to_blue = b - sum;
        *to_red = r - sum;
    }
}

#[inline(always)]
fn add_with_vectors<S: Simd>(_: S, differences: &[f32], count: usize, sums: &mut [f32]) {
    if count == 1 {
        for (sum, difference) in sums.iter_mut().zip(differences) {
            *sum += difference;
        }
        return;
    }
    let (pairs, last) = differences.as_chunks::<2>();
    for (sum, pair) in sums.iter_mut().zip(pairs) {
        *sum = *sum + pair[0] + pair[1];
    }
    if let ([last], Some(sum)) = (last, sums.last_mut()) {
        *sum += last;
    }
}

#[inline(always)]
fn store_with_vectors<S: Simd>(
    _: S,
    differences: &[f32],
    factor: f32,
    middle: f32,
    max: f32,
    output: &mut [u16],
) {
    for (output, difference) in output.iter_mut().zip(differences) {
        *output = round(difference * factor + middle, max);
    }
}

#[inline(always)]
fn round(value: f32, max: f32) -> u16 {
    (value + 0.5).clamp(0.0, max) as u16
}

/// The transparency of an image, if there is some. It is always the last channel.
pub(super) fn alpha_plane<T: Copy + Into<f32> + Sync>(
    samples: &[T],
    image: &Image,
    format: &Format,
    threads: &Threads,
) -> Option<Grid<u16>> {
    let (width, channels) = (image.width as usize, image.channels as usize);
    if channels % 2 == 1 {
        return None;
    }
    let (scale, max) = (format.scale(image), format.max());
    let mut plane = Grid::new(0..image.height as usize, 0..width, 0);
    threads.fill_rows(plane.data_mut(), width, ROWS, |y, line| {
        let pixels = samples[y * width * channels..].chunks_exact(channels);
        for (output, pixel) in line.iter_mut().zip(pixels) {
            *output = round(pixel[channels - 1].into() * scale, max);
        }
    });
    plane.data().iter().any(|&sample| sample != max as u16).then_some(plane)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avif::color::to_rgb;
    use crate::avif::raster::Raster;
    use crate::avif::{Pixels, Upsampling};
    use crate::encode::tests::Random;
    use crate::frame::Frame;

    fn image(width: u32, height: u32, channels: u32, samples: &[u8]) -> Image {
        Image::srgb(width, height, channels, samples.to_vec())
    }

    fn format(layout: ChromaLayout, bit_depth: u8, matrix: u8) -> Format {
        Format { layout, bit_depth, color: ColorInfo { matrix, ..ColorInfo::SRGB } }
    }

    fn planes(image: &Image, format: &Format) -> Vec<Vec<u16>> {
        let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
        let planes = to_planes(samples, image, format, &Threads::new(2));
        planes.into_iter().map(Grid::into_data).collect()
    }

    #[test]
    fn known_colors() {
        let colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255; 3], [0; 3], [100; 3]];
        let image = image(6, 1, 3, &colors.concat());
        assert_eq!(
            planes(&image, &format(ChromaLayout::Yuv444, 8, 6)),
            [
                [76, 150, 29, 255, 0, 100],
                [85, 44, 255, 128, 128, 128],
                [255, 21, 107, 128, 128, 128]
            ]
        );
        assert_eq!(
            planes(&image, &format(ChromaLayout::Yuv444, 10, 1)),
            [
                [217, 732, 74, 1023, 0, 401],
                [395, 118, 1023, 512, 512, 512],
                [1023, 47, 465, 512, 512, 512]
            ]
        );
        let gray = planes(&image, &format(ChromaLayout::Monochrome, 8, 6));
        assert_eq!(gray, [[76, 150, 29, 255, 0, 100]]);
    }

    #[test]
    fn small_color_planes() {
        // Two rows of blue and black, and a third one that has no partner
        let (on, off) = ([0, 0, 255], [0, 0, 0]);
        let rows = [[on, on, off], [on, off, on], [off, on, on]];
        let image = image(3, 3, 3, &rows.concat().concat());
        let [_, blue, _] = &planes(&image, &format(ChromaLayout::Yuv420, 8, 6))[..] else {
            panic!("there should be three planes")
        };
        // 128 without blue, and 255.5 with nothing else
        assert_eq!(blue[..], [224, 192, 192, 255]);
        let [_, blue, _] = &planes(&image, &format(ChromaLayout::Yuv422, 8, 6))[..] else {
            panic!("there should be three planes")
        };
        assert_eq!(blue[..], [255, 128, 192, 255, 192, 255]);
    }

    /// With enough bits and full-size color planes, nothing gets lost.
    #[test]
    fn colors_can_be_restored() {
        let mut random = Random::new(1);
        let samples: Vec<u8> = (0..3 * 5000).map(|_| random.below(256) as u8).collect();
        let image = image(5000, 1, 3, &samples);
        for matrix in [1, 4, 5, 6, 7, 9, 12] {
            let format = format(ChromaLayout::Yuv444, 12, matrix);
            assert_eq!(stored_color(&format.color), format.color);
            let planes = planes(&image, &format);
            let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
            let frame = Frame::new(5000, 1, 12, format.layout, format.color, &planes).unwrap();
            let output =
                super::super::Format { bit_depth: 8, upsampling: Upsampling::Nearest, threads: 1 };
            let raster: Raster<u8> = to_rgb(&frame, None, &format.color, &output).unwrap();
            assert!(raster.samples == samples, "matrix {matrix}");
        }
    }

    #[test]
    fn transparency() {
        let format = format(ChromaLayout::Monochrome, 10, 6);
        let alpha = |channels: u32, samples: &[u8]| {
            let image = image(samples.len() as u32 / channels, 1, channels, samples);
            alpha_plane(samples, &image, &format, &Threads::new(2)).map(Grid::into_data)
        };
        assert_eq!(alpha(4, &[1, 2, 3, 0, 4, 5, 6, 255]), Some(vec![0, 1023]));
        assert_eq!(alpha(2, &[9, 128, 9, 255]), Some(vec![514, 1023]));
        assert_eq!(alpha(4, &[1, 2, 3, 255, 4, 5, 6, 255]), None);
        assert_eq!(alpha(3, &[1, 2, 3, 0, 4, 5]), None);
    }

    #[test]
    fn unusual_matrices_are_replaced() {
        for matrix in [0, 2, 3, 8, 10, 11, 13, 14, 15, 16, 255] {
            let color = ColorInfo { primaries: 9, transfer: 16, matrix, ..ColorInfo::default() };
            let stored = stored_color(&color);
            assert_eq!((stored.primaries, stored.transfer, stored.matrix), (9, 16, 6));
            assert!(stored.full_range);
        }
    }
}
