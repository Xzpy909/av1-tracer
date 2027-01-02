//! Turning red, green and blue into luma and color differences.

use super::color::luma_weights;
use super::Image;
use crate::encode::filled_size;
use crate::grid::{split_into_bands, Grid, GridMut};
use crate::header::{ChromaLayout, ColorInfo, FrameSize};
use crate::simd::{dispatch, Floats, Ints, Simd};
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

/// Each thread converts so many rows at once, which is one row of superblocks.
const ROWS: usize = 64;

/// So many pixels next to each other are converted at once.
const PIXELS: usize = 16;

/// Makes the planes for the colors of an image, for `encode_image`. A smaller color plane gets the
/// average of the pixels that share a sample.
pub(super) fn to_planes<T: Copy + Default + Into<f32> + Sync>(
    samples: &[T],
    image: &Image,
    format: &Format,
    threads: &Threads,
) -> Vec<Grid<u16>> {
    if format.color.matrix == 0 {
        // No two values of a sample become the same if the format has as many bits as the image, or
        // more.
        return copy_channels(samples, image, &[1, 2, 0], format, threads);
    }
    let (width, channels) = (image.width as usize, image.channels as usize);
    let (red, blue) = luma_weights(&format.color).unwrap_or((0.299, 0.114));
    let (red, blue) = (red as f32, blue as f32);
    let colors = Colors {
        weights: [red, 1.0 - red - blue, blue],
        scale: format.scale(image),
        max: format.max(),
    };
    let middle = f32::from(1u16 << (format.bit_depth - 1));
    let has_colors = format.layout.planes() > 1;
    let (shift_x, shift_y) = if has_colors { format.layout.shifts() } else { (0, 0) };
    make_planes(samples, image, format.layout, threads, |samples, planes| {
        let stride = planes[0].stride();
        let mut lines: Vec<_> = planes.iter_mut().map(GridMut::lines_mut).collect();
        let mut pixels = vec![T::default(); stride * channels];
        let mut differences = [(); 2].map(|_| vec![0.0; stride]);
        let mut sums = [(); 2].map(|_| vec![0.0; stride >> shift_x]);
        for rows in samples.chunks((width * channels) << shift_y) {
            sums.iter_mut().for_each(|sums| sums.fill(0.0));
            for (row, luma) in rows.chunks_exact(width * channels).zip(lines[0].by_ref()) {
                pixels[..row.len()].copy_from_slice(row);
                split_colors(&colors, &pixels, channels, luma, &mut differences);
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
    })
}

/// The transparency of an image, if there is some. It is always the last channel.
pub(super) fn alpha_plane<T: Copy + Into<f32> + Sync>(
    samples: &[T],
    image: &Image,
    format: &Format,
    threads: &Threads,
) -> Option<Grid<u16>> {
    let channels = image.channels as usize;
    if channels % 2 == 1 {
        return None;
    }
    let mut planes = copy_channels(samples, image, &[channels - 1], format, threads);
    let plane = planes.remove(0);
    plane.data().iter().any(|&sample| sample != format.max() as u16).then_some(plane)
}

/// Makes a plane for each of some channels of an image.
fn copy_channels<T: Copy + Into<f32> + Sync>(
    samples: &[T],
    image: &Image,
    channels: &[usize],
    format: &Format,
    threads: &Threads,
) -> Vec<Grid<u16>> {
    let (scale, max) = (format.scale(image), format.max());
    let (width, count) = (image.width as usize, image.channels as usize);
    make_planes(samples, image, format.layout, threads, |samples, planes| {
        for (plane, &channel) in planes.iter_mut().zip(channels) {
            for (line, row) in plane.lines_mut().zip(samples.chunks_exact(width * count)) {
                for (output, pixel) in line.iter_mut().zip(row.chunks_exact(count)) {
                    *output = (pixel[channel].into() * scale + 0.5).clamp(0.0, max) as u16;
                }
            }
        }
    })
}

/// Makes the planes of an image. `convert` gets some rows of pixels, and where to write them. This
/// fills up the planes to whole superblocks.
fn make_planes<T: Sync>(
    samples: &[T],
    image: &Image,
    layout: ChromaLayout,
    threads: &Threads,
    convert: impl Fn(&[T], &mut [GridMut<u16>]) + Sync,
) -> Vec<Grid<u16>> {
    let size = FrameSize::new(image.width as usize, image.height as usize);
    let shifts = |plane: usize| if plane > 0 { layout.shifts() } else { (0, 0) };
    let new_plane = |plane: usize| {
        let (width, height) = filled_size(&size, shifts(plane));
        Grid::new(0..height, 0..width, 0)
    };
    let mut planes: Vec<Grid<u16>> = (0..layout.planes()).map(new_plane).collect();
    let bands = split_into_bands(&mut planes, 0..size.height, ROWS, |plane| shifts(plane).1);
    let work = samples.chunks(ROWS * size.width * image.channels as usize).zip(bands).collect();
    threads.in_parallel(work, |(samples, mut planes): (&[T], Vec<GridMut<u16>>)| {
        convert(samples, &mut planes);
        for (i, plane) in planes.iter_mut().enumerate() {
            let (shift_x, shift_y) = shifts(i);
            fill_up(plane, size.plane_size(shift_x, shift_y));
        }
    });
    planes
}

/// Repeats the last samples of a plane with a certain width and height, up to the end of the array.
fn fill_up(plane: &mut GridMut<u16>, (width, height): (usize, usize)) {
    let (stride, rows) = (plane.stride(), plane.rows());
    let (inside, outside) =
        plane.data_mut().split_at_mut((height.min(rows.end) - rows.start) * stride);
    for line in inside.chunks_exact_mut(stride) {
        let last = line[width - 1];
        line[width..].fill(last);
    }
    let last = &inside[inside.len() - stride..];
    outside.chunks_exact_mut(stride).for_each(|line| line.copy_from_slice(last));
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
    /// Finds the luma samples for a row of pixels, and how much more blue and red there is. The
    /// number of pixels is a multiple of `PIXELS`.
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

    /// Turns differences into color samples. The number of them is a multiple of `PIXELS`.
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
    simd: S,
    colors: &Colors,
    pixels: &[T],
    channels: usize,
    luma: &mut [u16],
    differences: &mut [Vec<f32>; 2],
) {
    match channels {
        1 => split_with_vectors::<S, T, 1>(simd, colors, pixels, luma, differences),
        2 => split_with_vectors::<S, T, 2>(simd, colors, pixels, luma, differences),
        3 => split_with_vectors::<S, T, 3>(simd, colors, pixels, luma, differences),
        _ => split_with_vectors::<S, T, 4>(simd, colors, pixels, luma, differences),
    }
}

#[inline(always)]
fn split_with_vectors<S: Simd, T: Copy + Into<f32>, const CHANNELS: usize>(
    simd: S,
    colors: &Colors,
    pixels: &[T],
    luma: &mut [u16],
    [to_blue, to_red]: &mut [Vec<f32>; 2],
) {
    let &Colors { weights: [red, green, blue], scale, max } = colors;
    let pixels = pixels.chunks_exact(CHANNELS * PIXELS);
    let outputs = luma.chunks_exact_mut(PIXELS).zip(to_blue.chunks_exact_mut(PIXELS));
    let outputs = outputs.zip(to_red.chunks_exact_mut(PIXELS));
    for (pixels, ((luma, to_blue), to_red)) in pixels.zip(outputs) {
        // The compiler finds the instructions for this.
        let mut rgb = [[0.0; PIXELS]; 3];
        for i in 0..PIXELS {
            for (channel, values) in rgb.iter_mut().enumerate() {
                let channel = if CHANNELS < 3 { 0 } else { channel };
                values[i] = pixels[i * CHANNELS + channel].into();
            }
        }
        for i in (0..PIXELS).step_by(S::LANES) {
            let r = simd.load_floats(&rgb[0][i..]) * scale;
            let g = simd.load_floats(&rgb[1][i..]) * scale;
            let b = simd.load_floats(&rgb[2][i..]) * scale;
            let sum = r * red + g * green + b * blue;
            sum.round().clamp(0, max as i32).store_samples(&mut luma[i..]);
            (b - sum).store(&mut to_blue[i..]);
            (r - sum).store(&mut to_red[i..]);
        }
    }
}

/// The compiler turns this into vector instructions.
#[inline(always)]
fn add_with_vectors<S: Simd>(_: S, differences: &[f32], count: usize, sums: &mut [f32]) {
    if count == 1 {
        for (sum, difference) in sums.iter_mut().zip(differences) {
            *sum += difference;
        }
        return;
    }
    for (sum, pair) in sums.iter_mut().zip(differences.as_chunks::<2>().0) {
        *sum = *sum + pair[0] + pair[1];
    }
}

#[inline(always)]
fn store_with_vectors<S: Simd>(
    simd: S,
    differences: &[f32],
    factor: f32,
    middle: f32,
    max: f32,
    output: &mut [u16],
) {
    let middle = simd.floats(middle);
    let differences = differences.chunks_exact(S::LANES);
    for (output, differences) in output.chunks_exact_mut(S::LANES).zip(differences) {
        let samples = simd.load_floats(differences) * factor + middle;
        samples.round().clamp(0, max as i32).store_samples(output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avif::color::to_rgb;
    use crate::avif::raster::Raster;
    use crate::avif::{Pixels, Upsampling};
    use crate::canvas::SharedSamples;
    use crate::encode::tests::Random;
    use crate::frame::Frame;
    use crate::simd::with_all_vectors;

    fn image(width: u32, height: u32, channels: u32, samples: &[u8]) -> Image {
        Image::srgb(width, height, channels, samples.to_vec())
    }

    fn format(layout: ChromaLayout, bit_depth: u8, matrix: u8) -> Format {
        Format { layout, bit_depth, color: ColorInfo { matrix, ..ColorInfo::SRGB } }
    }

    fn planes(image: &Image, format: &Format) -> Vec<Vec<u16>> {
        let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
        let size = FrameSize::new(image.width as usize, image.height as usize);
        let planes = to_planes(samples, image, format, &Threads::new(2)).into_iter().enumerate();
        let inside = |(i, plane): (usize, Grid<u16>)| {
            let (shift_x, shift_y) = if i > 0 { format.layout.shifts() } else { (0, 0) };
            let (width, height) = size.plane_size(shift_x, shift_y);
            (0..height).flat_map(|y| plane.row(y, 0..width).to_vec()).collect()
        };
        planes.map(inside).collect()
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

    #[test]
    fn planes_are_filled_up() {
        let mut random = Random::new(3);
        for (width, height) in [(70, 66), (64, 1), (1, 129)] {
            let count = 3 * width * height;
            let samples: Vec<u8> = (0..count).map(|_| random.below(256) as u8).collect();
            let image = image(width as u32, height as u32, 3, &samples);
            for matrix in [0, 6] {
                let layout = [ChromaLayout::Yuv444, ChromaLayout::Yuv420][matrix / 6];
                let format = format(layout, 8, matrix as u8);
                let planes = to_planes(&samples, &image, &format, &Threads::new(2));
                for (i, plane) in planes.iter().enumerate() {
                    let shift = usize::from(i > 0 && layout == ChromaLayout::Yuv420);
                    let end = |length: usize| length.next_multiple_of(64) >> shift;
                    assert_eq!((plane.columns(), plane.rows()), (0..end(width), 0..end(height)));
                    let last = |length: usize| (length - 1) >> shift;
                    for (y, x) in plane.rows().flat_map(|y| plane.columns().map(move |x| (y, x))) {
                        let inside = plane[(y.min(last(height)), x.min(last(width)))];
                        assert_eq!(plane[(y, x)], inside, "plane {i} at {y}, {x}");
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn check_vectors<S: Simd>(simd: S) {
        let mut random = Random::new(4);
        let colors =
            Colors { weights: [0.2126, 0.7152, 0.0722], scale: 1023.0 / 4095.0, max: 1023.0 };
        for channels in 1..=4 {
            let pixels: Vec<u16> =
                (0..3 * PIXELS * channels).map(|_| random.below(4096) as u16).collect();
            let mut luma = vec![0; 3 * PIXELS];
            let mut differences = [(); 2].map(|_| vec![0.0; 3 * PIXELS]);
            split_any_colors(simd, &colors, &pixels, channels, &mut luma, &mut differences);
            let mut blue = vec![0; 3 * PIXELS];
            store_with_vectors(simd, &differences[0], 0.6, 512.0, 1023.0, &mut blue);
            for (i, pixel) in pixels.chunks_exact(channels).enumerate() {
                let rgb = [0, 1, 2].map(|c| f32::from(pixel[if channels < 3 { 0 } else { c }]));
                let [r, g, b] = rgb.map(|value| value * colors.scale);
                let sum = r * colors.weights[0] + g * colors.weights[1] + b * colors.weights[2];
                assert_eq!(luma[i], sum.round_ties_even() as u16);
                assert_eq!([differences[0][i], differences[1][i]], [b - sum, r - sum]);
                let expected = ((b - sum) * 0.6 + 512.0).round_ties_even().clamp(0.0, 1023.0);
                assert_eq!(blue[i], expected as u16);
            }
        }
    }

    #[test]
    fn vectors_give_the_same_samples() {
        with_all_vectors!(check_vectors());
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
            let output = super::super::Format {
                bit_depth: 8,
                rgba: false,
                upsampling: Upsampling::Nearest,
                threads: 1,
            };
            let raster: Raster<u8> =
                to_rgb(&frame, None, &format.color, &output, SharedSamples::new).unwrap();
            assert!(raster.samples == samples, "matrix {matrix}");
        }
    }

    #[test]
    fn transparency() {
        let format = format(ChromaLayout::Monochrome, 10, 6);
        let alpha = |channels: u32, samples: &[u8]| {
            let width = samples.len() / channels as usize;
            let image = image(width as u32, 1, channels, samples);
            let plane = alpha_plane(samples, &image, &format, &Threads::new(2));
            plane.map(|plane| plane.row(0, 0..width).to_vec())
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
