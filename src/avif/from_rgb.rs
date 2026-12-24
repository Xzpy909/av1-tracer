//! Turning red, green and blue into luma and color differences.

use super::color::luma_weights;
use super::Image;
use crate::header::{ChromaLayout, ColorInfo};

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

    #[inline(always)]
    fn round(&self, value: f32) -> u16 {
        (value + 0.5).clamp(0.0, self.max()) as u16
    }
}

/// The colors to store an image with. The matrix can be chosen freely, because the pixels are RGB.
pub(super) fn stored_color(color: &ColorInfo) -> ColorInfo {
    let is_usable = color.matrix != 2 && luma_weights(color).is_ok();
    let matrix = if is_usable { color.matrix } else { ColorInfo::SRGB.matrix };
    ColorInfo { primaries: color.primaries, transfer: color.transfer, matrix, ..ColorInfo::SRGB }
}

/// Whether all pixels are gray.
pub(super) fn is_gray<T: Copy + PartialEq>(samples: &[T], channels: usize) -> bool {
    let is_same = |pixel: &[T]| pixel[0] == pixel[1] && pixel[1] == pixel[2];
    channels < 3 || samples.chunks_exact(channels).all(is_same)
}

/// Makes the planes for the colors of an image. A smaller color plane gets the average of the
/// pixels that share a sample.
pub(super) fn to_planes<T: Copy + Into<f32>>(
    samples: &[T],
    image: &Image,
    format: &Format,
) -> Vec<Vec<u16>> {
    let (width, channels) = (image.width as usize, image.channels as usize);
    let (red, blue) = luma_weights(&format.color).unwrap_or((0.299, 0.114));
    let (red, blue) = (red as f32, blue as f32);
    let green = 1.0 - red - blue;
    let (to_cb, to_cr) = (0.5 / (1.0 - blue), 0.5 / (1.0 - red));
    let scale = format.scale(image);
    let middle = f32::from(1u16 << (format.bit_depth - 1));
    let has_color = format.layout != ChromaLayout::Monochrome;
    let (shift_x, shift_y) = if has_color { format.layout.shifts() } else { (0, 0) };

    let mut planes = vec![Vec::new(); format.layout.planes()];
    let mut differences = vec![[0.0; 2]; (width + shift_x) >> shift_x];
    for rows in samples.chunks((width * channels) << shift_y) {
        differences.fill([0.0; 2]);
        for row in rows.chunks_exact(width * channels) {
            for (x, pixel) in row.chunks_exact(channels).enumerate() {
                let rgb = if channels < 3 { [pixel[0]; 3] } else { [pixel[0], pixel[1], pixel[2]] };
                let [r, g, b] = rgb.map(|sample| sample.into() * scale);
                let luma = red * r + green * g + blue * b;
                planes[0].push(format.round(luma));
                let [to_blue, to_red] = &mut differences[x >> shift_x];
                *to_blue += b - luma;
                *to_red += r - luma;
            }
        }
        if !has_color {
            continue;
        }
        let row_count = rows.len() / (width * channels);
        for (x, [to_blue, to_red]) in differences.iter().enumerate() {
            let column_count = (width - (x << shift_x)).min(1 << shift_x);
            let factor = 1.0 / (row_count * column_count) as f32;
            planes[1].push(format.round(to_blue * to_cb * factor + middle));
            planes[2].push(format.round(to_red * to_cr * factor + middle));
        }
    }
    planes
}

/// The transparency of an image, if there is some. It is always the last channel.
pub(super) fn alpha_plane<T: Copy + Into<f32>>(
    samples: &[T],
    image: &Image,
    format: &Format,
) -> Option<Vec<u16>> {
    if image.channels % 2 == 1 {
        return None;
    }
    let scale = format.scale(image);
    let alpha = samples.iter().skip(image.channels as usize - 1).step_by(image.channels as usize);
    let plane: Vec<u16> = alpha.map(|&sample| format.round(sample.into() * scale)).collect();
    let opaque = format.max() as u16;
    plane.iter().any(|&sample| sample != opaque).then_some(plane)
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
        to_planes(samples, image, format)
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
            alpha_plane(samples, &image, &format)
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
