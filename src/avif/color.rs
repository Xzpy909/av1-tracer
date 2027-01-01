//! Turning luma and color differences into red, green and blue.

use super::raster::{Raster, Sample};
use super::{Format, Upsampling};
use crate::error::{DecodeError, Result};
use crate::frame::{Frame, Plane};
use crate::header::{ChromaLayout, ChromaPosition, ColorInfo};
use crate::threads::in_parallel;

/// How to get from the planes to RGB.
enum Conversion {
    /// The planes are green, blue and red.
    Planes,
    /// Weights for the color planes, relative to luma. There is a pair for red, green and blue.
    Weights([[f64; 2]; 3]),
    /// The lossless kind of YCgCo, which takes two bits more than RGB.
    LosslessYCgCo,
}

impl Conversion {
    fn new(color: &ColorInfo) -> Result<Self> {
        let (red, blue) = match color.matrix {
            0 => return Ok(Conversion::Planes),
            8 => return Ok(Conversion::Weights([[-1.0, 1.0], [1.0, 0.0], [-1.0, -1.0]])),
            16 => return Ok(Conversion::LosslessYCgCo),
            _ => luma_weights(color)?,
        };
        let green = 1.0 - red - blue;
        let (from_cb, from_cr) = (2.0 * (1.0 - blue), 2.0 * (1.0 - red));
        let in_green = [-from_cb * blue / green, -from_cr * red / green];
        Ok(Conversion::Weights([[0.0, from_cr], in_green, [from_cb, 0.0]]))
    }
}

/// How much red and blue count for luma. Green is the rest.
pub(crate) fn luma_weights(color: &ColorInfo) -> Result<(f64, f64)> {
    Ok(match color.matrix {
        1 => (0.2126, 0.0722),
        // Without information, BT.601 is the rule for AVIF.
        2 | 5 | 6 => (0.299, 0.114),
        4 => (0.30, 0.11),
        7 => (0.212, 0.087),
        9 => (0.2627, 0.0593),
        // The weights follow from the color primaries.
        12 => match color.primaries {
            1 => (0.2126, 0.0722),
            9 => (0.2627, 0.0593),
            12 => (0.228975, 0.079287),
            _ => return Err(DecodeError::Unsupported("these color primaries")),
        },
        _ => return Err(DecodeError::Unsupported("these matrix coefficients")),
    })
}

/// How many bits the samples have after the conversion to RGB.
pub(super) fn rgb_depth(layout: ChromaLayout, bit_depth: u8, color: &ColorInfo) -> u8 {
    let is_lossless_ycgco = matches!(Conversion::new(color), Ok(Conversion::LosslessYCgCo));
    if is_lossless_ycgco && layout != ChromaLayout::Monochrome {
        (bit_depth - 2).max(8)
    } else {
        bit_depth
    }
}

/// The number of bits behind the point in the factors of [`Matrix`].
const FRACTION: u32 = 13;
/// The same for color samples that have been brought to the size of the luma plane.
const CHROMA_FRACTION: u32 = 4;
const SHIFT: u32 = FRACTION + CHROMA_FRACTION;

/// Pixels to convert at a time. They are few enough to stay in registers.
const BLOCK: usize = 32;

/// Factors that also change the samples to the bit depth of the output.
struct Matrix {
    luma_offset: i32,
    luma: i32,
    /// For red, green and blue: the factors of both color planes.
    chroma: [[i32; 2]; 3],
    max: i32,
    /// All factors, repeated for each pixel of a block, if 16 bits are enough for them and for the
    /// samples. Reading them from memory lets the compiler use the instructions for products of
    /// 16-bit numbers.
    small: Option<Box<[[i16; BLOCK]; 7]>>,
}

impl Matrix {
    fn new(weights: [[f64; 2]; 3], full_range: bool, bit_depth: u8, output_depth: u8) -> Self {
        let max = f64::from((1 << output_depth) - 1);
        let unit = f64::from(1 << (bit_depth - 8));
        let (luma_range, chroma_range, luma_offset) = if full_range {
            let range = f64::from((1 << bit_depth) - 1);
            (range, range, 0)
        } else {
            (219.0 * unit, 224.0 * unit, 16 << (bit_depth - 8))
        };
        let fixed = |factor: f64| (factor * max * f64::from(1 << FRACTION)).round() as i32;
        let luma = fixed(1.0 / luma_range);
        let chroma = weights.map(|pair| pair.map(|weight| fixed(weight / chroma_range)));
        let [red, green, blue] = chroma;
        let factors = [luma, red[0], red[1], green[0], green[1], blue[0], blue[1]];
        let is_small = u32::from(bit_depth) + CHROMA_FRACTION < 16
            && factors.iter().all(|&factor| i16::try_from(factor).is_ok());
        let small = is_small.then(|| Box::new(factors.map(|factor| [factor as i16; BLOCK])));
        Matrix { luma_offset, luma, chroma, max: max as i32, small }
    }

    #[inline(always)]
    fn finish<T: Sample>(&self, value: i32) -> T {
        let value = (value + (1 << (SHIFT - 1))) >> SHIFT;
        T::from_u16(value.clamp(0, self.max) as u16)
    }

    /// The gray for a luma sample.
    #[inline(always)]
    fn gray<T: Sample>(&self, luma: u16) -> T {
        self.finish(((i32::from(luma) - self.luma_offset) * self.luma) << CHROMA_FRACTION)
    }

    /// Converts a block. The color samples have [`CHROMA_FRACTION`], and zero in the middle.
    fn convert<T: Sample>(
        &self,
        luma: &[u16; BLOCK],
        [cb, cr]: [&[i16; BLOCK]; 2],
    ) -> [[T; BLOCK]; 3] {
        let mut rgb = [[T::default(); BLOCK]; 3];
        if let Some(factors) = &self.small {
            let offset = self.luma_offset as i16;
            let luma = luma.map(|luma| (luma as i16).wrapping_sub(offset) << CHROMA_FRACTION);
            let times = |a: i16, b: i16| i32::from(a) * i32::from(b);
            for (c, output) in rgb.iter_mut().enumerate() {
                let (for_cb, for_cr) = (&factors[1 + 2 * c], &factors[2 + 2 * c]);
                for i in 0..BLOCK {
                    let sum = times(luma[i], factors[0][i]) + times(cb[i], for_cb[i]);
                    output[i] = self.finish(sum + times(cr[i], for_cr[i]));
                }
            }
        } else {
            for (output, [for_cb, for_cr]) in rgb.iter_mut().zip(self.chroma) {
                for i in 0..BLOCK {
                    let luma =
                        ((i32::from(luma[i]) - self.luma_offset) * self.luma) << CHROMA_FRACTION;
                    let sum = luma + i32::from(cb[i]) * for_cb + i32::from(cr[i]) * for_cr;
                    output[i] = self.finish(sum);
                }
            }
        }
        rgb
    }
}

/// Where a color sample lies between the two luma samples that it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Position {
    First,
    Center,
}

/// The two color samples closest to a luma sample, and how much the second one counts, out of 4.
/// The first one can be -1.
fn neighbors(luma: usize, position: Position, upsampling: Upsampling) -> (isize, u16) {
    let own = (luma / 2) as isize;
    match (upsampling, position, luma % 2) {
        (Upsampling::Nearest, ..) | (_, Position::First, 0) => (own, 0),
        (_, Position::First, _) => (own, 2),
        (_, Position::Center, 0) => (own - 1, 3),
        (_, Position::Center, _) => (own, 1),
    }
}

/// Brings the color planes to the size of the luma plane, one row at a time.
struct Upsampler {
    layout: ChromaLayout,
    across: Position,
    down: Position,
    upsampling: Upsampling,
    /// The middle of the range of values, with [`CHROMA_FRACTION`].
    middle: u16,
    /// A row between two rows of color samples, with one more sample at both ends.
    row: Vec<u16>,
    /// The rows of color samples, if they have to be converted.
    buffers: [Vec<u16>; 2],
}

impl Upsampler {
    fn new(frame: &Frame, upsampling: Upsampling) -> Self {
        let (across, down) = match frame.color().chroma_position {
            // Encoders for images make each color sample from a square of four pixels.
            ChromaPosition::Unknown => (Position::Center, Position::Center),
            ChromaPosition::Vertical => (Position::First, Position::Center),
            ChromaPosition::Colocated => (Position::First, Position::First),
        };
        Upsampler {
            layout: frame.layout(),
            across,
            down,
            upsampling,
            middle: 1 << (u32::from(frame.bit_depth()) - 1 + CHROMA_FRACTION),
            row: Vec::new(),
            buffers: Default::default(),
        }
    }

    /// Makes the color samples for a row of luma samples.
    fn fill(&mut self, plane: &Plane, y: usize, output: &mut [i16]) {
        let middle = self.middle;
        // The results fit into 16 bits, even if there is an overflow on the way.
        let center = |value: u16| value.wrapping_sub(middle) as i16;
        let (shift_x, shift_y) = self.layout.shifts();
        let [first_buffer, second_buffer] = &mut self.buffers;
        if shift_x == 0 {
            let row = plane.read_row(y, first_buffer);
            for (output, &sample) in output.iter_mut().zip(row) {
                *output = center(sample << CHROMA_FRACTION);
            }
            return;
        }

        let (first, weight) =
            if shift_y == 0 { (y as isize, 0) } else { neighbors(y, self.down, self.upsampling) };
        let last = plane.height() - 1;
        let above = plane.read_row(first.max(0) as usize, first_buffer);
        let below = plane.read_row(((first + 1) as usize).min(last), second_buffer);
        self.row.clear();
        self.row.push(0);
        let mix = |(&above, &below): (&u16, &u16)| above * (4 - weight) + below * weight;
        self.row.extend(above.iter().zip(below).map(mix));
        self.row[0] = self.row[1];
        self.row.push(self.row[plane.width()]);

        let pair = [0, 1].map(|x| neighbors(x, self.across, self.upsampling));
        let mix = |samples: &[u16], (first, weight): (isize, u16)| {
            let first = (first + 1) as usize;
            let sum = samples[first].wrapping_mul(4 - weight);
            center(sum.wrapping_add(samples[first + 1].wrapping_mul(weight)))
        };
        for (output, samples) in output.chunks_mut(2).zip(self.row.windows(3)) {
            for (output, neighbors) in output.iter_mut().zip(pair) {
                *output = mix(samples, neighbors);
            }
        }
    }
}

/// Copies a block of samples, with zeros behind the end of a row. The fixed size lets the compiler
/// use vector instructions.
#[inline(always)]
fn block<T: Copy + Default>(row: &[T], start: usize) -> [T; BLOCK] {
    let samples = &row[start..row.len().min(start + BLOCK)];
    match samples.try_into() {
        Ok(block) => block,
        Err(_) => std::array::from_fn(|i| samples.get(i).copied().unwrap_or_default()),
    }
}

/// Transparency, as samples from 0 to the largest value.
pub(super) struct Alpha<'a> {
    plane: Plane<'a>,
    bit_depth: u8,
    full_range: bool,
}

impl<'a> Alpha<'a> {
    pub fn new(frame: &'a Frame) -> Result<Self> {
        let plane = frame.planes().next().ok_or(DecodeError::Invalid("a plane is missing"))?;
        // Images should always use the full range here, but some do not.
        let full_range = frame.color().full_range;
        Ok(Alpha { plane, bit_depth: frame.bit_depth(), full_range })
    }

    /// Fills one of `height` rows, and changes the size if it is different.
    pub fn fill<T: Sample>(&self, y: usize, height: usize, output_depth: u8, output: &mut [T]) {
        let mut buffer = Vec::new();
        let row = self.plane.read_row(y * self.plane.height() / height, &mut buffer);
        let max = (1 << output_depth) - 1;
        let (offset, range) = if self.full_range {
            (0, (1 << self.bit_depth) - 1)
        } else {
            (16 << (self.bit_depth - 8), 219 << (self.bit_depth - 8))
        };
        let convert = |sample: u16| {
            if range == max && offset == 0 {
                return T::from_u16(sample);
            }
            let value = (i32::from(sample) - offset).clamp(0, range);
            T::from_u16(((value * max + range / 2) / range) as u16)
        };
        if row.len() == output.len() {
            for (output, &sample) in output.iter_mut().zip(row) {
                *output = convert(sample);
            }
        } else {
            let width = output.len();
            for (x, output) in output.iter_mut().enumerate() {
                *output = convert(row[x * row.len() / width]);
            }
        }
    }
}

/// Starting threads takes longer than converting so many pixels.
const SMALL_IMAGE: usize = 1 << 18;

/// Makes an image with red, green and blue, and with transparency if there is some.
pub(super) fn to_rgb<T: Sample>(
    frame: &Frame,
    alpha: Option<Alpha>,
    color: &ColorInfo,
    format: &Format,
) -> Result<Raster<T>> {
    let output_depth = format.bit_depth;
    let (width, height) = (frame.width(), frame.height());
    let conversion = match frame.layout() {
        ChromaLayout::Monochrome => Conversion::Weights([[0.0; 2]; 3]),
        _ => Conversion::new(color)?,
    };
    if !matches!(conversion, Conversion::Weights(_)) && frame.layout() != ChromaLayout::Yuv444 {
        return Err(DecodeError::Invalid("RGB planes of different sizes"));
    }
    let weights =
        if let Conversion::Weights(weights) = conversion { weights } else { [[0.0; 2]; 3] };
    let matrix = Matrix::new(weights, color.full_range, frame.bit_depth(), output_depth);
    let planes: Vec<Plane> = frame.planes().collect();
    let channels = if alpha.is_some() { 4 } else { 3 };
    let mut samples = vec![T::default(); width * height * channels];
    // The others go through the upsampler.
    let direct_planes = if let Conversion::Weights(_) = conversion { 1 } else { 3 };
    let convert = |(first, output): (usize, &mut [T])| {
        let mut upsampler = Upsampler::new(frame, format.upsampling);
        let mut chroma = [vec![0; width], vec![0; width]];
        let mut buffers = [const { Vec::new() }; 3];
        let mut opacity = vec![T::default(); if alpha.is_some() { width } else { 0 }];
        for (y, output) in (first..).zip(output.chunks_exact_mut(width * channels)) {
            let mut rows = [&[][..]; 3];
            let sources = planes.iter().zip(&mut buffers).take(direct_planes);
            for (row, (plane, buffer)) in rows.iter_mut().zip(sources) {
                *row = plane.read_row(y, buffer);
            }
            let luma = rows[0];
            if let Some(alpha) = &alpha {
                alpha.fill(y, height, output_depth, &mut opacity);
            }
            if let ([_, cb, cr], Conversion::Weights(_)) = (&planes[..], &conversion) {
                upsampler.fill(cb, y, &mut chroma[0]);
                upsampler.fill(cr, y, &mut chroma[1]);
            }
            for start in (0..width).step_by(BLOCK) {
                let luma: [u16; BLOCK] = block(luma, start);
                let rgb: [[T; BLOCK]; 3] = match (&conversion, &planes[..]) {
                    (Conversion::Weights(_), [_, _, _]) => {
                        let [cb, cr] = &chroma;
                        matrix.convert(&luma, [&block(cb, start), &block(cr, start)])
                    }
                    (Conversion::Planes, [_, _, _]) => {
                        [block(rows[2], start), luma, block(rows[1], start)]
                            .map(|plane: [u16; BLOCK]| plane.map(|sample| matrix.gray(sample)))
                    }
                    (Conversion::LosslessYCgCo, [_, _, _]) => lossless_ycgco(
                        &luma,
                        [&block(rows[1], start), &block(rows[2], start)],
                        frame.bit_depth(),
                        output_depth,
                    ),
                    _ => [luma.map(|sample| matrix.gray(sample)); 3],
                };
                let end = (start + BLOCK).min(width);
                let pixels = output[start * channels..end * channels].chunks_exact_mut(channels);
                if channels == 4 {
                    for (i, (pixel, &alpha)) in pixels.zip(&opacity[start..end]).enumerate() {
                        pixel.copy_from_slice(&[rgb[0][i], rgb[1][i], rgb[2][i], alpha]);
                    }
                } else {
                    for (i, pixel) in pixels.enumerate() {
                        pixel.copy_from_slice(&[rgb[0][i], rgb[1][i], rgb[2][i]]);
                    }
                }
            }
        }
    };
    // A few threads are enough, because the memory is not faster.
    let rows = 64;
    let threads = if width * height < SMALL_IMAGE { 1 } else { format.threads.min(8) };
    let parts = samples.chunks_mut(rows * width * channels).enumerate();
    let parts = parts.map(|(i, part)| (i * rows, part)).collect();
    in_parallel(threads, parts, convert);
    Ok(Raster { width, height, channels, samples })
}

fn lossless_ycgco<T: Sample>(
    luma: &[u16; BLOCK],
    [cg, co]: [&[u16; BLOCK]; 2],
    bit_depth: u8,
    output_depth: u8,
) -> [[T; BLOCK]; 3] {
    let middle = 1 << (bit_depth - 1);
    let max = (1 << (bit_depth - 2)) - 1;
    let output_max = (1 << output_depth) - 1;
    let mut rgb = [[T::default(); BLOCK]; 3];
    for i in 0..BLOCK {
        let (cg, co) = (i32::from(cg[i]) - middle, i32::from(co[i]) - middle);
        let rest = i32::from(luma[i]) - (cg >> 1);
        let green = cg + rest;
        let blue = rest - (co >> 1);
        for (output, value) in rgb.iter_mut().zip([co + blue, green, blue]) {
            output[i] = T::from_u16(((value.clamp(0, max) * output_max + max / 2) / max) as u16);
        }
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORMAT: Format = Format { bit_depth: 8, upsampling: Upsampling::Bilinear, threads: 2 };
    use crate::frame::Picture;
    use crate::grid::Grid;
    use crate::header::FrameSize;
    use std::sync::Arc;

    fn color(matrix: u8, full_range: bool) -> ColorInfo {
        let chroma_position = ChromaPosition::Unknown;
        ColorInfo { primaries: 1, transfer: 13, matrix, full_range, chroma_position }
    }

    /// A frame with one row.
    fn frame(layout: ChromaLayout, bit_depth: u8, color: ColorInfo, planes: [&[u16]; 3]) -> Frame {
        let size = FrameSize::new(planes[0].len(), 1);
        let planes = planes.map(|samples| {
            let mut plane = Grid::new(0..1, 0..samples.len(), 0);
            plane.row_mut(0, 0..samples.len()).copy_from_slice(samples);
            plane
        });
        let count = layout.planes();
        let planes = planes.into_iter().take(count).collect();
        let picture = Picture::from_planes(size, bit_depth, layout, color, planes);
        Frame { picture: Arc::new(picture) }
    }

    /// Converts a single pixel with 8 bits.
    fn pixel(matrix: u8, full_range: bool, [y, cb, cr]: [u16; 3]) -> [u8; 3] {
        let color = color(matrix, full_range);
        let frame = frame(ChromaLayout::Yuv444, 8, color, [&[y], &[cb], &[cr]]);
        let raster: Raster<u8> = to_rgb(&frame, None, &color, &FORMAT).unwrap();
        raster.samples.try_into().unwrap()
    }

    #[test]
    fn known_colors() {
        // Red and green, white and black, with the numbers that the standards give
        assert_eq!(pixel(6, false, [81, 90, 240]), [254, 0, 0]);
        assert_eq!(pixel(1, false, [173, 42, 26]), [0, 255, 1]);
        assert_eq!(pixel(1, false, [235, 128, 128]), [255; 3]);
        assert_eq!(pixel(1, false, [16, 128, 128]), [0; 3]);
        for matrix in [1, 2, 4, 5, 6, 7, 8, 9, 12] {
            assert_eq!(pixel(matrix, true, [100, 128, 128]), [100; 3], "{matrix}");
        }
        assert_eq!(pixel(8, true, [110, 118, 208]), [200, 100, 40]);
        assert_eq!(pixel(0, true, [100, 40, 200]), [200, 100, 40]);
        assert_eq!(pixel(0, false, [16, 235, 126]), [128, 0, 255]);
        for matrix in [3, 10, 11, 13, 14, 15, 17, 255] {
            assert!(Conversion::new(&color(matrix, true)).is_err(), "{matrix}");
        }
    }

    #[test]
    fn lossless_ycgco_is_exact() {
        for rgb in [[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255], [201, 7, 90]]
        {
            let [red, green, blue]: [i32; 3] = rgb;
            let co = red - blue;
            let rest = blue + (co >> 1);
            let cg = green - rest;
            let planes = [rest + (cg >> 1), cg + 512, co + 512].map(|sample| [sample as u16]);
            let color = color(16, true);
            assert_eq!(rgb_depth(ChromaLayout::Yuv444, 10, &color), 8);
            let frame = frame(ChromaLayout::Yuv444, 10, color, planes.each_ref().map(|p| &p[..]));
            let raster: Raster<u8> = to_rgb(&frame, None, &color, &FORMAT).unwrap();
            assert_eq!(raster.samples, rgb.map(|sample| sample as u8));
        }
    }

    #[test]
    fn small_numbers_give_the_same() {
        for (bit_depth, output_depth) in [(8, 8), (10, 10), (10, 8)] {
            let Ok(Conversion::Weights(weights)) = Conversion::new(&color(9, false)) else {
                panic!("there should be weights")
            };
            let mut matrix = Matrix::new(weights, false, bit_depth, output_depth);
            let luma = std::array::from_fn(|i| (i * 37 + 5) as u16 & ((1 << bit_depth) - 1));
            let chroma = |factor: usize| -> [i16; BLOCK] {
                let max = (1 << (bit_depth - 1)) - 1;
                std::array::from_fn(|i| ((((i * factor) as i16) & (2 * max + 1)) - max) << 4)
            };
            let (cb, cr) = (chroma(53), chroma(91));
            assert!(matrix.small.is_some());
            let small: [[u16; BLOCK]; 3] = matrix.convert(&luma, [&cb, &cr]);
            matrix.small = None;
            let large: [[u16; BLOCK]; 3] = matrix.convert(&luma, [&cb, &cr]);
            assert_eq!(small, large);
        }
    }

    #[test]
    fn color_positions() {
        let row = |position, upsampling| {
            let color = ColorInfo { chroma_position: position, ..color(1, true) };
            let frame =
                frame(ChromaLayout::Yuv422, 8, color, [&[0; 5], &[128, 132, 140], &[128; 3]]);
            let mut output = [0; 5];
            let plane = frame.planes().nth(1).unwrap();
            Upsampler::new(&frame, upsampling).fill(&plane, 0, &mut output);
            // Quarters of a step
            output.map(|sample| sample / 4)
        };
        let bilinear = Upsampling::Bilinear;
        assert_eq!(row(ChromaPosition::Unknown, bilinear), [0, 4, 12, 24, 40]);
        assert_eq!(row(ChromaPosition::Vertical, bilinear), [0, 8, 16, 32, 48]);
        assert_eq!(row(ChromaPosition::Colocated, bilinear), [0, 8, 16, 32, 48]);
        assert_eq!(row(ChromaPosition::Unknown, Upsampling::Nearest), [0, 0, 16, 16, 48]);
    }

    #[test]
    fn transparency() {
        let limited =
            frame(ChromaLayout::Monochrome, 8, color(1, false), [&[0, 16, 235, 255], &[], &[]]);
        let mut output = [0u8; 4];
        Alpha::new(&limited).unwrap().fill(0, 1, 8, &mut output);
        assert_eq!(output, [0, 0, 255, 255]);
        // A smaller plane is enlarged, and other bit depths are converted.
        let small = frame(ChromaLayout::Monochrome, 8, color(1, true), [&[0, 255], &[], &[]]);
        let mut output = [0u16; 4];
        Alpha::new(&small).unwrap().fill(0, 1, 10, &mut output);
        assert_eq!(output, [0, 0, 1023, 1023]);
    }
}
