//! Turning luma and color differences into red, green and blue.

mod direct;
mod rows;

use super::raster::Raster;
use super::{Format, Upsampling};
use crate::canvas::{Canvas, SharedSamples};
use crate::error::{DecodeError, Result};
use crate::frame::{Frame, Picture, Plane};
use crate::header::{ChromaLayout, ChromaPosition, ColorInfo};
use crate::sample::Sample;
use crate::threads::in_parallel;
pub(super) use direct::Direct;
use rows::{Colors, Matrix, BLOCK, WEIGHTS};

/// How to get from the planes to the channels of the image.
enum Conversion {
    /// There is only luma, which is gray.
    Gray,
    /// The planes are green, blue and red.
    Planes,
    /// Weights for the color planes, relative to luma. There is a pair for red, green and blue.
    Weights([[f64; 2]; 3]),
    /// The lossless kind of YCgCo, which takes two bits more than RGB.
    LosslessYCgCo,
}

impl Conversion {
    fn new(layout: ChromaLayout, color: &ColorInfo) -> Result<Self> {
        if layout == ChromaLayout::Monochrome {
            return Ok(Conversion::Gray);
        }
        let (red, blue) = match color.matrix {
            0 | 16 if layout != ChromaLayout::Yuv444 => {
                return Err(DecodeError::Invalid("RGB planes of different sizes"));
            }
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
    match Conversion::new(layout, color) {
        Ok(Conversion::LosslessYCgCo) => (bit_depth - 2).max(8),
        _ => bit_depth,
    }
}

/// Where a color sample lies between the two luma samples that it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Position {
    First,
    Center,
}

/// The first of the two color samples closest to a luma sample, and the weights of both, whose sum is
/// [`WEIGHTS`]. The first one can be -1.
fn neighbors(luma: usize, position: Position, upsampling: Upsampling) -> (isize, [i16; 2]) {
    let own = (luma / 2) as isize;
    match (upsampling, position, luma % 2) {
        (Upsampling::Nearest, ..) | (_, Position::First, 0) => (own, [4, 0]),
        (_, Position::First, _) => (own, [2, 2]),
        (_, Position::Center, 0) => (own - 1, [1, 3]),
        (_, Position::Center, _) => (own, [3, 1]),
    }
}

/// Makes the color samples for a row of luma samples.
struct Upsampler {
    layout: ChromaLayout,
    /// The size of the color planes.
    size: (usize, usize),
    down: Position,
    upsampling: Upsampling,
    /// The weights across, see [`Colors::weights`].
    weights: [[i16; 2]; 2],
    /// A row for each color plane, see [`Colors`].
    rows: [Vec<i16>; 2],
}

impl Upsampler {
    fn new(converter: &Converter) -> Self {
        let &Converter { layout, chroma_size, width, format, .. } = converter;
        let upsampling = format.upsampling;
        let (across, down) = match converter.chroma_position {
            // Encoders for images make each color sample from a square of four pixels.
            ChromaPosition::Unknown => (Position::Center, Position::Center),
            ChromaPosition::Vertical => (Position::First, Position::Center),
            ChromaPosition::Colocated => (Position::First, Position::First),
        };
        let first = match neighbors(0, across, upsampling) {
            (-1, weights) => weights,
            (_, [own, _]) => [0, own],
        };
        let weights = [first, neighbors(1, across, upsampling).1];
        let length = width.next_multiple_of(BLOCK);
        let length = if layout == ChromaLayout::Yuv444 { length } else { length / 2 + 2 };
        let rows = [vec![0; length], vec![0; length]];
        Upsampler { layout, size: chroma_size, down, upsampling, weights, rows }
    }

    /// Fills the rows from the samples of a frame. See [`Converter::fill_rows`] for `row`.
    fn fill<P: Sample>(&mut self, row: FindRow<P>, y: usize, matrix: &Matrix) {
        let (width, height) = self.size;
        for (plane, output) in (1..).zip(&mut self.rows) {
            let (first, weights) = match self.layout {
                ChromaLayout::Yuv444 => {
                    rows::center(row(plane, y), matrix, output);
                    continue;
                }
                ChromaLayout::Yuv420 => neighbors(y, self.down, self.upsampling),
                _ => (y as isize, [WEIGHTS, 0]),
            };
            let second = ((first + 1) as usize).min(height - 1);
            let second = if weights[1] == 0 { first as usize } else { second };
            let sources = [first.max(0) as usize, second].map(|y| row(plane, y));
            rows::mix_rows(sources, weights, matrix, &mut output[1..]);
            output[0] = output[1];
            output[width + 1] = output[width];
        }
    }

    /// Makes red, green and blue from these rows and from luma.
    fn convert<P: Sample, T: Sample>(&self, luma: &[P], matrix: &Matrix, output: [&mut [T]; 3]) {
        let rows = self.rows.each_ref().map(|row| &row[..]);
        let weights = self.weights;
        if self.layout == ChromaLayout::Yuv444 {
            rows::convert(luma, Colors::<false> { rows, weights }, matrix, output);
        } else {
            rows::convert(luma, Colors::<true> { rows, weights }, matrix, output);
        }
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
        let y = y * self.plane.height() / height;
        if self.plane.has_bytes() {
            self.fill_from(self.plane.samples::<u8>(y), output_depth, output);
        } else {
            self.fill_from(self.plane.samples::<u16>(y), output_depth, output);
        }
    }

    fn fill_from<P: Sample, T: Sample>(&self, row: &[P], output_depth: u8, output: &mut [T]) {
        let max = (1 << output_depth) - 1;
        let (offset, range) = if self.full_range {
            (0, (1 << self.bit_depth) - 1)
        } else {
            (16 << (self.bit_depth - 8), 219 << (self.bit_depth - 8))
        };
        let convert = |sample: P| {
            if range == max && offset == 0 {
                return T::new(sample.to_i32());
            }
            let value = (sample.to_i32() - offset).clamp(0, range);
            T::new((value * max + range / 2) / range)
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

/// Makes an image with the colors of a frame: one channel for gray, or red, green and blue. The
/// transparency follows if there is some. The format can also ask for all four channels. `memory` gives
/// room for so many samples.
pub(super) fn to_rgb<T: Sample>(
    frame: &Frame,
    alpha: Option<Alpha>,
    color: &ColorInfo,
    format: &Format,
    memory: impl FnOnce(usize) -> SharedSamples<T>,
) -> Result<Raster<T>> {
    /// So many rows are a piece of work.
    const ROWS: usize = 64;
    let converter = Converter::new(&frame.picture, color, format)?;
    let (width, height) = (converter.width, converter.height);
    let channels = converter.channels(alpha.is_some());
    let parts = (0..height).step_by(ROWS).map(|start| start..(start + ROWS).min(height));
    let parts = parts.collect();
    let samples = Canvas::with_one_plane(width * channels, parts, memory);

    let planes: Vec<Plane> = frame.planes().collect();
    let has_bytes = planes.iter().all(Plane::has_bytes);
    // A few threads are enough, because the memory is not faster.
    let threads = if width * height < SMALL_IMAGE { 1 } else { format.threads.min(8) };
    in_parallel(threads, (0..height.div_ceil(ROWS)).collect(), |i| {
        let (first, alpha) = (i * ROWS, alpha.as_ref());
        samples.make(i, |output| {
            let rows = &mut output.rows(width * channels);
            match has_bytes {
                true => converter.fill_rows(first, &|i, y| planes[i].samples::<u8>(y), alpha, rows),
                false => {
                    converter.fill_rows(first, &|i, y| planes[i].samples::<u16>(y), alpha, rows)
                }
            }
        });
    });
    Ok(Raster { width, height, channels, samples: samples.into_first_plane() })
}

/// How to make the pixels of an image from its planes.
struct Converter {
    width: usize,
    height: usize,
    layout: ChromaLayout,
    /// The width and height of the color planes, if there are some.
    chroma_size: (usize, usize),
    chroma_position: ChromaPosition,
    /// The number of bits that the samples have before.
    bit_depth: u8,
    conversion: Conversion,
    matrix: Matrix,
    format: Format,
}

/// Gives a row of a plane without the samples beyond the edge. Those of the frame have the type `P` in
/// memory.
type FindRow<'a, P> = &'a dyn Fn(usize, usize) -> &'a [P];

impl Converter {
    fn new(picture: &Picture, color: &ColorInfo, format: &Format) -> Result<Self> {
        let &Picture { size, layout, bit_depth, color: ColorInfo { chroma_position, .. }, .. } =
            picture;
        let conversion = Conversion::new(layout, color)?;
        let weights =
            if let Conversion::Weights(weights) = conversion { weights } else { [[0.0; 2]; 3] };
        let (shift_x, shift_y) = layout.shifts();
        Ok(Converter {
            width: size.upscaled_width,
            height: size.height,
            layout,
            chroma_size: size.plane_size(shift_x, shift_y),
            chroma_position,
            bit_depth,
            conversion,
            matrix: Matrix::new(weights, color.full_range, bit_depth, format.bit_depth),
            format: *format,
        })
    }

    /// The number of channels of the image.
    fn channels(&self, has_alpha: bool) -> usize {
        match self.format.rgba {
            true => 4,
            false => self.color_channels() + usize::from(has_alpha),
        }
    }

    /// How many different channels there are without transparency.
    fn color_channels(&self) -> usize {
        match self.conversion {
            Conversion::Gray => 1,
            _ => 3,
        }
    }

    /// Fills some rows of the image. `first` is the number of the first one. `row` gives the rows of the
    /// planes.
    fn fill_rows<'o, P: Sample, T: Sample>(
        &self,
        first: usize,
        row: FindRow<P>,
        alpha: Option<&Alpha>,
        output: &mut dyn Iterator<Item = &'o mut [T]>,
    ) {
        let &Converter { width, height, bit_depth, ref matrix, format, .. } = self;
        // Each channel has a row of its own first. The one for alpha stays as it is if nothing is
        // transparent.
        let count = self.color_channels() + usize::from(alpha.is_some() || format.rgba);
        let opaque = T::new((1 << format.bit_depth) - 1);
        let mut channels = vec![vec![opaque; width.next_multiple_of(BLOCK)]; count];
        let mut upsampler = Upsampler::new(self);
        let mut buffer = Vec::new();
        for (y, output) in (first..).zip(output) {
            match (&self.conversion, &mut channels[..]) {
                (Conversion::Planes, [red, green, blue, ..]) => {
                    for (plane, output) in [green, blue, red].into_iter().enumerate() {
                        rows::scale(row(plane, y), matrix, output);
                    }
                }
                (Conversion::Weights(_), [red, green, blue, ..]) => {
                    upsampler.fill(row, y, matrix);
                    let luma = whole_blocks(row(0, y), &mut buffer);
                    upsampler.convert(luma, matrix, [red, green, blue]);
                }
                (Conversion::LosslessYCgCo, [red, green, blue, ..]) => {
                    let depths = (bit_depth, format.bit_depth);
                    let planes = [0, 1, 2].map(|plane| row(plane, y));
                    lossless_ycgco(planes, depths, [red, green, blue]);
                }
                (_, channels) => rows::scale(row(0, y), matrix, &mut channels[0]),
            }
            if let (Some(alpha), Some(channel)) = (alpha, channels.last_mut()) {
                alpha.fill(y, height, format.bit_depth, &mut channel[..width]);
            }
            match &channels[..] {
                [gray, alpha] if format.rgba => {
                    rows::join([gray, gray, gray, alpha], output.as_chunks_mut().0);
                }
                [a, b] => rows::join([a, b], output.as_chunks_mut().0),
                [a, b, c] => rows::join([a, b, c], output.as_chunks_mut().0),
                [a, b, c, d] => rows::join([a, b, c, d], output.as_chunks_mut().0),
                _ => output.copy_from_slice(&channels[0][..width]),
            }
        }
    }
}

/// Makes a row longer, so that it consists of blocks. Most rows are long enough, and are not copied.
fn whole_blocks<'a, P: Sample>(row: &'a [P], buffer: &'a mut Vec<P>) -> &'a [P] {
    if row.len() % BLOCK == 0 {
        return row;
    }
    buffer.clear();
    buffer.extend_from_slice(row);
    buffer.resize(row.len().next_multiple_of(BLOCK), P::default());
    buffer
}

fn lossless_ycgco<P: Sample, T: Sample>(
    [luma, cg, co]: [&[P]; 3],
    (bit_depth, output_depth): (u8, u8),
    [red, green, blue]: [&mut [T]; 3],
) {
    let middle = 1 << (bit_depth - 1);
    let max = (1 << (bit_depth - 2)) - 1;
    let output_max = (1 << output_depth) - 1;
    let finish = |value: i32| T::new((value.clamp(0, max) * output_max + max / 2) / max);
    for x in 0..luma.len() {
        let (cg, co) = (cg[x].to_i32() - middle, co[x].to_i32() - middle);
        let rest = luma[x].to_i32() - (cg >> 1);
        let without_co = rest - (co >> 1);
        red[x] = finish(co + without_co);
        green[x] = finish(cg + rest);
        blue[x] = finish(without_co);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::frame::tests::with_bytes;
    use crate::frame::Picture;
    use crate::grid::Grid;
    use crate::header::FrameSize;
    use std::sync::Arc;

    const FORMAT: Format =
        Format { bit_depth: 8, rgba: false, upsampling: Upsampling::Bilinear, threads: 2 };

    fn color(matrix: u8, full_range: bool) -> ColorInfo {
        let chroma_position = ChromaPosition::Unknown;
        ColorInfo { primaries: 1, transfer: 13, matrix, full_range, chroma_position }
    }

    /// A frame whose planes consist of these rows.
    fn frame(
        layout: ChromaLayout,
        bit_depth: u8,
        color: ColorInfo,
        planes: &[Vec<Vec<u16>>],
    ) -> Frame {
        let size = FrameSize::new(planes[0][0].len(), planes[0].len());
        let planes = planes.iter().map(|rows| {
            let mut plane = Grid::new(0..rows.len(), 0..rows[0].len(), 0);
            for (y, row) in rows.iter().enumerate() {
                plane.row_mut(y, 0..row.len()).copy_from_slice(row);
            }
            plane
        });
        let picture = Picture::from_planes(size, bit_depth, layout, color, planes.collect());
        Frame { picture: Arc::new(picture) }
    }

    /// Converts a single pixel with 8 bits.
    fn pixel(matrix: u8, full_range: bool, samples: [u16; 3]) -> [u8; 3] {
        let color = color(matrix, full_range);
        let planes = samples.map(|sample| vec![vec![sample]]);
        let frame = frame(ChromaLayout::Yuv444, 8, color, &planes);
        let raster: Raster<u8> = to_rgb(&frame, None, &color, &FORMAT, SharedSamples::new).unwrap();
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
            let conversion = Conversion::new(ChromaLayout::Yuv444, &color(matrix, true));
            assert!(conversion.is_err(), "{matrix}");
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
            let planes =
                [rest + (cg >> 1), cg + 512, co + 512].map(|sample| vec![vec![sample as u16]]);
            let color = color(16, true);
            assert_eq!(rgb_depth(ChromaLayout::Yuv444, 10, &color), 8);
            let frame = frame(ChromaLayout::Yuv444, 10, color, &planes);
            let raster: Raster<u8> =
                to_rgb(&frame, None, &color, &FORMAT, SharedSamples::new).unwrap();
            assert_eq!(raster.samples, rgb.map(|sample| sample as u8));
        }
    }

    /// Computes one pixel after the other.
    fn simple(frame: &Frame, color: &ColorInfo, format: &Format) -> Vec<u16> {
        let planes: Vec<Vec<Vec<i64>>> = frame
            .planes()
            .map(|plane| plane.rows().map(|row| row.iter().map(|&v| v.into()).collect()).collect())
            .collect();
        let (shift_x, shift_y) = frame.layout().shifts();
        let (across, down) = match frame.color().chroma_position {
            ChromaPosition::Unknown => (Position::Center, Position::Center),
            ChromaPosition::Vertical => (Position::First, Position::Center),
            ChromaPosition::Colocated => (Position::First, Position::First),
        };
        // The samples around a pixel, and their weights out of 4
        let around = |place: usize, shift: usize, position: Position| {
            if shift == 0 {
                return [(place as isize, 4), (place as isize, 0)];
            }
            let (first, [a, b]) = neighbors(place, position, format.upsampling);
            [(first, i64::from(a)), (first + 1, i64::from(b))]
        };
        let chroma = |plane: usize, x: usize, y: usize| {
            let rows = &planes[plane];
            let mut sum = 0;
            for (row, in_row) in around(y, shift_y, down) {
                let row = &rows[row.clamp(0, rows.len() as isize - 1) as usize];
                for (x, in_column) in around(x, shift_x, across) {
                    sum += row[x.clamp(0, row.len() as isize - 1) as usize] * in_row * in_column;
                }
            }
            sum - (16 << (frame.bit_depth() - 1))
        };

        let unit = 1i64 << (frame.bit_depth() - 8);
        let (luma_range, chroma_range, lowest) = match color.full_range {
            true => ((256 * unit) - 1, (256 * unit) - 1, 0),
            false => (219 * unit, 224 * unit, 16 * unit),
        };
        let max = (1i64 << format.bit_depth) - 1;
        let fixed =
            |weight: f64, range: i64| (weight * 8192.0 * max as f64 / range as f64).round() as i64;
        let finish = |sum: i64| ((sum + (1 << 16)) >> 17).clamp(0, max) as u16;
        let luma = |plane: usize, x: usize, y: usize| {
            (planes[plane][y][x] - lowest) * 16 * fixed(1.0, luma_range)
        };
        let mut output = vec![];
        for y in 0..frame.height() {
            for x in 0..frame.width() {
                match Conversion::new(frame.layout(), color).unwrap() {
                    Conversion::Gray => output.push(finish(luma(0, x, y))),
                    Conversion::Planes => output.extend([2, 0, 1].map(|c| finish(luma(c, x, y)))),
                    Conversion::Weights(weights) => {
                        output.extend(weights.map(|[for_cb, for_cr]| {
                            let cb = chroma(1, x, y) * fixed(for_cb, chroma_range);
                            let cr = chroma(2, x, y) * fixed(for_cr, chroma_range);
                            finish(luma(0, x, y) + cb + cr)
                        }))
                    }
                    Conversion::LosslessYCgCo => unreachable!("this has its own test"),
                }
            }
        }
        output
    }

    /// Random frames give the same as with the simple way, with all instructions.
    #[test]
    fn rows_are_the_same_as_single_pixels() {
        let mut random = Random::new(7);
        let layouts = [
            ChromaLayout::Monochrome,
            ChromaLayout::Yuv420,
            ChromaLayout::Yuv422,
            ChromaLayout::Yuv444,
        ];
        let positions =
            [ChromaPosition::Unknown, ChromaPosition::Vertical, ChromaPosition::Colocated];
        let depths = [(8, 8), (10, 10), (10, 8), (12, 12), (12, 8)];
        for i in 0..400 {
            let (layout, (bit_depth, output_depth)) = (layouts[i % 4], depths[i / 4 % 5]);
            let matrix = if layout == ChromaLayout::Yuv444 && i % 5 == 0 {
                0
            } else {
                [1, 5, 8, 9][random.below(4)]
            };
            let chroma_position = positions[random.below(3)];
            let color = ColorInfo { chroma_position, ..color(matrix, random.below(2) == 0) };
            let (width, height) = (1 + random.below(100), 1 + random.below(6));
            let (shift_x, shift_y) = layout.shifts();
            let planes: Vec<Vec<Vec<u16>>> = (0..layout.planes())
                .map(|plane| {
                    let shifts = if plane == 0 { (0, 0) } else { (shift_x, shift_y) };
                    let (width, height) =
                        FrameSize::new(width, height).plane_size(shifts.0, shifts.1);
                    // Often the smallest and the largest value
                    let mut sample = || match random.below(4) {
                        0 => 0,
                        1 => (1 << bit_depth) - 1,
                        _ => random.below(1 << bit_depth) as u16,
                    };
                    (0..height).map(|_| (0..width).map(|_| sample()).collect()).collect()
                })
                .collect();
            let shorts = frame(layout, bit_depth, color, &planes);
            let upsampling = [Upsampling::Bilinear, Upsampling::Nearest][random.below(2)];
            let format = Format { bit_depth: output_depth, rgba: false, upsampling, threads: 1 };
            let expected = simple(&shorts, &color, &format);
            let mut frames = vec![shorts];
            if bit_depth == 8 {
                let picture = with_bytes(&frames[0].picture);
                frames.push(Frame { picture: Arc::new(picture) });
            }

            let check = || {
                for frame in &frames {
                    let name = format!("{width}x{height}, {layout:?}, {bit_depth}, {color:?}");
                    let samples: Vec<u16> = if output_depth == 8 {
                        let raster =
                            to_rgb::<u8>(frame, None, &color, &format, SharedSamples::new).unwrap();
                        raster.samples.into_iter().map(u16::from).collect()
                    } else {
                        to_rgb::<u16>(frame, None, &color, &format, SharedSamples::new)
                            .unwrap()
                            .samples
                    };
                    assert!(samples == expected, "{name}, {format:?}");
                }
            };
            #[cfg(target_arch = "x86_64")]
            crate::simd::with_each_level(check);
            #[cfg(not(target_arch = "x86_64"))]
            check();
        }
    }

    #[test]
    fn transparency() {
        let gray = |color: ColorInfo, samples: &[u16]| {
            frame(ChromaLayout::Monochrome, 8, color, &[vec![samples.to_vec()]])
        };
        let limited = gray(color(1, false), &[0, 16, 235, 255]);
        let mut output = [0u8; 4];
        Alpha::new(&limited).unwrap().fill(0, 1, 8, &mut output);
        assert_eq!(output, [0, 0, 255, 255]);
        // A smaller plane is enlarged, and other bit depths are converted.
        let small = gray(color(1, true), &[0, 255]);
        let mut output = [0u16; 4];
        Alpha::new(&small).unwrap().fill(0, 1, 10, &mut output);
        assert_eq!(output, [0, 0, 1023, 1023]);

        // It is the last channel, for gray and for colors.
        let to_rgb = |frame: &Frame, has_alpha: bool, rgba| {
            let alpha = has_alpha.then(|| Alpha::new(&small).unwrap());
            let format = Format { rgba, ..FORMAT };
            let raster =
                to_rgb::<u8>(frame, alpha, &frame.color(), &format, SharedSamples::new).unwrap();
            (raster.channels, raster.samples)
        };
        let frames = [[1, 4], [2, 5], [3, 6]].map(|samples| vec![samples.to_vec()]);
        let (gray, colors) = (
            gray(color(1, true), &[7, 9]),
            frame(ChromaLayout::Yuv444, 8, color(0, true), &frames),
        );
        assert_eq!(to_rgb(&gray, true, false), (2, vec![7, 0, 9, 255]));
        assert_eq!(to_rgb(&gray, true, true), (4, vec![7, 7, 7, 0, 9, 9, 9, 255]));
        assert_eq!(to_rgb(&gray, false, true), (4, vec![7, 7, 7, 255, 9, 9, 9, 255]));
        for rgba in [false, true] {
            assert_eq!(to_rgb(&colors, true, rgba), (4, vec![3, 1, 2, 0, 6, 4, 5, 255]));
        }
        assert_eq!(to_rgb(&colors, false, true), (4, vec![3, 1, 2, 255, 6, 4, 5, 255]));
    }
}
