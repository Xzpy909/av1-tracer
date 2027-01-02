//! Converting an image while its frame is drawn.

use super::{Converter, FindRow, Format, Raster};
use crate::avif::raster::View;
use crate::canvas::{Canvas, SharedSamples, Stripes};
use crate::error::Result;
use crate::frame::{Picture, Taker};
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo};
use crate::pool::lock;
use crate::sample::Sample;
use std::ops::Range;
use std::sync::{Mutex, PoisonError, RwLock};

/// Makes the pixels of an image as soon as the bands of its frame are finished. Their samples are still
/// in the cache then, and the frame needs no memory for all of them.
pub(in crate::avif) struct Direct<T> {
    converter: Converter,
    /// What to show, if this is not the image as it is stored.
    view: Option<View>,
    /// The first row of each band, and the height of the image.
    starts: Vec<usize>,
    /// The rows of each part. There is one part for each band. If rows also need color samples from the
    /// band above or below, there is another part with the two rows next to each border between bands.
    parts: Vec<Range<usize>>,
    pixels: RwLock<Option<Pixels<T>>>,
    /// For each of these borders, what the band that was finished first has next to it.
    borders: Vec<Mutex<Option<Border>>>,
    /// Memory for the rows of a part before they are put where the view has them.
    memory: Mutex<Vec<Vec<T>>>,
}

/// The pixels of an image, as far as they are there.
enum Pixels<T> {
    Rows(Canvas<T>),
    /// The rows of the image become columns, so the parts are next to each other.
    Columns(Stripes<T>),
}

/// A row of each plane.
type Border = Vec<Vec<u16>>;

impl<T: Sample> Direct<T> {
    /// `memory` gives room for so many samples.
    pub fn new(
        picture: &Picture,
        color: &ColorInfo,
        format: &Format,
        view: View,
        memory: impl FnOnce(usize) -> SharedSamples<T>,
    ) -> Result<Self> {
        let converter = Converter::new(picture, color, format)?;
        let bands = 0..picture.band_count();
        let starts = bands.map(|band| picture.band_rows(band, 0).start);
        let starts: Vec<_> = starts.chain([converter.height]).collect();
        let bands: Vec<_> = starts.windows(2).map(|rows| rows[0]..rows[1]).collect();
        let has_borders = converter.layout == ChromaLayout::Yuv420;
        let parts = match has_borders {
            true => split_at_borders(&bands),
            false => bands,
        };
        let borders = starts[1..starts.len() - 1].iter().filter(|_| has_borders);
        let view = Some(view).filter(|view| !view.is_same(converter.width, converter.height));
        let channels = converter.channels(false);
        let pixels = if let Some(view) = &view {
            let mut places: Vec<_> = parts.iter().map(|rows| view.place(rows.clone())).collect();
            if view.is_reversed() {
                places.reverse();
            }
            if view.is_turned() {
                let columns = places.iter().map(|p| p.start * channels..p.end * channels);
                Pixels::Columns(Stripes::new(view.height, columns.collect(), memory))
            } else {
                Pixels::Rows(Canvas::with_one_plane(view.width * channels, places, memory))
            }
        } else {
            Pixels::Rows(Canvas::with_one_plane(converter.width * channels, parts.clone(), memory))
        };
        Ok(Direct {
            view,
            borders: borders.map(|_| Mutex::default()).collect(),
            parts,
            pixels: RwLock::new(Some(pixels)),
            starts,
            converter,
            memory: Mutex::default(),
        })
    }

    /// Whether all pixels are there.
    pub fn is_finished(&self) -> bool {
        let pixels = self.pixels.read().unwrap_or_else(PoisonError::into_inner);
        pixels.as_ref().is_some_and(|pixels| match pixels {
            Pixels::Rows(canvas) => canvas.is_complete(),
            Pixels::Columns(stripes) => stripes.is_complete(),
        })
    }

    /// Gives the image, which has to be finished. This is possible once.
    pub fn take_raster(&self) -> Raster<T> {
        let pixels = self.pixels.write().unwrap_or_else(PoisonError::into_inner).take();
        let samples = match pixels.expect("nobody has taken the image yet") {
            Pixels::Rows(canvas) => canvas.into_first_plane(),
            Pixels::Columns(stripes) => stripes.into_samples(),
        };
        let &Converter { width, height, .. } = &self.converter;
        let (width, height) = self.view.map_or((width, height), |view| (view.width, view.height));
        Raster { width, height, channels: self.converter.channels(false), samples }
    }

    /// Makes the pixels of a part. `row` gives the rows of the planes.
    fn make<P: Sample>(&self, part: usize, row: FindRow<P>) {
        let pixels = self.pixels.read().unwrap_or_else(PoisonError::into_inner);
        let pixels = pixels.as_ref().expect("the image is not finished");
        let (first, length) = (self.parts[part].start, self.row_length());
        match (pixels, &self.view) {
            (Pixels::Rows(canvas), None) => canvas.make(part, |output| {
                self.converter.fill_rows(first, row, None, &mut output.rows(length));
            }),
            (_, Some(view)) => match self.converter.channels(false) {
                1 => self.show::<P, 1>(part, row, view, pixels),
                3 => self.show::<P, 3>(part, row, view, pixels),
                _ => self.show::<P, 4>(part, row, view, pixels),
            },
            (Pixels::Columns(_), None) => unreachable!("only a view can turn the image"),
        }
    }

    /// The number of samples in a row of the image as it is stored.
    fn row_length(&self) -> usize {
        self.converter.width * self.converter.channels(false)
    }

    /// The same as [`make`](Self::make), if the pixels have another order in the end.
    fn show<P: Sample, const N: usize>(
        &self,
        part: usize,
        row: FindRow<P>,
        view: &View,
        pixels: &Pixels<T>,
    ) {
        let (rows, length) = (self.parts[part].clone(), self.row_length());
        let place = view.place(rows.clone());
        let mut memory = lock(&self.memory).pop().unwrap_or_default();
        if !place.is_empty() {
            memory.resize(rows.len() * length, T::default());
            let output = &mut memory.chunks_exact_mut(length);
            self.converter.fill_rows(rows.start, row, None, output);
        }
        let source = (&memory[..], self.converter.width, rows.start);
        let number = if view.is_reversed() { self.parts.len() - 1 - part } else { part };
        match pixels {
            Pixels::Rows(canvas) => canvas.make(number, |output| {
                for (y, output) in place.zip(output.rows(view.width * N)) {
                    view.copy::<T, N>((0, y), source, output);
                }
            }),
            Pixels::Columns(stripes) => stripes.make(number, |y, output| {
                view.copy::<T, N>((place.start, y), source, output);
            }),
        }
        lock(&self.memory).push(memory);
    }
}

/// The inner rows of each band, and between them the two rows at each border.
fn split_at_borders(bands: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut parts = Vec::new();
    let mut start = 0;
    for band in &bands[..bands.len() - 1] {
        let border = band.end - 1..band.end + 1;
        parts.extend([start..border.start, border.clone()]);
        start = border.end;
    }
    parts.push(start..bands[bands.len() - 1].end);
    parts
}

impl<P: Sample, T: Sample> Taker<P> for Direct<T> {
    fn take(&self, band: usize, planes: &[Grid<P, &[P]>]) {
        let Converter { width, chroma_size, .. } = self.converter;
        let width = |plane: usize| if plane == 0 { width } else { chroma_size.0 };
        let row = |plane: usize, y: usize| planes[plane].row(y, 0..width(plane));
        if self.borders.is_empty() {
            return self.make(band, &row);
        }
        self.make(2 * band, &row);

        let rows = self.starts[band]..self.starts[band + 1];
        let borders = [(band.wrapping_sub(1), rows.start, true), (band, rows.end - 1, false)];
        for (index, y, is_below) in borders {
            let Some(border) = self.borders.get(index) else { continue };
            let own = |plane: usize| {
                let samples = row(plane, if plane == 0 { y } else { y / 2 });
                samples.iter().map(|sample| sample.to_u16()).collect::<Vec<_>>()
            };
            let own: Border = (0..planes.len()).map(own).collect();
            let other = {
                let mut border = lock(border);
                let other = border.take();
                if other.is_none() {
                    *border = Some(own);
                    continue;
                }
                other.unwrap_or_default()
            };
            let (above, below) = if is_below { (&other, &own) } else { (&own, &other) };
            let first = self.starts[index + 1] - 1;
            let row = |plane: usize, y: usize| {
                let is_above = y == if plane == 0 { first } else { first / 2 };
                let rows = if is_above { above } else { below };
                &rows[plane][..]
            };
            self.make(2 * index + 1, &row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::to_rgb;
    use super::*;
    use crate::avif::boxes::Transform;
    use crate::avif::raster::tests::random_transforms;
    use crate::avif::Upsampling;
    use crate::encode::tests::Random;
    use crate::frame::Frame;
    use crate::header::{ChromaPosition, FrameSize};
    use crate::pool::Pool;
    use std::sync::Arc;

    /// Makes an image from the bands of a picture, in a random order and on several threads.
    fn convert<P: Sample, T: Sample>(
        picture: &Picture,
        source: &[Grid<u16>],
        format: &Format,
        transforms: &[Transform],
        random: &mut Random,
    ) -> Raster<T> {
        let size = (picture.size.upscaled_width, picture.size.height);
        let view = View::new(size, transforms).unwrap();
        let direct =
            Direct::<T>::new(picture, &picture.color, format, view, SharedSamples::new).unwrap();
        let count = picture.band_count();
        let mut bands: Vec<(usize, Vec<Grid<P>>)> = (0..count)
            .map(|band| {
                let planes = source.iter().enumerate().map(|(plane, source)| {
                    let shift_y = if plane == 0 { 0 } else { picture.layout.shifts().1 };
                    let (rows, columns) = (picture.band_rows(band, shift_y), source.columns());
                    let samples = rows.clone().flat_map(|y| {
                        // The bands can end behind the last row of the picture.
                        let y = y.min(source.rows().end - 1);
                        source.row(y, columns.clone()).iter().map(|&sample| P::new(sample.into()))
                    });
                    Grid::from_data(rows, columns.clone(), samples.collect())
                });
                (band, planes.collect())
            })
            .collect();
        (1..count).for_each(|i| bands.swap(i, random.below(i + 1)));
        let (first, second) = bands.split_at(random.below(count + 1));
        std::thread::scope(|scope| {
            for bands in [first, second] {
                let direct = &direct;
                scope.spawn(move || {
                    for (band, planes) in bands {
                        assert!(!direct.is_finished());
                        direct.take(*band, &planes.iter().map(Grid::view).collect::<Vec<_>>());
                    }
                });
            }
        });
        assert!(direct.is_finished());
        direct.take_raster()
    }

    /// The pixels are the same as if the whole frame was there first, and was turned and cropped then.
    #[test]
    fn bands_give_the_same_as_whole_frames() {
        let mut random = Random::new(1);
        let pool = Pool::new(1);
        let layouts = [
            ChromaLayout::Monochrome,
            ChromaLayout::Yuv420,
            ChromaLayout::Yuv422,
            ChromaLayout::Yuv444,
        ];
        let positions =
            [ChromaPosition::Unknown, ChromaPosition::Vertical, ChromaPosition::Colocated];
        for i in 0..300 {
            let (layout, (bit_depth, output_depth)) =
                (layouts[i % 4], [(8, 8), (10, 10), (10, 8), (12, 12)][i / 4 % 4]);
            // Often, only one or two rows are in the last band.
            let (band_log2, offset) = (6 + random.below(2) as u32, [0, 8][random.below(2)]);
            let height = match random.below(2) {
                0 => 1 + random.below(300),
                _ => ((1 + random.below(3)) << band_log2) - offset + 1 + random.below(3),
            };
            let size = FrameSize::new(1 + random.below(70), height);
            let matrix = if layout == ChromaLayout::Yuv444 && i % 3 == 0 { 0 } else { 6 };
            let color = ColorInfo {
                primaries: 1,
                transfer: 13,
                matrix,
                full_range: random.below(2) == 0,
                chroma_position: positions[random.below(3)],
            };
            let upsampling = [Upsampling::Bilinear, Upsampling::Nearest][random.below(2)];
            let rgba = random.below(3) == 0;
            let format = Format { bit_depth: output_depth, rgba, upsampling, threads: 1 };

            let bands = (band_log2, offset);
            let picture = Picture::new(size, bit_depth, layout, color, bands, pool.queue(), None);
            let planes: Vec<Grid<u16>> = (0..layout.planes())
                .map(|plane| {
                    let (shift_x, shift_y) = if plane == 0 { (0, 0) } else { layout.shifts() };
                    let (width, height) = size.plane_size(shift_x, shift_y);
                    let samples =
                        (0..width * height).map(|_| random.below(1 << bit_depth) as u16).collect();
                    Grid::from_data(0..height, 0..width, samples)
                })
                .collect();
            let whole = Picture::from_planes(size, bit_depth, layout, color, planes.clone());
            let whole = Frame { picture: Arc::new(whole) };

            let count = random.below(4);
            let transforms =
                random_transforms((size.upscaled_width, size.height), count, &mut random);
            let all: Vec<_> = transforms.iter().collect();

            let name = format!("{size:?}, {layout:?}, {bit_depth} bits, {bands:?}, {format:?}");
            let name = format!("{name}, {transforms:?}");
            if output_depth == 8 {
                let result = match bit_depth {
                    8 => convert::<u8, u8>(&picture, &planes, &format, &transforms, &mut random),
                    _ => convert::<u16, u8>(&picture, &planes, &format, &transforms, &mut random),
                };
                let expected =
                    to_rgb::<u8>(&whole, None, &color, &format, SharedSamples::new).unwrap();
                assert!(result == expected.apply(&all, 1).unwrap(), "{name}");
            } else {
                let result =
                    convert::<u16, u16>(&picture, &planes, &format, &transforms, &mut random);
                let expected =
                    to_rgb::<u16>(&whole, None, &color, &format, SharedSamples::new).unwrap();
                assert!(result == expected.apply(&all, 1).unwrap(), "{name}");
            }
        }
    }
}
