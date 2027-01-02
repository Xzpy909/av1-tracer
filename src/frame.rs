//! Frames that were decoded, or that will be encoded.

use crate::canvas::{Band, Canvas};
use crate::cdf::Cdfs;
use crate::error::EncodeError;
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, FrameHeader, FrameSize};
use crate::motion::FrameMotion;
use crate::pool::{lock, wait, Queue};
use crate::sample::Sample;
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// The samples of a frame, which may still be in the works. The planes are divided into bands, and
/// each of them is finished as a whole.
pub(crate) struct Picture {
    pub size: FrameSize,
    pub bit_depth: u8,
    pub layout: ChromaLayout,
    pub color: ColorInfo,
    samples: Samples,
    /// What gets the bands as soon as they are finished.
    taker: Option<AnyTaker>,
    band_count: usize,
    /// The height of a band in luma rows.
    band_log2: u32,
    /// How many luma rows the bands lie above the superblocks.
    band_offset: usize,
    /// Whether some bands will never be finished, because of a bug.
    has_failed: Mutex<bool>,
    changed: Condvar,
    /// The work that is left. Whoever waits for this picture can help.
    queue: Option<Arc<Queue>>,
}

/// The planes of a picture. They may be wider and higher than the frame.
pub(crate) enum Samples {
    /// Those that were there from the start. They have 16 bits in memory.
    Finished(Vec<Grid<u16>>),
    /// Those with 8 bits that are made one band after the other. If someone has asked for them with
    /// 16 bits, there are copies of all bands of the first plane, then of the second one, and so on.
    Bytes(Canvas<u8>, OnceLock<Vec<WideBand>>),
    /// The same for those with more bits.
    Shorts(Canvas<u16>),
    /// The picture does not keep the bands, because something else takes them.
    Missing,
}

/// Takes the bands of a picture as soon as they are finished, in any order.
pub(crate) trait Taker<T>: Send + Sync {
    /// `planes` have the rows of [`Picture::band_rows`].
    fn take(&self, band: usize, planes: &[Grid<T, &[T]>]);
}

/// The same for one of the two kinds of samples.
pub(crate) enum AnyTaker {
    Bytes(Arc<dyn Taker<u8>>),
    Shorts(Arc<dyn Taker<u16>>),
}

/// Gives something that takes the bands of a picture, if this is possible. The picture has no samples
/// yet.
pub(crate) type FindTaker = dyn Fn(&Picture) -> Option<AnyTaker> + Send + Sync;

/// The samples of a band with 16 bits, as soon as someone needs them.
type WideBand = OnceLock<Vec<u16>>;

impl Picture {
    /// A picture without samples, for as many bands as there are superblock rows. These have `1 <<
    /// band_log2` lines, and the bands lie higher by `band_offset` lines. If `taker` gives something
    /// that takes them, the picture does not keep them without [`keep`](Self::keep).
    pub fn new(
        size: FrameSize,
        bit_depth: u8,
        layout: ChromaLayout,
        color: ColorInfo,
        (band_log2, band_offset): (u32, usize),
        queue: &Arc<Queue>,
        taker: Option<&FindTaker>,
    ) -> Self {
        let count = (size.mi_rows * 4).div_ceil(1 << band_log2);
        let mut picture = Picture {
            size,
            bit_depth,
            layout,
            color,
            samples: Samples::Missing,
            taker: None,
            band_count: count,
            band_log2,
            band_offset,
            has_failed: Mutex::new(false),
            changed: Condvar::new(),
            queue: Some(queue.clone()),
        };
        picture.taker = taker.and_then(|find| find(&picture));
        if picture.taker.is_none() {
            picture.keep(queue);
        }
        picture
    }

    /// Makes room for the samples, if the picture would not keep them.
    pub fn keep(&mut self, queue: &Queue) {
        if !self.keeps_samples() {
            self.samples = match self.bit_depth {
                8 => self.new_planes::<u8>(queue),
                _ => self.new_planes::<u16>(queue),
            };
        }
    }

    pub fn keeps_samples(&self) -> bool {
        !matches!(self.samples, Samples::Missing)
    }

    fn new_planes<T: Sample>(&self, queue: &Queue) -> Samples {
        let planes = (0..self.layout.planes()).map(|plane| {
            let (shift_x, shift_y) = self.shifts(plane);
            let bands = (0..self.band_count).map(|band| self.band_rows(band, shift_y));
            let bands: Vec<_> = bands.collect();
            let width = self.band_width(shift_x);
            (queue.samples(width * bands[self.band_count - 1].end), width, bands)
        });
        T::new_planes(Canvas::new(planes.collect()))
    }

    /// Another picture of the same kind without samples.
    pub fn new_like(&self, queue: &Arc<Queue>) -> Self {
        let bands = (self.band_log2, self.band_offset);
        Self::new(self.size, self.bit_depth, self.layout, self.color, bands, queue, None)
    }

    /// A finished picture.
    pub fn from_planes(
        size: FrameSize,
        bit_depth: u8,
        layout: ChromaLayout,
        color: ColorInfo,
        planes: Vec<Grid<u16>>,
    ) -> Self {
        Picture {
            size,
            bit_depth,
            layout,
            color,
            samples: Samples::Finished(planes),
            taker: None,
            band_count: 1,
            band_log2: 0,
            band_offset: 0,
            has_failed: Mutex::new(false),
            changed: Condvar::new(),
            queue: None,
        }
    }

    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            self.layout.shifts()
        } else {
            (0, 0)
        }
    }

    pub fn band_count(&self) -> usize {
        self.band_count
    }

    /// How many luma rows the bands lie above the superblocks.
    pub fn band_offset(&self) -> usize {
        self.band_offset
    }

    /// The rows of a plane that belong to a band. The end of the last one is rounded up to whole
    /// blocks of 8x8 luma samples.
    pub fn band_rows(&self, band: usize, shift_y: usize) -> Range<usize> {
        let start =
            |band: usize| ((band << self.band_log2).saturating_sub(self.band_offset)) >> shift_y;
        let end = match band + 1 == self.band_count {
            true => (self.size.mi_rows * 4) >> shift_y,
            false => start(band + 1),
        };
        start(band)..end
    }

    /// The width of a plane, rounded up to whole blocks of 8x8 luma samples.
    pub fn band_width(&self, shift_x: usize) -> usize {
        self.size.upscaled_width.next_multiple_of(8) >> shift_x
    }

    /// Which band has a row.
    #[inline]
    pub fn band_of(&self, row: usize, shift_y: usize) -> usize {
        (((row << shift_y) + self.band_offset) >> self.band_log2).min(self.band_count - 1)
    }

    /// All planes of a picture that was finished from the start.
    pub fn planes(&self) -> &[Grid<u16>] {
        match &self.samples {
            Samples::Finished(planes) => planes,
            _ => panic!("the picture was made in bands"),
        }
    }

    /// The samples of a plane in some bands next to each other. This waits until they are there.
    ///
    /// # Panics
    ///
    /// If the picture has the other kind of samples.
    #[inline]
    pub fn bands<T: Sample>(&self, plane: usize, first: usize, last: usize) -> Grid<T, &[T]> {
        if let Some(canvas) = T::canvas(&self.samples) {
            for band in first..=last {
                if !canvas.is_finished(band) {
                    self.wait_for(band);
                }
            }
            return canvas.rows(plane, first, last);
        }
        T::finished(&self.samples).expect("the samples are of this kind")[plane].view()
    }

    /// The samples of a plane in one band with 16 bits. Bytes are copied for this, but only once.
    fn wide_band(&self, plane: usize, band: usize) -> Grid<u16, &[u16]> {
        let Samples::Bytes(_, copies) = &self.samples else {
            return self.bands(plane, band, band);
        };
        let count = self.band_count * self.layout.planes();
        let copies = copies.get_or_init(|| (0..count).map(|_| OnceLock::new()).collect());
        let samples = self.bands::<u8>(plane, band, band);
        let copy = copies[plane * self.band_count + band]
            .get_or_init(|| samples.data().iter().map(|&sample| sample.into()).collect());
        Grid::from_data(samples.rows(), samples.columns(), copy)
    }

    fn is_finished(&self, band: usize) -> bool {
        match &self.samples {
            Samples::Finished(_) | Samples::Missing => true,
            Samples::Bytes(canvas, _) => canvas.is_finished(band),
            Samples::Shorts(canvas) => canvas.is_finished(band),
        }
    }

    /// Waits until something has happened that [`notify`](Self::notify) tells about, and helps with the
    /// work that is left.
    pub fn wait_until(&self, has_happened: impl Fn() -> bool) {
        if let Some(queue) = &self.queue {
            while !has_happened() && queue.help() {}
        }
        self.sleep_until(has_happened);
    }

    #[cold]
    fn wait_for(&self, band: usize) {
        self.sleep_until(|| self.is_finished(band));
    }

    fn sleep_until(&self, has_happened: impl Fn() -> bool) {
        let mut has_failed = lock(&self.has_failed);
        while !has_happened() {
            assert!(!*has_failed, "a thread of the decoder has panicked");
            has_failed = wait(&self.changed, has_failed);
        }
    }

    /// Works on tasks until a band is there, or until there are none left to start.
    fn help_with(&self, band: usize) {
        if let Some(queue) = &self.queue {
            while !self.is_finished(band) && queue.help() {}
        }
    }

    /// Gives a band to fill, which is possible once.
    pub fn fill<T: Sample>(&self, band: usize) -> Band<'_, T> {
        let canvas = T::canvas(&self.samples);
        canvas.expect("the picture is made in bands with this kind of samples").fill(band)
    }

    /// What takes the bands, if there is something.
    pub fn taker<T: Sample>(&self) -> Option<&dyn Taker<T>> {
        self.taker.as_ref().and_then(T::taker)
    }

    /// Shows a band that the picture also keeps to what takes the bands. It has to be finished.
    pub fn show_band<T: Sample>(&self, band: usize) {
        /// Lets the others know about a panic, so that they do not wait forever.
        struct Guard<'a>(&'a Picture);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.fail();
                }
            }
        }
        let _guard = Guard(self);
        if let Some(taker) = self.taker() {
            let planes = (0..self.layout.planes()).map(|plane| self.bands::<T>(plane, band, band));
            taker.take(band, &planes.collect::<Vec<_>>());
            self.notify();
        }
    }

    /// Hands in the samples of a band.
    pub fn finish<T: Sample>(&self, band: Band<T>) {
        band.finish();
        self.notify();
    }

    /// Lets everyone know that a band is finished.
    pub fn notify(&self) {
        // With the lock, nobody can miss this between looking for the band and waiting.
        drop(lock(&self.has_failed));
        self.changed.notify_all();
    }

    /// Tells everyone not to wait any longer.
    pub fn fail(&self) {
        *lock(&self.has_failed) = true;
        self.changed.notify_all();
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        let samples = std::mem::replace(&mut self.samples, Samples::Missing);
        let Some(queue) = &self.queue else { return };
        // Most often, this is enough for two pictures.
        let limit = (2 + queue.more_frames()) * self.layout.planes();
        match samples {
            Samples::Finished(_) | Samples::Missing => {}
            Samples::Bytes(canvas, _) => queue.keep(canvas.into_samples(), limit),
            Samples::Shorts(canvas) => queue.keep(canvas.into_samples(), limit),
        }
    }
}

/// A frame that later frames can refer to. Other threads may still be working on it.
pub(crate) struct Reference {
    pub header: Arc<FrameHeader>,
    /// The samples without film grain.
    pub picture: Arc<Picture>,
    /// The motion of each 8x8 luma samples. This is empty if all blocks come from this frame.
    pub motion: Arc<FrameMotion>,
    /// What is known as soon as all tiles are read.
    pub ending: OnceLock<Ending>,
}

/// What the tiles of a frame leave behind for later ones.
pub(crate) struct Ending {
    /// The probabilities at the end.
    pub cdfs: Cdfs,
    /// The segment of each block, if there are segments.
    pub segments: Option<Grid<u8>>,
}

impl Reference {
    /// The probabilities at the end of the frame, whose tiles have to be read before.
    pub fn cdfs(&self) -> &Cdfs {
        &self.ending.get().expect("the tiles are read").cdfs
    }
}

/// A frame of a video: one that was decoded, or one to encode.
///
/// With several threads, a decoded frame can still be in the works. Its size and the other facts
/// are known from the start, and looking at the samples waits until they are finished.
#[derive(Clone)]
pub struct Frame {
    pub(crate) picture: Arc<Picture>,
}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("bit_depth", &self.bit_depth())
            .field("layout", &self.layout())
            .finish_non_exhaustive()
    }
}

impl Frame {
    /// Makes a frame from its samples, to encode it.
    ///
    /// `planes` are Y, U and V, or only Y if there is no color. For RGB they are G, B and R. Each
    /// one has the samples of all rows, one after the other and without gaps. If the layout says
    /// that color planes have half the width or height, that is rounded up. Samples with 8 bits can
    /// be `u8` or `u16`.
    pub fn new<S: Copy + Into<u16>>(
        width: usize,
        height: usize,
        bit_depth: u8,
        layout: ChromaLayout,
        color: ColorInfo,
        planes: &[&[S]],
    ) -> Result<Frame, EncodeError> {
        if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
            return Err(EncodeError::Invalid("the width and height must be from 1 to 65536"));
        }
        check_bit_depth(bit_depth)?;
        if planes.len() != layout.planes() {
            return Err(EncodeError::Invalid("the layout needs another number of planes"));
        }
        let size = FrameSize::new(width, height);
        let max = (1 << bit_depth) - 1;
        let mut grids = Vec::new();
        for (i, &samples) in planes.iter().enumerate() {
            let (shift_x, shift_y) = if i > 0 { layout.shifts() } else { (0, 0) };
            let (width, height) = size.plane_size(shift_x, shift_y);
            if samples.len() != width * height {
                return Err(EncodeError::Invalid("a plane has the wrong number of samples"));
            }
            let (samples, bits) = copy_samples(samples);
            if bits > max {
                return Err(EncodeError::Invalid("a sample is too large for the bit depth"));
            }
            grids.push(Grid::from_data(0..height, 0..width, samples));
        }
        Ok(Self::from_planes(size, bit_depth, layout, color, grids))
    }

    /// The same for planes that have the right size and no values that are too large.
    pub(crate) fn from_planes(
        size: FrameSize,
        bit_depth: u8,
        layout: ChromaLayout,
        color: ColorInfo,
        planes: Vec<Grid<u16>>,
    ) -> Frame {
        let picture = Picture::from_planes(size, bit_depth, layout, color, planes);
        Frame { picture: Arc::new(picture) }
    }

    /// The same frame with another number of bits per sample: 8, 10 or 12.
    ///
    /// With fewer bits, the values are rounded. Going back from more bits gives the same frame
    /// again.
    pub fn with_bit_depth(&self, bit_depth: u8) -> Result<Frame, EncodeError> {
        let conversion = self.conversion(bit_depth)?;
        if bit_depth == self.bit_depth() {
            return Ok(self.clone());
        }
        let Picture { size, layout, color, .. } = *self.picture;
        let planes = self.planes().enumerate().map(|(i, plane)| {
            let mut output = Grid::new(0..plane.height(), 0..plane.width(), 0);
            for (y, row) in plane.rows().enumerate() {
                conversion.convert(i, row, output.row_mut(y, 0..row.len()));
            }
            output
        });
        Ok(Self::from_planes(size, bit_depth, layout, color, planes.collect()))
    }

    /// How to get another number of bits per sample.
    pub(crate) fn conversion(&self, bit_depth: u8) -> Result<Conversion, EncodeError> {
        check_bit_depth(bit_depth)?;
        let color = self.color();
        let change = |has_middle| {
            let shift = u32::from(bit_depth.saturating_sub(self.bit_depth()));
            let values =
                converted_values((self.bit_depth(), bit_depth), color.full_range, has_middle);
            let is_shifted = (0..).zip(&values).all(|(sample, &value)| value == sample << shift);
            if is_shifted {
                Change::Shift(shift)
            } else {
                Change::Table(values)
            }
        };
        // RGB has no color planes with gray in the middle.
        Ok(Conversion { bit_depth, changes: [change(false), change(color.matrix != 0)] })
    }

    /// The width in samples of the first plane.
    #[allow(clippy::misnamed_getters)] // The other width is the one before super-resolution.
    pub fn width(&self) -> usize {
        self.picture.size.upscaled_width
    }

    /// The height in samples of the first plane.
    pub fn height(&self) -> usize {
        self.picture.size.height
    }

    /// The size at which the video should be shown. It is usually the same as the width and
    /// height, and only a hint otherwise.
    pub fn render_size(&self) -> (usize, usize) {
        (self.picture.size.render_width, self.picture.size.render_height)
    }

    /// The number of bits per sample: 8, 10 or 12.
    pub fn bit_depth(&self) -> u8 {
        self.picture.bit_depth
    }

    /// Whether there are color planes, and how large they are.
    pub fn layout(&self) -> ChromaLayout {
        self.picture.layout
    }

    /// How to turn samples into colors.
    pub fn color(&self) -> ColorInfo {
        self.picture.color
    }

    /// The planes: Y, U and V, or only Y. For RGB videos they are G, B and R.
    pub fn planes(&self) -> impl ExactSizeIterator<Item = Plane<'_>> {
        (0..self.picture.layout.planes()).map(|index| {
            let (shift_x, shift_y) = self.picture.shifts(index);
            let (width, height) = self.picture.size.plane_size(shift_x, shift_y);
            Plane { picture: &self.picture, index, shift_y, width, height }
        })
    }
}

/// Copies samples. Also gives the bits that are set in any of them, see `all_bits`.
fn copy_samples<S: Copy + Into<u16>>(samples: &[S]) -> (Vec<u16>, u16) {
    let mut output = Vec::with_capacity(samples.len());
    let mut bits = 0;
    // Each part is still in the fastest memory for the second step.
    for part in samples.chunks(1 << 12) {
        let start = output.len();
        output.extend(part.iter().map(|&sample| sample.into()));
        bits |= all_bits(&output[start..]);
    }
    (output, bits)
}

/// The bits that are set in any of the samples. This finds values that are too large faster than
/// looking at each of them.
pub(crate) fn all_bits(samples: &[u16]) -> u16 {
    samples.iter().fold(0, |bits, &sample| bits | sample)
}

/// How to change the number of bits per sample.
pub(crate) struct Conversion {
    /// The new number.
    pub bit_depth: u8,
    /// For the first plane, and for the others.
    changes: [Change; 2],
}

enum Change {
    /// There are only new bits at the end. This is the most frequent change, and much faster than
    /// the other one.
    Shift(u32),
    /// The new value for each one.
    Table(Vec<u16>),
}

impl Conversion {
    /// Converts some samples of a plane.
    pub fn convert(&self, plane: usize, samples: &[u16], output: &mut [u16]) {
        let places = output.iter_mut().zip(samples);
        match &self.changes[plane.min(1)] {
            Change::Shift(shift) => places.for_each(|(output, &sample)| *output = sample << shift),
            Change::Table(values) => {
                places.for_each(|(output, &sample)| *output = values[usize::from(sample)])
            }
        }
    }
}

/// What becomes of each value of a sample if the number of bits changes from the first to the second
/// one. `has_middle` is for planes where the value in the middle stands for no color.
fn converted_values((from, to): (u8, u8), is_full_range: bool, has_middle: bool) -> Vec<u16> {
    let max = |bits: u8| f32::from((1u16 << bits) - 1);
    let middle = |bits: u8| if has_middle { f32::from(1u16 << (bits - 1)) } else { 0.0 };
    let scale = match is_full_range {
        true => max(to) / max(from),
        false => (f32::from(to) - f32::from(from)).exp2(),
    };
    let convert = |value: u16| (f32::from(value) - middle(from)) * scale + middle(to);
    (0..1 << from).map(|value| convert(value).round().clamp(0.0, max(to)) as u16).collect()
}

pub(crate) fn check_bit_depth(bit_depth: u8) -> Result<(), EncodeError> {
    match bit_depth {
        8 | 10 | 12 => Ok(()),
        _ => Err(EncodeError::Invalid("samples must have 8, 10 or 12 bits")),
    }
}

/// One color component of a frame.
#[derive(Clone, Copy)]
pub struct Plane<'a> {
    picture: &'a Picture,
    index: usize,
    shift_y: usize,
    width: usize,
    height: usize,
}

impl fmt::Debug for Plane<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plane")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl<'a> Plane<'a> {
    /// The number of samples in a row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The number of rows.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The rows from top to bottom.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &'a [u16]> {
        let plane = *self;
        (0..self.height).map(move |y| plane.row(y))
    }

    /// One row. The first one has the number 0. If it is still in the works, this waits for it.
    ///
    /// # Panics
    ///
    /// If there are not that many rows.
    pub fn row(&self, y: usize) -> &'a [u16] {
        assert!(y < self.height, "the plane has only {} rows", self.height);
        let band = self.picture.band_of(y, self.shift_y);
        self.picture.help_with(band);
        self.picture.wide_band(self.index, band).into_row(y, 0..self.width)
    }

    pub(crate) fn has_bytes(&self) -> bool {
        matches!(self.picture.samples, Samples::Bytes(..))
    }

    /// The rows with a byte for each sample. This is faster than [`rows`](Self::rows), but frames
    /// only have it if they come from the decoder and have 8 bits per sample.
    pub fn rows_of_bytes(&self) -> Option<impl ExactSizeIterator<Item = &'a [u8]>> {
        let plane = *self;
        self.has_bytes().then(|| (0..self.height).map(move |y| plane.samples(y)))
    }

    /// A row, whose samples have to be of this kind.
    pub(crate) fn samples<T: Sample>(&self, y: usize) -> &'a [T] {
        self.part(y..y + 1).into_row(y, 0..self.width)
    }

    /// Some rows, and maybe others around them. The samples have to be of this kind.
    pub(crate) fn part<T: Sample>(&self, rows: Range<usize>) -> Grid<T, &'a [T]> {
        let [first, last] =
            [rows.start, rows.end - 1].map(|y| self.picture.band_of(y, self.shift_y));
        (first..=last).for_each(|band| self.picture.help_with(band));
        self.picture.bands(self.index, first, last)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::header::ChromaPosition;
    use crate::pool::Pool;

    /// A finished picture without color, whose samples are of this kind in memory.
    pub fn picture<T: Sample>(
        samples: Grid<u16>,
        width: usize,
        height: usize,
        bit_depth: u8,
    ) -> Picture {
        let color = ColorInfo {
            primaries: 1,
            transfer: 1,
            matrix: 1,
            full_range: true,
            chroma_position: ChromaPosition::Unknown,
        };
        let size = FrameSize::new(width, height);
        let layout = ChromaLayout::Monochrome;
        let picture = Picture::from_planes(size, bit_depth, layout, color, vec![samples]);
        if T::IS_BYTE {
            return with_bytes(&picture);
        }
        picture
    }

    /// The same picture with bytes in memory.
    pub fn with_bytes(picture: &Picture) -> Picture {
        let Picture { size, bit_depth, layout, color, .. } = *picture;
        let pool = Pool::new(1);
        let bytes = Picture::new(size, bit_depth, layout, color, (6, 8), pool.queue(), None);
        for band in 0..bytes.band_count() {
            let mut output = bytes.fill::<u8>(band);
            for (samples, output) in picture.planes().iter().zip(&mut output.planes()) {
                let (last, width) = (samples.rows().end - 1, samples.columns().end);
                for y in output.rows() {
                    let row = samples.row(y.min(last), 0..width);
                    for (output, &sample) in output.row_mut(y, 0..width).iter_mut().zip(row) {
                        *output = sample as u8;
                    }
                }
            }
            bytes.finish(output);
        }
        bytes
    }

    #[test]
    fn bytes_are_the_same_samples() {
        let (width, height) = (70, 150);
        let mut samples = Grid::new(0..height, 0..width, 0);
        for y in 0..height {
            for (x, sample) in samples.row_mut(y, 0..width).iter_mut().enumerate() {
                *sample = (x * 7 + y * 3) as u16 % 256;
            }
        }
        let frames = [
            picture::<u16>(samples.clone(), width, height, 8),
            picture::<u8>(samples, width, height, 8),
        ]
        .map(|picture| Frame { picture: Arc::new(picture) });
        let [shorts, bytes] = frames.each_ref().map(|frame| frame.planes().next().unwrap());
        assert!(shorts.rows_of_bytes().is_none());
        let rows = bytes.rows_of_bytes().unwrap();
        assert_eq!((rows.len(), bytes.rows().len()), (height, height));
        for (y, row) in rows.enumerate() {
            let row: Vec<_> = row.iter().map(|&sample| u16::from(sample)).collect();
            assert_eq!(row, shorts.row(y));
            assert_eq!(row, bytes.row(y));
        }
    }

    #[test]
    fn other_bit_depths() {
        let values: Vec<u16> = (0..256).collect();
        let samples = |frame: &Frame, plane| {
            let plane = frame.planes().nth(plane).unwrap();
            plane.rows().flatten().copied().collect::<Vec<u16>>()
        };
        // Whether all values are used, the matrix, and what some values of the planes are with 10
        // bits
        let cases = [
            (false, 1, [(16, 64), (235, 940)], [(128, 512), (240, 960)]),
            (true, 1, [(0, 0), (255, 1023)], [(128, 512), (1, 3)]),
            (true, 0, [(0, 0), (255, 1023)], [(128, 514), (1, 4)]),
        ];
        for (full_range, matrix, first, second) in cases {
            let color = ColorInfo { matrix, full_range, ..ColorInfo::default() };
            let planes = [&values[..]; 3];
            let frame = Frame::new(16, 16, 8, ChromaLayout::Yuv444, color, &planes).unwrap();
            let with_10 = frame.with_bit_depth(10).unwrap();
            for (plane, pairs) in [first, second, second].iter().enumerate() {
                for &(value, expected) in pairs {
                    assert_eq!(samples(&with_10, plane)[value], expected, "{value}, {plane}");
                }
                for bit_depth in [8, 10, 12] {
                    let other = frame.with_bit_depth(bit_depth).unwrap();
                    assert_eq!((other.bit_depth(), other.color()), (bit_depth, color));
                    assert!(samples(&other.with_bit_depth(8).unwrap(), plane) == values);
                }
            }
        }
    }

    #[test]
    fn bands() {
        let queue = crate::pool::Pool::new(1);
        let color = picture::<u16>(Grid::default(), 1, 1, 8).color;
        let size = FrameSize::new(100, 130);
        let (layout, queue) = (ChromaLayout::Yuv420, queue.queue());
        let picture = Picture::new(size, 8, layout, color, (6, 8), queue, None);
        assert_eq!(picture.band_count(), 3);
        assert_eq!([0, 1, 2].map(|i| picture.band_rows(i, 0)), [0..56, 56..120, 120..136]);
        assert_eq!([0, 1, 2].map(|i| picture.band_rows(i, 1)), [0..28, 28..60, 60..68]);
        assert_eq!([0, 55, 56, 119, 120, 129].map(|y| picture.band_of(y, 0)), [0, 0, 1, 1, 2, 2]);
        assert_eq!([27, 28, 60].map(|y| picture.band_of(y, 1)), [0, 1, 2]);
    }
}
