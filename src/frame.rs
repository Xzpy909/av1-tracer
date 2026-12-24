//! Frames that were decoded, or that will be encoded.

use crate::cdf::Cdfs;
use crate::error::EncodeError;
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, FrameHeader, FrameSize};
use crate::motion::SavedMotion;
use crate::pool::{lock, wait, Queue};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// How far the bands of a frame are shifted up from the superblocks, in luma rows. The filters
/// for the last rows of a superblock need the ones below it.
pub(crate) const BAND_OFFSET: usize = 8;

/// The samples of a frame, which may still be in the works. The planes are divided into bands, and
/// each of them is finished as a whole.
pub(crate) struct Picture {
    pub size: FrameSize,
    pub bit_depth: u8,
    pub layout: ChromaLayout,
    pub color: ColorInfo,
    /// All planes for the rows of a band. They may be wider and higher than the frame.
    bands: Vec<OnceLock<Vec<Grid<u16>>>>,
    /// The height of a band in luma rows.
    band_log2: u32,
    /// Whether some bands will never be finished, because of a bug.
    has_failed: Mutex<bool>,
    changed: Condvar,
    /// The work that is left. Whoever waits for this picture can help.
    queue: Option<Arc<Queue>>,
}

impl Picture {
    /// A picture without samples, for as many bands as there are superblock rows.
    pub fn new(
        size: FrameSize,
        bit_depth: u8,
        layout: ChromaLayout,
        color: ColorInfo,
        band_log2: u32,
        queue: &Arc<Queue>,
    ) -> Self {
        let count = (size.mi_rows * 4).div_ceil(1 << band_log2);
        Picture {
            size,
            bit_depth,
            layout,
            color,
            bands: (0..count).map(|_| OnceLock::new()).collect(),
            band_log2,
            has_failed: Mutex::new(false),
            changed: Condvar::new(),
            queue: Some(queue.clone()),
        }
    }

    /// Another picture of the same kind without samples.
    pub fn new_like(&self, queue: &Arc<Queue>) -> Self {
        Self::new(self.size, self.bit_depth, self.layout, self.color, self.band_log2, queue)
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
            bands: vec![OnceLock::from(planes)],
            band_log2: 0,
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
        self.bands.len()
    }

    /// The rows of a plane that belong to a band. The end of the last one is rounded up to whole
    /// blocks of 8x8 luma samples.
    pub fn band_rows(&self, band: usize, shift_y: usize) -> Range<usize> {
        let start = |band: usize| ((band << self.band_log2).saturating_sub(BAND_OFFSET)) >> shift_y;
        let end = match band + 1 == self.bands.len() {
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
        (((row << shift_y) + BAND_OFFSET) >> self.band_log2).min(self.bands.len() - 1)
    }

    /// The samples of a band. This waits until they are there.
    #[inline]
    pub fn band(&self, band: usize) -> &[Grid<u16>] {
        match self.bands[band].get() {
            Some(planes) => planes,
            None => self.wait_for(band),
        }
    }

    #[cold]
    fn wait_for(&self, band: usize) -> &[Grid<u16>] {
        let mut has_failed = lock(&self.has_failed);
        loop {
            if let Some(planes) = self.bands[band].get() {
                return planes;
            }
            assert!(!*has_failed, "a thread of the decoder has panicked");
            has_failed = wait(&self.changed, has_failed);
        }
    }

    /// Waits for a band too, but works on tasks until there are none left to start.
    fn band_with_help(&self, band: usize) -> &[Grid<u16>] {
        if let Some(queue) = &self.queue {
            while self.bands[band].get().is_none() && queue.help() {}
        }
        self.band(band)
    }

    /// Memory for a plane of a band, which can still have old samples.
    pub fn band_buffer(&self, rows: Range<usize>, columns: Range<usize>) -> Grid<u16> {
        let length = rows.len() * columns.len();
        let data = match &self.queue {
            Some(queue) => queue.buffer(length),
            None => vec![0; length],
        };
        Grid::from_data(rows, columns, data)
    }

    /// Hands in the samples of a band.
    pub fn finish_band(&self, band: usize, planes: Vec<Grid<u16>>) {
        let _ = self.bands[band].set(planes);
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
        if let Some(queue) = &self.queue {
            // Enough for two pictures
            let limit = 2 * self.bands.len() * self.layout.planes();
            let planes = self.bands.iter_mut().filter_map(OnceLock::take).flatten();
            queue.keep(planes.map(Grid::into_data), limit);
        }
    }
}

/// A frame that later frames can refer to.
pub(crate) struct Reference {
    pub header: Arc<FrameHeader>,
    /// The samples without film grain.
    pub picture: Arc<Picture>,
    /// The probabilities at the end of the frame.
    pub cdfs: Cdfs,
    /// The segment of each block, if there are segments.
    pub segments: Option<Grid<u8>>,
    /// The motion of each 8x8 luma samples.
    pub motion: Grid<SavedMotion>,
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
    /// that color planes have half the width or height, that is rounded up.
    pub fn new(
        width: usize,
        height: usize,
        bit_depth: u8,
        layout: ChromaLayout,
        color: ColorInfo,
        planes: &[&[u16]],
    ) -> Result<Frame, EncodeError> {
        if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
            return Err(EncodeError::Invalid("the width and height must be from 1 to 65536"));
        }
        if ![8, 10, 12].contains(&bit_depth) {
            return Err(EncodeError::Invalid("samples must have 8, 10 or 12 bits"));
        }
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
            if samples.iter().any(|&sample| sample > max) {
                return Err(EncodeError::Invalid("a sample is too large for the bit depth"));
            }
            let mut grid = Grid::new(0..height, 0..width, 0);
            grid.tail_mut(0, 0).copy_from_slice(samples);
            grids.push(grid);
        }
        let picture = Picture::from_planes(size, bit_depth, layout, color, grids);
        Ok(Frame { picture: Arc::new(picture) })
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
        self.picture.band_with_help(band)[self.index].row(y, 0..self.width)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::header::ChromaPosition;

    /// A finished picture without color.
    pub fn picture(samples: Grid<u16>, width: usize, height: usize, bit_depth: u8) -> Picture {
        let color = ColorInfo {
            primaries: 1,
            transfer: 1,
            matrix: 1,
            full_range: true,
            chroma_position: ChromaPosition::Unknown,
        };
        let size = FrameSize::new(width, height);
        Picture::from_planes(size, bit_depth, ChromaLayout::Monochrome, color, vec![samples])
    }

    #[test]
    fn bands() {
        let queue = crate::pool::Pool::new(1);
        let color = picture(Grid::default(), 1, 1, 8).color;
        let size = FrameSize::new(100, 130);
        let picture = Picture::new(size, 8, ChromaLayout::Yuv420, color, 6, queue.queue());
        assert_eq!(picture.band_count(), 3);
        assert_eq!([0, 1, 2].map(|i| picture.band_rows(i, 0)), [0..56, 56..120, 120..136]);
        assert_eq!([0, 1, 2].map(|i| picture.band_rows(i, 1)), [0..28, 28..60, 60..68]);
        assert_eq!([0, 55, 56, 119, 120, 129].map(|y| picture.band_of(y, 0)), [0, 0, 1, 1, 2, 2]);
        assert_eq!([27, 28, 60].map(|y| picture.band_of(y, 1)), [0, 1, 2]);
    }
}
