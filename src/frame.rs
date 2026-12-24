//! Frames that were decoded, or that will be encoded.

use crate::cdf::Cdfs;
use crate::error::EncodeError;
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, FrameHeader, FrameSize};
use crate::motion::SavedMotion;
use std::sync::Arc;

/// The samples of a frame.
#[derive(Clone, Debug)]
pub(crate) struct Picture {
    pub size: FrameSize,
    pub bit_depth: u8,
    pub layout: ChromaLayout,
    pub color: ColorInfo,
    /// The planes may be larger than the frame.
    pub planes: Vec<Grid<u16>>,
}

/// A frame that later frames can refer to.
pub(crate) struct Reference {
    pub header: FrameHeader,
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
#[derive(Clone, Debug)]
pub struct Frame {
    pub(crate) picture: Arc<Picture>,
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
        let picture = Picture { size, bit_depth, layout, color, planes: grids };
        Ok(Frame { picture: Arc::new(picture) })
    }

    /// An empty frame of another size.
    pub(crate) fn new_like(&self, width: usize, height: usize) -> Picture {
        let size = FrameSize::new(width, height);
        let layout = self.layout();
        let planes = (0..layout.planes()).map(|i| {
            let (x, y) = if i > 0 { layout.shifts() } else { (0, 0) };
            let (width, height) = size.plane_size(x, y);
            Grid::new(0..height, 0..width, 0)
        });
        let (bit_depth, color) = (self.bit_depth(), self.color());
        Picture { size, bit_depth, layout, color, planes: planes.collect() }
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
        self.picture.planes.iter().enumerate().map(|(i, samples)| {
            let (x, y) = if i > 0 { self.picture.layout.shifts() } else { (0, 0) };
            let (width, height) = self.picture.size.plane_size(x, y);
            Plane { samples, width, height }
        })
    }
}

/// One color component of a frame.
#[derive(Clone, Copy, Debug)]
pub struct Plane<'a> {
    samples: &'a Grid<u16>,
    width: usize,
    height: usize,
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

    /// One row. The first one has the number 0.
    ///
    /// # Panics
    ///
    /// If there are not that many rows.
    pub fn row(&self, y: usize) -> &'a [u16] {
        assert!(y < self.height, "the plane has only {} rows", self.height);
        self.samples.row(y, 0..self.width)
    }
}
