//! Decoded frames.

use crate::cdf::Cdfs;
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

/// A decoded frame of a video.
#[derive(Clone, Debug)]
pub struct Frame {
    pub(crate) picture: Arc<Picture>,
}

impl Frame {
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
