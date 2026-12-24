//! Decoded frames.

use crate::cdf::Cdfs;
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, FrameHeader, FrameSize, SequenceHeader};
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

impl Reference {
    /// Whether frames of a sequence can be predicted from this one.
    pub fn matches(&self, sequence: &SequenceHeader) -> bool {
        self.picture.bit_depth == sequence.info.bit_depth
            && self.picture.layout == sequence.info.layout
    }
}

/// A decoded frame of a video.
#[derive(Clone, Debug)]
pub struct Frame {
    pub(crate) picture: Arc<Picture>,
}

impl Frame {
    /// The width in samples of the first plane.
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
        let (samples, width) = (self.samples, self.width);
        (0..self.height).map(move |y| samples.row(y, 0..width))
    }
}
