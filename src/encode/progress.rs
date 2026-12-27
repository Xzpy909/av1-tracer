//! Tells other threads how far the encoder is.

use crate::header::ChromaLayout;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// How far an [`Encoder`](crate::Encoder) is.
///
/// Packets come in groups, and only after a while. This also counts the frames that wait for others
/// in their group. A copy counts the same frames, so another thread can look at it while the encoder
/// works.
#[derive(Clone, Debug, Default)]
pub struct Progress {
    frames: Arc<AtomicUsize>,
}

impl Progress {
    /// The number of frames that are encoded.
    pub fn frames(&self) -> usize {
        self.frames.load(Ordering::Relaxed)
    }

    pub(super) fn add_frame(&self) {
        self.frames.fetch_add(1, Ordering::Relaxed);
    }
}

/// How far the encoder is with an AVIF image, see
/// [`encode_with_progress`](crate::avif::encode_with_progress).
///
/// A copy is about the same image, so another thread can look at it while the encoder works.
#[derive(Clone, Debug, Default)]
pub struct ImageProgress {
    state: Arc<ImageState>,
}

#[derive(Debug, Default)]
struct ImageState {
    /// The number of superblocks that are decided, and that of all of them.
    done: AtomicUsize,
    count: AtomicUsize,
    format: OnceLock<ImageFormat>,
    content: OnceLock<ImageContent>,
}

/// How an image is stored in its file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageFormat {
    /// The size of the color planes.
    pub layout: ChromaLayout,
    /// Bits per sample: 8, 10 or 12.
    pub bit_depth: u8,
    /// Whether the file has transparency.
    pub has_alpha: bool,
    /// Whether the file has a gain map, which leads to a version for HDR screens.
    pub has_gain_map: bool,
    /// Whether the file has exactly the same pixels as the image.
    pub is_lossless: bool,
}

/// What the encoder takes an image for. It uses different tools for each of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageContent {
    /// A photo, or anything else with many colors.
    Photo,
    /// A photo that has been a JPEG file before.
    FormerJpeg,
    /// A drawing with some flat colors.
    Drawing,
    /// A screenshot, or another image with text or few colors.
    Screenshot,
}

impl ImageProgress {
    /// The part of the image whose blocks are decided, from 0 to 1. This takes nearly all of the
    /// time. Only the filters and the file itself come after it.
    pub fn share(&self) -> f32 {
        let [done, count] =
            [&self.state.done, &self.state.count].map(|number| number.load(Ordering::Relaxed));
        done as f32 / count.max(1) as f32
    }

    /// How the image is stored, as soon as this is known.
    pub fn format(&self) -> Option<ImageFormat> {
        self.state.format.get().copied()
    }

    /// What the encoder takes the image for, as soon as this is known.
    pub fn content(&self) -> Option<ImageContent> {
        self.state.content.get().copied()
    }

    /// Prepares for the superblocks of all planes with colors, of those with transparency, and
    /// of the gain map.
    pub(crate) fn start(&self, format: ImageFormat, count: usize) {
        self.state.count.store(count, Ordering::Relaxed);
        // If it is used for a second image, the facts about the first one stay.
        let _ = self.state.format.set(format);
    }

    /// Only the first call counts, which is the one for the colors.
    pub(super) fn set_content(&self, content: ImageContent) {
        let _ = self.state.content.set(content);
    }

    pub(super) fn add_superblock(&self) {
        self.state.done.fetch_add(1, Ordering::Relaxed);
    }
}
