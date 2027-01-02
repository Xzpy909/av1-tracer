//! Decoding many images with the same threads and memory.

use super::{decode_main, Image, Options, Pixels};
use crate::canvas::SharedSamples;
use crate::error::DecodeError;
use crate::pool::{lock, Pool, SampleBuffers};
use std::sync::{Arc, Mutex};

/// Decodes one image after another.
///
/// It keeps its threads and some of its memory for the next image. New ones take time, so this is
/// faster than [`decode_with`](super::decode_with) for programs that open many images, above all on
/// Windows.
///
/// ```
/// use av1_tracer::avif::{ImageDecoder, Options};
///
/// # let photo = include_bytes!("../../tests/data/photo.avif");
/// # let files = [photo, photo];
/// let mut decoder = ImageDecoder::new(Options::default());
/// for file in files {
///     let image = decoder.decode(file)?;
///     println!("{} x {}", image.width, image.height);
///     // Nobody needs this image any longer, so the next one can have its memory.
///     decoder.reuse(image);
/// }
/// # Ok::<(), av1_tracer::DecodeError>(())
/// ```
pub struct ImageDecoder {
    options: Options,
    kept: Kept,
}

impl ImageDecoder {
    /// A decoder with these settings for all images.
    pub fn new(options: Options) -> Self {
        ImageDecoder { options, kept: Kept { is_on: true, ..Kept::default() } }
    }

    /// Decodes the main image of a file. For animations this is usually the first frame.
    pub fn decode(&mut self, file: &[u8]) -> Result<Image, DecodeError> {
        let image = decode_main(file, &self.options, &self.kept);
        self.kept.finish_image();
        image
    }

    /// Takes back an image that the program does not need any longer. The next one gets the memory of
    /// its pixels, if the size is similar. Only the last image that came back counts.
    pub fn reuse(&mut self, image: Image) {
        let memory = SampleBuffers::default();
        match image.pixels {
            Pixels::U8(samples) => lock(&memory.bytes).push_back(SharedSamples::from_vec(samples)),
            Pixels::U16(samples) => {
                lock(&memory.shorts).push_back(SharedSamples::from_vec(samples));
            }
        }
        self.kept.memory = Arc::new(memory);
    }
}

/// What stays for the next image.
#[derive(Default)]
pub(super) struct Kept {
    /// Whether there can be another image.
    pub is_on: bool,
    /// Threads without work, and their memory.
    pools: Mutex<Vec<Arc<Pool>>>,
    /// Those that the current image has used.
    used: Mutex<Vec<Arc<Pool>>>,
    /// For the pixels.
    pub memory: Arc<SampleBuffers>,
}

impl Kept {
    /// Does some work with so many threads.
    pub fn with_pool<R>(&self, threads: usize, work: impl FnOnce(&Arc<Pool>) -> R) -> R {
        let threads = threads.max(1);
        let mut pools = lock(&self.pools);
        let found = pools.iter().position(|pool| pool.queue().threads() == threads);
        let found = found.map(|index| pools.swap_remove(index));
        drop(pools);
        let pool = found.unwrap_or_else(|| Arc::new(Pool::new(threads)));
        let result = work(&pool);
        if self.is_on {
            lock(&self.used).push(pool);
        }
        result
    }

    /// Keeps only what the image has used. So there is never much more than one image needs.
    fn finish_image(&mut self) {
        self.pools = std::mem::take(&mut self.used);
        self.memory = Arc::default();
    }
}
