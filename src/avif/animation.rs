//! Animations, which are stored like the video of an MP4 file.

use super::boxes::{is_alpha_name, Av1Config, Colors, Kind, Property, Reader, Transform};
use super::color::rgb_depth;
use super::{find_box, finish, has_sequence_header, Image, ImageInfo, Options, Settings};
use crate::decoder::Decoder;
use crate::error::{DecodeError, Result};
use crate::frame::Frame;
use crate::header::ColorInfo;
use crate::pool::SampleBuffers;
use std::time::Duration;

/// An animated image. Many files hold a still image too, which [`decode`](super::decode) gives.
///
/// ```no_run
/// use av1_tracer::avif::Animation;
///
/// # let file = &[][..];
/// let animation = Animation::open(file)?;
/// println!("{} frames", animation.frame_count());
/// for frame in animation.frames() {
///     let frame = frame?;
///     println!("{} x {}, {:?}", frame.image.width, frame.image.height, frame.duration);
/// }
/// # Ok::<(), av1_tracer::DecodeError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Animation<'a> {
    options: Options,
    color: Track<'a>,
    alpha: Option<Track<'a>>,
    loop_count: u32,
}

/// One picture of an [`Animation`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AnimationFrame {
    /// The picture. It is always complete, and does not depend on the ones before it.
    pub image: Image,
    /// How long to show it.
    pub duration: Duration,
}

impl<'a> Animation<'a> {
    /// Reads where the frames of an animation are, without decoding them.
    pub fn open(file: &'a [u8]) -> Result<Self, DecodeError> {
        Self::open_with(file, &Options::default())
    }

    /// The same with other settings.
    pub fn open_with(file: &'a [u8], options: &Options) -> Result<Self, DecodeError> {
        let movie = find_box(file, b"moov")?;
        let mut movie = movie.ok_or(DecodeError::Unsupported("files without an animation"))?;
        let mut tracks = Vec::new();
        while !movie.is_empty() {
            let (kind, content) = movie.next_box()?;
            if &kind == b"trak" {
                let mut track = Track::default();
                track.read(content)?;
                tracks.push(track);
            }
        }
        let color = tracks.iter().position(Track::is_main);
        let color = color.ok_or(DecodeError::Unsupported("files without an animation"))?;
        let mut color = tracks.swap_remove(color);
        color.find_packets(file)?;
        let mut alpha = tracks.into_iter().find(|track| track.is_alpha_of(&color));
        if let Some(alpha) = &mut alpha {
            alpha.find_packets(file)?;
            if alpha.packets.len() != color.packets.len() {
                return Err(DecodeError::Invalid("the transparency has a different length"));
            }
        }
        let loop_count = color.loop_count();
        Ok(Animation { options: options.clone(), color, alpha, loop_count })
    }

    /// The width in pixels.
    pub fn width(&self) -> u32 {
        self.size().0
    }

    /// The height in pixels.
    pub fn height(&self) -> u32 {
        self.size().1
    }

    fn size(&self) -> (u32, u32) {
        let (mut width, mut height) = self.color.size;
        for transform in self.color.transforms(&self.options) {
            // Transformations that fail give an error for each frame.
            (width, height) = transform.new_size(width, height).unwrap_or((width, height));
        }
        (width as u32, height as u32)
    }

    /// The number of frames.
    pub fn frame_count(&self) -> usize {
        self.color.packets.len()
    }

    /// How often to show the animation. Zero stands for endless repetition.
    pub fn loop_count(&self) -> u32 {
        self.loop_count
    }

    /// How long it takes to show all frames once.
    pub fn duration(&self) -> Duration {
        self.color.packets.iter().map(|packet| packet.duration).sum()
    }

    /// Whether there is transparency.
    pub fn has_alpha(&self) -> bool {
        self.alpha.is_some()
    }

    /// Decodes the frames one after the other, from the start.
    pub fn frames(&self) -> Frames<'_> {
        Frames {
            animation: self,
            next: 0,
            color: self.color.decoder(&self.options),
            alpha: self.alpha.as_ref().map(|alpha| alpha.decoder(&self.options)),
        }
    }

    pub(super) fn info(&self) -> ImageInfo {
        let (color, icc_profile) = self.color.colors();
        let bit_depth = self.color.config.map_or(8, |config| match &color {
            Some(color) => rgb_depth(config.layout, config.bit_depth, color),
            None => config.bit_depth,
        });
        ImageInfo {
            width: self.width(),
            height: self.height(),
            bit_depth: u32::from(bit_depth),
            has_alpha: self.has_alpha(),
            is_animated: self.frame_count() > 1,
            has_gain_map: false,
            color,
            icc_profile,
        }
    }
}

/// The frames of an [`Animation`], in the order in which they are shown.
///
/// A damaged frame gives an error. The ones after it may be fine again.
pub struct Frames<'a> {
    animation: &'a Animation<'a>,
    next: usize,
    color: Decoder,
    alpha: Option<Decoder>,
}

impl Frames<'_> {
    fn decode(&mut self, index: usize) -> Result<AnimationFrame> {
        let Animation { options, color: track, alpha, .. } = self.animation;
        // Decode both, so that the next frame has what it needs even if there is an error.
        let frame = track.decode(&mut self.color, index);
        let decode_alpha =
            |(track, decoder): (&Track, &mut Decoder)| track.decode(decoder, index).map(Some);
        let opacity = alpha.as_ref().zip(self.alpha.as_mut()).map_or(Ok(None), decode_alpha);
        let (frame, opacity) = (frame?, opacity?);
        let (color, icc_profile) = track.colors();
        let settings = Settings {
            color: color.unwrap_or(frame.color()),
            icc_profile,
            transforms: track.transforms(options).collect(),
            premultiplied_alpha: alpha.as_ref().is_some_and(|alpha| track.is_multiplied_by(alpha)),
            threads: options.threads,
        };
        let memory = SampleBuffers::default();
        let image = finish(&frame, opacity.as_ref(), settings, options, &memory)?;
        Ok(AnimationFrame { image, duration: track.packets[index].duration })
    }
}

impl Iterator for Frames<'_> {
    type Item = Result<AnimationFrame, DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        let index = self.next;
        if index == self.animation.frame_count() {
            return None;
        }
        self.next += 1;
        Some(self.decode(index))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.animation.frame_count() - self.next;
        (left, Some(left))
    }
}

impl ExactSizeIterator for Frames<'_> {}

impl std::fmt::Debug for Frames<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frames").field("next", &self.next).finish_non_exhaustive()
    }
}

/// The compressed data of one frame.
#[derive(Clone, Copy, Debug)]
struct Packet<'a> {
    data: &'a [u8],
    duration: Duration,
}

/// A series of frames.
#[derive(Clone, Debug, Default)]
struct Track<'a> {
    id: u32,
    /// What the track is for.
    handler: Kind,
    /// The kind of the reference and the number of the other track.
    references: Vec<(Kind, u32)>,
    size: (usize, usize),
    config: Option<Av1Config<'a>>,
    /// What else the file says about the frames.
    properties: Vec<Property<'a>>,
    /// The name of the kind of an auxiliary track.
    auxiliary: Option<&'a [u8]>,
    /// How long the track is with all repetitions. Nothing stands for endless.
    total_duration: Option<u64>,
    has_edits: bool,
    /// How long one repetition is, if there are any.
    repeated: Option<u64>,
    /// Units of time per second.
    time_scale: u32,
    /// Numbers of frames, and the duration of each of them.
    durations: Vec<(u32, u32)>,
    /// The size of each frame.
    sizes: Vec<u32>,
    /// The size and the number of the frames, if they all have the same size.
    equal_sizes: (u32, u32),
    /// The first chunk of a run, and how many frames each chunk has.
    chunk_runs: Vec<(u32, u32)>,
    /// Where the chunks are in the file.
    chunk_starts: Vec<u64>,
    /// The frames, once [`find_packets`](Self::find_packets) has put all this together.
    packets: Vec<Packet<'a>>,
}

impl<'a> Track<'a> {
    fn read(&mut self, r: Reader<'a>) -> Result<()> {
        // A damaged file could have so many boxes inside of each other that recursion would crash.
        let mut waiting = vec![r];
        while let Some(mut r) = waiting.pop() {
            while !r.is_empty() {
                let (kind, content) = r.next_box()?;
                match &kind {
                    b"edts" | b"mdia" | b"minf" | b"stbl" => waiting.push(content),
                    b"tref" => self.read_references(content)?,
                    b"tkhd" | b"elst" | b"mdhd" | b"hdlr" | b"stsd" | b"stts" | b"stsz"
                    | b"stsc" | b"stco" | b"co64" => self.read_table(kind, content)?,
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn read_references(&mut self, mut r: Reader) -> Result<()> {
        while !r.is_empty() {
            let (kind, mut r) = r.next_box()?;
            while !r.is_empty() {
                self.references.push((kind, r.u32()?));
            }
        }
        Ok(())
    }

    /// Reads a box that has a version.
    fn read_table(&mut self, kind: Kind, mut r: Reader<'a>) -> Result<()> {
        let (version, flags) = r.version_and_flags()?;
        let time_size = if version == 1 { 8 } else { 4 };
        match &kind {
            b"tkhd" => {
                r.bytes(2 * time_size)?;
                self.id = r.u32()?;
                r.u32()?;
                let duration = r.number(time_size)?;
                let endless = if version == 1 { u64::MAX } else { u64::from(u32::MAX) };
                self.total_duration = (duration != endless).then_some(duration);
            }
            b"elst" => {
                self.has_edits = true;
                if flags & 1 == 1 && r.u32()? == 1 {
                    self.repeated = Some(r.number(time_size)?).filter(|&duration| duration > 0);
                }
            }
            b"mdhd" => {
                r.bytes(2 * time_size)?;
                self.time_scale = r.u32()?;
            }
            b"hdlr" => {
                r.u32()?;
                self.handler = r.kind()?;
            }
            b"stsd" => {
                r.u32()?;
                let (kind, content) = r.next_box()?;
                if &kind == b"av01" {
                    self.read_description(content)?;
                }
            }
            b"stts" => {
                for _ in 0..r.u32()? {
                    self.durations.push((r.u32()?, r.u32()?));
                }
            }
            b"stsz" => {
                let (size, count) = (r.u32()?, r.u32()?);
                self.equal_sizes = (size, count);
                if size == 0 {
                    for _ in 0..count {
                        self.sizes.push(r.u32()?);
                    }
                }
            }
            b"stsc" => {
                for _ in 0..r.u32()? {
                    self.chunk_runs.push((r.u32()?, r.u32()?));
                    r.u32()?;
                }
            }
            _ => {
                let size = if &kind == b"co64" { 8 } else { 4 };
                for _ in 0..r.u32()? {
                    self.chunk_starts.push(r.number(size)?);
                }
            }
        }
        Ok(())
    }

    /// Reads what all frames have in common.
    fn read_description(&mut self, mut r: Reader<'a>) -> Result<()> {
        r.bytes(24)?;
        self.size = (usize::from(r.u16()?), usize::from(r.u16()?));
        r.bytes(50)?;
        while !r.is_empty() {
            let (kind, mut content) = r.next_box()?;
            if &kind == b"auxi" {
                content.version_and_flags()?;
                self.auxiliary = Some(content.text());
                continue;
            }
            match Property::parse(kind, content)? {
                Property::Av1Config(config) => self.config = Some(config),
                property => self.properties.push(property),
            }
        }
        Ok(())
    }

    /// Finds the data and the duration of each frame.
    fn find_packets(&mut self, file: &'a [u8]) -> Result<()> {
        /// Each frame is at least as large as the first one, which has the headers. Without a
        /// limit, a file could have a frame for each of its bytes.
        const MIN_SIZE: usize = 8;
        let (size, count) = self.equal_sizes;
        let equal_count = if size > 0 { count as usize } else { 0 };
        if equal_count > file.len() / MIN_SIZE {
            return Err(DecodeError::Invalid("the frames are larger than the file"));
        }
        let equal_sizes = std::iter::repeat_n(size, equal_count);
        let mut sizes = equal_sizes.chain(self.sizes.iter().copied()).peekable();
        let mut durations =
            self.durations.iter().flat_map(|&(count, time)| (0..count).map(move |_| time));
        let mut duration = 0;
        let mut runs = self.chunk_runs.iter().peekable();
        let mut frames_per_chunk = 0;
        self.packets.reserve(equal_count + self.sizes.len());
        for (chunk, &start) in (1..).zip(&self.chunk_starts) {
            while let Some(&(_, count)) = runs.next_if(|&&(first, _)| first <= chunk) {
                frames_per_chunk = count;
            }
            let mut start = usize::try_from(start).unwrap_or(usize::MAX);
            for size in sizes.by_ref().take(frames_per_chunk as usize) {
                let data = file.get(start..).and_then(|data| data.get(..size as usize));
                let data = data.ok_or(DecodeError::Invalid("a frame lies outside of the file"))?;
                start += data.len();
                // The last duration also counts for all frames after it.
                duration = durations.next().unwrap_or(duration);
                let seconds = f64::from(duration) / f64::from(self.time_scale.max(1));
                self.packets.push(Packet { data, duration: Duration::from_secs_f64(seconds) });
            }
        }
        if sizes.next().is_some() {
            return Err(DecodeError::Invalid("the places of some frames are missing"));
        }
        if self.packets.is_empty() {
            return Err(DecodeError::Invalid("the animation has no frames"));
        }
        Ok(())
    }

    /// Whether the track holds the pictures of an animation, and nothing that belongs to another
    /// track.
    fn is_main(&self) -> bool {
        let is_auxiliary = self.references.iter().any(|(kind, _)| kind == b"auxl");
        &self.handler == b"pict" && self.config.is_some() && !is_auxiliary
    }

    fn is_alpha_of(&self, other: &Track) -> bool {
        self.references.contains(&(*b"auxl", other.id))
            && self.config.is_some()
            && self.auxiliary.is_none_or(is_alpha_name)
    }

    fn is_multiplied_by(&self, alpha: &Track) -> bool {
        self.references.contains(&(*b"prem", alpha.id))
    }

    fn loop_count(&self) -> u32 {
        match (self.repeated, self.total_duration) {
            (Some(one), Some(all)) => u32::try_from(all.div_ceil(one)).unwrap_or(0),
            // This is how files say that they are shown only once.
            (None, _) if self.has_edits => 1,
            _ => 0,
        }
    }

    fn transforms<'t>(&'t self, options: &Options) -> impl Iterator<Item = &'t Transform> {
        let is_wanted = options.apply_transforms;
        self.properties.iter().filter_map(move |property| match property {
            Property::Transform(transform) if is_wanted => Some(transform),
            _ => None,
        })
    }

    fn colors(&self) -> (Option<ColorInfo>, Option<Vec<u8>>) {
        let (mut numbers, mut profile) = (None, None);
        for property in &self.properties {
            match property {
                Property::Colors(Colors::Numbers(color)) => numbers = Some(*color),
                Property::Colors(Colors::IccProfile(data)) => profile = Some(data.to_vec()),
                _ => {}
            }
        }
        (numbers, profile)
    }

    fn decoder(&self, options: &Options) -> Decoder {
        let mut decoder = Decoder::new();
        decoder.set_max_samples(options.max_pixels);
        decoder.set_image(0, None);
        decoder.set_threads(options.threads);
        decoder
    }

    fn decode(&self, decoder: &mut Decoder, index: usize) -> Result<Frame> {
        let data = self.packets[index].data;
        if index == 0 && !has_sequence_header(data) {
            decoder.decode(self.config.map_or(&[], |config| config.obus))?;
        }
        decoder.decode(data)?.pop().ok_or(DecodeError::Invalid("a frame is not visible"))
    }
}
