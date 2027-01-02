//! Encodes frames: takes them one after the other, and gives packets.

mod bits;
mod camera;
mod cells;
mod clean;
mod coefficients;
mod color;
mod copies;
mod costs;
mod detail;
mod differences;
mod edges;
mod effort;
mod estimate;
mod fades;
mod filters;
mod follow;
mod frame;
mod grain;
mod group;
mod hdr;
mod headers;
mod importance;
mod incoming;
mod keep;
mod levels;
mod lines;
mod logarithm;
mod matrix;
mod motion;
mod palette;
mod places;
mod plan;
mod progress;
mod pyramid;
mod quality;
mod quantizer;
mod rate;
mod repeats;
mod restoration;
mod same;
mod scenes;
mod search;
mod section;
mod squares;
mod symbol;
mod tile;
mod transform;
mod visibility;
mod writer;
mod zones;

use crate::decoder::default_threads;
use crate::error::EncodeError;
use crate::frame::{check_bit_depth, Frame, Picture};
use crate::grid::Grid;
use crate::header::{
    BlockDeltas, Cdef, Choice, ChromaLayout, ColorInfo, FilmGrain, FrameHeader, FrameSize,
    FrameType, LoopFilter, OperatingPoint, Quantization, Segmentation, SequenceHeader, StreamInfo,
    TileInfo, TxMode, MAX_SEGMENTS,
};
use crate::obu::ObuKind;
use crate::threads::Threads;
use bits::write_obu;
use color::Eye;
pub(crate) use effort::DEFAULT_SPEED;
use effort::{cleaning_reach, FASTEST};
use fades::{find_turn, Turn};
pub(crate) use frame::filled_size;
use frame::{encode_frame, Original, Sources};
use grain::Noise;
use group::{Slots, GROUP_SIZE};
pub use hdr::{ContentLight, DolbyVision, Hdr10Plus, MasteringDisplay};
use importance::LOOK_AHEAD;
use incoming::{Copies, NewFrame};
use motion::guess_near_motion;
use palette::few_colors;
pub use progress::{ImageContent, ImageFormat, ImageProgress, Progress};
pub(crate) use quality::step_size;
use quality::{image_quantization, matrix_change, quantization, segmentation, FrameQuality};
use quantizer::Quantizer;
pub use rate::{Analysis, FirstPass};
use rate::{Measured, Next, Rate};
use repeats::Repeats;
use scenes::novelty;
use search::SUPERBLOCK_LOG2;
use section::{Compared, Section, Work};
use squares::{fine_texture, jpeg_share};
use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
pub use zones::{Zone, ZoneQuality};

/// Settings for an [`Encoder`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderSettings {
    /// How much detail may be lost, from 1 to 255. The smaller the number, the better the frames
    /// look, and the more data they need. The default is 100. It has no effect if the video should
    /// have a certain bitrate, see [`Encoder::with_analysis`].
    pub quantizer: u8,
    /// How many bits each sample has in the video: 8, 10 or 12. By default there are as many as in
    /// the frames, but at least 10. This makes videos about 5 % smaller at the same quality than
    /// with 8, because less is lost by rounding.
    pub bit_depth: Option<u8>,
    /// How fast to encode, from 0 to 10. With 0, files get as small as possible, and each step needs
    /// less time and a bit more data for the same quality. The default is 2.
    pub speed: u8,
    /// The largest number of frames from one key frame to the next. Players can only start at key
    /// frames, but they need much more data than others. The default is 240.
    pub key_distance: usize,
    /// Whether to use tools that are made for screen recordings: palettes, and copies of other parts
    /// of the same key frame. By default, each frame is checked for text and other sharp shapes on a
    /// plain background, and uses them if there are enough. Other videos can get larger with them.
    pub screen_content: Option<bool>,
    /// How much of the noise that gets lost comes back, in percent. The file only describes it, and
    /// decoders add new noise that looks alike. This keeps dark walls and old films from looking
    /// smeared, and hides steps between similar colors, for about 150 bytes per scene and 3 per
    /// frame. The best scores of measures that compare samples need 0, which is the default.
    pub film_grain: u8,
    /// Parts of the video that should look better or worse. If a frame is in several of them, the
    /// last one counts.
    pub zones: Vec<Zone>,
    /// The screen that an HDR video was made on. Players use this and the next three to show the
    /// video on other screens. They change nothing about the frames.
    pub mastering_display: Option<MasteringDisplay>,
    /// How bright an HDR video gets.
    pub content_light: Option<ContentLight>,
    /// HDR10+ metadata for each frame.
    pub hdr10_plus: Option<Hdr10Plus>,
    /// Dolby Vision metadata for each frame. A video can have this and HDR10+ at the same time.
    pub dolby_vision: Option<DolbyVision>,
    /// Largest number of threads to use, by default one per CPU core. The result does not depend
    /// on it.
    pub threads: usize,
}

impl Default for EncoderSettings {
    fn default() -> Self {
        EncoderSettings {
            quantizer: 100,
            bit_depth: None,
            speed: DEFAULT_SPEED,
            key_distance: 240,
            screen_content: None,
            film_grain: 0,
            zones: Vec::new(),
            mastering_display: None,
            content_light: None,
            hdr10_plus: None,
            dolby_vision: None,
            threads: default_threads(),
        }
    }
}

impl EncoderSettings {
    /// The largest number for [`speed`](Self::speed), which takes the least time.
    pub const MAX_SPEED: u8 = FASTEST;
}

/// A piece of an encoded video, for one frame.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Packet {
    /// What a decoder needs. This is a temporal unit in the words of the AV1 specification.
    pub data: Vec<u8>,
    /// The frame that every decoder gets from it, for example to compare it with the original. It
    /// can have more bits per sample, see [`EncoderSettings::bit_depth`].
    pub frame: Frame,
    /// The frames whose data is in here. This is not always one: some frames are needed for others
    /// before they are shown. They are in an earlier packet then, and their own has only a few
    /// bytes. The same goes for frames that look like the one before or after them, because decoders
    /// just show that one again.
    pub contents: Vec<EncodedFrame>,
}

/// Facts about the data of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodedFrame {
    /// 0 for key frames, and 1 for the last frame of each group. Frames of higher layers lie between
    /// others, and fewer frames depend on them.
    pub layer: usize,
    /// The usual quantizer of the frame, from 1 to 255. It is smaller if other frames depend on it.
    pub quantizer: u8,
    /// The number of bytes.
    pub size: usize,
}

/// Encodes AV1 video.
///
/// Frames are encoded in groups, so most packets come some frames later. The last ones are there
/// after [`finish`](Encoder::finish).
///
/// ```
/// use av1_tracer::{ChromaLayout, ColorInfo, Encoder, EncoderSettings, Frame};
///
/// // A gray frame with 64x48 samples, and color planes of half the size
/// let (luma, color) = ([128_u8; 64 * 48], [128; 32 * 24]);
/// let layout = ChromaLayout::Yuv420;
/// let frame = Frame::new(64, 48, 8, layout, ColorInfo::default(), &[&luma, &color, &color])?;
///
/// let mut encoder = Encoder::new(EncoderSettings::default())?;
/// let mut packets = encoder.encode(&frame)?;
/// packets.extend(encoder.encode(&frame)?);
/// packets.extend(encoder.finish()?);
/// assert_eq!(packets.len(), 2);
/// # Ok::<(), av1_tracer::EncodeError>(())
/// ```
pub struct Encoder {
    settings: EncoderSettings,
    /// What all frames have in common. This is known from the first one on.
    sequence: Option<SequenceHeader>,
    /// The last frames, which threads prepare.
    incoming: VecDeque<NewFrame>,
    /// Copies of the last two, for the next frame. The very last one comes first.
    last_copies: [Option<Copies>; 2],
    /// Frames that wait until enough of those after them are known.
    waiting: VecDeque<Arc<Original>>,
    /// The last frames before those that wait.
    earlier: Vec<Arc<Original>>,
    /// The number of the first frame that waits.
    next_number: usize,
    /// The number of the next key frame.
    next_key: usize,
    /// The shares of a fade that has started already, for the last frame before those that wait and
    /// for each of these until the fade ends, see `Turn`.
    fade: Vec<f32>,
    /// The frames that others can refer to.
    slots: Slots,
    /// Whether all frames are there.
    is_complete: bool,
    threads: Threads,
    /// The number of key frames and groups so far.
    sections: usize,
    /// What the last section has found out about the next one.
    compared: Option<Compared>,
    /// The key frames and groups that threads are working on.
    in_work: VecDeque<Work>,
    progress: Progress,
    /// How to choose the quality.
    rate: Rate,
}

impl Encoder {
    /// Prepares to encode a video.
    pub fn new(settings: EncoderSettings) -> Result<Self, EncodeError> {
        if settings.quantizer == 0 {
            return Err(EncodeError::Unsupported("encoding without any loss"));
        }
        settings.bit_depth.map_or(Ok(()), check_bit_depth)?;
        check_grain(settings.film_grain)?;
        check_speed(settings.speed)?;
        zones::check(&settings.zones)?;
        let threads = Threads::for_jobs(settings.threads);
        Ok(Encoder {
            settings,
            sequence: None,
            incoming: VecDeque::new(),
            last_copies: [None, None],
            waiting: VecDeque::new(),
            earlier: Vec::new(),
            next_number: 0,
            next_key: 0,
            fade: Vec::new(),
            slots: Slots::default(),
            is_complete: false,
            threads,
            sections: 0,
            compared: None,
            in_work: VecDeque::new(),
            progress: Progress::default(),
            rate: Rate::Constant,
        })
    }

    /// Prepares the second pass for a video that should have a certain bitrate. The frames and the
    /// settings must be the same as those of the [`FirstPass`], but the speed can be different.
    ///
    /// All scenes get about the same quality, so those with a lot of detail and motion get more
    /// data. Zones have a better or a worse one, and the rest makes up for that.
    pub fn with_analysis(
        settings: EncoderSettings,
        analysis: &Analysis,
    ) -> Result<Self, EncodeError> {
        let mut encoder = Encoder::new(settings)?;
        encoder.rate = Rate::new(&encoder.settings, analysis);
        Ok(encoder)
    }

    /// Counts the frames that are encoded. Another thread can look at it.
    pub fn progress(&self) -> Progress {
        self.progress.clone()
    }

    /// What the start of the video says about it. This is known from the first frame on.
    pub fn info(&self) -> Option<StreamInfo> {
        self.sequence.as_ref().map(|sequence| sequence.info)
    }

    /// Encodes the next frame. All frames need the same size and format.
    ///
    /// The packets are for this frame or for earlier ones, and there can be none at all.
    pub fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, EncodeError> {
        let size = FrameSize::new(frame.width(), frame.height());
        check_color(frame.layout(), &frame.color())?;
        let bit_depth = self.settings.bit_depth.unwrap_or(frame.bit_depth().max(10));
        let conversion = frame.conversion(bit_depth)?;
        let usual = sequence_header(&size, bit_depth, frame.layout(), frame.color());
        let sequence = SequenceHeader {
            info: StreamInfo { film_grain: self.settings.film_grain > 0, ..usual.info },
            screen_content: match self.settings.screen_content {
                Some(false) => Choice::Off,
                _ => Choice::PerFrame,
            },
            superblock_128: true,
            ..usual
        };
        if self.sequence.as_ref().is_some_and(|first| *first != sequence) {
            return Err(EncodeError::Invalid("a frame has another size or format than the first"));
        }
        self.sequence = Some(sequence);
        let new = NewFrame::start(frame, conversion, self.last_copies.clone(), &self.threads);
        self.last_copies = [Some(new.copies.clone()), self.last_copies[0].take()];
        self.incoming.push_back(new);
        let mut packets = Vec::new();
        while self.incoming.len() > self.most_incoming() {
            self.take_in(&mut packets)?;
        }
        Ok(packets)
    }

    /// Gives the packets that are left after the last frame.
    pub fn finish(&mut self) -> Result<Vec<Packet>, EncodeError> {
        let mut packets = Vec::new();
        while !self.incoming.is_empty() {
            self.take_in(&mut packets)?;
        }
        self.is_complete = true;
        while !self.waiting.is_empty() {
            self.start_next()?;
            self.finish_work(self.most_in_work(), &mut packets);
        }
        self.finish_work(0, &mut packets);
        self.rate.check_end(self.next_number)?;
        Ok(packets)
    }

    /// Waits until the oldest new frame is ready, and starts to encode those before it if that is
    /// possible now.
    fn take_in(&mut self, packets: &mut Vec<Packet>) -> Result<(), EncodeError> {
        let Some(new) = self.incoming.pop_front() else { return Ok(()) };
        self.waiting.push_back(Arc::new(new.finish()));
        while self.waiting.len() > self.most_waiting() {
            self.start_next()?;
        }
        self.finish_work(self.most_in_work(), packets);
        Ok(())
    }

    /// So many frames wait before the next one is encoded.
    fn most_waiting(&self) -> usize {
        let usual = GROUP_SIZE + LOOK_AHEAD + clean::MORE_FRAMES;
        if self.waiting.len() <= usual {
            return usual;
        }
        let (mut count, _) = self.next_group(0);
        if count == 0 {
            (count, _) = self.next_group(1);
        }
        usual + count.saturating_sub(GROUP_SIZE)
    }

    /// So many new frames can be prepared at the same time while others are encoded.
    fn most_incoming(&self) -> usize {
        match self.settings.threads {
            1 => 0,
            threads => threads.div_ceil(4).min(8),
        }
    }

    /// So many frames can be in work when packets are returned. More of them keep more threads busy,
    /// but need more memory.
    fn most_in_work(&self) -> usize {
        match self.settings.threads {
            1 => 0,
            threads if self.rate.is_constant() => self.frames_for_threads(threads),
            threads => self.frames_for_threads(threads).min(self.delay()),
        }
    }

    /// The sizes of so many frames before the next one are not known yet when its quality is chosen
    /// for a bitrate. This does not depend on the number of threads, so that the result does not
    /// either. It is enough to keep many of them busy.
    fn delay(&self) -> usize {
        // At the start, it matters more to find the right quality soon.
        self.frames_for_threads(16).min((self.next_number / 4).max(GROUP_SIZE))
    }

    /// The number of frames that keep so many threads busy.
    fn frames_for_threads(&self, threads: usize) -> usize {
        let Some(sequence) = &self.sequence else { return 0 };
        let count = |length: u32| (length as usize).div_ceil(sequence.superblock_size());
        let (columns, rows) = (count(sequence.info.max_width), count(sequence.info.max_height));
        // In a frame, each row of superblocks stays two of them behind the one above. So only
        // `columns * rows / (columns + 2 * rows)` threads can work on it at the same time. On
        // average, one and a half frames of each group are ready to be encoded.
        let busy = (3 * columns * rows / (2 * (columns + 2 * rows))).max(1);
        threads.div_ceil(busy).min(8) * GROUP_SIZE
    }

    /// Starts to encode the next key frame or the next group.
    fn start_next(&mut self) -> Result<(), EncodeError> {
        let sequence = self.sequence.clone().expect("this is known from the first frame on");
        let (count, turn) = self.next_group(0);
        let next = Next { first: self.next_number, count: count.max(1), is_key: count == 0 };
        let info = sequence.info;
        let step = self.rate.choose_step(
            &self.settings,
            info.bit_depth,
            (info.max_width as usize, info.max_height as usize),
            next,
            self.next_number.saturating_sub(self.delay()),
        )?;
        if count == 0 {
            self.next_key = self.next_number + self.settings.key_distance.max(1);
        }
        if !turn.is_open {
            self.fade = turn.shares.clone();
        }
        // A key frame knows what follows.
        let (group_length, turn) = if count == 0 { self.next_group(1) } else { (count, turn) };
        let mut scene_length = self.count_until_key(1);
        if self.is_complete {
            scene_length = scene_length.min(self.waiting.len());
        }
        let section = Section {
            settings: self.settings.clone(),
            eye: Eye::new(&sequence),
            sequence,
            first_number: self.next_number,
            earlier: self.earlier.clone(),
            frames: self.waiting.iter().cloned().collect(),
            scene_length,
            group_length,
            turn,
            comparison: Arc::default(),
            importance: OnceLock::new(),
            later: OnceLock::new(),
            index: self.sections,
            progress: self.progress.clone(),
            step,
            skips_leaves: self.rate.skips_leaves(),
        };
        let compared = self.compared.take();
        let work = if count == 0 {
            let (work, compared) = section.start_key_frame(&mut self.slots, &self.threads);
            self.compared = Some(compared);
            work
        } else {
            section.start_group(compared, &mut self.slots, &self.threads)
        };
        self.sections += 1;
        self.next_number += work.count;
        self.fade.drain(..work.count.min(self.fade.len()));
        self.earlier.extend(self.waiting.drain(..work.count));
        let reach = cleaning_reach(self.settings.speed, 1);
        self.earlier.drain(..self.earlier.len().saturating_sub(reach));
        self.in_work.push_back(work);
        Ok(())
    }

    /// Waits for the oldest frames in work until there are at most so many.
    fn finish_work(&mut self, limit: usize, packets: &mut Vec<Packet>) {
        while self.in_work.iter().map(|work| work.count).sum::<usize>() > limit {
            let work = self.in_work.pop_front().expect("there are frames in work");
            let (first, count, is_key, step) = (work.first, work.count, work.is_key, work.step);
            let size = work.finish(packets) as f32;
            self.rate.add(Measured { first, count, is_key, step, size });
        }
    }

    /// The number of frames in the group that starts with the one with this index, and what it has to
    /// do with a fade. If the frame is a key frame, there are none.
    fn next_group(&self, first: usize) -> (usize, Turn) {
        let until_key = self.count_until_key(first).min(self.waiting.len()) - first;
        let edge = zones::count_until_edge(&self.settings.zones, self.next_number + first);
        let before = first.checked_sub(1).map_or(self.earlier.last(), |i| self.waiting.get(i));
        let shares = self.fade.get(first..).unwrap_or_default();
        let turn = match before {
            // This fade has started before the group.
            _ if shares.len() > 1 => {
                let count = Some((shares.len() - 1).min(GROUP_SIZE));
                Turn { count, shares: shares.to_vec(), ..Turn::default() }
            }
            Some(before) => {
                let frames = self.waiting.iter().skip(first).take(until_key);
                find_turn(&before.luma, frames.map(|frame| &*frame.luma))
            }
            None => Turn::default(),
        };
        let count = until_key.min(edge).min(turn.count.unwrap_or(GROUP_SIZE));
        (count, turn)
    }

    /// The number of frames until the next key frame. `first` is the index of the first one that
    /// can be a key frame.
    fn count_until_key(&self, first: usize) -> usize {
        let is_cut = |&i: &usize| self.waiting[i].starts_scene && !self.is_flash(i);
        let cut = (first..self.waiting.len()).find(is_cut);
        let latest = match self.next_key - self.next_number {
            // The very next frame is a key frame, and this looks for the one after that.
            0 if first > 0 => self.settings.key_distance.max(1),
            count => count,
        };
        cut.unwrap_or(usize::MAX).min(latest)
    }

    /// Whether a frame is different from the one before, but the next one is clearly not.
    fn is_flash(&self, index: usize) -> bool {
        let before = index.checked_sub(1).map_or(self.earlier.last(), |i| self.waiting.get(i));
        let (Some(before), Some(after)) = (before, self.waiting.get(index + 1)) else {
            return false;
        };
        let (motion, _) = guess_near_motion(&after.luma, &before.luma);
        novelty(&before.luma, &after.luma, &motion) < 0.9
    }
}

/// The last bits of the number of a frame. They tell in which order frames are shown.
fn order_hint(sequence: &SequenceHeader, number: usize) -> u32 {
    number as u32 & ((1 << sequence.order_hint_bits) - 1)
}

/// Settings for a single image.
pub(crate) struct ImageSettings {
    /// About the usual size of the steps between levels, see `step_size`. Without it, nothing gets
    /// lost. This is not possible if the color planes are smaller than luma.
    pub step: Option<f32>,
    /// The same as for videos.
    pub speed: u8,
    /// How much of the lost noise comes back, in percent.
    pub film_grain: u8,
}

/// Encodes a single image, like those in AVIF files. The planes have the size that `filled_size`
/// gives. Gives the facts about the image that a file has to repeat, and the data.
pub(crate) fn encode_image(
    picture: Picture,
    &ImageSettings { step, speed, film_grain }: &ImageSettings,
    threads: &Threads,
    progress: &ImageProgress,
) -> Result<(StreamInfo, Vec<u8>), EncodeError> {
    let Picture { size, bit_depth, layout, color, .. } = picture;
    check_color(layout, &color)?;
    let has_fine_steps = step.is_none_or(|step| step <= step_size(COARSE_QUANTIZER, bit_depth));
    let has_grain = film_grain > 0 && step.is_some();
    let sequence = sequence_header(&size, bit_depth, layout, color);
    let sequence = SequenceHeader {
        info: StreamInfo { still_picture: true, film_grain: has_grain, ..sequence.info },
        reduced_still_picture: true,
        // The short header for images leaves this to the frame.
        screen_content: Choice::PerFrame,
        order_hint_bits: 0,
        cdef: step.is_some(),
        restoration: step.is_some(),
        ref_frame_mvs: false,
        ..sequence
    };
    let mut data = Vec::new();
    write_obu(ObuKind::SequenceHeader, &headers::write_sequence(&sequence), &mut data);
    let mut original = Original::from_picture(picture, threads);
    let Some(mut step) = step else {
        data.extend(lossless_frame(original, &sequence, size, speed, threads, progress)?);
        return Ok((sequence.info, data));
    };
    let repeats = Repeats::find(&original, 1 << SUPERBLOCK_LOG2, threads);
    // Repeated parts are most often letters and symbols, and texture hides less there.
    let masking = if repeats.is_some() { visibility::TEXT } else { visibility::PHOTO };
    let mut weights = visibility::weights(&original, masking, threads);
    let mut change = None;
    if let Some(repeats) = &repeats {
        repeats.raise_weights(&original, &mut weights, threads);
        // With such weights, a quantizer would mean a bit less quality than for other images.
        step *= 0.96;
    } else {
        let own = matrix_change(fine_texture(&original.planes()[0], &weights, bit_depth, threads));
        // Strong matrices make most of the steps larger. This makes up for it, so that a quantizer
        // means about the same quality for all images. There is not much to make up for in those
        // with a weak matrix, because they have few high frequencies.
        step = step.min(10.0 * (step / 10.0).powf(0.92));
        step *= (own * if own < 0.0 { 0.05 } else { 0.015 }).exp();
        change = Some(own);
    }
    let mut quality = FrameQuality::new(step, weights, bit_depth);
    let mut quantization = image_quantization(&sequence, quality.base, change);
    if let Some(change) = change {
        let quantizer = Quantizer::new(&quantization, 0, bit_depth);
        original.jpeg_share = jpeg_share(&original.planes()[0], &quantizer, threads);
        if original.jpeg_share.is_some() {
            let weights = visibility::weights(&original, visibility::FORMER_JPEG, threads);
            // Many of the high frequencies are gone already, so larger steps do less harm there.
            // With smaller ones for all the others, a quality means the same as for other photos.
            quality.change_weights(weights, 1.12);
            quantization = image_quantization(&sequence, quality.base, Some(change - 3.0));
        }
    }
    quality.noise = has_grain.then(|| Noise::find(&[&original], film_grain, threads));
    let mut header = key_frame_header(&sequence, size, quality.base);
    header.segmentation = segmentation(quality.base, quality.base, bit_depth);
    header.quantization = quantization;
    header.film_grain.seed = 1234;
    // This keeps more detail at the edges between blocks.
    header.loop_filter.sharpness = 7;
    header.intrabc = repeats.is_some();
    header.screen_content = repeats.is_some();
    if has_fine_steps {
        header.tiles = image_tiles(&sequence, &header);
    }
    // In former JPEG files, squares with only a few coefficients can also have few colors. But
    // palettes are of no use there.
    if repeats.is_none() && original.jpeg_share.is_none() {
        let share = few_colors(&original, threads);
        header.screen_content = share > 0.01;
        // Most images with text have several times as much.
        original.is_drawing = header.screen_content && share < 0.04;
    }
    progress.set_content(match header.screen_content {
        true if original.is_drawing => ImageContent::Drawing,
        true => ImageContent::Screenshot,
        false if original.jpeg_share.is_some() => ImageContent::FormerJpeg,
        false => ImageContent::Photo,
    });
    original.progress = Some(progress.clone());
    let sources = repeats.map_or(Sources::Nowhere, Sources::SameFrame);
    let (frame, _) = encode_frame(&original, &sequence, header, sources, &quality, speed, threads);
    data.extend(frame);
    Ok((sequence.info, data))
}

/// Images with larger steps than those of this quantizer have as few tiles as possible. It stands for
/// a quality of 50.
const COARSE_QUANTIZER: u8 = 128;

/// How to divide an image into tiles. Several threads can read them at the same time, so there are
/// more of them in large images than necessary. That takes up to 0.1 % more data, and up to 0.4 % at
/// a quality of 50.
fn image_tiles(sequence: &SequenceHeader, header: &FrameHeader) -> TileInfo {
    /// The smallest number of samples in a tile, on average.
    const AREA: usize = 1_500_000;
    if header.intrabc {
        // A tile cannot repeat parts of others.
        return header.tiles.clone();
    }
    TileInfo::with_area(&header.size, sequence.superblock_128, AREA)
}

/// Encodes the frame of an image without any loss.
fn lossless_frame(
    mut original: Original,
    sequence: &SequenceHeader,
    size: FrameSize,
    speed: u8,
    threads: &Threads,
    progress: &ImageProgress,
) -> Result<Vec<u8>, EncodeError> {
    if !matches!(original.picture.layout, ChromaLayout::Monochrome | ChromaLayout::Yuv444) {
        return Err(EncodeError::Unsupported("smaller color planes without any loss"));
    }
    let (rows, columns) = (size.mi_rows.div_ceil(2), size.mi_cols.div_ceil(2));
    let is_drawn = share_of_equal(&original, threads) >= MIN_EQUAL;
    let repeats = Repeats::find_lossless(&original, is_drawn.then_some(speed), threads);
    let share = few_colors(&original, threads);
    let content = match share {
        0.04.. => ImageContent::Screenshot,
        0.01.. => ImageContent::Drawing,
        _ => ImageContent::Photo,
    };
    let has_palettes = content != ImageContent::Photo;
    // With more bits, the smallest steps are not a whole number of samples.
    let has_samples = is_drawn && sequence.info.bit_depth == 8;
    let header = lossless_header(sequence, size, has_palettes, repeats.is_some(), has_samples);
    let header = FrameHeader { tiles: image_tiles(sequence, &header), ..header };
    original.is_drawing = content == ImageContent::Drawing;
    progress.set_content(content);
    original.progress = Some(progress.clone());
    let weights = Grid::new(0..rows, 0..columns, 1.0);
    let quality = FrameQuality { base: 0, weights, color: None, noise: None, with_lines: None };
    let sources = repeats.map_or(Sources::Nowhere, Sources::SameFrame);
    Ok(encode_frame(&original, sequence, header, sources, &quality, speed, threads).0)
}

/// The share of equal samples from which on an image without any loss is not treated like a photo.
/// Photos have up to a quarter.
const MIN_EQUAL: f32 = 0.3;

/// The share of samples that are the same as those to their left in all planes.
fn share_of_equal(original: &Original, threads: &Threads) -> f32 {
    let (width, height) = (original.picture.size.width, original.picture.size.height);
    let planes = original.planes();
    let counts = threads.in_parallel((0..height).collect(), |y| {
        let mut differences = vec![0; width - 1];
        for plane in planes {
            let line = plane.row(y, 0..width);
            for (sum, (a, b)) in differences.iter_mut().zip(line.iter().zip(&line[1..])) {
                *sum |= a ^ b;
            }
        }
        differences.iter().filter(|&&difference| difference == 0).count()
    });
    counts.iter().sum::<usize>() as f32 / (width * height) as f32
}

/// The header of an image that loses nothing. Its steps are so small that all levels are exact, and
/// it has no filters. With `has_samples`, there is a second segment for blocks with transforms that
/// leave the samples as they are. Its steps are one larger than the smallest ones, because those are
/// only for the usual transform without any loss.
fn lossless_header(
    sequence: &SequenceHeader,
    size: FrameSize,
    has_few_colors: bool,
    has_repeats: bool,
    has_samples: bool,
) -> FrameHeader {
    let mut lossless = [!has_samples; MAX_SEGMENTS];
    lossless[0] = true;
    FrameHeader {
        segmentation: match has_samples {
            true => Segmentation::with_quantizers(&[-1, 0]),
            false => Segmentation::default(),
        },
        quantization: Quantization {
            base_index: has_samples.into(),
            dc_delta: [0; 3],
            ac_delta: [0; 3],
            matrix_levels: None,
        },
        lossless,
        coded_lossless: !has_samples,
        tx_mode: if has_samples { TxMode::Select } else { TxMode::Only4x4 },
        screen_content: has_few_colors || has_repeats,
        intrabc: has_repeats,
        ..key_frame_header(sequence, size, 1)
    }
}

/// The number of superblocks in an image.
pub(crate) fn count_superblocks(width: usize, height: usize) -> usize {
    [width, height].map(|length| length.div_ceil(1 << SUPERBLOCK_LOG2)).iter().product()
}

pub(crate) fn check_speed(speed: u8) -> Result<(), EncodeError> {
    if speed > FASTEST {
        return Err(EncodeError::Invalid("the speed must be from 0 to 10"));
    }
    Ok(())
}

pub(crate) fn check_grain(percent: u8) -> Result<(), EncodeError> {
    if percent > 100 {
        return Err(EncodeError::Invalid("the film grain must be from 0 to 100 percent"));
    }
    Ok(())
}

/// Some colors go only with planes of the same size and with the full range.
fn check_color(layout: ChromaLayout, color: &ColorInfo) -> Result<(), EncodeError> {
    if layout == ChromaLayout::Monochrome || color.matrix != 0 {
        return Ok(());
    }
    if layout != ChromaLayout::Yuv444 {
        return Err(EncodeError::Invalid("RGB needs planes of the same size"));
    }
    if (color.primaries, color.transfer, color.matrix) == headers::SRGB && !color.full_range {
        return Err(EncodeError::Invalid("sRGB needs the full range of values"));
    }
    Ok(())
}

/// Describes a video whose frames have the given size and format.
fn sequence_header(
    size: &FrameSize,
    bit_depth: u8,
    layout: ChromaLayout,
    color: ColorInfo,
) -> SequenceHeader {
    let profile = match layout {
        ChromaLayout::Yuv422 => 2,
        _ if bit_depth == 12 => 2,
        ChromaLayout::Yuv444 => 1,
        _ => 0,
    };
    let bits = |length: usize| (usize::BITS - (length - 1).leading_zeros()).max(1);
    SequenceHeader {
        info: StreamInfo {
            profile,
            level: level_for(size),
            high_tier: false,
            max_width: size.width as u32,
            max_height: size.height as u32,
            bit_depth,
            layout,
            color,
            still_picture: false,
            film_grain: false,
        },
        reduced_still_picture: false,
        equal_picture_interval: false,
        decoder_model: None,
        operating_points: vec![OperatingPoint { layers: 0, has_decoder_model: false }],
        width_bits: bits(size.width),
        height_bits: bits(size.height),
        frame_ids: None,
        superblock_128: false,
        filter_intra: true,
        intra_edge_filter: true,
        interintra: false,
        masked_compound: false,
        warped_motion: true,
        dual_filter: true,
        order_hint_bits: 7,
        distance_weights: false,
        ref_frame_mvs: true,
        screen_content: Choice::Off,
        integer_mv: Choice::PerFrame,
        superres: false,
        cdef: true,
        restoration: true,
        separate_uv_delta_q: layout != ChromaLayout::Monochrome,
    }
}

/// The lowest level for a frame size. It tells players how much work the video is.
fn level_for(size: &FrameSize) -> u8 {
    /// The number of each level, and the largest number of samples, width and height.
    const LEVELS: [(u8, usize, usize, usize); 7] = [
        (0, 147_456, 2048, 1152),
        (1, 278_784, 2816, 1584),
        (4, 665_856, 4352, 2448),
        (5, 1_065_024, 5504, 3096),
        (8, 2_359_296, 6144, 3456),
        (12, 8_912_896, 8192, 4352),
        (16, 35_651_584, 16384, 8704),
    ];
    /// This one has no limits.
    const HIGHEST: u8 = 31;
    let fits = |&(_, samples, width, height): &(u8, usize, usize, usize)| {
        size.width * size.height <= samples && size.width <= width && size.height <= height
    };
    LEVELS.iter().find(|level| fits(level)).map_or(HIGHEST, |level| level.0)
}

fn key_frame_header(sequence: &SequenceHeader, size: FrameSize, quantizer: u8) -> FrameHeader {
    FrameHeader {
        frame_type: FrameType::Key,
        show_frame: true,
        showable_frame: false,
        error_resilient: true,
        disable_cdf_update: false,
        disable_frame_end_update_cdf: true,
        screen_content: false,
        integer_mv: true,
        frame_id: 0,
        order_hint: 0,
        primary_ref: None,
        refresh: 0xff,
        ref_slots: [0; 7],
        size,
        intrabc: false,
        high_precision_mv: false,
        interpolation: Some(0),
        motion_mode_switchable: false,
        ref_frame_mvs: false,
        order_hints: [0; 8],
        sign_bias: [false; 8],
        tiles: TileInfo::fewest(&size, sequence.superblock_128),
        quantization: quantization(sequence, quantizer),
        segmentation: Segmentation::default(),
        deltas: BlockDeltas::default(),
        lossless: [false; MAX_SEGMENTS],
        coded_lossless: false,
        loop_filter: LoopFilter { delta_enabled: false, ..LoopFilter::default() },
        cdef: Cdef::default(),
        restoration: Default::default(),
        tx_mode: TxMode::Select,
        reference_select: false,
        skip_mode: None,
        warped_motion: false,
        reduced_tx_set: false,
        global_motion: Default::default(),
        film_grain: FilmGrain::default(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::encode::color::ColorQuality;
    use crate::frame::{AnyTaker, Reference, Taker};
    use crate::grid::Grid;
    use crate::header::{HLG, PQ};
    use crate::sample::Sample;
    use crate::tile::coefficients::Class;
    use crate::Decoder;
    use std::sync::Mutex;

    /// Numbers that look random, but are the same each time.
    pub struct Random(u64);

    impl Random {
        pub fn new(seed: u64) -> Self {
            Random(seed)
        }

        pub fn below(&mut self, limit: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) as usize % limit
        }
    }

    /// The headers for a video of this size.
    pub fn headers(
        (width, height): (usize, usize),
        layout: ChromaLayout,
    ) -> (SequenceHeader, FrameHeader) {
        let size = FrameSize::new(width, height);
        let sequence = sequence_header(&size, 8, layout, ColorInfo::default());
        let header = key_frame_header(&sequence, size, 100);
        (sequence, header)
    }

    /// The levels of a transform, up to 15, by column and row. This has some room behind them.
    pub(super) struct Levels([[u8; 40]; 40]);

    impl Default for Levels {
        fn default() -> Self {
            Levels([[0; 40]; 40])
        }
    }

    impl Levels {
        pub fn set(&mut self, (x, y): (usize, usize), level: usize) {
            self.0[x][y] = level as u8;
        }

        /// Adds up the levels around a place that select probabilities: for the part of a level
        /// above 3, and for the part up to 3.
        pub fn around(&self, (x, y): (usize, usize), class: Class) -> (usize, usize) {
            let (near, far) = match class {
                Class::Both => ([(0, 1), (1, 0), (1, 1)], [(0, 2), (2, 0)]),
                Class::Rows => ([(0, 1), (1, 0), (2, 0)], [(3, 0), (4, 0)]),
                Class::Columns => ([(0, 1), (1, 0), (0, 2)], [(0, 3), (0, 4)]),
            };
            let get = |(right, down): (usize, usize)| usize::from(self.0[x + right][y + down]);
            let all = near.iter().chain(&far).map(|&place| get(place).min(3)).sum();
            (near.map(get).iter().sum(), all)
        }
    }

    /// A square picture that is easy to follow: rectangles of different sizes that cover each
    /// other. All samples are below 200.
    pub fn rectangles(side: usize, random: &mut Random) -> Grid<u16> {
        let mut picture = Grid::new(0..side, 0..side, 100);
        for _ in 0..side * side / 270 {
            let (row, column) = (random.below(side - 40), random.below(side - 40));
            let (height, width) = (8 + random.below(32), 8 + random.below(32));
            let value = random.below(200) as u16;
            picture.fill(row..row + height, column..column + width, value);
        }
        picture
    }

    /// Makes a frame of a part of a picture. It is as wide as it is high.
    pub(super) fn part(picture: &Grid<u16>, row: usize, column: usize, side: usize) -> Original {
        let rows = (row..row + side).map(|row| picture.row(row, column..column + side));
        let samples: Vec<u16> = rows.flatten().copied().collect();
        let (layout, color) = (ChromaLayout::Monochrome, ColorInfo::default());
        let frame = Frame::new(side, side, 8, layout, color, &[&samples]).unwrap();
        Original::new(&frame, &Threads::new(1))
    }

    pub const ALL_LAYOUTS: [ChromaLayout; 4] = [
        ChromaLayout::Monochrome,
        ChromaLayout::Yuv420,
        ChromaLayout::Yuv422,
        ChromaLayout::Yuv444,
    ];

    /// A picture with smooth areas, sharp edges, lines and noise.
    fn test_frame(width: usize, height: usize, bit_depth: u8, layout: ChromaLayout) -> Frame {
        let mut random = Random::new((width * height + 1) as u64);
        let max = (1 << bit_depth) - 1;
        let planes: Vec<Vec<u16>> = (0..layout.planes())
            .map(|plane| {
                let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
                let (width, height) = FrameSize::new(width, height).plane_size(shift_x, shift_y);
                let sample = |i: usize| {
                    let (x, y) = (i % width, i / width);
                    let value = match (x / 24 + y / 40 + plane) % 5 {
                        0 => max / 3 + (x * max / 200) + (y * max / 150),
                        1 => random.below(max + 1),
                        2 => (x + y) / 3 % 2 * max,
                        3 => max / 2 + random.below(max / 16 + 1),
                        _ => max - y % 100 * max / 100,
                    };
                    value.min(max) as u16
                };
                (0..width * height).map(sample).collect()
            })
            .collect();
        let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
        Frame::new(width, height, bit_depth, layout, ColorInfo::default(), &planes).unwrap()
    }

    fn assert_same(a: &Frame, b: &Frame, name: &str) {
        assert_eq!((a.width(), a.height()), (b.width(), b.height()), "{name}");
        assert_eq!((a.bit_depth(), a.layout()), (b.bit_depth(), b.layout()), "{name}");
        for (i, (a, b)) in a.planes().zip(b.planes()).enumerate() {
            for (y, (a, b)) in a.rows().zip(b.rows()).enumerate() {
                assert!(a == b, "{name}: line {y} of plane {i} is different");
            }
        }
    }

    /// Encodes frames without another bit depth, and makes sure that the decoder gets the same ones
    /// as the encoder.
    fn check(frames: &[Frame], settings: EncoderSettings) -> Vec<Packet> {
        let first = &frames[0];
        let settings = EncoderSettings { bit_depth: Some(first.bit_depth()), ..settings };
        let name = format!(
            "{} of {}x{} {:?} with {} bits, quantizer {}, speed {}",
            frames.len(),
            first.width(),
            first.height(),
            first.layout(),
            first.bit_depth(),
            settings.quantizer,
            settings.speed
        );
        let mut encoder = Encoder::new(settings).unwrap();
        let mut packets = Vec::new();
        for frame in frames {
            packets.extend(encoder.encode(frame).unwrap());
        }
        packets.extend(encoder.finish().unwrap());
        assert_eq!(packets.len(), frames.len(), "{name}");
        let mut decoder = Decoder::new();
        for (i, packet) in packets.iter().enumerate() {
            let decoded = decoder.decode(&packet.data).unwrap();
            assert_eq!(decoded.len(), 1, "{name}, packet {i}");
            assert_same(&packet.frame, &decoded[0], &format!("{name}, packet {i}"));
        }
        packets
    }

    fn settings(quantizer: u8) -> EncoderSettings {
        EncoderSettings { quantizer, threads: 2, ..EncoderSettings::default() }
    }

    #[test]
    fn decoder_gets_the_same_frame() {
        let sizes = [
            (1, 1),
            (1, 40),
            (70, 2),
            (8, 8),
            (9, 7),
            (16, 16),
            (17, 15),
            (33, 64),
            (64, 33),
            (65, 63),
            (100, 75),
            (130, 200),
        ];
        let mut random = Random::new(1);
        for (width, height) in sizes {
            for bit_depth in [8, 10, 12] {
                for layout in ALL_LAYOUTS {
                    let frame = test_frame(width, height, bit_depth, layout);
                    for quantizer in [1, 60, 130, 255] {
                        let speed = random.below(11) as u8;
                        let settings = EncoderSettings { speed, ..settings(quantizer) };
                        check(std::slice::from_ref(&frame), settings);
                    }
                }
            }
        }
    }

    /// Makes a frame. `sample` gives the values of a plane at a position in luma samples.
    pub(super) fn draw(
        (width, height): (usize, usize),
        bit_depth: u8,
        layout: ChromaLayout,
        mut sample: impl FnMut(usize, usize, usize) -> usize,
    ) -> Frame {
        let mut planes = Vec::new();
        for plane in 0..layout.planes() {
            let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
            let size = FrameSize::new(width, height).plane_size(shift_x, shift_y);
            let places = (0..size.1).flat_map(|y| (0..size.0).map(move |x| (x, y)));
            let samples = places.map(|(x, y)| sample(plane, x << shift_x, y << shift_y) as u16);
            planes.push(samples.collect::<Vec<_>>());
        }
        let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
        Frame::new(width, height, bit_depth, layout, ColorInfo::default(), &planes).unwrap()
    }

    /// The brightness from 0 to 1 at a place in a picture with waves in many directions, which is
    /// known between the samples too.
    pub(super) fn waves(x: f64, y: f64, plane: usize) -> f64 {
        let waves = [(0.31, 0.12), (-0.17, 0.41), (0.05, -0.23), (0.43, -0.29), (0.11, 0.07)];
        let waves = waves.iter().zip(plane..);
        0.5 + waves.map(|((a, b), i)| (a * x + b * y + i as f64).sin()).sum::<f64>() / 10.0
    }

    /// Something like letters and windows with few colors on a background that changes slowly.
    fn text_frame(size: (usize, usize), bit_depth: u8, layout: ChromaLayout) -> Frame {
        let mut random = Random::new((size.0 + size.1) as u64);
        let max = (1 << bit_depth) - 1;
        let mut value = || random.below(max + 1);
        // For each kind of area, up to nine colors
        let colors: Vec<[[usize; 3]; 9]> =
            (0..6).map(|_| [(); 9].map(|_| [value(), value(), value()])).collect();
        draw(size, bit_depth, layout, |plane, x, y| {
            let kind = (x / 48 + y / 40 * 3) % 7;
            if kind == 6 {
                return ((x + y) * max / 1000 + plane * max / 5).min(max);
            }
            let stroke = (x * 7 + y / 9 * 5) % 23 / (3 + kind) + (y * 3 + x / 5) % 17 / 9;
            colors[kind][stroke.min(3 + kind)][plane]
        })
    }

    /// A page of text, where each letter comes many times. Some parts of the paper have noise.
    fn page_frame(size: (usize, usize), bit_depth: u8, layout: ChromaLayout) -> Frame {
        let mut random = Random::new((size.0 + size.1) as u64);
        let max = (1 << bit_depth) - 1;
        // Each letter has 12 lines, and there are 12 different ones.
        let letters: Vec<usize> = (0..12 * 12).map(|_| random.below(256)).collect();
        let text: Vec<usize> = (0..97).map(|_| random.below(12)).collect();
        let paper = [max * 9 / 10, max * 4 / 10, max * 6 / 10];
        let ink = [max / 10, max * 7 / 10, max * 5 / 10];
        draw(size, bit_depth, layout, |plane, x, y| {
            let letter = text[(y / 16 * 41 + x / 9) % text.len()];
            let line = if y % 16 < 12 { letters[letter * 12 + y % 16] } else { 0 };
            let color = if line >> (x % 9) & 1 == 1 { ink } else { paper };
            let is_clean = (x / 100 + y / 100) % 3 > 0;
            color[plane] + if is_clean { 0 } else { random.below(max / 60) }
        })
    }

    /// Something like a former JPEG file: lines and noise, where the coefficients of each square of
    /// 8x8 luma samples have been rounded.
    pub(super) fn jpeg_frame(size: (usize, usize), bit_depth: u8, layout: ChromaLayout) -> Frame {
        use std::array::from_fn;
        type Square = [[f32; 8]; 8];
        let mut random = Random::new((size.0 + size.1) as u64);
        let max = (1 << bit_depth) - 1;
        // The waves of the transform
        let waves: Square = from_fn(|i| {
            let size = if i == 0 { 0.125f32.sqrt() } else { 0.5 };
            from_fn(|x| size * (((2 * x + 1) * i) as f32 * std::f32::consts::PI / 16.0).cos())
        });
        let back: Square = from_fn(|x| from_fn(|i| waves[i][x]));
        // Does this for the rows, and turns them into columns.
        let transform = |square: &Square, waves: &Square| -> Square {
            from_fn(|i| from_fn(|y| (0..8).map(|x| square[y][x] * waves[i][x]).sum()))
        };
        let (columns, rows) = (size.0.div_ceil(8), size.1.div_ceil(8));
        let square = |i: usize| {
            let square: Square = from_fn(|y| {
                from_fn(|x| {
                    let (x, y) = ((i % columns * 8 + x) as f32, (i / columns * 8 + y) as f32);
                    let line = ((x + 0.4 * y) / 7.0).sin() * (y / 50.0).cos();
                    0.5 + 0.25 * line + random.below(100) as f32 / 1000.0
                })
            });
            let coefficients = transform(&transform(&square, &waves), &waves);
            let rounded = coefficients.map(|row| row.map(|value| (value * 10.0).round() / 10.0));
            transform(&transform(&rounded, &back), &back)
        };
        let squares: Vec<Square> = (0..rows * columns).map(square).collect();
        draw(size, bit_depth, layout, |plane, x, y| match plane {
            0 => (squares[y / 8 * columns + x / 8][y % 8][x % 8] * max as f32).round() as usize,
            _ => max / 4 + (x + plane * y) * max / 2000,
        })
    }

    /// What helps to make images small, apart from the usual ways to encode them.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Tools {
        Usual,
        Palettes,
        Copies,
        JpegSquares,
    }

    /// Encodes a frame as an image. Makes sure that the decoder gets the same samples as the
    /// encoder, and returns the size.
    fn check_image(frame: &Frame, quantizer: u8, speed: u8, tools: Tools) -> usize {
        let (width, height, layout) = (frame.width(), frame.height(), frame.layout());
        let bit_depth = frame.bit_depth();
        let name = format!(
            "{width}x{height} {layout:?}, {bit_depth} bits, {quantizer}, {speed}, {tools:?}"
        );
        let size = FrameSize::new(width, height);
        let sequence = sequence_header(&size, bit_depth, layout, frame.color());
        let sequence = SequenceHeader { screen_content: Choice::PerFrame, ..sequence };
        let threads = &Threads::new(2);
        let mut original = Original::new(frame, threads);
        original.jpeg_share = (tools == Tools::JpegSquares).then_some(0.5);
        let weights = visibility::weights(&original, visibility::TEXT, threads);
        let quality = FrameQuality::new(step_size(quantizer, bit_depth), weights, bit_depth);
        let header = FrameHeader {
            screen_content: matches!(tools, Tools::Palettes | Tools::Copies),
            intrabc: tools == Tools::Copies,
            ..key_frame_header(&sequence, size, quality.base)
        };
        let sources = match tools {
            Tools::Copies => {
                Sources::SameFrame(Repeats::find(&original, 64, threads).expect(&name))
            }
            _ => Sources::Nowhere,
        };
        let mut data = Vec::new();
        write_obu(ObuKind::SequenceHeader, &headers::write_sequence(&sequence), &mut data);
        let (encoded, expected) =
            encode_frame(&original, &sequence, header, sources, &quality, speed, threads);
        data.extend(encoded);
        let decoded = Decoder::new().decode(&data).unwrap();
        let expected = Frame { picture: expected.picture };
        assert_same(&expected, &decoded[0], &name);
        if tools == Tools::Copies {
            // Blocks copy from the samples that something else takes.
            for threads in [1, 3] {
                check_taker(&data, &expected, threads, &name);
            }
        }
        data.len()
    }

    #[test]
    fn decoder_gets_the_same_text() {
        let mut random = Random::new(1);
        for size in [(16, 16), (9, 30), (68, 90), (250, 170)] {
            for bit_depth in [8, 10, 12] {
                for layout in ALL_LAYOUTS {
                    let frame = text_frame(size, bit_depth, layout);
                    for quantizer in [1, 90, 200] {
                        check_image(&frame, quantizer, random.below(11) as u8, Tools::Palettes);
                    }
                }
            }
        }
    }

    /// The camera zooms and turns, and something in front of it stays in its place.
    #[test]
    fn decoder_gets_the_same_camera_motion() {
        let mut random = Random::new(1);
        for (size, layout) in
            [(130, 100), (97, 210), (64, 66), (200, 200)].into_iter().zip(ALL_LAYOUTS)
        {
            for bit_depth in [8, 10, 12] {
                let max = (1 << bit_depth) - 1;
                let frames: Vec<Frame> = (0..6)
                    .map(|i| {
                        let zoom = 1.01f64.powi(i);
                        let (sin, cos) = (f64::from(i) * 0.008).sin_cos();
                        draw(size, bit_depth, layout, |plane, x, y| {
                            if x.abs_diff(70) < 16 && y.abs_diff(40) < 9 {
                                return max / 2 + (x * 7 + y * 5) % 11 * max / 40;
                            }
                            let (x, y) = (x as f64 * zoom, y as f64 * zoom);
                            let value = waves(x * cos - y * sin, x * sin + y * cos, plane);
                            (value * max as f64) as usize
                        })
                    })
                    .collect();
                for quantizer in [20, 100] {
                    let speed = random.below(11) as u8;
                    check(&frames, EncoderSettings { speed, ..settings(quantizer) });
                }
            }
        }
    }

    #[test]
    fn palettes_make_text_small() {
        for layout in ALL_LAYOUTS {
            let frame = text_frame((250, 170), 8, layout);
            for speed in [0, 7, FASTEST] {
                let [with, without] = [Tools::Palettes, Tools::Usual]
                    .map(|tools| check_image(&frame, 60, speed, tools));
                assert!(with * 2 < without, "{layout:?}, {speed}: {with} of {without}");
            }
        }
    }

    /// Copies come from the same row of superblocks only if the image is wide enough, and from far
    /// above if it is narrow.
    #[test]
    fn decoder_gets_the_same_copies() {
        let mut random = Random::new(1);
        let mut quantizers = [1, 90, 200, 40, 140].into_iter().cycle();
        for size in [(705, 60), (60, 700), (130, 301), (250, 210)] {
            for bit_depth in [8, 10, 12] {
                for layout in ALL_LAYOUTS {
                    let frame = page_frame(size, bit_depth, layout);
                    let (quantizer, speed) = (quantizers.next().unwrap(), random.below(11) as u8);
                    check_image(&frame, quantizer, speed, Tools::Copies);
                }
            }
        }
    }

    #[test]
    fn copies_make_pages_small() {
        for layout in ALL_LAYOUTS {
            let frame = page_frame((400, 300), 8, layout);
            for speed in [0, 7, FASTEST] {
                let [with, without] = [Tools::Copies, Tools::Palettes]
                    .map(|tools| check_image(&frame, 60, speed, tools));
                assert!(with * 4 < without * 3, "{layout:?}, {speed}: {with} of {without}");
            }
        }
    }

    /// Blocks at the edges can have transforms that are not in the frame.
    #[test]
    fn decoder_gets_the_same_squares() {
        let mut random = Random::new(1);
        for size in [(8, 8), (9, 30), (68, 90), (130, 75), (200, 130)] {
            for bit_depth in [8, 10, 12] {
                for layout in ALL_LAYOUTS {
                    let frame = jpeg_frame(size, bit_depth, layout);
                    for quantizer in [1, 60, 130] {
                        let speed = random.below(11) as u8;
                        check_image(&frame, quantizer, speed, Tools::JpegSquares);
                    }
                }
            }
        }
    }

    #[test]
    fn squares_make_former_jpeg_files_small() {
        for layout in ALL_LAYOUTS {
            let frame = jpeg_frame((250, 170), 8, layout);
            for speed in [0, 7, FASTEST] {
                let [with, without] = [Tools::JpegSquares, Tools::Usual]
                    .map(|tools| check_image(&frame, 30, speed, tools));
                assert!(with * 10 < without * 9, "{layout:?}, {speed}: {with} of {without}");
            }
        }
    }

    /// If the edges of the image have been cut off, the squares are in the wrong places.
    #[test]
    fn finds_squares_only_in_the_right_places() {
        let threads = &Threads::new(2);
        let frame = jpeg_frame((264, 264), 8, ChromaLayout::Monochrome);
        let original = Original::new(&frame, threads);
        let [aligned, shifted] = [0, 4].map(|start| {
            let part = part(&original.planes()[0], start, start, 256);
            let settings = ImageSettings { step: Some(step_size(30, 8)), speed: 7, film_grain: 0 };
            encode_image(part.picture, &settings, threads, &ImageProgress::default())
                .unwrap()
                .1
                .len()
        });
        assert!(aligned * 10 < shifted * 9, "{aligned} of {shifted}");
    }

    /// A page that moves up by some lines in each frame.
    fn page_video(size: (usize, usize), bit_depth: u8, layout: ChromaLayout) -> Vec<Frame> {
        const COUNT: usize = 7;
        let page = page_frame((size.0, size.1 + 6 * COUNT), bit_depth, layout);
        let planes: Vec<_> = page.planes().collect();
        let part = |i: usize| {
            draw(size, bit_depth, layout, |plane, x, y| {
                let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
                usize::from(planes[plane].row((y + 6 * i) >> shift_y)[x >> shift_x])
            })
        };
        (0..COUNT).map(part).collect()
    }

    #[test]
    fn decoder_gets_the_same_screens() {
        let mut quantizers = [1, 90, 200, 40, 140].into_iter().cycle();
        for bit_depth in [8, 10, 12] {
            for (i, layout) in ALL_LAYOUTS.into_iter().enumerate() {
                let frames = page_video((210, 130), bit_depth, layout);
                let settings = EncoderSettings {
                    speed: [0, 2, 7, FASTEST][i],
                    bit_depth: Some(bit_depth),
                    screen_content: Some(true),
                    ..settings(quantizers.next().unwrap())
                };
                check(&frames, settings);
            }
        }
    }

    /// All frames get grain, also those that are hidden at first.
    #[test]
    fn decoder_gets_the_same_grain() {
        let mut random = Random::new(1);
        for bit_depth in [8, 10, 12] {
            for layout in ALL_LAYOUTS {
                let unit = 1 << (bit_depth - 8);
                let frames: Vec<Frame> = (0..10)
                    .map(|i| {
                        draw((210, 131), bit_depth, layout, |_, x, y| {
                            (60 + (x + y + i) / 4 + random.below(9)) * unit
                        })
                    })
                    .collect();
                let encode = |film_grain: u8| {
                    let settings = EncoderSettings { speed: 6, film_grain, ..settings(150) };
                    check(&frames, settings)
                };
                let (with, without) = (encode(100), encode(0));
                for (with, without) in with.iter().zip(&without) {
                    let planes = with.frame.planes().zip(without.frame.planes());
                    for (a, b) in planes {
                        assert!(!a.rows().eq(b.rows()), "{layout:?}, {bit_depth} bits");
                    }
                }
                let size = |packets: &[Packet]| packets.iter().map(|p| p.data.len()).sum::<usize>();
                assert!(size(&with) < size(&without) + 200);
            }
        }
    }

    /// Images have a short header, and only one frame to measure the noise in.
    #[test]
    fn images_get_grain() {
        let mut random = Random::new(1);
        let threads = &Threads::new(2);
        for bit_depth in [8, 10, 12] {
            for layout in ALL_LAYOUTS {
                let unit = 1 << (bit_depth - 8);
                let frame = draw((210, 131), bit_depth, layout, |_, x, y| {
                    (60 + (x + y) / 4 + random.below(9)) * unit
                });
                let encode = |film_grain: u8, step: Option<f32>| {
                    let picture = Original::new(&frame, threads).picture;
                    let settings = ImageSettings { step, speed: 7, film_grain };
                    let progress = &ImageProgress::default();
                    let (info, data) = encode_image(picture, &settings, threads, progress).unwrap();
                    let mut decoder = Decoder::new();
                    let decode = |decoder: &mut Decoder| {
                        decoder.decode(&data).unwrap().pop().expect("an image has a frame")
                    };
                    let with = decode(&mut decoder);
                    decoder.set_film_grain(false);
                    (info.film_grain, data.len(), with, decode(&mut decoder))
                };
                let step = Some(step_size(150, bit_depth));
                let (with, without) = (encode(100, step), encode(0, step));
                assert!(with.0 && !without.0);
                assert!(with.1 < without.1 + 200, "{} bytes instead of {}", with.1, without.1);
                // The image below the grain is the same.
                let same = |a: &Frame, b: &Frame| {
                    a.planes()
                        .zip(b.planes())
                        .map(|(a, b)| a.rows().eq(b.rows()))
                        .collect::<Vec<_>>()
                };
                assert!(same(&with.3, &without.2).iter().all(|&same| same));
                assert!(same(&with.2, &without.2).iter().all(|&same| !same), "{layout:?}");
                if layout == ChromaLayout::Yuv444 {
                    assert!(!encode(100, None).0, "an image without any loss keeps its own noise");
                }
            }
        }
    }

    /// The encoder finds out by itself which videos are screen recordings.
    #[test]
    fn screens_are_found() {
        let size = |frames: &[Frame], screen_content: Option<bool>| {
            let settings = EncoderSettings { screen_content, ..settings(60) };
            check(frames, settings).iter().map(|packet| packet.data.len()).sum::<usize>()
        };
        for layout in ALL_LAYOUTS {
            let page = page_video((400, 300), 8, layout);
            let [usual, with, without] = [None, Some(true), Some(false)].map(|c| size(&page, c));
            assert_eq!(usual, with, "{layout:?}");
            assert!(with * 4 < without * 3, "{layout:?}: {with} of {without}");
            let mut random = Random::new(1);
            let video = [0, 3, 6].map(|i| {
                draw((200, 150), 8, layout, |_, x, y| (x + y + i) / 2 + 20 + random.below(4))
            });
            let [usual, without] = [None, Some(false)].map(|c| size(&video, c));
            // Each frame has a flag for these tools.
            assert!(usual.abs_diff(without) <= 3, "{layout:?}: {usual} instead of {without}");
        }
    }

    /// Encodes a frame without others, and makes sure that the decoder gets the same one. `change` can
    /// change the header. Returns the final one.
    fn check_quality(
        frame: &Frame,
        quality: &FrameQuality,
        change: impl FnOnce(&mut FrameHeader),
        name: &str,
    ) -> Arc<FrameHeader> {
        let (data, expected) = encode_alone(frame, quality, change);
        let decoded = Decoder::new().decode(&data).unwrap();
        assert_same(&Frame { picture: expected.picture }, &decoded[0], name);
        expected.header
    }

    /// Encodes a frame without others. Gives its data, and what the decoder should get.
    fn encode_alone(
        frame: &Frame,
        quality: &FrameQuality,
        change: impl FnOnce(&mut FrameHeader),
    ) -> (Vec<u8>, Reference) {
        let size = FrameSize::new(frame.width(), frame.height());
        let sequence = sequence_header(&size, frame.bit_depth(), frame.layout(), frame.color());
        let mut header = key_frame_header(&sequence, size, quality.base);
        change(&mut header);
        let mut data = Vec::new();
        write_obu(ObuKind::SequenceHeader, &headers::write_sequence(&sequence), &mut data);
        let (sources, threads) = (Sources::Nowhere, &Threads::new(2));
        let original = Original::new(frame, threads);
        let (encoded, expected) =
            encode_frame(&original, &sequence, header, sources, quality, DEFAULT_SPEED, threads);
        data.extend(encoded);
        (data, expected)
    }

    /// Takes the finished bands of a picture.
    #[derive(Default)]
    struct Collector(Mutex<Vec<(usize, Vec<Grid<u16>>)>>);

    impl<T: Sample> Taker<T> for Collector {
        fn take(&self, band: usize, planes: &[Grid<T, &[T]>]) {
            let planes = planes.iter().map(|plane| {
                let samples = plane.data().iter().map(|sample| sample.to_u16()).collect();
                Grid::from_data(plane.rows(), plane.columns(), samples)
            });
            self.0.lock().unwrap().push((band, planes.collect()));
        }
    }

    /// Lets something else take the samples of an image, and compares them with those of a frame.
    fn check_taker(data: &[u8], expected: &Frame, threads: usize, name: &str) {
        let collector = Arc::new(Collector::default());
        let taker = collector.clone();
        let mut decoder = Decoder::new();
        decoder.set_threads(threads);
        decoder.set_taker(Some(Box::new(move |picture| match picture.bit_depth {
            8 => Some(AnyTaker::Bytes(taker.clone())),
            _ => Some(AnyTaker::Shorts(taker.clone())),
        })));
        let decoded = decoder.decode(data).unwrap().remove(0);
        let count = decoded.picture.band_count();
        let all = || collector.0.lock().unwrap();
        decoded.picture.wait_until(|| all().len() == count);
        let mut found = vec![0; expected.planes().len()];
        for (_, planes) in &*all() {
            for ((plane, samples), found) in expected.planes().zip(planes).zip(&mut found) {
                for y in samples.rows().start..samples.rows().end.min(plane.height()) {
                    let row: Vec<u16> = plane.rows().nth(y).unwrap().to_vec();
                    assert!(samples.row(y, 0..row.len()) == row, "{name}: taken line {y}");
                    *found += 1;
                }
            }
        }
        assert!(expected.planes().map(|plane| plane.height()).eq(found), "{name}");
    }

    #[test]
    fn large_images_have_more_tiles() {
        let count = |(width, height), has_repeats| {
            let size = FrameSize::new(width, height);
            let sequence = sequence_header(&size, 8, ChromaLayout::Yuv420, ColorInfo::default());
            let header = key_frame_header(&sequence, size, 50);
            let header = FrameHeader { intrabc: has_repeats, ..header };
            let tiles = image_tiles(&sequence, &header);
            (tiles.columns(), tiles.rows())
        };
        assert_eq!(count((1700, 1700), false), (1, 1));
        assert_eq!(count((2000, 3000), false), (2, 2));
        assert_eq!(count((6000, 4000), false), (4, 4));
        assert_eq!(count((8688, 5792), false), (8, 4));
        assert_eq!(count((800, 12000), false), (1, 4));
        // Without a good reason, there are only as many as necessary.
        assert_eq!(count((6000, 4000), true), (2, 2));
    }

    /// The threads switch between the tiles. That changes neither the frame nor the error, even if
    /// several tiles are damaged.
    #[test]
    fn threads_read_damaged_tiles_in_the_same_way() {
        let (mut random, mut errors) = (Random::new(1), 0);
        for i in 0..8 {
            let frame = test_frame(520, 260, 8, ALL_LAYOUTS[i % 4]);
            let weights = Grid::new(0..33, 0..65, 2.0);
            let quality =
                FrameQuality { base: 40, weights, color: None, noise: None, with_lines: None };
            let (data, _) = encode_alone(&frame, &quality, |header| {
                let (columns_log2, rows_log2) = [(2, 2), (3, 2), (0, 2), (2, 0)][i / 2];
                header.tiles = TileInfo::equal(&header.size, false, columns_log2, rows_log2);
            });
            for count in 0..12 {
                let mut data = data.clone();
                for _ in 0..count {
                    let place = 60 + random.below(data.len() - 60);
                    data[place] ^= 1 << random.below(8);
                }
                let decode = |threads| {
                    let mut decoder = Decoder::new();
                    decoder.set_threads(threads);
                    let frames = decoder.decode(&data)?;
                    let rows = frames[0].planes().flat_map(|plane| plane.rows());
                    Ok::<Vec<u16>, crate::DecodeError>(rows.flatten().copied().collect())
                };
                let expected = decode(1);
                errors += usize::from(expected.is_err());
                for threads in [2, 3, 5, 16] {
                    assert!(decode(threads) == expected, "{i}, {count} changes, {threads} threads");
                }
            }
        }
        assert!(errors > 20, "{errors}");
    }

    /// The first row of a tile may be drawn before the last one of the tile above is read. It gets the
    /// same samples, and so does something that takes them instead of the frame.
    #[test]
    fn decoder_gets_the_same_rows_of_tiles() {
        for i in 0..16 {
            let (bit_depth, layout) = ([8, 10][i % 2], ALL_LAYOUTS[i / 2 % 4]);
            let (columns_log2, rows_log2) = [(0, 1), (1, 2), (2, 3), (0, 3), (1, 3)][i % 5];
            let frame = test_frame(300, 500 + i, bit_depth, layout);
            let weights = Grid::new(0..frame.height().div_ceil(8), 0..38, 2.0);
            let base = [60, 160, 255][i % 3];
            let quality =
                FrameQuality { base, weights, color: None, noise: None, with_lines: None };
            let (data, expected) = encode_alone(&frame, &quality, |header| {
                header.tiles = TileInfo::equal(&header.size, false, columns_log2, rows_log2);
            });
            let tiles = &expected.header.tiles;
            let (columns, rows) = (tiles.columns(), tiles.rows());
            assert!(rows > 1);
            let expected = Frame { picture: expected.picture };
            for threads in [1, 2, 3, 8] {
                let name = format!("{layout:?}, {columns}x{rows} tiles, {threads} threads");
                let mut decoder = Decoder::new();
                decoder.set_threads(threads);
                assert_same(&expected, &decoder.decode(&data).unwrap()[0], &name);

                check_taker(&data, &expected, threads, &name);
            }
        }
    }

    /// Blocks can have any segments, and all sizes of transforms have quantizer matrices.
    #[test]
    fn decoder_gets_the_same_quality() {
        let mut random = Random::new(1);
        for level in 0..=15 {
            let layout = ALL_LAYOUTS[usize::from(level) % 4];
            let frame = test_frame(300, 180, 10, layout);
            let mut weights = || {
                let mut weights = Grid::new(0..23, 0..38, 0.0);
                for weight in weights.data_mut() {
                    *weight = (random.below(200) as f32 / 20.0 - 5.0).exp();
                }
                weights
            };
            let (luma, color) = (weights(), [weights(), weights()]);
            let color =
                (level % 3 > 0).then_some(ColorQuality { weights: color, steps: [0.1, 3.0] });
            let quality =
                FrameQuality { base: 101, weights: luma, color, noise: None, with_lines: None };
            let change = |header: &mut FrameHeader| {
                let changes = [-100, -77, -30, -2, 0, 40, 41, 255];
                let changes = &changes[usize::from(level) % 3..];
                header.segmentation = Segmentation::with_quantizers(changes);
                header.quantization.matrix_levels = Some([level, 15 - level, 15 - level]);
            };
            let name = format!("{layout:?} with matrices of level {level}");
            check_quality(&frame, &quality, change, &name);
        }
    }

    /// Some superblocks have slow waves, where blocks have to be smoothed, and others have fine lines.
    /// The levels are different there. Wide frames have several tiles.
    #[test]
    fn decoder_gets_the_same_filters() {
        let mut random = Random::new(1);
        let mut changed = 0;
        for (i, width) in [100usize, 300, 4200, 4200].into_iter().enumerate() {
            for base in [80, 140, 255] {
                let layout = ALL_LAYOUTS[i % 4];
                let columns = width.div_ceil(64);
                let mut with_lines = Grid::new(0..3, 0..columns, false);
                with_lines.data_mut().iter_mut().for_each(|area| *area = random.below(2) == 0);
                let contrast = usize::from(base) * 3 / 20;
                let frame = draw((width, 150), 8, layout, |_, x, y| {
                    if with_lines[(y / 64, x / 64)] {
                        return 90 + contrast * usize::from((3 * x + y) / 4 % 8 == 0);
                    }
                    let (x, y) = (x as f64 / 30.0, y as f64 / 30.0);
                    (100.0 + 60.0 * x.sin() * y.cos()) as usize
                });
                let weights = Grid::new(0..19, 0..width.div_ceil(8), 3.0);
                let with_lines = Some(with_lines);
                let quality = FrameQuality { base, weights, color: None, noise: None, with_lines };
                let name = format!("{layout:?} with {width} columns and quantizer {base}");
                let header = check_quality(&frame, &quality, |_| {}, &name);
                changed += usize::from(header.deltas.loop_filter);
            }
        }
        assert!(changed > 5, "only {changed} of 12 frames have changes");
    }

    /// A picture that moves by some samples in each frame, with something else in front of it.
    fn test_video(
        (width, height): (usize, usize),
        bit_depth: u8,
        layout: ChromaLayout,
        count: usize,
    ) -> Vec<Frame> {
        let background = test_frame(width + 5 * count, height + 3 * count, bit_depth, layout);
        let frame = |i: usize| {
            let planes: Vec<Vec<u16>> = background
                .planes()
                .enumerate()
                .map(|(plane, samples)| {
                    let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
                    let size = FrameSize::new(width, height).plane_size(shift_x, shift_y);
                    let (x, y) = ((5 * i) >> shift_x, (3 * i) >> shift_y);
                    let mut output = Vec::new();
                    for (row, line) in samples.rows().skip(y).take(size.1).enumerate() {
                        output.extend_from_slice(&line[x..x + size.0]);
                        if (row << shift_y) % 64 >= 40 {
                            let start = output.len() - size.0;
                            let place = ((i * i) >> shift_x).min(size.0);
                            let end = (place + (16 >> shift_x)).min(size.0);
                            output[start + place..start + end].fill(100 + 7 * i as u16);
                        }
                    }
                    output
                })
                .collect();
            let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
            Frame::new(width, height, bit_depth, layout, ColorInfo::default(), &planes).unwrap()
        };
        (0..count).map(frame).collect()
    }

    /// Blocks that stay the same are the average of the closest frames, without any details.
    #[test]
    fn still_videos_are_small() {
        let frame = test_frame(512, 320, 8, ChromaLayout::Yuv420);
        let frames: Vec<Frame> = (0..17).map(|_| frame.clone()).collect();
        let packets = check(&frames, settings(100));
        let sizes: Vec<usize> = packets.iter().map(|packet| packet.data.len()).collect();
        // The second packet is for the last frame. It can improve what the first one left over.
        assert!(sizes[1] < sizes[0] / 50, "{sizes:?}");
        assert!(sizes[2..].iter().sum::<usize>() < 330, "{sizes:?}");
    }

    /// Something that moves only with every third frame, like many drawings. The others repeat the
    /// one before, with a bit of noise.
    #[test]
    fn repeated_frames_are_only_shown_again() {
        let mut random = Random::new(1);
        for (bit_depth, layout) in [8, 10, 12, 10].into_iter().zip(ALL_LAYOUTS) {
            let pictures = test_video((130, 70), bit_depth, layout, 12);
            let noise = 1 << (bit_depth - 8);
            let mut frame = |i: usize| {
                let planes = pictures[i / 3].planes().map(|plane| {
                    let samples = plane.rows().flatten().map(|sample| {
                        (sample + random.below(noise + 1) as u16).min((1 << bit_depth) - 1)
                    });
                    samples.collect::<Vec<u16>>()
                });
                let planes: Vec<Vec<u16>> = planes.collect();
                let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
                let color = ColorInfo::default();
                Frame::new(130, 70, bit_depth, layout, color, &planes).unwrap()
            };
            let frames: Vec<Frame> = (0..36).map(&mut frame).collect();
            let count = |film_grain: u8| {
                let settings = EncoderSettings { speed: 8, film_grain, ..settings(90) };
                let packets = check(&frames, settings);
                packets.iter().map(|packet| packet.contents.len()).sum::<usize>()
            };
            let count = [0, 50].map(count);
            assert!((12..20).contains(&count[0]), "{layout:?}: {count:?}");
            // The grain would stand still.
            assert_eq!(count[1], frames.len(), "{layout:?}");
        }
    }

    /// A long fade between two pictures that stay as they are. It can be faster at the start.
    #[test]
    fn long_fades_are_one_group() {
        let mut random = Random::new(1);
        let pictures = [0; 2].map(|_| rectangles(128, &mut random));
        let frame = |i: usize, power: f32| {
            let share = (i.saturating_sub(3) as f32 / 30.0).min(1.0).powf(power);
            let samples = pictures[0].data().iter().zip(pictures[1].data());
            let mixed = samples
                .map(|(&a, &b)| (f32::from(a) * (1.0 - share) + f32::from(b) * share + 0.5) as u16);
            let (luma, color) = (mixed.collect::<Vec<u16>>(), [128; 64 * 64]);
            let (layout, colors) = (ChromaLayout::Yuv420, ColorInfo::default());
            Frame::new(128, 128, 8, layout, colors, &[&luma, &color, &color]).unwrap()
        };
        for (threads, power) in [(1, 1.0), (3, 1.0), (3, 0.8)] {
            let frames: Vec<Frame> = (0..60).map(|i| frame(i, power)).collect();
            let packets = check(&frames, EncoderSettings { speed: 8, threads, ..settings(100) });
            // The last frame of a group is in the packet of the first one.
            let has_last = |packet: &Packet| {
                packet.contents.iter().any(|frame| frame.layer == group::BASE_LEVEL)
            };
            let starts: Vec<usize> =
                (0..packets.len()).filter(|&i| has_last(&packets[i])).collect();
            assert_eq!(starts, [1, 4, 34, 50]);
        }
    }

    #[test]
    fn slow_speeds_save_data() {
        let frames = test_video((192, 128), 8, ChromaLayout::Yuv420, 9);
        let sizes = [0, FASTEST].map(|speed| {
            let packets = check(&frames, EncoderSettings { speed, ..settings(100) });
            packets.iter().map(|packet| packet.data.len()).sum::<usize>()
        });
        assert!(sizes[0] < sizes[1], "{sizes:?} for a video");
        let frame = test_frame(300, 200, 8, ChromaLayout::Yuv444);
        let threads = &Threads::new(2);
        let sizes = [0, FASTEST].map(|speed| {
            let picture = Original::new(&frame, threads).picture;
            let settings = ImageSettings { step: Some(step_size(100, 8)), speed, film_grain: 0 };
            encode_image(picture, &settings, threads, &ImageProgress::default()).unwrap().1.len()
        });
        assert!(sizes[0] < sizes[1], "{sizes:?} for an image");
    }

    #[test]
    fn decoder_gets_the_same_video() {
        let mut random = Random::new(1);
        for (size, count) in [((1, 1), 3), ((9, 70), 5), ((64, 64), 2), ((130, 70), 20)] {
            let quantizers = [[1, 130], [60, 255], [40, 200], [20, 90]];
            let formats = [8, 10, 12, 8].into_iter().zip(ALL_LAYOUTS).zip(quantizers);
            for ((bit_depth, layout), quantizers) in formats {
                let frames = test_video(size, bit_depth, layout, count);
                for quantizer in quantizers {
                    let speed = random.below(11) as u8;
                    let settings =
                        EncoderSettings { key_distance: 18, speed, ..settings(quantizer) };
                    check(&frames, settings);
                }
            }
        }
    }

    /// Two areas that move in different ways, and get darker or brighter in some places. Most of this
    /// fits into large blocks, with and without coefficients.
    #[test]
    fn decoder_gets_the_same_large_blocks() {
        let formats = [8, 10, 12, 10].into_iter().zip(ALL_LAYOUTS);
        for ((bit_depth, layout), speed) in formats.zip([1, 4, 6, 8]) {
            let max = ((1 << bit_depth) - 1) as f64;
            let frame = |i: usize| {
                draw((400, 300), bit_depth, layout, |plane, x, y| {
                    let (x, y) = if x < 192 { (x + 3 * i, y + i) } else { (x, y) };
                    let (x, y, i) = (x as f64, y as f64, i as f64);
                    let light = 1.0 + (i / 9.0 + x / 150.0).sin() * (y / 90.0).cos() / 8.0;
                    (max * (0.1 + 0.6 * light * waves(x / 3.0, y / 3.0, plane))) as usize
                })
            };
            let frames: Vec<Frame> = (0..17).map(frame).collect();
            for quantizer in [70, 140, 210] {
                check(&frames, EncoderSettings { speed, ..settings(quantizer) });
            }
        }
    }

    /// The same samples, which stand for other colors.
    fn with_color(frame: &Frame, color: ColorInfo) -> Frame {
        let samples = frame.planes().map(|plane| plane.rows().flatten().copied().collect());
        let planes: Vec<Vec<u16>> = samples.collect();
        let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
        let (width, height) = (frame.width(), frame.height());
        Frame::new(width, height, frame.bit_depth(), frame.layout(), color, &planes).unwrap()
    }

    /// The steps for color and their weights are different in each frame of an HDR video.
    #[test]
    fn decoder_gets_the_same_hdr_video() {
        let mut random = Random::new(1);
        for (size, count) in [((9, 70), 2), ((130, 70), 18)] {
            for (bit_depth, layout) in [10, 10, 12].into_iter().zip(&ALL_LAYOUTS[1..]) {
                let transfer = if random.below(2) == 0 { PQ } else { HLG };
                let color =
                    ColorInfo { transfer, full_range: random.below(2) == 0, ..ColorInfo::HDR };
                let frames = test_video(size, bit_depth, *layout, count);
                let frames: Vec<_> = frames.iter().map(|frame| with_color(frame, color)).collect();
                let speed = random.below(11) as u8;
                check(&frames, EncoderSettings { speed, ..settings(80) });
            }
        }
    }
}
