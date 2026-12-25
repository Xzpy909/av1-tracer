//! Encodes frames: takes them one after the other, and gives packets.

mod bits;
mod clean;
mod coefficients;
mod copies;
mod costs;
mod edges;
mod estimate;
mod filters;
mod frame;
mod group;
mod headers;
mod importance;
mod matrix;
mod motion;
mod palette;
mod plan;
mod pyramid;
mod quality;
mod quantizer;
mod repeats;
mod restoration;
mod scenes;
mod search;
mod symbol;
mod transform;
mod visibility;
mod writer;

use crate::decoder::default_threads;
use crate::error::EncodeError;
use crate::frame::{check_bit_depth, Frame};
use crate::header::{
    skip_mode_references, BlockDeltas, Cdef, Choice, ChromaLayout, ColorInfo, FilmGrain,
    FrameHeader, FrameSize, FrameType, LoopFilter, OperatingPoint, Segmentation, SequenceHeader,
    StreamInfo, TileInfo, TxMode, MAX_SEGMENTS,
};
use crate::obu::ObuKind;
use crate::threads::{Job, Threads};
use bits::write_obu;
use frame::{encode_frame, Original, Sources};
use group::{PlannedFrame, References, Slots, Step, BASE_LEVEL, GROUP_SIZE};
use importance::{find_importance, Importance};
use palette::has_few_colors;
use quality::{matrix_levels, quantization, segmentation, step_size, FrameQuality, WEIGHT_SIZE};
use repeats::Repeats;
use scenes::is_new_scene;
use std::collections::VecDeque;
use std::sync::Arc;

/// Settings for an [`Encoder`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderSettings {
    /// How much detail may be lost, from 1 to 255. The smaller the number, the better the frames
    /// look, and the more data they need. The default is 100.
    pub quantizer: u8,
    /// How many bits each sample has in the video: 8, 10 or 12. By default there are as many as in
    /// the frames, but at least 10. This makes videos about 5 % smaller at the same quality than
    /// with 8, because less is lost by rounding.
    pub bit_depth: Option<u8>,
    /// The largest number of frames from one key frame to the next. Players can only start at key
    /// frames, but they need much more data than others. The default is 240.
    pub key_distance: usize,
    /// Largest number of threads to use, by default one per CPU core. The result does not depend
    /// on it.
    pub threads: usize,
}

impl Default for EncoderSettings {
    fn default() -> Self {
        EncoderSettings {
            quantizer: 100,
            bit_depth: None,
            key_distance: 240,
            threads: default_threads(),
        }
    }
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
/// let (luma, color) = ([128; 64 * 48], [128; 32 * 24]);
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
    /// Frames that wait until enough of those after them are known.
    waiting: VecDeque<Original>,
    /// The last frames before those that wait.
    earlier: Vec<Original>,
    /// The number of the first frame that waits.
    next_number: usize,
    /// The number of the next key frame.
    next_key: usize,
    /// The frames that others can refer to.
    slots: Slots,
    /// How much the parts of the next frames matter for others.
    importance: Vec<Importance>,
    /// Whether all frames are there.
    is_complete: bool,
}

/// A frame of a group that should be encoded.
struct InterFrame {
    /// The place in the group.
    index: usize,
    level: usize,
    is_shown: bool,
    /// Where the seven reference frames are, and the same frames by their names.
    ref_slots: [u8; 7],
    references: References<PlannedFrame>,
    /// The slots that this frame goes to, with one bit for each.
    refresh: u8,
    /// The same frame for those that refer to it.
    planned: Arc<PlannedFrame>,
}

/// What a step for a group adds to the video.
enum Part<'scope> {
    /// A new frame, and whether it is shown right away.
    Encoded(Job<'scope, (Vec<u8>, Frame)>, bool),
    /// A frame from before, and its slot.
    ShownAgain(Arc<PlannedFrame>, usize),
}

impl Encoder {
    /// Prepares to encode a video.
    pub fn new(settings: EncoderSettings) -> Result<Self, EncodeError> {
        if settings.quantizer == 0 {
            return Err(EncodeError::Unsupported("encoding without any loss"));
        }
        settings.bit_depth.map_or(Ok(()), check_bit_depth)?;
        Ok(Encoder {
            settings,
            sequence: None,
            waiting: VecDeque::new(),
            earlier: Vec::new(),
            next_number: 0,
            next_key: 0,
            slots: Slots::default(),
            importance: Vec::new(),
            is_complete: false,
        })
    }

    /// Encodes the next frame. All frames need the same size and format.
    ///
    /// The packets are for this frame or for earlier ones, and there can be none at all.
    pub fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, EncodeError> {
        let size = FrameSize::new(frame.width(), frame.height());
        check_color(frame.layout(), &frame.color())?;
        let bit_depth = self.settings.bit_depth.unwrap_or(frame.bit_depth().max(10));
        let frame = &frame.with_bit_depth(bit_depth)?;
        let sequence = sequence_header(&size, bit_depth, frame.layout(), frame.color());
        if self.sequence.as_ref().is_some_and(|first| *first != sequence) {
            return Err(EncodeError::Invalid("a frame has another size or format than the first"));
        }
        self.sequence = Some(sequence);
        let mut original = Original::new(frame);
        if let Some(last) = self.waiting.back().or(self.earlier.last()) {
            original.starts_scene = is_new_scene(&last.luma, &original.luma);
        }
        self.waiting.push_back(original);
        let mut packets = Vec::new();
        while self.waiting.len() > GROUP_SIZE + clean::REACH {
            self.encode_next(&mut packets);
        }
        Ok(packets)
    }

    /// Gives the packets that are left after the last frame.
    pub fn finish(&mut self) -> Result<Vec<Packet>, EncodeError> {
        let mut packets = Vec::new();
        self.is_complete = true;
        while !self.waiting.is_empty() {
            self.encode_next(&mut packets);
        }
        Ok(packets)
    }

    /// Encodes the next key frame or the next group.
    fn encode_next(&mut self, packets: &mut Vec<Packet>) {
        let threads = &Threads::new(self.settings.threads);
        let mut count = self.count_until_key(0).min(GROUP_SIZE).min(self.waiting.len());
        if count == 0 {
            count = 1;
            self.next_key = self.next_number + self.settings.key_distance.max(1);
            self.find_importance(1, threads);
            packets.push(self.encode_key_frame(threads));
        } else {
            self.find_importance(0, threads);
            self.encode_group(count, threads, packets);
        }
        self.next_number += count;
        self.earlier.extend(self.waiting.drain(..count));
        self.earlier.drain(..self.earlier.len().saturating_sub(clean::REACH));
    }

    /// The number of frames until the next key frame. `first` is the index of the first one that
    /// can be a key frame.
    fn count_until_key(&self, first: usize) -> usize {
        let is_cut = |&i: &usize| self.waiting[i].starts_scene && !self.is_flash(i);
        let cut = (first..self.waiting.len()).find(is_cut);
        cut.unwrap_or(usize::MAX).min(self.next_key - self.next_number)
    }

    /// Whether a frame is different from the one before, but the next one is not.
    fn is_flash(&self, index: usize) -> bool {
        let before = index.checked_sub(1).map_or(self.earlier.last(), |i| self.waiting.get(i));
        match (before, self.waiting.get(index + 1)) {
            (Some(before), Some(after)) => !is_new_scene(&before.luma, &after.luma),
            _ => false,
        }
    }

    /// Finds out how much the frames of the next group matter for others, and also the one before
    /// it. `first` is the index of the first frame of the group.
    fn find_importance(&mut self, first: usize, threads: &Threads) {
        let mut left = self.count_until_key(1) - first;
        if self.is_complete {
            left = left.min(self.waiting.len() - first);
        }
        let count = left.min(GROUP_SIZE).min(self.waiting.len() - first);
        let before = if first > 0 { self.waiting.front() } else { self.earlier.last() };
        let frames = before.into_iter().chain(self.waiting.iter().skip(first).take(count));
        let frames: Vec<&Original> = frames.collect();
        let step = step_size(self.settings.quantizer, self.sequence().info.bit_depth);
        self.importance = find_importance(&frames, step, left > count, threads);
    }

    /// Chooses how well the parts of a frame of the next group should look. `position` is that in
    /// the group, and the frame before the group has the position 0.
    fn choose_quality(&self, original: &Original, position: usize) -> FrameQuality {
        /// The size of the steps for parts that no other frames depend on, compared with those of
        /// the setting.
        const FACTOR: f32 = 1.25;
        let bit_depth = self.sequence().info.bit_depth;
        let step = step_size(self.settings.quantizer, bit_depth) * FACTOR;
        let importance = importance::weights(&self.importance[position]);
        let mut weights = visibility::weights(original);
        for row in weights.rows() {
            for (column, weight) in weights.row_mut(row, weights.columns()).iter_mut().enumerate() {
                let (row, column) = (row * WEIGHT_SIZE, column * WEIGHT_SIZE);
                *weight *= importance[(row / importance::SIZE, column / importance::SIZE)];
            }
        }
        FrameQuality::new(step, weights, bit_depth)
    }

    /// Removes noise from a frame with the help of those around it, if there are some. `index`
    /// counts from the first one that waits.
    fn clean(&self, index: usize, quantizer: u8, threads: &Threads) -> Option<Original> {
        let original = &self.waiting[index];
        // Only frames from the same scene show the same.
        let mut others: Vec<&Original> = Vec::new();
        let mut is_first = original.starts_scene;
        for other in self.earlier.iter().chain(self.waiting.iter().take(index)).rev() {
            if is_first || others.len() == clean::REACH {
                break;
            }
            is_first = other.starts_scene;
            others.push(other);
        }
        let after = self.waiting.iter().skip(index + 1).take(clean::REACH);
        others.extend(after.take_while(|other| !other.starts_scene));
        if others.is_empty() {
            return None;
        }
        let step = step_size(quantizer, original.picture.bit_depth);
        Some(clean::clean(original, &others, step, threads))
    }

    /// Encodes the next frame without any others.
    fn encode_key_frame(&mut self, threads: &Threads) -> Packet {
        let (sequence, number) = (self.sequence(), self.next_number);
        let mut data = Vec::new();
        write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
        write_obu(ObuKind::SequenceHeader, &headers::write_sequence(sequence), &mut data);
        let quality = self.choose_quality(&self.waiting[0], 0);
        let cleaned = self.clean(0, quality.base, threads);
        let original = cleaned.as_ref().unwrap_or(&self.waiting[0]);
        let header = FrameHeader {
            disable_frame_end_update_cdf: false,
            order_hint: order_hint(sequence, number),
            segmentation: segmentation(
                self.settings.quantizer,
                quality.base,
                sequence.info.bit_depth,
            ),
            ..key_frame_header(sequence, original.picture.size, quality.base)
        };
        let sources = Sources::Nowhere;
        let reference =
            encode_frame(original, sequence, header, sources, &quality, threads, &mut data);
        let frame = Frame { picture: reference.picture.clone() };
        let planned = PlannedFrame::new(number, 0);
        planned.store(reference);
        self.slots.store(&planned, 0xff);
        Packet { data, frame }
    }

    /// Encodes the next frames as a group. Several of them can be in work at the same time.
    fn encode_group(&mut self, count: usize, threads: &Threads, packets: &mut Vec<Packet>) {
        let mut slots = std::mem::take(&mut self.slots);
        let encoder = &*self;
        std::thread::scope(|scope| {
            let mut parts = Vec::new();
            for step in group::steps(count) {
                parts.push(match step {
                    Step::Encode { index, level, is_shown, is_reference } => {
                        let number = encoder.next_number + index;
                        let ref_slots = slots.choose(number, level, encoder.next_number);
                        let references = slots.by_name(&ref_slots);
                        let refresh = if is_reference { 1 << slots.next_slot(number) } else { 0 };
                        let planned = PlannedFrame::new(number, level);
                        slots.store(&planned, refresh);
                        let frame = InterFrame {
                            index,
                            level,
                            is_shown,
                            ref_slots,
                            references,
                            refresh,
                            planned,
                        };
                        let encode = move || encoder.encode_inter_frame(frame, threads);
                        Part::Encoded(threads.start(scope, encode), is_shown)
                    }
                    Step::Show { index } => {
                        let (frame, slot) = slots.find(encoder.next_number + index);
                        Part::ShownAgain(frame, slot)
                    }
                });
            }
            let mut data = Vec::new();
            for part in parts {
                if data.is_empty() {
                    write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
                }
                let frame = match part {
                    Part::Encoded(job, is_shown) => {
                        let (new, frame) = job.finish(threads);
                        data.extend_from_slice(&new);
                        if !is_shown {
                            continue;
                        }
                        frame
                    }
                    Part::ShownAgain(frame, slot) => {
                        let header = headers::write_shown_again(slot);
                        write_obu(ObuKind::FrameHeader, &header, &mut data);
                        Frame { picture: frame.wait(threads).reference.picture.clone() }
                    }
                };
                packets.push(Packet { data: std::mem::take(&mut data), frame });
            }
        });
        self.slots = slots;
    }

    /// Encodes a frame that is predicted from others, as soon as they are there. Gives its data,
    /// and the frame that a decoder gets from it.
    fn encode_inter_frame(&self, frame: InterFrame, threads: &Threads) -> (Vec<u8>, Frame) {
        let InterFrame { index, level, is_shown, ref_slots, references, refresh, planned } = frame;
        let _guard = planned.guard();
        let references = references.map(|frame| frame.map(|frame| frame.wait(threads)));
        let (sequence, number) = (self.sequence(), self.next_number + index);
        let quality = self.choose_quality(&self.waiting[index], index + 1);
        // Not many others depend on frames of higher levels.
        let is_cleaned = level <= BASE_LEVEL;
        let cleaned = is_cleaned.then(|| self.clean(index, quality.base, threads)).flatten();
        let original = cleaned.as_ref().unwrap_or(&self.waiting[index]);
        let order_hint = order_hint(sequence, number);
        let order_hints = references
            .each_ref()
            .map(|frame| frame.as_ref().map_or(0, |frame| frame.reference.header.order_hint));
        let is_later = |hint: u32| sequence.relative_distance(hint, order_hint) > 0;
        let header = FrameHeader {
            frame_type: FrameType::Inter,
            show_frame: is_shown,
            showable_frame: true,
            error_resilient: false,
            disable_frame_end_update_cdf: false,
            integer_mv: false,
            order_hint,
            primary_ref: group::primary_reference(&references, level),
            refresh,
            ref_slots,
            high_precision_mv: quality.base < 128,
            interpolation: None,
            motion_mode_switchable: true,
            ref_frame_mvs: true,
            order_hints,
            sign_bias: order_hints.map(is_later),
            segmentation: segmentation(
                self.settings.quantizer,
                quality.base,
                sequence.info.bit_depth,
            ),
            reference_select: true,
            skip_mode: skip_mode_references(sequence, order_hint, &order_hints),
            warped_motion: true,
            ..key_frame_header(sequence, original.picture.size, quality.base)
        };
        let sources = Sources::OtherFrames(&references);
        let mut data = Vec::new();
        let reference =
            encode_frame(original, sequence, header, sources, &quality, threads, &mut data);
        let frame = Frame { picture: reference.picture.clone() };
        if refresh > 0 {
            planned.store(reference);
        }
        (data, frame)
    }

    fn sequence(&self) -> &SequenceHeader {
        self.sequence.as_ref().expect("this is known from the first frame on")
    }
}

/// The last bits of the number of a frame. They tell in which order frames are shown.
fn order_hint(sequence: &SequenceHeader, number: usize) -> u32 {
    number as u32 & ((1 << sequence.order_hint_bits) - 1)
}

/// Encodes a frame as a single image, like those in AVIF files. Gives the facts about the image
/// that a file has to repeat, and the data.
pub(crate) fn encode_image(
    frame: &Frame,
    quantizer: u8,
    threads: usize,
) -> Result<(StreamInfo, Vec<u8>), EncodeError> {
    let size = FrameSize::new(frame.width(), frame.height());
    check_color(frame.layout(), &frame.color())?;
    let sequence = sequence_header(&size, frame.bit_depth(), frame.layout(), frame.color());
    let sequence = SequenceHeader {
        info: StreamInfo { still_picture: true, ..sequence.info },
        reduced_still_picture: true,
        // The short header for images leaves this to the frame.
        screen_content: Choice::PerFrame,
        order_hint_bits: 0,
        ref_frame_mvs: false,
        ..sequence
    };
    let mut data = Vec::new();
    write_obu(ObuKind::SequenceHeader, &headers::write_sequence(&sequence), &mut data);
    let original = Original::new(frame);
    let bit_depth = frame.bit_depth();
    let step = step_size(quantizer, bit_depth);
    let threads = &Threads::new(threads);
    let mut weights = visibility::weights(&original);
    let repeats = Repeats::find(&original, threads);
    if let Some(repeats) = &repeats {
        repeats.raise_weights(&original, &mut weights, threads);
    }
    let quality = FrameQuality::new(step, weights, bit_depth);
    let mut header = key_frame_header(&sequence, size, quality.base);
    header.segmentation = segmentation(quality.base, quality.base, bit_depth);
    header.quantization.matrix_levels = Some(matrix_levels(&sequence.info, repeats.is_some()));
    header.intrabc = repeats.is_some();
    header.screen_content = repeats.is_some() || has_few_colors(&original);
    let sources = repeats.map_or(Sources::Nowhere, Sources::SameFrame);
    encode_frame(&original, &sequence, header, sources, &quality, threads, &mut data);
    Ok((sequence.info, data))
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
        separate_uv_delta_q: false,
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
    use crate::grid::Grid;
    use crate::Decoder;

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
        Original::new(&Frame::new(side, side, 8, layout, color, &[&samples]).unwrap())
    }

    const ALL_LAYOUTS: [ChromaLayout; 4] = [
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
            "{} of {}x{} {:?} with {} bits, quantizer {}",
            frames.len(),
            first.width(),
            first.height(),
            first.layout(),
            first.bit_depth(),
            settings.quantizer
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
        for (width, height) in sizes {
            for bit_depth in [8, 10, 12] {
                for layout in ALL_LAYOUTS {
                    let frame = test_frame(width, height, bit_depth, layout);
                    for quantizer in [1, 60, 130, 255] {
                        check(std::slice::from_ref(&frame), settings(quantizer));
                    }
                }
            }
        }
    }

    /// Makes a frame. `sample` gives the values of a plane at a position in luma samples.
    fn draw(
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

    /// The most that blocks of images can be made of, apart from the usual predictions.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Tools {
        Usual,
        Palettes,
        Copies,
    }

    /// Encodes a frame as an image. Makes sure that the decoder gets the same samples as the
    /// encoder, and returns the size.
    fn check_image(frame: &Frame, quantizer: u8, tools: Tools) -> usize {
        let (width, height, layout) = (frame.width(), frame.height(), frame.layout());
        let bit_depth = frame.bit_depth();
        let name = format!("{width}x{height} {layout:?}, {bit_depth} bits, {quantizer}, {tools:?}");
        let size = FrameSize::new(width, height);
        let sequence = sequence_header(&size, bit_depth, layout, frame.color());
        let sequence = SequenceHeader { screen_content: Choice::PerFrame, ..sequence };
        let original = Original::new(frame);
        let step = step_size(quantizer, bit_depth);
        let quality = FrameQuality::new(step, visibility::weights(&original), bit_depth);
        let header = FrameHeader {
            screen_content: tools != Tools::Usual,
            intrabc: tools == Tools::Copies,
            ..key_frame_header(&sequence, size, quality.base)
        };
        let threads = &Threads::new(2);
        let sources = match tools {
            Tools::Copies => Sources::SameFrame(Repeats::find(&original, threads).expect(&name)),
            _ => Sources::Nowhere,
        };
        let mut data = Vec::new();
        write_obu(ObuKind::SequenceHeader, &headers::write_sequence(&sequence), &mut data);
        let expected =
            encode_frame(&original, &sequence, header, sources, &quality, threads, &mut data);
        let decoded = Decoder::new().decode(&data).unwrap();
        assert_same(&Frame { picture: expected.picture }, &decoded[0], &name);
        data.len()
    }

    #[test]
    fn decoder_gets_the_same_text() {
        for size in [(16, 16), (9, 30), (68, 90), (250, 170)] {
            for bit_depth in [8, 10, 12] {
                for layout in ALL_LAYOUTS {
                    let frame = text_frame(size, bit_depth, layout);
                    for quantizer in [1, 90, 200] {
                        check_image(&frame, quantizer, Tools::Palettes);
                    }
                }
            }
        }
    }

    #[test]
    fn palettes_make_text_small() {
        for layout in ALL_LAYOUTS {
            let frame = text_frame((250, 170), 8, layout);
            let [with, without] =
                [Tools::Palettes, Tools::Usual].map(|tools| check_image(&frame, 60, tools));
            assert!(with * 2 < without, "{layout:?}: {with} of {without}");
        }
    }

    /// Copies come from the same row of superblocks only if the image is wide enough, and from far
    /// above if it is narrow.
    #[test]
    fn decoder_gets_the_same_copies() {
        let mut quantizers = [1, 90, 200, 40, 140].into_iter().cycle();
        for size in [(705, 60), (60, 700), (130, 301), (250, 210)] {
            for bit_depth in [8, 10, 12] {
                for layout in ALL_LAYOUTS {
                    let frame = page_frame(size, bit_depth, layout);
                    check_image(&frame, quantizers.next().unwrap(), Tools::Copies);
                }
            }
        }
    }

    #[test]
    fn copies_make_pages_small() {
        for layout in ALL_LAYOUTS {
            let frame = page_frame((400, 300), 8, layout);
            let [with, without] =
                [Tools::Copies, Tools::Palettes].map(|tools| check_image(&frame, 60, tools));
            assert!(with * 4 < without * 3, "{layout:?}: {with} of {without}");
        }
    }

    /// Blocks can have any segments, and all sizes of transforms have quantizer matrices.
    #[test]
    fn decoder_gets_the_same_quality() {
        let mut random = Random::new(1);
        for level in 0..=15 {
            let layout = ALL_LAYOUTS[usize::from(level) % 4];
            let frame = test_frame(300, 180, 10, layout);
            let size = FrameSize::new(frame.width(), frame.height());
            let sequence = sequence_header(&size, 10, layout, frame.color());
            let mut weights = Grid::new(0..23, 0..38, 0.0);
            for weight in weights.data_mut() {
                *weight = (random.below(200) as f32 / 20.0 - 5.0).exp();
            }
            let quality = FrameQuality { base: 101, weights };
            let mut header = key_frame_header(&sequence, size, quality.base);
            let changes = [-100, -77, -30, -2, 0, 40, 41, 255];
            header.segmentation = Segmentation::with_quantizers(&changes[usize::from(level) % 3..]);
            header.quantization.matrix_levels = Some([level, 15 - level, 15 - level]);
            let mut data = Vec::new();
            write_obu(ObuKind::SequenceHeader, &headers::write_sequence(&sequence), &mut data);
            let original = Original::new(&frame);
            let (sources, threads) = (Sources::Nowhere, &Threads::new(2));
            let expected =
                encode_frame(&original, &sequence, header, sources, &quality, threads, &mut data);
            let decoded = Decoder::new().decode(&data).unwrap();
            let name = format!("{layout:?} with matrices of level {level}");
            assert_same(&Frame { picture: expected.picture }, &decoded[0], &name);
        }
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

    #[test]
    fn decoder_gets_the_same_video() {
        for (size, count) in [((1, 1), 3), ((9, 70), 5), ((64, 64), 2), ((130, 70), 20)] {
            let quantizers = [[1, 130], [60, 255], [40, 200], [20, 90]];
            let formats = [8, 10, 12, 8].into_iter().zip(ALL_LAYOUTS).zip(quantizers);
            for ((bit_depth, layout), quantizers) in formats {
                let frames = test_video(size, bit_depth, layout, count);
                for quantizer in quantizers {
                    let settings = EncoderSettings { key_distance: 18, ..settings(quantizer) };
                    check(&frames, settings);
                }
            }
        }
    }
}
