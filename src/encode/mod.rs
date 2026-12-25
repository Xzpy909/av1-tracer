//! Encodes frames: takes them one after the other, and gives packets.

mod bits;
mod coefficients;
mod costs;
mod edges;
mod estimate;
mod filters;
mod frame;
mod group;
mod headers;
mod motion;
mod plan;
mod pyramid;
mod quantizer;
mod restoration;
mod search;
mod symbol;
mod transform;
mod writer;

use crate::decoder::default_threads;
use crate::error::EncodeError;
use crate::frame::Frame;
use crate::header::{
    BlockDeltas, Cdef, Choice, ChromaLayout, ColorInfo, FilmGrain, FrameHeader, FrameSize,
    FrameType, LoopFilter, OperatingPoint, Quantization, Segmentation, SequenceHeader, StreamInfo,
    TileInfo, TxMode, MAX_SEGMENTS,
};
use crate::obu::ObuKind;
use crate::tables::quantizer::AC;
use bits::write_obu;
use frame::encode_frame;
use group::{Slots, Step, StoredFrame, GROUP_SIZE};

/// Settings for an [`Encoder`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderSettings {
    /// How much detail may be lost, from 1 to 255. The smaller the number, the better the frames
    /// look, and the more data they need. The default is 100.
    pub quantizer: u8,
    /// The largest number of frames from one key frame to the next. Players can only start at key
    /// frames, but they need much more data than others. The default is 240.
    pub key_distance: usize,
    /// Largest number of threads to use, by default one per CPU core. The result does not depend
    /// on it.
    pub threads: usize,
}

impl Default for EncoderSettings {
    fn default() -> Self {
        EncoderSettings { quantizer: 100, key_distance: 240, threads: default_threads() }
    }
}

/// A piece of an encoded video, for one frame.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Packet {
    /// What a decoder needs. This is a temporal unit in the words of the AV1 specification.
    pub data: Vec<u8>,
    /// The frame that every decoder gets from it, for example to compare it with the original.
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
    /// Frames that wait for others of the same group.
    waiting: Vec<Frame>,
    /// The number of the next frame that is encoded or waits.
    next_number: usize,
    /// The number of the next key frame.
    next_key: usize,
    /// The frames that others can refer to.
    slots: Slots,
}

impl Encoder {
    /// Prepares to encode a video.
    pub fn new(settings: EncoderSettings) -> Result<Self, EncodeError> {
        if settings.quantizer == 0 {
            return Err(EncodeError::Unsupported("encoding without any loss"));
        }
        Ok(Encoder {
            settings,
            sequence: None,
            waiting: Vec::new(),
            next_number: 0,
            next_key: 0,
            slots: Slots::default(),
        })
    }

    /// Encodes the next frame. All frames need the same size and format.
    ///
    /// The packets are for this frame or for earlier ones, and there can be none at all.
    pub fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, EncodeError> {
        let size = FrameSize::new(frame.width(), frame.height());
        check_color(frame.layout(), &frame.color())?;
        let sequence = sequence_header(&size, frame.bit_depth(), frame.layout(), frame.color());
        if self.sequence.as_ref().is_some_and(|first| *first != sequence) {
            return Err(EncodeError::Invalid("a frame has another size or format than the first"));
        }
        self.sequence = Some(sequence);
        let mut packets = Vec::new();
        if self.next_number == self.next_key {
            self.encode_group(&mut packets);
            packets.push(self.encode_key_frame(frame));
            self.next_key += self.settings.key_distance.max(1);
        } else {
            self.waiting.push(frame.clone());
        }
        self.next_number += 1;
        if self.waiting.len() == GROUP_SIZE {
            self.encode_group(&mut packets);
        }
        Ok(packets)
    }

    /// Gives the packets that are left after the last frame.
    pub fn finish(&mut self) -> Result<Vec<Packet>, EncodeError> {
        let mut packets = Vec::new();
        self.encode_group(&mut packets);
        Ok(packets)
    }

    /// Encodes a frame without any others.
    fn encode_key_frame(&mut self, frame: &Frame) -> Packet {
        let sequence = self.sequence.as_ref().expect("this is known from the first frame on");
        let size = FrameSize::new(frame.width(), frame.height());
        let number = self.next_number;
        let mut data = Vec::new();
        write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
        write_obu(ObuKind::SequenceHeader, &headers::write_sequence(sequence), &mut data);
        let quantizer = quantizer_for_level(sequence, self.settings.quantizer, 0);
        let header = FrameHeader {
            disable_frame_end_update_cdf: false,
            order_hint: order_hint(sequence, number),
            ..key_frame_header(sequence, size, quantizer)
        };
        let threads = self.settings.threads;
        let reference = encode_frame(frame, sequence, header, None, threads, &mut data);
        let frame = Frame { picture: reference.picture.clone() };
        self.slots.store(StoredFrame::new(reference, number, 0), 0xff);
        Packet { data, frame }
    }

    /// Encodes the frames that wait.
    fn encode_group(&mut self, packets: &mut Vec<Packet>) {
        let frames = std::mem::take(&mut self.waiting);
        let first = self.next_number - frames.len();
        let mut data = Vec::new();
        for step in group::steps(frames.len()) {
            if data.is_empty() {
                write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
            }
            match step {
                Step::Encode { index, level, is_shown, is_reference } => {
                    let place = (first + index, level);
                    let is_stored = is_reference;
                    let frame = self.encode_inter_frame(
                        &frames[index],
                        place,
                        is_shown,
                        is_stored,
                        &mut data,
                    );
                    if is_shown {
                        packets.push(Packet { data: std::mem::take(&mut data), frame });
                    }
                }
                Step::Show { index } => {
                    let (slot, frame) = self.slots.find(first + index);
                    write_obu(ObuKind::FrameHeader, &headers::write_shown_again(slot), &mut data);
                    packets.push(Packet { data: std::mem::take(&mut data), frame });
                }
            }
        }
    }

    /// Encodes a frame that is predicted from others. Its place is the number in the video and the
    /// level in the group.
    fn encode_inter_frame(
        &mut self,
        frame: &Frame,
        (number, level): (usize, usize),
        is_shown: bool,
        is_stored: bool,
        data: &mut Vec<u8>,
    ) -> Frame {
        let sequence = self.sequence.as_ref().expect("this is known from the first frame on");
        let size = FrameSize::new(frame.width(), frame.height());
        let quantizer = quantizer_for_level(sequence, self.settings.quantizer, level);
        let ref_slots = self.slots.choose(number);
        let references = self.slots.by_name(&ref_slots);
        let order_hint = order_hint(sequence, number);
        let order_hints = references
            .each_ref()
            .map(|frame| frame.as_ref().map_or(0, |frame| frame.reference.header.order_hint));
        let is_later = |hint: u32| sequence.relative_distance(hint, order_hint) > 0;
        let slot = self.slots.next_slot(number);
        let header = FrameHeader {
            frame_type: FrameType::Inter,
            show_frame: is_shown,
            showable_frame: true,
            error_resilient: false,
            disable_frame_end_update_cdf: false,
            integer_mv: false,
            order_hint,
            primary_ref: group::primary_reference(&references, level),
            refresh: if is_stored { 1 << slot } else { 0 },
            ref_slots,
            high_precision_mv: quantizer < 128,
            ref_frame_mvs: true,
            order_hints,
            sign_bias: order_hints.map(is_later),
            reference_select: true,
            ..key_frame_header(sequence, size, quantizer)
        };
        let threads = self.settings.threads;
        let refresh = header.refresh;
        let reference = encode_frame(frame, sequence, header, Some(&references), threads, data);
        let frame = Frame { picture: reference.picture.clone() };
        if refresh != 0 {
            self.slots.store(StoredFrame::new(reference, number, level), refresh);
        }
        frame
    }
}

/// The quantizer for the frames on a level of the group. Those that many others depend on get more
/// bits.
fn quantizer_for_level(sequence: &SequenceHeader, quantizer: u8, level: usize) -> u8 {
    /// The size of the steps compared with those of the setting.
    const FACTORS: [f32; 6] = [0.5, 0.65, 0.8, 0.95, 1.1, 1.25];
    let steps = &AC[usize::from(sequence.info.bit_depth - 8) / 2];
    let wanted = f32::from(steps[usize::from(quantizer)]) * FACTORS[level.min(5)];
    nearest_quantizer(steps, wanted).max(1)
}

/// Finds the quantizer whose step size is closest to a number.
fn nearest_quantizer(steps: &[u16; 256], wanted: f32) -> u8 {
    let distance = |index: &u8| (f32::from(steps[usize::from(*index)]) - wanted).abs();
    let nearest = (0..=255).min_by(|a, b| distance(a).total_cmp(&distance(b)));
    nearest.expect("there are 256 of them")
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
    let header = key_frame_header(&sequence, size, quantizer);
    encode_frame(frame, &sequence, header, None, threads, &mut data);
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
        warped_motion: false,
        dual_filter: false,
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

/// Chooses the steps for color, which are smaller if there are fewer samples than for luma, because
/// each of them is seen in a larger area.
fn quantization(sequence: &SequenceHeader, base_index: u8) -> Quantization {
    let StreamInfo { layout, color, bit_depth, .. } = sequence.info;
    // The square of the steps compared with those of luma
    let ratio = match layout {
        ChromaLayout::Yuv420 => 0.6f32,
        ChromaLayout::Yuv422 => 0.83,
        // In RGB, all planes matter.
        _ if color.matrix == 0 => 1.0,
        _ => 1.15,
    };
    let steps = &AC[usize::from(bit_depth - 8) / 2];
    let wanted = f32::from(steps[usize::from(base_index)]) * ratio.sqrt();
    let delta = i16::from(nearest_quantizer(steps, wanted)) - i16::from(base_index);
    let delta = delta.clamp(-64, 63) as i8;
    let deltas = [0, delta, delta];
    Quantization { base_index, dc_delta: deltas, ac_delta: deltas, matrix_levels: None }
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

    /// Encodes frames, and makes sure that the decoder gets the same ones as the encoder.
    fn check(frames: &[Frame], settings: EncoderSettings) -> Vec<Packet> {
        let first = &frames[0];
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

    #[test]
    fn decoder_gets_the_same_video() {
        for (size, count) in [((1, 1), 3), ((9, 70), 5), ((64, 64), 2), ((130, 100), 20)] {
            for (bit_depth, layout) in [8, 10, 12, 8].into_iter().zip(ALL_LAYOUTS) {
                let frames = test_video(size, bit_depth, layout, count);
                for quantizer in [1, 60, 130, 255] {
                    let settings = EncoderSettings { key_distance: 18, ..settings(quantizer) };
                    check(&frames, settings);
                }
            }
        }
    }
}
