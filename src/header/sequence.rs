//! The sequence header: what all frames of a video have in common.

use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

/// How large the two color planes are compared to the luma plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaLayout {
    /// There are no color planes.
    Monochrome,
    /// 4:2:0. Color planes have half the width and half the height.
    Yuv420,
    /// 4:2:2. Color planes have half the width and the full height.
    Yuv422,
    /// 4:4:4. All planes have the same size.
    Yuv444,
}

impl ChromaLayout {
    /// By how many bits the luma width and height are shifted to get the size of a color plane.
    ///
    /// Monochrome video counts as 4:2:0 here.
    pub const fn shifts(self) -> (usize, usize) {
        match self {
            ChromaLayout::Monochrome | ChromaLayout::Yuv420 => (1, 1),
            ChromaLayout::Yuv422 => (1, 0),
            ChromaLayout::Yuv444 => (0, 0),
        }
    }

    /// One plane for monochrome video, three otherwise.
    pub const fn planes(self) -> usize {
        match self {
            ChromaLayout::Monochrome => 1,
            _ => 3,
        }
    }
}

/// Where the color samples of 4:2:0 video lie between the luma samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChromaPosition {
    /// The stream does not say.
    #[default]
    Unknown,
    /// Level with a luma sample horizontally, and between two of them vertically.
    Vertical,
    /// At the same place as the top left luma sample.
    Colocated,
}

/// The transfer functions of HDR.
pub(crate) const PQ: u8 = 16;
pub(crate) const HLG: u8 = 18;

/// How to turn the samples into colors.
///
/// The three numbers have the meaning defined by ITU-T H.273, where 2 means that it is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorInfo {
    /// The color primaries, for example 1 for BT.709 and 9 for BT.2020.
    pub primaries: u8,
    /// The transfer characteristics, for example 1 for BT.709, 16 for PQ and 18 for HLG. With the
    /// last two, the encoder gives bright areas a larger part of the data, and colors as much as
    /// people see of them.
    pub transfer: u8,
    /// The matrix coefficients, for example 1 for BT.709, 9 for BT.2020 and 0 for RGB.
    pub matrix: u8,
    /// Whether samples use the full range of values, instead of 16 to 235 (for 8 bits).
    pub full_range: bool,
    /// Where the color samples lie.
    pub chroma_position: ChromaPosition,
}

impl ColorInfo {
    /// The usual colors for images: sRGB, and the matrix of BT.601 with the full range of values.
    pub const SRGB: ColorInfo = ColorInfo {
        primaries: 1,
        transfer: 13,
        matrix: 6,
        full_range: true,
        chroma_position: ChromaPosition::Unknown,
    };

    /// Usual colors for HDR images: BT.2020 with PQ, and the full range of values.
    pub const HDR: ColorInfo = ColorInfo { primaries: 9, transfer: 16, matrix: 9, ..Self::SRGB };

    /// Whether the transfer function is that of HDR: PQ or HLG.
    pub(crate) fn is_hdr(&self) -> bool {
        matches!(self.transfer, PQ | HLG)
    }
}

impl Default for ColorInfo {
    /// Nothing is known about the colors, and the samples do not use the full range.
    fn default() -> Self {
        ColorInfo {
            primaries: 2,
            transfer: 2,
            matrix: 2,
            full_range: false,
            chroma_position: ChromaPosition::Unknown,
        }
    }
}

/// What the start of a stream says about the whole video.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamInfo {
    /// The profile: 0 is Main, 1 is High and 2 is Professional.
    pub profile: u8,
    /// The level, as the number `seq_level_idx` of the specification. Level 4.0 is 8, 5.1 is 13.
    pub level: u8,
    /// Whether the video uses the High tier of its level.
    pub high_tier: bool,
    /// The largest width of a frame.
    pub max_width: u32,
    /// The largest height of a frame.
    pub max_height: u32,
    /// Bits per sample: 8, 10 or 12.
    pub bit_depth: u8,
    /// The size of the color planes.
    pub layout: ChromaLayout,
    /// How to turn the samples into colors.
    pub color: ColorInfo,
    /// Whether the stream holds a single picture.
    pub still_picture: bool,
    /// Whether frames may come with film grain.
    pub film_grain: bool,
}

/// The tools that a header may turn on, leave out, or leave to each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Choice {
    Off,
    On,
    PerFrame,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OperatingPoint {
    /// Which layers belong to it: temporal layers in the low 8 bits, spatial layers above. Zero
    /// stands for all layers.
    pub layers: u16,
    pub has_decoder_model: bool,
}

impl OperatingPoint {
    pub fn contains(&self, temporal_id: u8, spatial_id: u8) -> bool {
        self.layers == 0 || self.layers >> temporal_id & self.layers >> (spatial_id + 8) & 1 == 1
    }

    /// The highest spatial layer, if the layers are listed.
    pub fn highest_spatial_layer(&self) -> Option<u8> {
        (self.layers >> 8).checked_ilog2().map(|layer| layer as u8)
    }
}

/// Lengths of the fields of the decoder model, which are only read to be skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecoderModel {
    pub removal_time_bits: u32,
    pub presentation_time_bits: u32,
}

/// Lengths of frame numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameIds {
    pub bits: u32,
    pub delta_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SequenceHeader {
    pub info: StreamInfo,
    pub reduced_still_picture: bool,
    pub equal_picture_interval: bool,
    pub decoder_model: Option<DecoderModel>,
    pub operating_points: Vec<OperatingPoint>,
    pub width_bits: u32,
    pub height_bits: u32,
    pub frame_ids: Option<FrameIds>,
    pub superblock_128: bool,
    pub filter_intra: bool,
    pub intra_edge_filter: bool,
    pub interintra: bool,
    pub masked_compound: bool,
    pub warped_motion: bool,
    pub dual_filter: bool,
    /// The number of bits of an order hint, or 0 without order hints.
    pub order_hint_bits: u32,
    pub distance_weights: bool,
    pub ref_frame_mvs: bool,
    pub screen_content: Choice,
    pub integer_mv: Choice,
    pub superres: bool,
    pub cdef: bool,
    pub restoration: bool,
    pub separate_uv_delta_q: bool,
}

impl SequenceHeader {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let r = &mut BitReader::new(data);
        let profile = r.small(3)?;
        if profile > 2 {
            return Err(DecodeError::Unsupported("this profile is not defined"));
        }
        let still_picture = r.flag()?;
        let reduced = r.flag()?;
        if reduced && !still_picture {
            return Err(DecodeError::Invalid("a short still picture header in a video"));
        }

        let mut equal_picture_interval = false;
        let mut decoder_model = None;
        let mut operating_points = Vec::new();
        let level;
        let mut high_tier = false;
        if reduced {
            level = r.small(5)?;
            operating_points.push(OperatingPoint { layers: 0, has_decoder_model: false });
        } else {
            let mut delay_bits = 0;
            if r.flag()? {
                r.bits(32)?; // num_units_in_display_tick
                r.bits(32)?; // time_scale
                equal_picture_interval = r.flag()?;
                if equal_picture_interval {
                    r.variable_length()?; // num_ticks_per_picture_minus_1
                }
                if r.flag()? {
                    delay_bits = r.bits(5)? + 1;
                    r.bits(32)?; // num_units_in_decoding_tick
                    decoder_model = Some(DecoderModel {
                        removal_time_bits: r.bits(5)? + 1,
                        presentation_time_bits: r.bits(5)? + 1,
                    });
                }
            }
            let has_display_delay = r.flag()?;
            let mut first_level = 0;
            for i in 0..=r.bits(5)? {
                let layers = r.bits(12)? as u16;
                let level = r.small(5)?;
                let tier = level > 7 && r.flag()?;
                if i == 0 {
                    first_level = level;
                    high_tier = tier;
                }
                let has_decoder_model = decoder_model.is_some() && r.flag()?;
                if has_decoder_model {
                    r.bits(delay_bits)?; // decoder_buffer_delay
                    r.bits(delay_bits)?; // encoder_buffer_delay
                    r.flag()?; // low_delay_mode_flag
                }
                if has_display_delay && r.flag()? {
                    r.bits(4)?; // initial_display_delay_minus_1
                }
                operating_points.push(OperatingPoint { layers, has_decoder_model });
            }
            level = first_level;
        }

        let width_bits = r.bits(4)? + 1;
        let height_bits = r.bits(4)? + 1;
        let max_width = r.bits(width_bits)? + 1;
        let max_height = r.bits(height_bits)? + 1;
        let mut frame_ids = None;
        if !reduced && r.flag()? {
            let delta_bits = r.bits(4)? + 2;
            let bits = delta_bits + r.bits(3)? + 1;
            if bits > 16 {
                return Err(DecodeError::Invalid("frame numbers are too long"));
            }
            frame_ids = Some(FrameIds { bits, delta_bits });
        }
        let superblock_128 = r.flag()?;
        let filter_intra = r.flag()?;
        let intra_edge_filter = r.flag()?;

        let mut interintra = false;
        let mut masked_compound = false;
        let mut warped_motion = false;
        let mut dual_filter = false;
        let mut order_hint_bits = 0;
        let mut distance_weights = false;
        let mut ref_frame_mvs = false;
        let mut screen_content = Choice::PerFrame;
        let mut integer_mv = Choice::PerFrame;
        if !reduced {
            interintra = r.flag()?;
            masked_compound = r.flag()?;
            warped_motion = r.flag()?;
            dual_filter = r.flag()?;
            let order_hints = r.flag()?;
            if order_hints {
                distance_weights = r.flag()?;
                ref_frame_mvs = r.flag()?;
            }
            screen_content = read_choice(r)?;
            if screen_content != Choice::Off {
                integer_mv = read_choice(r)?;
            }
            if order_hints {
                order_hint_bits = r.bits(3)? + 1;
            }
        }
        let superres = r.flag()?;
        let cdef = r.flag()?;
        let restoration = r.flag()?;
        let (bit_depth, layout, color) = read_color(r, profile)?;
        let separate_uv_delta_q = layout != ChromaLayout::Monochrome && r.flag()?;
        let film_grain = r.flag()?;

        Ok(SequenceHeader {
            info: StreamInfo {
                profile,
                level,
                high_tier,
                max_width,
                max_height,
                bit_depth,
                layout,
                color,
                still_picture,
                film_grain,
            },
            reduced_still_picture: reduced,
            equal_picture_interval,
            decoder_model,
            operating_points,
            width_bits,
            height_bits,
            frame_ids,
            superblock_128,
            filter_intra,
            intra_edge_filter,
            interintra,
            masked_compound,
            warped_motion,
            dual_filter,
            order_hint_bits,
            distance_weights,
            ref_frame_mvs,
            screen_content,
            integer_mv,
            superres,
            cdef,
            restoration,
            separate_uv_delta_q,
        })
    }

    pub fn planes(&self) -> usize {
        self.info.layout.planes()
    }

    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            self.info.layout.shifts()
        } else {
            (0, 0)
        }
    }

    /// The width and height of a superblock in luma samples.
    pub fn superblock_size(&self) -> usize {
        if self.superblock_128 {
            128
        } else {
            64
        }
    }

    /// How far `a` lies after `b` in display order. Order hints wrap around, so the result is only
    /// right for frames that are close to each other.
    pub fn relative_distance(&self, a: u32, b: u32) -> i32 {
        if self.order_hint_bits == 0 {
            return 0;
        }
        let difference = a as i32 - b as i32;
        let sign = 1 << (self.order_hint_bits - 1);
        (difference & (sign - 1)) - (difference & sign)
    }
}

fn read_choice(r: &mut BitReader) -> Result<Choice> {
    Ok(if r.flag()? {
        Choice::PerFrame
    } else if r.flag()? {
        Choice::On
    } else {
        Choice::Off
    })
}

fn read_color(r: &mut BitReader, profile: u8) -> Result<(u8, ChromaLayout, ColorInfo)> {
    let high_bit_depth = r.flag()?;
    let bit_depth = match (profile, high_bit_depth) {
        (2, true) if r.flag()? => 12,
        (_, true) => 10,
        (_, false) => 8,
    };
    let monochrome = profile != 1 && r.flag()?;
    let mut color = ColorInfo::default();
    if r.flag()? {
        color.primaries = r.small(8)?;
        color.transfer = r.small(8)?;
        color.matrix = r.small(8)?;
    }
    if monochrome {
        color.full_range = r.flag()?;
        return Ok((bit_depth, ChromaLayout::Monochrome, color));
    }
    let layout;
    if (color.primaries, color.transfer, color.matrix) == (1, 13, 0) {
        // sRGB, stored as it is.
        color.full_range = true;
        layout = ChromaLayout::Yuv444;
        if profile == 0 || profile == 2 && bit_depth != 12 {
            return Err(DecodeError::Invalid("RGB video in a profile without 4:4:4"));
        }
    } else {
        color.full_range = r.flag()?;
        layout = match profile {
            0 => ChromaLayout::Yuv420,
            1 => ChromaLayout::Yuv444,
            _ if bit_depth != 12 => ChromaLayout::Yuv422,
            _ if !r.flag()? => ChromaLayout::Yuv444,
            _ if !r.flag()? => ChromaLayout::Yuv422,
            _ => ChromaLayout::Yuv420,
        };
        if layout == ChromaLayout::Yuv420 {
            color.chroma_position = match r.bits(2)? {
                1 => ChromaPosition::Vertical,
                2 => ChromaPosition::Colocated,
                _ => ChromaPosition::Unknown,
            };
        }
        if color.matrix == 0 && layout != ChromaLayout::Yuv444 {
            return Err(DecodeError::Invalid("RGB video with reduced color planes"));
        }
    }
    Ok((bit_depth, layout, color))
}
