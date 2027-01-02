//! The frame header: everything that is stored about a frame before its tiles.

mod filters;
mod grain;
mod motion;
mod quant;
mod sequence;
mod size;
mod tiles;

pub(crate) use filters::{Cdef, CdefStrength, LoopFilter, Restoration, RestorationKind};
pub(crate) use grain::{ChromaMix, FilmGrain, ScalingCurve};
pub(crate) use motion::{
    inverse_recenter, skip_mode_references, GlobalMotion, MotionKind, ALTREF2_FRAME, ALTREF_FRAME,
    BWDREF_FRAME, GOLDEN_FRAME, INTRA_FRAME, LAST2_FRAME, LAST3_FRAME, LAST_FRAME, NONE,
    WARP_PRECISION,
};
pub(crate) use quant::{BlockDeltas, Feature, Quantization, Segmentation, MAX_SEGMENTS};
pub(crate) use sequence::{Choice, OperatingPoint, SequenceHeader, HLG, PQ};
pub use sequence::{ChromaLayout, ChromaPosition, ColorInfo, StreamInfo};
pub(crate) use size::{FrameSize, SUPERRES_NUMERATOR};
pub(crate) use tiles::{TileInfo, TileLimits};

use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

/// The headers of the frames in the eight slots for reference frames.
pub(crate) type References<'a> = [Option<&'a FrameHeader>; 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameType {
    Key,
    Inter,
    IntraOnly,
    /// An inter frame at which a player may switch to another version of the video.
    Switch,
}

impl FrameType {
    pub fn is_intra(self) -> bool {
        matches!(self, FrameType::Key | FrameType::IntraOnly)
    }

    /// Whether the decoder predicts blocks of the frame from others. Without the feature `video`, it
    /// refuses such frames at their start, so the compiler leaves out everything that only they need.
    pub fn has_references(self) -> bool {
        cfg!(feature = "video") && !self.is_intra()
    }
}

/// The largest transform that blocks use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TxMode {
    Only4x4,
    /// As large as the block.
    Largest,
    /// Each block chooses.
    Select,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FrameHeader {
    pub frame_type: FrameType,
    /// Whether the frame is shown right after it has been decoded.
    pub show_frame: bool,
    /// Whether the frame may be shown later.
    pub showable_frame: bool,
    pub error_resilient: bool,
    pub disable_cdf_update: bool,
    pub disable_frame_end_update_cdf: bool,
    pub screen_content: bool,
    /// Whether motion vectors have no fractional part.
    pub integer_mv: bool,
    pub frame_id: u32,
    pub order_hint: u32,
    /// Which of the seven reference frames gives the symbol statistics and other settings.
    pub primary_ref: Option<usize>,
    /// The slots that this frame is stored in once it is decoded, one bit for each.
    pub refresh: u8,
    /// The slots of the seven reference frames, starting with LAST.
    pub ref_slots: [u8; 7],
    pub size: FrameSize,
    pub intrabc: bool,
    pub high_precision_mv: bool,
    /// The filter for all blocks. Without it, each block chooses.
    pub interpolation: Option<u8>,
    pub motion_mode_switchable: bool,
    pub ref_frame_mvs: bool,
    /// The order hint of each reference frame, by its number.
    pub order_hints: [u32; 8],
    /// Whether each reference frame comes later in display order.
    pub sign_bias: [bool; 8],
    pub tiles: TileInfo,
    pub quantization: Quantization,
    pub segmentation: Segmentation,
    pub deltas: BlockDeltas,
    /// Whether nothing is lost, for each segment.
    pub lossless: [bool; MAX_SEGMENTS],
    /// Whether nothing is lost in any segment.
    pub coded_lossless: bool,
    pub loop_filter: LoopFilter,
    pub cdef: Cdef,
    pub restoration: [Restoration; 3],
    pub tx_mode: TxMode,
    /// Whether blocks may be predicted from two reference frames.
    pub reference_select: bool,
    /// The two reference frames of blocks in skip mode, if there are such blocks.
    pub skip_mode: Option<[i8; 2]>,
    pub warped_motion: bool,
    pub reduced_tx_set: bool,
    pub global_motion: [GlobalMotion; 8],
    pub film_grain: FilmGrain,
}

#[derive(Debug, PartialEq)]
pub(crate) enum ParsedHeader {
    /// Shows the frame in this slot again.
    ShowExisting(usize),
    New(Box<FrameHeader>),
}

impl FrameHeader {
    /// Reads a header. `temporal_id` and `spatial_id` are the layers of the frame. As soon as it
    /// is known which slots the frame goes to, they are written to `refresh`.
    pub fn parse(
        r: &mut BitReader,
        seq: &SequenceHeader,
        references: &References,
        (temporal_id, spatial_id): (u8, u8),
        refresh: &mut u8,
    ) -> Result<ParsedHeader> {
        const MISSING: DecodeError = DecodeError::MissingReference;

        let mut references = *references;
        let presentation_time_bits = match seq.decoder_model {
            Some(model) if !seq.equal_picture_interval => model.presentation_time_bits,
            _ => 0,
        };
        let mut frame_type = FrameType::Key;
        let mut show_frame = true;
        let mut showable_frame = false;
        let mut error_resilient = true;
        if !seq.reduced_still_picture {
            if r.flag()? {
                let slot = r.bits(3)? as usize;
                r.bits(presentation_time_bits)?;
                if let Some(ids) = seq.frame_ids {
                    let id = r.bits(ids.bits)?;
                    if references[slot].is_some_and(|f| f.frame_id != id) {
                        return Err(MISSING);
                    }
                }
                return Ok(ParsedHeader::ShowExisting(slot));
            }
            frame_type = match r.bits(2)? {
                0 => FrameType::Key,
                1 => FrameType::Inter,
                2 => FrameType::IntraOnly,
                _ => FrameType::Switch,
            };
            show_frame = r.flag()?;
            if show_frame {
                r.bits(presentation_time_bits)?;
                showable_frame = frame_type != FrameType::Key;
            } else {
                showable_frame = r.flag()?;
            }
            error_resilient = frame_type == FrameType::Switch
                || frame_type == FrameType::Key && show_frame
                || r.flag()?;
        }
        let is_intra = frame_type.is_intra();

        let disable_cdf_update = r.flag()?;
        let screen_content = read_choice(r, seq.screen_content)?;
        let mut integer_mv = screen_content && read_choice(r, seq.integer_mv)?;
        integer_mv |= is_intra;
        let mut frame_id = 0;
        if let Some(ids) = seq.frame_ids {
            frame_id = r.bits(ids.bits)?;
        }
        let has_own_size =
            frame_type == FrameType::Switch || !seq.reduced_still_picture && r.flag()?;
        let order_hint = r.bits(seq.order_hint_bits)?;
        let mut primary_ref = None;
        if !is_intra && !error_resilient {
            primary_ref = Some(r.bits(3)? as usize).filter(|&i| i < 7);
        }
        if let Some(model) = seq.decoder_model {
            if r.flag()? {
                for point in &seq.operating_points {
                    if point.has_decoder_model && point.contains(temporal_id, spatial_id) {
                        r.bits(model.removal_time_bits)?;
                    }
                }
            }
        }

        let refreshes_all =
            frame_type == FrameType::Switch || frame_type == FrameType::Key && show_frame;
        *refresh = if refreshes_all { 0xff } else { r.small(8)? };
        if frame_type == FrameType::IntraOnly && *refresh == 0xff {
            return Err(DecodeError::Invalid("an intra-only frame replaces all others"));
        }
        if (!is_intra || *refresh != 0xff) && error_resilient {
            // The order hints that the reference frames should have. If there is a difference, the
            // right frame was lost.
            for reference in &mut references {
                let expected = r.bits(seq.order_hint_bits)?;
                *reference = reference.filter(|f| f.order_hint == expected);
            }
        }

        let size;
        let mut intrabc = false;
        let mut ref_slots = [0; 7];
        let mut high_precision_mv = false;
        let mut interpolation = Some(0);
        let mut motion_mode_switchable = false;
        let mut ref_frame_mvs = false;
        let mut order_hints = [0; 8];
        let mut sign_bias = [false; 8];
        if is_intra {
            size = FrameSize::parse(r, seq, has_own_size)?;
            intrabc = screen_content && !size.uses_superres() && r.flag()?;
        } else {
            let short_signaling = seq.order_hint_bits > 0 && r.flag()?;
            if short_signaling {
                let (last, golden) = (r.small(3)?, r.small(3)?);
                ref_slots = motion::infer_references(seq, &references, order_hint, last, golden)?;
            }
            for slot in &mut ref_slots {
                if !short_signaling {
                    *slot = r.small(3)?;
                }
                let reference = references[usize::from(*slot)].ok_or(MISSING)?;
                if let Some(ids) = seq.frame_ids {
                    let count = 1 << ids.bits;
                    let distance = r.bits(ids.delta_bits)? + 1;
                    if reference.frame_id != (frame_id + count - distance) % count {
                        return Err(MISSING);
                    }
                }
            }
            size = if has_own_size && !error_resilient {
                FrameSize::parse_with_references(r, seq, &references, &ref_slots)?
            } else {
                FrameSize::parse(r, seq, has_own_size)?
            };
            high_precision_mv = !integer_mv && r.flag()?;
            interpolation = if r.flag()? { None } else { Some(r.small(2)?) };
            motion_mode_switchable = r.flag()?;
            ref_frame_mvs = !error_resilient && seq.ref_frame_mvs && r.flag()?;
            for (i, &slot) in ref_slots.iter().enumerate() {
                let hint = references[usize::from(slot)].ok_or(MISSING)?.order_hint;
                order_hints[i + 1] = hint;
                sign_bias[i + 1] = seq.relative_distance(hint, order_hint) > 0;
            }
        }
        let primary = primary_ref.and_then(|i| references[usize::from(ref_slots[i])]);
        let disable_frame_end_update_cdf =
            seq.reduced_still_picture || disable_cdf_update || r.flag()?;

        let tiles = TileInfo::parse(r, &size, seq.superblock_128)?;
        let quantization = Quantization::parse(r, seq)?;
        let segmentation = Segmentation::parse(r, primary.map(|p| &p.segmentation))?;
        let deltas = BlockDeltas::parse(r, quantization.base_index, intrabc)?;
        let mut lossless = [false; MAX_SEGMENTS];
        for (segment, lossless) in lossless.iter_mut().enumerate() {
            let index = segmentation.quantizer_index(segment as u8, quantization.base_index);
            *lossless = quantization.is_lossless(index);
        }
        let coded_lossless = lossless == [true; MAX_SEGMENTS];
        let all_lossless = coded_lossless && !size.uses_superres();

        let planes = seq.planes();
        let mut loop_filter = LoopFilter::default();
        if !coded_lossless && !intrabc {
            let previous = primary.map_or(loop_filter, |p| p.loop_filter);
            loop_filter = LoopFilter::parse(r, planes, &previous)?;
        }
        let mut cdef = Cdef::default();
        if !coded_lossless && !intrabc && seq.cdef {
            cdef = Cdef::parse(r, planes)?;
        }
        let mut restoration = [Restoration::default(); 3];
        if !all_lossless && !intrabc && seq.restoration {
            restoration = Restoration::parse(r, seq)?;
        }
        let tx_mode = if coded_lossless {
            TxMode::Only4x4
        } else if r.flag()? {
            TxMode::Select
        } else {
            TxMode::Largest
        };
        let reference_select = !is_intra && r.flag()?;
        let mut skip_mode = None;
        if reference_select {
            skip_mode = skip_mode_references(seq, order_hint, &order_hints);
            if skip_mode.is_some() && !r.flag()? {
                skip_mode = None;
            }
        }
        let warped_motion = !is_intra && !error_resilient && seq.warped_motion && r.flag()?;
        let reduced_tx_set = r.flag()?;
        let mut global_motion = [GlobalMotion::default(); 8];
        if !is_intra {
            for (i, motion) in global_motion.iter_mut().enumerate().skip(1) {
                let previous = primary.map_or(*motion, |p| p.global_motion[i]);
                *motion = GlobalMotion::parse(r, &previous, high_precision_mv)?;
            }
        }
        let mut film_grain = FilmGrain::default();
        if seq.info.film_grain && (show_frame || showable_frame) {
            film_grain = FilmGrain::parse(r, seq, frame_type, &references, &ref_slots)?;
        }

        Ok(ParsedHeader::New(Box::new(FrameHeader {
            frame_type,
            show_frame,
            showable_frame,
            error_resilient,
            disable_cdf_update,
            disable_frame_end_update_cdf,
            screen_content,
            integer_mv,
            frame_id,
            order_hint,
            primary_ref,
            refresh: *refresh,
            ref_slots,
            size,
            intrabc,
            high_precision_mv,
            interpolation,
            motion_mode_switchable,
            ref_frame_mvs,
            order_hints,
            sign_bias,
            tiles,
            quantization,
            segmentation,
            deltas,
            lossless,
            coded_lossless,
            loop_filter,
            cdef,
            restoration,
            tx_mode,
            reference_select,
            skip_mode,
            warped_motion,
            reduced_tx_set,
            global_motion,
            film_grain,
        })))
    }
}

fn read_choice(r: &mut BitReader, choice: Choice) -> Result<bool> {
    match choice {
        Choice::Off => Ok(false),
        Choice::On => Ok(true),
        Choice::PerFrame => r.flag(),
    }
}
