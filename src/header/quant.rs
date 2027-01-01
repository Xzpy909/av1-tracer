//! How coarsely the coefficients are stored, for the frame and for its segments.

use super::sequence::{ChromaLayout, SequenceHeader};
use crate::bits::BitReader;
use crate::error::Result;

pub(crate) const MAX_SEGMENTS: usize = 8;

/// The features a segment can have.
#[derive(Clone, Copy)]
pub(crate) enum Feature {
    Quantizer = 0,
    /// The first of four loop filter strengths: vertical and horizontal luma edges, U and V.
    LoopFilter = 1,
    Reference = 5,
    Skip = 6,
    GlobalMotion = 7,
}

const FEATURES: usize = 8;
const FEATURE_BITS: [u32; FEATURES] = [8, 6, 6, 6, 6, 3, 0, 0];
const FEATURE_SIGNED: [bool; FEATURES] = [true, true, true, true, true, false, false, false];
const FEATURE_MAX: [i32; FEATURES] = [255, 63, 63, 63, 63, 7, 0, 0];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Quantization {
    pub base_index: u8,
    /// What is added to the index for the DC coefficient of each plane.
    pub dc_delta: [i8; 3],
    /// The same for all other coefficients. The luma value is always zero.
    pub ac_delta: [i8; 3],
    /// The level of the quantizer matrix of each plane.
    pub matrix_levels: Option<[u8; 3]>,
}

fn read_delta(r: &mut BitReader) -> Result<i8> {
    Ok(if r.flag()? { r.signed(7)? as i8 } else { 0 })
}

impl Quantization {
    pub fn parse(r: &mut BitReader, seq: &SequenceHeader) -> Result<Self> {
        let mut q = Quantization { base_index: r.small(8)?, ..Default::default() };
        q.dc_delta[0] = read_delta(r)?;
        if seq.info.layout != ChromaLayout::Monochrome {
            let separate = seq.separate_uv_delta_q && r.flag()?;
            q.dc_delta[1] = read_delta(r)?;
            q.ac_delta[1] = read_delta(r)?;
            q.dc_delta[2] = if separate { read_delta(r)? } else { q.dc_delta[1] };
            q.ac_delta[2] = if separate { read_delta(r)? } else { q.ac_delta[1] };
        }
        if r.flag()? {
            let y = r.small(4)?;
            let u = r.small(4)?;
            let v = if seq.separate_uv_delta_q { r.small(4)? } else { u };
            q.matrix_levels = Some([y, u, v]);
        }
        Ok(q)
    }

    /// Whether nothing is lost by a segment with the index `index`.
    pub fn is_lossless(&self, index: u8) -> bool {
        index == 0 && self.dc_delta == [0; 3] && self.ac_delta == [0; 3]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    /// Whether the segment is read before it is known if the block has coefficients.
    pub before_skip: bool,
    pub last_active_segment: u8,
    features: [[Option<i16>; FEATURES]; MAX_SEGMENTS],
}

impl Segmentation {
    /// `previous` comes from the primary reference frame, if there is one.
    pub fn parse(r: &mut BitReader, previous: Option<&Segmentation>) -> Result<Self> {
        let mut s = Segmentation { enabled: r.flag()?, ..Default::default() };
        if !s.enabled {
            return Ok(s);
        }
        let mut update_data = true;
        s.update_map = true;
        if let Some(previous) = previous {
            s.update_map = r.flag()?;
            s.temporal_update = s.update_map && r.flag()?;
            update_data = r.flag()?;
            s.features = previous.features;
        }
        if update_data {
            for segment in &mut s.features {
                for (i, feature) in segment.iter_mut().enumerate() {
                    *feature = None;
                    if r.flag()? {
                        let max = FEATURE_MAX[i];
                        *feature = Some(if FEATURE_SIGNED[i] {
                            r.signed(1 + FEATURE_BITS[i])?.clamp(-max, max) as i16
                        } else {
                            r.bits(FEATURE_BITS[i])?.min(max as u32) as i16
                        });
                    }
                }
            }
        }
        for (i, segment) in s.features.iter().enumerate() {
            if segment.iter().any(Option::is_some) {
                s.last_active_segment = i as u8;
            }
            s.before_skip |= segment[Feature::Reference as usize..].iter().any(Option::is_some);
        }
        Ok(s)
    }

    /// Segments that differ in the quantizer index, by the given numbers. Every block says to which
    /// one it belongs.
    pub fn with_quantizers(changes: &[i16]) -> Self {
        let mut s = Segmentation { enabled: true, update_map: true, ..Default::default() };
        for (segment, &change) in s.features.iter_mut().zip(changes) {
            segment[Feature::Quantizer as usize] = Some(change);
            s.last_active_segment = changes.len() as u8 - 1;
        }
        s
    }

    /// Whether the segments have the same features as those of another frame.
    pub fn has_same_features(&self, other: &Self) -> bool {
        self.features == other.features
    }

    /// The value of a feature, if the segment has it.
    pub fn feature(&self, segment: u8, feature: Feature) -> Option<i32> {
        self.features[usize::from(segment)][feature as usize].map(i32::from)
    }

    /// These segments if any of them can do without reading something about its blocks. Then it has a
    /// fixed reference frame, for example.
    pub fn if_special(&self) -> Option<&Self> {
        Some(self).filter(|s| s.before_skip)
    }

    pub fn has(&self, segment: u8, feature: Feature) -> bool {
        self.feature(segment, feature).is_some()
    }

    /// The change of the loop filter strength `i`: vertical and horizontal luma edges, U and V.
    pub fn loop_filter_delta(&self, segment: u8, i: usize) -> Option<i32> {
        self.features[usize::from(segment)][Feature::LoopFilter as usize + i].map(i32::from)
    }

    /// The quantizer index of a segment, given the index of the frame or block.
    pub fn quantizer_index(&self, segment: u8, index: u8) -> u8 {
        let delta = self.feature(segment, Feature::Quantizer).unwrap_or(0);
        (i32::from(index) + delta).clamp(0, 255) as u8
    }
}

/// Changes of the quantizer index and the loop filter strengths between superblocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlockDeltas {
    pub quantizer: bool,
    pub quantizer_shift: u8,
    pub loop_filter: bool,
    pub loop_filter_shift: u8,
    /// Whether the four loop filter strengths change separately.
    pub loop_filter_multi: bool,
}

impl BlockDeltas {
    pub fn parse(r: &mut BitReader, base_index: u8, allow_intrabc: bool) -> Result<Self> {
        let quantizer = base_index > 0 && r.flag()?;
        let mut d = BlockDeltas { quantizer, ..Default::default() };
        if d.quantizer {
            d.quantizer_shift = r.small(2)?;
            d.loop_filter = !allow_intrabc && r.flag()?;
            if d.loop_filter {
                d.loop_filter_shift = r.small(2)?;
                d.loop_filter_multi = r.flag()?;
            }
        }
        Ok(d)
    }
}
