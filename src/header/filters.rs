//! Settings of the filters that run after a frame has been decoded.

use super::sequence::{ChromaLayout, SequenceHeader};
use crate::bits::BitReader;
use crate::error::Result;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoopFilter {
    /// Strengths for vertical and horizontal luma edges, U and V.
    pub levels: [u8; 4],
    pub sharpness: u8,
    /// Whether the strength depends on the reference frame and the mode of a block.
    pub delta_enabled: bool,
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
}

impl Default for LoopFilter {
    fn default() -> Self {
        LoopFilter {
            levels: [0; 4],
            sharpness: 0,
            delta_enabled: true,
            // Intra, LAST, LAST2, LAST3, GOLDEN, BWDREF, ALTREF2, ALTREF.
            ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            mode_deltas: [0; 2],
        }
    }
}

impl LoopFilter {
    /// `previous` comes from the primary reference frame, or is the default.
    pub fn parse(r: &mut BitReader, planes: usize, previous: &LoopFilter) -> Result<Self> {
        let mut f = LoopFilter { levels: [0; 4], ..*previous };
        f.levels[0] = r.small(6)?;
        f.levels[1] = r.small(6)?;
        if planes > 1 && (f.levels[0] > 0 || f.levels[1] > 0) {
            f.levels[2] = r.small(6)?;
            f.levels[3] = r.small(6)?;
        }
        f.sharpness = r.small(3)?;
        f.delta_enabled = r.flag()?;
        if f.delta_enabled && r.flag()? {
            for delta in f.ref_deltas.iter_mut().chain(&mut f.mode_deltas) {
                if r.flag()? {
                    *delta = r.signed(7)? as i8;
                }
            }
        }
        Ok(f)
    }
}

/// Strengths of the directional filter for one choice of a 64x64 block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CdefStrength {
    pub primary: u8,
    pub secondary: u8,
}

/// The constrained directional enhancement filter (CDEF).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cdef {
    pub damping: u8,
    /// The number of bits that select one of the strengths.
    pub bits: u8,
    pub luma: [CdefStrength; 8],
    pub chroma: [CdefStrength; 8],
}

impl Default for Cdef {
    fn default() -> Self {
        Cdef { damping: 3, bits: 0, luma: Default::default(), chroma: Default::default() }
    }
}

impl Cdef {
    pub fn parse(r: &mut BitReader, planes: usize) -> Result<Self> {
        let mut cdef = Cdef { damping: r.small(2)? + 3, bits: r.small(2)?, ..Default::default() };
        for i in 0..1 << cdef.bits {
            cdef.luma[i] = read_strength(r)?;
            if planes > 1 {
                cdef.chroma[i] = read_strength(r)?;
            }
        }
        Ok(cdef)
    }
}

fn read_strength(r: &mut BitReader) -> Result<CdefStrength> {
    let primary = r.small(4)?;
    let secondary = match r.small(2)? {
        3 => 4,
        other => other,
    };
    Ok(CdefStrength { primary, secondary })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RestorationKind {
    #[default]
    None,
    Wiener,
    SelfGuided,
    /// Each unit chooses.
    Switchable,
}

/// Loop restoration of one plane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Restoration {
    pub kind: RestorationKind,
    /// The base 2 logarithm of the size of a unit, in samples of the plane.
    pub unit_size_log2: u8,
}

impl Restoration {
    /// The number of units next to each other in a plane with a certain width, or below each
    /// other for a height. The last unit gets the rest, up to half a unit more.
    pub fn unit_count(&self, length: usize) -> usize {
        let size = 1usize << self.unit_size_log2;
        ((length + size / 2) / size).max(1)
    }

    /// The units that begin in a range of positions, which are multiplied by a fraction before.
    /// `length` is the width or height of the plane.
    pub fn units_from(
        &self,
        positions: Range<usize>,
        (numerator, denominator): (usize, usize),
        length: usize,
    ) -> Range<usize> {
        let size = denominator << self.unit_size_log2;
        let unit = |position: usize| (position * numerator).div_ceil(size);
        unit(positions.start)..unit(positions.end).min(self.unit_count(length))
    }

    pub fn parse(r: &mut BitReader, seq: &SequenceHeader) -> Result<[Self; 3]> {
        let mut planes = [Restoration::default(); 3];
        for plane in &mut planes[..seq.planes()] {
            plane.kind = match r.bits(2)? {
                0 => RestorationKind::None,
                1 => RestorationKind::Switchable,
                2 => RestorationKind::Wiener,
                _ => RestorationKind::SelfGuided,
            };
        }
        let used = |p: &Restoration| p.kind != RestorationKind::None;
        if planes.iter().any(used) {
            let is_larger = seq.superblock_128 || r.flag()?;
            let size = if is_larger { 7 + r.small(1)? } else { 6 };
            let subsampled = seq.info.layout == ChromaLayout::Yuv420;
            let smaller = subsampled && planes[1..].iter().any(used) && r.flag()?;
            planes[0].unit_size_log2 = size;
            planes[1].unit_size_log2 = size - u8::from(smaller);
            planes[2].unit_size_log2 = size - u8::from(smaller);
        }
        Ok(planes)
    }
}
