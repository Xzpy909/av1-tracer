//! Parameters of the film grain that is added to frames when they are shown.

use super::sequence::{ChromaLayout, SequenceHeader};
use super::{FrameType, References};
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

/// A curve given by points, which tells how strong the grain is for each brightness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScalingCurve {
    count: usize,
    /// Pairs of brightness and strength, for 8-bit samples.
    points: [(u8, u8); 14],
}

impl ScalingCurve {
    fn parse(r: &mut BitReader, max: usize) -> Result<Self> {
        let mut curve = ScalingCurve { count: r.bits(4)? as usize, ..Default::default() };
        if curve.count > max {
            return Err(DecodeError::Invalid("a film grain curve has too many points"));
        }
        for i in 0..curve.count {
            curve.points[i] = (r.small(8)?, r.small(8)?);
            if i > 0 && curve.points[i].0 <= curve.points[i - 1].0 {
                return Err(DecodeError::Invalid(
                    "the points of a film grain curve are not sorted",
                ));
            }
        }
        Ok(curve)
    }

    /// There can be up to 14 points for luma, and 10 for a color plane.
    pub fn new(list: &[(u8, u8)]) -> Self {
        let mut curve = ScalingCurve { count: list.len(), ..Default::default() };
        curve.points[..list.len()].copy_from_slice(list);
        curve
    }

    pub fn points(&self) -> &[(u8, u8)] {
        &self.points[..self.count]
    }

    /// Whether there is no grain in this plane.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// How the strength of the grain of a color plane depends on the brightness of the pixel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChromaMix {
    pub chroma: i32,
    pub luma: i32,
    pub offset: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FilmGrain {
    pub apply: bool,
    pub seed: u16,
    pub luma_curve: ScalingCurve,
    /// Whether color planes use the luma curve.
    pub chroma_from_luma: bool,
    pub chroma_curves: [ScalingCurve; 2],
    pub scaling_shift: u8,
    /// How many rows and columns before a sample take part in the auto-regressive filter.
    pub lag: usize,
    pub luma_coefficients: [i8; 24],
    pub chroma_coefficients: [[i8; 25]; 2],
    pub coefficient_shift: u8,
    pub grain_shift: u8,
    pub chroma_mix: [ChromaMix; 2],
    pub overlap: bool,
    pub limited_range: bool,
}

impl FilmGrain {
    pub fn parse(
        r: &mut BitReader,
        seq: &SequenceHeader,
        frame_type: FrameType,
        references: &References,
        reference_slots: &[u8; 7],
    ) -> Result<Self> {
        if !r.flag()? {
            return Ok(FilmGrain::default());
        }
        let seed = r.bits(16)? as u16;
        let update = frame_type != FrameType::Inter || r.flag()?;
        if !update {
            let slot = r.small(3)?;
            let reference = references[usize::from(slot)]
                .filter(|_| reference_slots.contains(&slot))
                .ok_or(DecodeError::Invalid("film grain from a frame that is no reference"))?;
            return Ok(FilmGrain { seed, ..reference.film_grain });
        }

        let mut g = FilmGrain { apply: true, seed, ..Default::default() };
        let layout = seq.info.layout;
        g.luma_curve = ScalingCurve::parse(r, 14)?;
        g.chroma_from_luma = layout != ChromaLayout::Monochrome && r.flag()?;
        let no_chroma_curves = layout == ChromaLayout::Monochrome
            || g.chroma_from_luma
            || layout == ChromaLayout::Yuv420 && g.luma_curve.is_empty();
        if !no_chroma_curves {
            g.chroma_curves[0] = ScalingCurve::parse(r, 10)?;
            g.chroma_curves[1] = ScalingCurve::parse(r, 10)?;
            if layout == ChromaLayout::Yuv420
                && g.chroma_curves[0].is_empty() != g.chroma_curves[1].is_empty()
            {
                return Err(DecodeError::Invalid("film grain for only one color plane"));
            }
        }
        g.scaling_shift = r.small(2)? + 8;
        g.lag = r.bits(2)? as usize;
        let count = 2 * g.lag * (g.lag + 1);
        let read_coefficients = |r: &mut BitReader, list: &mut [i8]| -> Result<()> {
            for coefficient in list {
                *coefficient = (r.bits(8)? as i32 - 128) as i8;
            }
            Ok(())
        };
        let has_luma = !g.luma_curve.is_empty();
        if has_luma {
            read_coefficients(r, &mut g.luma_coefficients[..count])?;
        }
        for plane in 0..2 {
            if g.chroma_from_luma || !g.chroma_curves[plane].is_empty() {
                let count = count + usize::from(has_luma);
                read_coefficients(r, &mut g.chroma_coefficients[plane][..count])?;
            }
        }
        g.coefficient_shift = r.small(2)? + 6;
        g.grain_shift = r.small(2)?;
        for plane in 0..2 {
            if !g.chroma_curves[plane].is_empty() {
                g.chroma_mix[plane] = ChromaMix {
                    chroma: r.bits(8)? as i32 - 128,
                    luma: r.bits(8)? as i32 - 128,
                    offset: r.bits(9)? as i32 - 256,
                };
            }
        }
        g.overlap = r.flag()?;
        g.limited_range = r.flag()?;
        Ok(g)
    }
}
