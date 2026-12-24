//! The size of a frame.

use super::sequence::SequenceHeader;
use super::References;
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

/// The numerator of the scale that super-resolution uses. The denominator is between 9 and 16, or
/// 8 without super-resolution.
pub(crate) const SUPERRES_NUMERATOR: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameSize {
    /// The width that the tiles decode to, before super-resolution.
    pub width: usize,
    pub height: usize,
    /// The width of the final frame.
    pub upscaled_width: usize,
    pub superres_denominator: usize,
    /// The size at which the frame should be shown.
    pub render_width: usize,
    pub render_height: usize,
    /// The size in units of 4x4 luma samples, rounded up to an even number.
    pub mi_cols: usize,
    pub mi_rows: usize,
}

impl FrameSize {
    pub fn parse(r: &mut BitReader, seq: &SequenceHeader, has_own_size: bool) -> Result<Self> {
        let (mut width, mut height) = (seq.info.max_width, seq.info.max_height);
        if has_own_size {
            width = r.bits(seq.width_bits)? + 1;
            height = r.bits(seq.height_bits)? + 1;
        }
        let mut size = Self::with_superres(r, seq, width as usize, height as usize)?;
        if r.flag()? {
            size.render_width = r.bits(16)? as usize + 1;
            size.render_height = r.bits(16)? as usize + 1;
        }
        Ok(size)
    }

    /// Reads a size that may be the one of a reference frame.
    pub fn parse_with_references(
        r: &mut BitReader,
        seq: &SequenceHeader,
        references: &References,
        reference_slots: &[u8; 7],
    ) -> Result<Self> {
        for &slot in reference_slots {
            if r.flag()? {
                let reference = references[usize::from(slot)]
                    .ok_or(DecodeError::Invalid("a reference frame is missing"))?;
                let source = reference.size;
                let size = Self::with_superres(r, seq, source.upscaled_width, source.height)?;
                return Ok(FrameSize {
                    render_width: source.render_width,
                    render_height: source.render_height,
                    ..size
                });
            }
        }
        Self::parse(r, seq, true)
    }

    /// The width and height of a plane of the final frame. The shifts say how much smaller it is.
    pub fn plane_size(&self, shift_x: usize, shift_y: usize) -> (usize, usize) {
        ((self.upscaled_width + shift_x) >> shift_x, (self.height + shift_y) >> shift_y)
    }

    fn with_superres(
        r: &mut BitReader,
        seq: &SequenceHeader,
        upscaled_width: usize,
        height: usize,
    ) -> Result<Self> {
        if upscaled_width > seq.info.max_width as usize || height > seq.info.max_height as usize {
            return Err(DecodeError::Invalid("a frame is larger than the header allows"));
        }
        let mut denominator = SUPERRES_NUMERATOR;
        let mut width = upscaled_width;
        if seq.superres && r.flag()? {
            denominator = r.bits(3)? as usize + 9;
            width = (upscaled_width * SUPERRES_NUMERATOR + denominator / 2) / denominator;
            // Streams must not go below 16 here. Other decoders correct it like this.
            width = width.max(upscaled_width.min(16));
        }
        Ok(FrameSize {
            width,
            height,
            upscaled_width,
            superres_denominator: denominator,
            render_width: upscaled_width,
            render_height: height,
            mi_cols: 2 * width.div_ceil(8),
            mi_rows: 2 * height.div_ceil(8),
        })
    }

    pub fn uses_superres(&self) -> bool {
        self.superres_denominator != SUPERRES_NUMERATOR
    }
}
