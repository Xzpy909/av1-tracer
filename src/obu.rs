//! Open bitstream units (OBUs), the packets an AV1 stream is made of.

use crate::bits::leb128;
use crate::error::{DecodeError, Result};

/// What an OBU holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObuKind {
    SequenceHeader,
    TemporalDelimiter,
    FrameHeader,
    TileGroup,
    /// A frame header followed by a tile group.
    Frame,
    /// A copy of the frame header that was already sent.
    RedundantFrameHeader,
    TileList,
    /// Facts for screens, for example HDR10+ and Dolby Vision. The decoder skips them.
    Metadata,
    /// Padding and kinds that are not defined yet. These are skipped.
    Other,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Obu<'a> {
    pub kind: ObuKind,
    pub temporal_id: u8,
    pub spatial_id: u8,
    /// Whether the two layer numbers were in the stream.
    pub has_layers: bool,
    pub payload: &'a [u8],
}

/// Reads one OBU from the start of `data`, and gives it with the bytes after it.
///
/// An OBU without its own size takes all of `data`.
pub(crate) fn read_obu(data: &[u8]) -> Result<(Obu<'_>, &[u8])> {
    let (&header, mut rest) =
        data.split_first().ok_or(DecodeError::Invalid("an OBU header is missing"))?;
    if header & 0x80 != 0 {
        return Err(DecodeError::Invalid("an OBU header is damaged"));
    }
    let kind = match header >> 3 & 15 {
        1 => ObuKind::SequenceHeader,
        2 => ObuKind::TemporalDelimiter,
        3 => ObuKind::FrameHeader,
        4 => ObuKind::TileGroup,
        5 => ObuKind::Metadata,
        6 => ObuKind::Frame,
        7 => ObuKind::RedundantFrameHeader,
        8 => ObuKind::TileList,
        _ => ObuKind::Other,
    };
    let has_layers = header & 4 != 0;
    let mut layers = 0;
    if has_layers {
        (layers, rest) = match rest.split_first() {
            Some((&layers, rest)) => (layers, rest),
            None => return Err(DecodeError::Invalid("an OBU header is missing")),
        };
    }
    let mut size = rest.len();
    if header & 2 != 0 {
        (size, rest) = leb128(rest)?;
    }
    if size > rest.len() {
        return Err(DecodeError::Invalid("an OBU is cut off"));
    }
    let (payload, rest) = rest.split_at(size);
    let obu =
        Obu { kind, temporal_id: layers >> 5, spatial_id: layers >> 3 & 3, has_layers, payload };
    Ok((obu, rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_and_without_size() {
        let (obu, rest) = read_obu(&[0x12, 0x00, 0x0a]).unwrap();
        assert_eq!(obu.kind, ObuKind::TemporalDelimiter);
        assert!(obu.payload.is_empty());
        assert_eq!(rest, [0x0a]);

        let (obu, rest) = read_obu(&[0x34, 0b0100_1000, 1, 2, 3]).unwrap();
        assert_eq!(obu.kind, ObuKind::Frame);
        assert!(obu.has_layers);
        assert_eq!((obu.temporal_id, obu.spatial_id), (2, 1));
        assert_eq!(obu.payload, [1, 2, 3]);
        assert!(rest.is_empty());
    }

    #[test]
    fn damaged() {
        assert!(read_obu(&[]).is_err());
        assert!(read_obu(&[0x92, 0]).is_err());
        assert!(read_obu(&[0x14]).is_err());
        assert!(read_obu(&[0x32, 5, 1, 2]).is_err());
    }
}
