//! Files that hold nothing but AV1 video.

use crate::bits::leb128;
use crate::error::{DecodeError, Result};
use crate::obu::{read_obu, ObuKind};
use std::borrow::Cow;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Ivf,
    /// OBUs that follow each other.
    Obu,
    /// OBUs with their lengths in front, as described in Annex B of the specification.
    AnnexB,
}

/// Splits a file with bare AV1 video into the pieces that [`Decoder::decode`] takes.
///
/// The file can be in the IVF format, a plain stream of OBUs (usually named `.obu`), or in the
/// length-delimited format of Annex B of the AV1 specification. MP4 and Matroska files need a
/// demuxer instead.
///
/// [`Decoder::decode`]: crate::Decoder::decode
#[derive(Clone, Debug)]
pub struct StreamReader<'a> {
    format: Format,
    rest: &'a [u8],
    frame_rate: Option<(u32, u32)>,
}

impl<'a> StreamReader<'a> {
    /// Finds out the format of a file.
    pub fn new(data: &'a [u8]) -> Result<Self, DecodeError> {
        if data.starts_with(b"DKIF") {
            return Self::ivf(data);
        }
        let format = if starts_with_annex_b(data) {
            Format::AnnexB
        } else if matches!(read_obu(data), Ok((obu, _)) if obu.kind != ObuKind::Other) {
            Format::Obu
        } else {
            return Err(DecodeError::Invalid("the file format is not known"));
        };
        Ok(StreamReader { format, rest: data, frame_rate: None })
    }

    fn ivf(data: &'a [u8]) -> Result<Self> {
        if data.len() < 32 {
            return Err(DecodeError::Invalid("the IVF header is cut off"));
        }
        if &data[8..12] != b"AV01" {
            return Err(DecodeError::Unsupported("the IVF file does not hold AV1"));
        }
        let header_size = usize::from(u16::from_le_bytes([data[6], data[7]])).max(32);
        let rest = data.get(header_size..).unwrap_or(&[]);
        let number =
            |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        let rate = (number(16), number(20));
        let frame_rate =
            Some(rate).filter(|&(numerator, denominator)| numerator > 0 && denominator > 0);
        Ok(StreamReader { format: Format::Ivf, rest, frame_rate })
    }

    /// Frames per second as a fraction, if the file has them. They are not always right.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        self.frame_rate
    }

    fn next_ivf(&mut self) -> Result<Cow<'a, [u8]>> {
        const CUT_OFF: DecodeError = DecodeError::Invalid("an IVF frame is cut off");
        if self.rest.len() < 12 {
            return Err(CUT_OFF);
        }
        let (header, rest) = self.rest.split_at(12);
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        if size > rest.len() {
            return Err(CUT_OFF);
        }
        let (unit, rest) = rest.split_at(size);
        self.rest = rest;
        Ok(Cow::Borrowed(unit))
    }

    /// Everything up to the next temporal delimiter.
    fn next_obus(&mut self) -> Result<Cow<'a, [u8]>> {
        let start = self.rest;
        let (_, mut rest) = read_obu(start)?;
        while !rest.is_empty() {
            let (obu, after) = read_obu(rest)?;
            if obu.kind == ObuKind::TemporalDelimiter {
                break;
            }
            rest = after;
        }
        self.rest = rest;
        Ok(Cow::Borrowed(&start[..start.len() - rest.len()]))
    }

    /// Rewrites the OBUs of a temporal unit so that each has its size in its header.
    fn next_annex_b(&mut self) -> Result<Cow<'a, [u8]>> {
        let (mut unit, rest) = split_sized(self.rest)?;
        self.rest = rest;
        let mut out = Vec::with_capacity(unit.len() + 16);
        while !unit.is_empty() {
            let (mut frame, rest) = split_sized(unit)?;
            unit = rest;
            while !frame.is_empty() {
                let (obu, rest) = split_sized(frame)?;
                frame = rest;
                let (parsed, _) = read_obu(obu)?;
                out.push(obu[0] | 2);
                if parsed.has_layers {
                    out.push(obu[1]);
                }
                let mut size = parsed.payload.len();
                while size >= 0x80 {
                    out.push(size as u8 | 0x80);
                    size >>= 7;
                }
                out.push(size as u8);
                out.extend_from_slice(parsed.payload);
            }
        }
        Ok(Cow::Owned(out))
    }
}

impl<'a> Iterator for StreamReader<'a> {
    type Item = Result<Cow<'a, [u8]>, DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let unit = match self.format {
            Format::Ivf => self.next_ivf(),
            Format::Obu => self.next_obus(),
            Format::AnnexB => self.next_annex_b(),
        };
        if unit.is_err() {
            self.rest = &[];
        }
        Some(unit)
    }
}

/// Writes an IVF file, which holds nothing but video. [`StreamReader`] reads it again.
///
/// The packets come from an [`Encoder`](crate::Encoder).
#[derive(Debug)]
pub struct IvfWriter<W> {
    output: W,
    count: u64,
}

impl<W: Write> IvfWriter<W> {
    /// Starts a file. The frame rate is a fraction, for example `(24000, 1001)`.
    pub fn new(
        mut output: W,
        width: usize,
        height: usize,
        frame_rate: (u32, u32),
    ) -> io::Result<Self> {
        // Players take the size from the video, so it does not matter if it is too large for this.
        let [width, height] = [width, height].map(|length| length.min(0xffff) as u16);
        let mut header = b"DKIF\0\0\x20\0AV01".to_vec();
        header.extend_from_slice(&width.to_le_bytes());
        header.extend_from_slice(&height.to_le_bytes());
        header.extend_from_slice(&frame_rate.0.to_le_bytes());
        header.extend_from_slice(&frame_rate.1.to_le_bytes());
        // The number of frames, which is not known yet, and four bytes without a meaning
        header.extend_from_slice(&[0; 8]);
        output.write_all(&header)?;
        Ok(IvfWriter { output, count: 0 })
    }

    /// Adds the data of the packet for the next frame.
    pub fn write(&mut self, packet: &[u8]) -> io::Result<()> {
        let size = u32::try_from(packet.len());
        let size = size.map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        self.output.write_all(&size.to_le_bytes())?;
        self.output.write_all(&self.count.to_le_bytes())?;
        self.output.write_all(packet)?;
        self.count += 1;
        Ok(())
    }

    /// Ends the file, and gives back where it was written to.
    pub fn finish(mut self) -> io::Result<W> {
        self.output.flush()?;
        Ok(self.output)
    }
}

/// Reads a length and gives that many bytes, and the bytes after them.
fn split_sized(data: &[u8]) -> Result<(&[u8], &[u8])> {
    let (size, rest) = leb128(data)?;
    if size > rest.len() {
        return Err(DecodeError::Invalid("a unit is cut off"));
    }
    Ok(rest.split_at(size))
}

/// Whether the data starts with a temporal delimiter behind the three lengths of Annex B.
fn starts_with_annex_b(data: &[u8]) -> bool {
    let first_obu = || -> Result<ObuKind> {
        let (unit, _) = split_sized(data)?;
        let (frame, _) = split_sized(unit)?;
        let (obu, _) = split_sized(frame)?;
        let (obu, _) = read_obu(obu)?;
        Ok(if obu.payload.is_empty() { obu.kind } else { ObuKind::Other })
    };
    first_obu() == Ok(ObuKind::TemporalDelimiter)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn units(data: &[u8]) -> Vec<Vec<u8>> {
        StreamReader::new(data).unwrap().map(|unit| unit.unwrap().into_owned()).collect()
    }

    #[test]
    fn plain_obus() {
        let first = [0x12, 0, 0x32, 2, 1, 2];
        let second = [0x12, 0, 0x32, 1, 3, 0x7a, 1, 0];
        assert_eq!(units(&[&first[..], &second[..]].concat()), [&first[..], &second[..]]);
    }

    #[test]
    fn annex_b() {
        // A temporal delimiter and a frame without a size, then a frame that has one.
        let data = [6, 5, 1, 0x10, 2, 0x30, 9, 8, 2, 1, 0x10, 4, 3, 0x32, 1, 8];
        let expected = [[0x12, 0, 0x32, 1, 9], [0x12, 0, 0x32, 1, 8]];
        assert_eq!(units(&data), expected);
    }

    #[test]
    fn ivf() {
        let mut data = b"DKIF\0\0\x20\0AV01".to_vec();
        data.extend_from_slice(&[64, 0, 48, 0, 30, 0, 0, 0, 1, 0, 0, 0]);
        data.resize(32, 0);
        let mut writer = IvfWriter::new(Vec::new(), 64, 48, (30, 1)).unwrap();
        for (i, unit) in [&[1, 2, 3][..], &[4][..]].into_iter().enumerate() {
            data.extend_from_slice(&[unit.len() as u8, 0, 0, 0, i as u8, 0, 0, 0, 0, 0, 0, 0]);
            data.extend_from_slice(unit);
            writer.write(unit).unwrap();
        }
        assert_eq!(writer.finish().unwrap(), data);
        assert_eq!(units(&data), [&[1, 2, 3][..], &[4][..]]);
        assert_eq!(StreamReader::new(&data).unwrap().frame_rate(), Some((30, 1)));

        data.pop();
        let mut reader = StreamReader::new(&data).unwrap();
        assert!(reader.next().unwrap().is_ok());
        assert!(reader.next().unwrap().is_err());
        assert!(reader.next().is_none());
    }

    #[test]
    fn other_files() {
        assert!(StreamReader::new(b"").is_err());
        assert!(StreamReader::new(b"RIFF1234AVI ").is_err());
        assert!(StreamReader::new(b"DKIF").is_err());
    }
}
