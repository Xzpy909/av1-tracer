//! What stands in front of the pixels of a JPEG file.

use crate::avif::boxes::{Reader, Transform};
use crate::error::{DecodeError, Result};
use crate::header::ChromaLayout;

/// The parts of a file up to the first scan, which begins the pixels. Unknown parts are skipped.
#[derive(Default)]
pub(super) struct Headers<'a> {
    pub exif: Option<&'a [u8]>,
    /// XMP data, which is XML text.
    pub xmp: Option<&'a [u8]>,
    /// The facts about a gain map from ISO 21496-1.
    pub iso_gain_map: Option<&'a [u8]>,
    /// The parts of the ICC profile with their numbers, which begin at 1.
    profile: Vec<(u8, &'a [u8])>,
    has_jfif: bool,
    /// Whether the colors are converted to luma and differences, if a program of Adobe says it.
    adobe_transform: Option<u8>,
    /// The kind of the frame, and what it says.
    frame: Option<(u8, &'a [u8])>,
}

/// How an image is stored.
pub(super) struct Frame {
    pub width: usize,
    pub height: usize,
    pub is_progressive: bool,
    pub components: Vec<Component>,
    /// The largest numbers of blocks per unit of all components.
    pub max_blocks: [usize; 2],
}

/// How a color plane is stored.
#[derive(Clone, Copy, Debug)]
pub(super) struct Component {
    pub id: u8,
    /// How many blocks there are in each unit, across and down.
    pub blocks: [usize; 2],
    /// The number of its quantization table.
    pub table: usize,
}

/// Finds the next marker, and gives its kind and the place behind it. Bytes that do not belong to
/// one are skipped.
pub(super) fn next_marker(file: &[u8], mut place: usize) -> Option<(u8, usize)> {
    loop {
        place += file.get(place..)?.iter().position(|&byte| byte == 0xff)? + 1;
        match *file.get(place)? {
            // An ordinary byte of the pixels, or one that only fills a gap
            0 | 0xff => {}
            kind => return Some((kind, place + 1)),
        }
    }
}

/// The content of a part that begins at `place`, and the place behind it.
pub(super) fn segment(file: &[u8], place: usize) -> Result<(&[u8], usize)> {
    const CUT_OFF: DecodeError = DecodeError::Invalid("the JPEG file is cut off");
    let mut r = Reader::new(file.get(place..).ok_or(CUT_OFF)?);
    let length = usize::from(r.u16().map_err(|_| CUT_OFF)?);
    let length =
        length.checked_sub(2).ok_or(DecodeError::Invalid("a part of the file has no size"))?;
    Ok((r.bytes(length).map_err(|_| CUT_OFF)?, place + 2 + length))
}

/// Whether a marker stands alone, without any content.
pub(super) fn is_alone(kind: u8) -> bool {
    matches!(kind, 0x01 | 0xd0..=0xd8)
}

impl<'a> Headers<'a> {
    pub fn read(file: &'a [u8]) -> Result<Self> {
        if !super::is_jpeg(file) {
            return Err(DecodeError::Invalid("this is not a JPEG file"));
        }
        let mut headers = Headers::default();
        let mut place = 2;
        loop {
            let (kind, start) =
                next_marker(file, place).ok_or(DecodeError::Invalid("the file has no pixels"))?;
            place = start;
            if is_alone(kind) {
                continue;
            }
            if kind == 0xd9 {
                return Err(DecodeError::Invalid("the file has no pixels"));
            }
            let (content, end) = segment(file, start)?;
            place = end;
            match kind {
                0xda => return Ok(headers),
                0xc0..=0xcf if !matches!(kind, 0xc4 | 0xc8 | 0xcc) => {
                    if headers.frame.replace((kind, content)).is_some() {
                        return Err(DecodeError::Invalid("there is more than one frame"));
                    }
                }
                0xe0 => headers.has_jfif |= content.starts_with(b"JFIF\0"),
                0xe1 => {
                    let xmp = content.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0");
                    headers.xmp = headers.xmp.or(xmp);
                    headers.exif = headers.exif.or(content.strip_prefix(b"Exif\0\0"));
                }
                0xe2 => {
                    if let Some([number, _count, part @ ..]) =
                        content.strip_prefix(b"ICC_PROFILE\0")
                    {
                        headers.profile.push((*number, part));
                    }
                    // The main image has one too, but only with the version.
                    let iso = content.strip_prefix(b"urn:iso:std:iso:ts:21496:-1\0");
                    headers.iso_gain_map =
                        headers.iso_gain_map.or(iso.filter(|facts| facts.len() > 4));
                }
                0xee => {
                    if let Some(rest) = content.strip_prefix(b"Adobe") {
                        headers.adobe_transform = rest.get(6).copied();
                    }
                }
                _ => {}
            }
        }
    }

    pub fn frame(&self) -> Result<Frame> {
        let (kind, content) = self.frame.ok_or(DecodeError::Invalid("the size is missing"))?;
        let is_progressive = match kind {
            0xc0 | 0xc1 => false,
            0xc2 => true,
            _ => return Err(DecodeError::Unsupported("this kind of JPEG file")),
        };
        let mut r = Reader::new(content);
        if r.u8()? != 8 {
            return Err(DecodeError::Unsupported("JPEG files with more than 8 bits"));
        }
        let (height, width) = (usize::from(r.u16()?), usize::from(r.u16()?));
        if width == 0 || height == 0 {
            return Err(DecodeError::Unsupported("JPEG files without a size"));
        }
        let count = r.u8()?;
        if count != 1 && count != 3 {
            return Err(DecodeError::Unsupported("JPEG files for printing (CMYK)"));
        }
        let mut components = Vec::new();
        for _ in 0..count {
            let (id, blocks, table) = (r.u8()?, r.u8()?, r.u8()?);
            let blocks = [blocks >> 4, blocks & 15].map(usize::from);
            if blocks.iter().any(|count| !(1..=4).contains(count)) || table > 3 {
                return Err(DecodeError::Invalid("a color plane has a wrong format"));
            }
            components.push(Component { id, blocks, table: table.into() });
        }
        if count == 1 {
            // Without other planes to compare with, these numbers have no meaning.
            components[0].blocks = [1, 1];
        }
        let max_blocks = [0, 1].map(|i| components.iter().map(|c| c.blocks[i]).max().unwrap_or(1));
        if components.iter().any(|c| (0..2).any(|i| max_blocks[i] % c.blocks[i] != 0)) {
            return Err(DecodeError::Unsupported("color planes of this size"));
        }
        Ok(Frame { width, height, is_progressive, components, max_blocks })
    }

    /// Whether the planes are red, green and blue.
    pub fn has_rgb(&self, frame: &Frame) -> bool {
        match self.adobe_transform {
            _ if frame.components.len() != 3 => false,
            Some(transform) => transform == 0,
            None => !self.has_jfif && frame.components.iter().map(|c| c.id).eq(*b"RGB"),
        }
    }

    /// Puts the parts of the ICC profile together.
    pub fn icc_profile(&self) -> Option<Vec<u8>> {
        let mut parts = self.profile.clone();
        parts.sort_by_key(|&(number, _)| number);
        let is_complete = parts.iter().zip(1..).all(|(&(number, _), expected)| number == expected);
        (is_complete && !parts.is_empty())
            .then(|| parts.iter().flat_map(|(_, part)| part.iter().copied()).collect())
    }

    /// How the image has to be turned, from 1 to 8 as in Exif. The normal orientation is 1.
    pub fn orientation(&self) -> u8 {
        let find = || {
            let exif = self.exif?;
            exif.get(find_orientation(exif)?).copied()
        };
        find().filter(|orientation| (1..=8).contains(orientation)).unwrap_or(1)
    }

    /// The Exif data for an image that was already turned.
    pub fn upright_exif(&self) -> Option<Vec<u8>> {
        let mut exif = self.exif?.to_vec();
        if !exif.starts_with(b"II*\0") && !exif.starts_with(b"MM\0*") {
            return None;
        }
        if let Some(place) = find_orientation(&exif) {
            exif[place] = 1;
        }
        Some(exif)
    }
}

impl Frame {
    /// The layout of an AV1 image with as many color samples.
    pub fn layout(&self) -> ChromaLayout {
        let [_, others @ ..] = &self.components[..] else { return ChromaLayout::Monochrome };
        let luma = self.components[0].blocks;
        let ratio =
            |c: &Component| [self.max_blocks[0] / c.blocks[0], self.max_blocks[1] / c.blocks[1]];
        let is = |wanted| luma == self.max_blocks && others.iter().all(|c| ratio(c) == wanted);
        match () {
            () if others.is_empty() => ChromaLayout::Monochrome,
            () if is([2, 2]) => ChromaLayout::Yuv420,
            () if is([2, 1]) => ChromaLayout::Yuv422,
            () => ChromaLayout::Yuv444,
        }
    }
}

/// Reads the numbers in Exif data, which are in one of two orders.
#[derive(Clone, Copy)]
pub(super) struct Tiff<'a> {
    data: &'a [u8],
    is_big_endian: bool,
}

/// An entry of a directory in Exif data.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub tag: u16,
    pub kind: u16,
    /// Where the value is, or the place where it can be found.
    pub place: usize,
}

impl<'a> Tiff<'a> {
    /// Gives the reader and the place of the first directory.
    pub fn new(data: &'a [u8]) -> Option<(Self, usize)> {
        let is_big_endian = match data.get(..4)? {
            b"MM\0*" => true,
            b"II*\0" => false,
            _ => return None,
        };
        let tiff = Tiff { data, is_big_endian };
        Some((tiff, tiff.u32(4)? as usize))
    }

    pub fn big_endian(data: &'a [u8]) -> Self {
        Tiff { data, is_big_endian: true }
    }

    pub fn u16(&self, place: usize) -> Option<u16> {
        let bytes = [*self.data.get(place)?, *self.data.get(place + 1)?];
        Some(if self.is_big_endian { u16::from_be_bytes(bytes) } else { u16::from_le_bytes(bytes) })
    }

    pub fn u32(&self, place: usize) -> Option<u32> {
        let bytes = self.data.get(place..)?.first_chunk().copied()?;
        Some(if self.is_big_endian { u32::from_be_bytes(bytes) } else { u32::from_le_bytes(bytes) })
    }

    /// Finds an entry of the directory at `place`.
    pub fn find(&self, place: usize, tag: u16) -> Option<Entry> {
        let entries = (0..usize::from(self.u16(place)?)).map(|i| place + 2 + 12 * i);
        let mut entries = entries.map_while(|place| {
            Some(Entry { tag: self.u16(place)?, kind: self.u16(place + 2)?, place: place + 8 })
        });
        entries.find(|entry| entry.tag == tag)
    }
}

/// The place of the byte with the orientation.
fn find_orientation(exif: &[u8]) -> Option<usize> {
    let (tiff, directory) = Tiff::new(exif)?;
    let entry = tiff.find(directory, 0x112).filter(|entry| entry.kind == 3)?;
    // The other byte of the number is 0.
    let value = tiff.u16(entry.place)?;
    (value < 256).then_some(entry.place + usize::from(tiff.is_big_endian))
}

/// How to turn an image with an orientation from Exif.
pub(super) fn transforms(orientation: u8) -> &'static [Transform] {
    use Transform::{FlipHorizontally, FlipVertically, Rotate};
    match orientation {
        2 => &[FlipHorizontally],
        3 => &[Rotate(2)],
        4 => &[FlipVertically],
        5 => &[Rotate(1), FlipVertically],
        6 => &[Rotate(3)],
        7 => &[Rotate(3), FlipVertically],
        8 => &[Rotate(1)],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers() {
        let file = [1, 2, 0xff, 0, 3, 0xff, 0xff, 0xc4, 0, 3, 9, 0xff];
        assert_eq!(next_marker(&file, 0), Some((0xc4, 8)));
        assert_eq!(segment(&file, 8), Ok((&file[10..11], 11)));
        assert_eq!(next_marker(&file, 11), None);
        assert!(
            segment(&file, 9).is_err() && segment(&file, 2).is_err() && segment(&file, 20).is_err()
        );
    }

    #[test]
    fn orientation_in_both_orders() {
        let little = b"II*\0\x08\0\0\0\x02\0\x0f\x01\x03\0\x01\0\0\0\x05\0\0\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0";
        let big = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0";
        for exif in [&little[..], big] {
            let headers = Headers { exif: Some(exif), ..Headers::default() };
            assert_eq!(headers.orientation(), 6);
            let upright = headers.upright_exif().unwrap();
            let headers = Headers { exif: Some(&upright), ..Headers::default() };
            assert_eq!(headers.orientation(), 1);
            for end in 0..exif.len() {
                let cut = Headers { exif: Some(&exif[..end]), ..Headers::default() };
                let _ = (cut.orientation(), cut.upright_exif());
            }
        }
    }
}
