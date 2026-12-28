//! The boxes that a file consists of, and the items that they describe (ISO/IEC 14496-12 and
//! 23008-12).

use crate::error::{DecodeError, Result};
use crate::header::{ChromaLayout, ChromaPosition, ColorInfo};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// The type of a box or an item: four letters.
pub(super) type Kind = [u8; 4];

const CUT_OFF: DecodeError = DecodeError::Invalid("the file ends too early");

/// Reads numbers with the highest byte first.
#[derive(Clone, Copy, Debug)]
pub(super) struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Reader { data }
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Everything that has not been read yet.
    pub fn rest(&self) -> &'a [u8] {
        self.data
    }

    pub fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self.data.split_at_checked(count).ok_or(CUT_OFF)?;
        self.data = rest;
        Ok(bytes)
    }

    /// A number of `size` bytes, at most 8.
    pub fn number(&mut self, size: usize) -> Result<u64> {
        Ok(self.bytes(size)?.iter().fold(0, |number, &byte| number << 8 | u64::from(byte)))
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.number(1)? as u8)
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(self.number(2)? as u16)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(self.number(4)? as u32)
    }

    pub fn kind(&mut self) -> Result<Kind> {
        let bytes = self.bytes(4)?;
        Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    /// The version and the flags at the start of many boxes.
    pub fn version_and_flags(&mut self) -> Result<(u8, u32)> {
        let value = self.u32()?;
        Ok(((value >> 24) as u8, value & 0xff_ffff))
    }

    /// Text that ends with a zero byte, or at the end of the data.
    pub fn text(&mut self) -> &'a [u8] {
        let end = self.data.iter().position(|&byte| byte == 0);
        let text = &self.data[..end.unwrap_or(self.data.len())];
        self.data = end.map_or(&[], |end| &self.data[end + 1..]);
        text
    }

    /// The type and the content of the next box.
    pub fn next_box(&mut self) -> Result<(Kind, Reader<'a>)> {
        let size = u64::from(self.u32()?);
        let kind = self.kind()?;
        let content = match size {
            // Up to the end of the file
            0 => Some(self.data.len() as u64),
            1 => self.number(8)?.checked_sub(16),
            _ => size.checked_sub(8),
        };
        let content = content.ok_or(DecodeError::Invalid("a box is smaller than its header"))?;
        let content = self.bytes(usize::try_from(content).unwrap_or(usize::MAX))?;
        Ok((kind, Reader::new(content)))
    }
}

/// What the `av1C` box says about AV1 data.
#[derive(Clone, Copy, Debug)]
pub(super) struct Av1Config<'a> {
    pub bit_depth: u8,
    pub layout: ChromaLayout,
    /// Headers that belong in front of the data.
    pub obus: &'a [u8],
}

impl<'a> Av1Config<'a> {
    pub fn parse(mut r: Reader<'a>) -> Result<Self> {
        let fields = r.u32()?;
        if fields >> 24 != 0x81 {
            return Err(DecodeError::Unsupported("the version of the AV1 configuration"));
        }
        let bit = |place: u32| fields >> place & 1 == 1;
        let profile = fields >> 21 & 7;
        let bit_depth = match (bit(14), bit(13)) {
            (false, _) => 8,
            (true, true) if profile == 2 => 12,
            (true, _) => 10,
        };
        let layout = match (bit(12), bit(11), bit(10)) {
            (true, _, _) => ChromaLayout::Monochrome,
            (_, true, true) => ChromaLayout::Yuv420,
            (_, true, false) => ChromaLayout::Yuv422,
            _ => ChromaLayout::Yuv444,
        };
        Ok(Av1Config { bit_depth, layout, obus: r.rest() })
    }
}

/// The part of an image to show. Each pair is a fraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Crop {
    pub width: (u32, u32),
    pub height: (u32, u32),
    /// How far the center of the part is to the right of the center of the image.
    pub right: (i32, u32),
    pub down: (i32, u32),
}

/// A change to the finished picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Transform {
    Crop(Crop),
    /// Quarter turns anticlockwise.
    Rotate(u8),
    FlipVertically,
    FlipHorizontally,
}

/// The color information of the `colr` box.
#[derive(Clone, Copy, Debug)]
pub(super) enum Colors<'a> {
    Numbers(ColorInfo),
    IccProfile(&'a [u8]),
}

impl<'a> Colors<'a> {
    /// Gives nothing for kinds that are not known.
    pub fn parse(mut r: Reader<'a>) -> Result<Option<Self>> {
        Ok(match &r.kind()? {
            b"nclx" => {
                // Larger numbers are not defined, and 2 stands for something unknown.
                let mut number = || Ok(u8::try_from(r.u16()?).unwrap_or(2));
                let (primaries, transfer, matrix) = (number()?, number()?, number()?);
                Some(Colors::Numbers(ColorInfo {
                    primaries,
                    transfer,
                    matrix,
                    full_range: r.u8()? >> 7 == 1,
                    chroma_position: ChromaPosition::Unknown,
                }))
            }
            b"prof" | b"rICC" => Some(Colors::IccProfile(r.rest())),
            _ => None,
        })
    }
}

/// Something that the file says about an item.
#[derive(Clone, Copy, Debug)]
pub(super) enum Property<'a> {
    Av1Config(Av1Config<'a>),
    Size(u32, u32),
    /// The bits per sample of the first channel.
    Bits(u8),
    Colors(Colors<'a>),
    Transform(Transform),
    /// The name of the kind of an auxiliary image.
    Auxiliary(&'a [u8]),
    OperatingPoint(u8),
    /// The spatial layer to show. A value of `0xffff` leaves the choice to the decoder.
    Layer(u16),
    /// Not needed for decoding.
    Ignored,
    Unknown,
}

impl<'a> Property<'a> {
    pub fn parse(kind: Kind, mut r: Reader<'a>) -> Result<Self> {
        Ok(match &kind {
            b"av1C" => Property::Av1Config(Av1Config::parse(r)?),
            b"ispe" => {
                r.version_and_flags()?;
                Property::Size(r.u32()?, r.u32()?)
            }
            b"colr" => Colors::parse(r)?.map_or(Property::Ignored, Property::Colors),
            b"clap" => Property::Transform(Transform::Crop(Crop {
                width: (r.u32()?, r.u32()?),
                height: (r.u32()?, r.u32()?),
                right: (r.u32()? as i32, r.u32()?),
                down: (r.u32()? as i32, r.u32()?),
            })),
            b"irot" => Property::Transform(Transform::Rotate(r.u8()? & 3)),
            b"imir" => Property::Transform(match r.u8()? & 1 {
                0 => Transform::FlipVertically,
                _ => Transform::FlipHorizontally,
            }),
            b"auxC" => {
                r.version_and_flags()?;
                Property::Auxiliary(r.text())
            }
            b"a1op" => Property::OperatingPoint(r.u8()?),
            b"lsel" => Property::Layer(r.u16()?),
            // The version, the number of channels, and the bits of each. The rest does not matter.
            b"pixi" => r.rest().get(5).map_or(Property::Ignored, |&bits| Property::Bits(bits)),
            b"a1lx" | b"pasp" | b"clli" | b"mdcv" | b"cclv" | b"amve" | b"udes" => {
                Property::Ignored
            }
            _ => Property::Unknown,
        })
    }
}

/// Where the data of an item is.
#[derive(Clone, Debug, Default)]
struct Location {
    /// 0 for positions in the file, 1 for positions in the `idat` box.
    method: u16,
    is_in_other_file: bool,
    /// The start and the length of each part.
    parts: Vec<(u64, u64)>,
}

/// An image, or a piece of metadata.
#[derive(Clone, Debug)]
pub(super) struct Item<'a> {
    pub id: u32,
    pub kind: Kind,
    /// The MIME type, for items of the kind `mime`.
    pub content_type: &'a [u8],
    is_encrypted: bool,
    location: Location,
    /// Indices into the list of properties, and whether each must be understood.
    properties: Vec<(usize, bool)>,
}

/// The images and the metadata of a file, from its `meta` box.
#[derive(Clone, Debug)]
pub(super) struct Meta<'a> {
    file: &'a [u8],
    /// The number of the main image.
    pub primary: u32,
    items: BTreeMap<u32, Item<'a>>,
    properties: Vec<Property<'a>>,
    /// Which items are made from which others, or describe others.
    references: BTreeMap<(Kind, u32), Vec<u32>>,
    /// The alpha image of each image that has one.
    alpha: BTreeMap<u32, u32>,
    /// Groups of images that replace each other. The best one comes first.
    alternatives: Vec<Vec<u32>>,
    idat: &'a [u8],
}

impl<'a> Meta<'a> {
    /// Gives nothing if the box is not about images.
    pub fn parse(file: &'a [u8], mut r: Reader<'a>) -> Result<Option<Self>> {
        let mut meta = Meta {
            file,
            primary: 0,
            items: BTreeMap::new(),
            properties: Vec::new(),
            references: BTreeMap::new(),
            alpha: BTreeMap::new(),
            alternatives: Vec::new(),
            idat: &[],
        };
        let mut locations = Vec::new();
        let mut associations = Vec::new();
        r.version_and_flags()?;
        while !r.is_empty() {
            let (kind, mut content) = r.next_box()?;
            match &kind {
                b"hdlr" => {
                    content.bytes(8)?;
                    if &content.kind()? != b"pict" {
                        return Ok(None);
                    }
                }
                b"pitm" => {
                    let (version, _) = content.version_and_flags()?;
                    meta.primary = content.number(if version == 0 { 2 } else { 4 })? as u32;
                }
                b"iinf" => meta.items = parse_items(content)?,
                b"iloc" => locations = parse_locations(content)?,
                b"iref" => meta.references = parse_references(content)?,
                b"iprp" => (meta.properties, associations) = parse_properties(content)?,
                // Images can be decoded without this.
                b"grpl" => meta.alternatives = parse_alternatives(content).unwrap_or_default(),
                b"idat" => meta.idat = content.rest(),
                _ => {}
            }
        }
        for (id, location) in locations {
            if let Some(item) = meta.items.get_mut(&id) {
                item.location = location;
            }
        }
        for (id, properties) in associations {
            // There should be only one list for each item.
            if let Some(item) = meta.items.get_mut(&id).filter(|item| item.properties.is_empty()) {
                item.properties = properties;
            }
        }
        meta.find_alpha();
        Ok(Some(meta))
    }

    fn find_alpha(&mut self) {
        for ((kind, from), images) in &self.references {
            let Some(item) = self.items.get(from).filter(|_| kind == b"auxl") else { continue };
            let is_alpha = self.properties(item).any(
                |property| matches!(property, Property::Auxiliary(name) if is_alpha_name(name)),
            );
            if is_alpha {
                for &image in images {
                    self.alpha.entry(image).or_insert(*from);
                }
            }
        }
    }

    /// The number of bytes in the whole file.
    pub fn file_size(&self) -> usize {
        self.file.len()
    }

    pub fn item(&self, id: u32) -> Result<&Item<'a>> {
        self.items.get(&id).ok_or(DecodeError::Invalid("an image is missing"))
    }

    pub fn items(&self) -> impl Iterator<Item = &Item<'a>> {
        self.items.values()
    }

    /// The items that an item refers to.
    pub fn references(&self, kind: &Kind, from: u32) -> &[u32] {
        self.references.get(&(*kind, from)).map_or(&[], Vec::as_slice)
    }

    /// The alpha image that belongs to an image.
    pub fn alpha(&self, id: u32) -> Option<u32> {
        self.alpha.get(&id).copied()
    }

    /// The image that says how to turn one of these images into a version for other screens, and
    /// the image with the gain map for this.
    pub fn gain_map(&self, images: &[&Item]) -> Option<(&Item<'a>, &Item<'a>)> {
        self.items().filter(|item| &item.kind == b"tmap").find_map(|tone_map| {
            let &[base, map] = self.references(b"dimg", tone_map.id) else { return None };
            // Without such a group, the file does not say that it is about the same picture.
            let is_better = self.alternatives.iter().any(|group| {
                let place = |id: u32| group.iter().position(|&other| other == id);
                let own = images.iter().filter_map(|image| place(image.id)).min();
                place(tone_map.id).zip(own).is_some_and(|(tone_map, own)| tone_map < own)
            });
            let is_wanted = is_better && images.iter().any(|image| image.id == base);
            is_wanted.then_some(tone_map).zip(self.items.get(&map))
        })
    }

    /// The properties of an item, in the order in which transformations are applied.
    pub fn properties<'m>(
        &'m self,
        item: &'m Item<'a>,
    ) -> impl Iterator<Item = &'m Property<'a>> + 'm {
        item.properties.iter().filter_map(|&(index, _)| self.properties.get(index))
    }

    /// Gives an error if the file demands something of an item that is not known here.
    pub fn check_properties(&self, item: &Item) -> Result<()> {
        let is_unknown = |&(index, is_essential): &(usize, bool)| {
            is_essential && matches!(self.properties.get(index), Some(Property::Unknown) | None)
        };
        if item.properties.iter().any(is_unknown) {
            return Err(DecodeError::Unsupported("a property that the image depends on"));
        }
        Ok(())
    }

    /// The bytes of the tiles of an image.
    pub fn tile_data(&self, tiles: &[&Item]) -> Result<Vec<Cow<'a, [u8]>>> {
        /// Tiles that look the same can share their data. But if all tiles share a lot of data, a
        /// small file takes hours to decode.
        const MAX_REUSE: usize = 16;
        let mut size = 0;
        let get = |tile: &&Item| {
            let data = self.data(tile)?;
            size += data.len();
            if size / MAX_REUSE > self.file.len() {
                return Err(DecodeError::Unsupported("tiles that share so much data"));
            }
            Ok(data)
        };
        tiles.iter().map(get).collect()
    }

    /// The bytes of an item.
    pub fn data(&self, item: &Item) -> Result<Cow<'a, [u8]>> {
        if item.is_encrypted {
            return Err(DecodeError::Unsupported("encrypted images"));
        }
        if item.location.is_in_other_file {
            return Err(DecodeError::Unsupported("images in another file"));
        }
        let source = match item.location.method {
            0 => self.file,
            1 => self.idat,
            _ => return Err(DecodeError::Unsupported("data that is made of other items")),
        };
        let find = |&(start, length): &(u64, u64)| {
            let start = usize::try_from(start).ok()?;
            let length = usize::try_from(length).ok()?;
            source.get(start..start.checked_add(length)?)
        };
        match &item.location.parts[..] {
            // A single part without a length goes on to the end.
            &[(start, 0)] => {
                let start = usize::try_from(start).unwrap_or(usize::MAX);
                source.get(start..).map(Cow::Borrowed).ok_or(CUT_OFF)
            }
            [part] => find(part).map(Cow::Borrowed).ok_or(CUT_OFF),
            parts => {
                let mut data = Vec::new();
                for part in parts {
                    let part = find(part).ok_or(CUT_OFF)?;
                    // Nothing is stored twice in a real file.
                    if data.len() + part.len() > source.len() {
                        return Err(DecodeError::Invalid("the parts of an image overlap"));
                    }
                    data.extend_from_slice(part);
                }
                Ok(Cow::Owned(data))
            }
        }
    }
}

/// Whether an auxiliary image with this name holds transparency.
pub(super) fn is_alpha_name(name: &[u8]) -> bool {
    name == b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha" || name == b"urn:mpeg:hevc:2015:auxid:1"
}

fn parse_items(mut r: Reader) -> Result<BTreeMap<u32, Item>> {
    let (version, _) = r.version_and_flags()?;
    let count = r.number(if version == 0 { 2 } else { 4 })?;
    let mut items = BTreeMap::new();
    for _ in 0..count {
        let (kind, mut r) = r.next_box()?;
        if &kind != b"infe" {
            continue;
        }
        let (version, _) = r.version_and_flags()?;
        if version < 2 {
            // Only later versions have a type, which images need.
            continue;
        }
        let id = r.number(if version == 2 { 2 } else { 4 })? as u32;
        let is_encrypted = r.u16()? != 0;
        let kind = r.kind()?;
        r.text(); // The name of the item
        let content_type = if &kind == b"mime" { r.text() } else { &[] };
        let (location, properties) = (Location::default(), Vec::new());
        items.entry(id).or_insert(Item {
            id,
            kind,
            content_type,
            is_encrypted,
            location,
            properties,
        });
    }
    Ok(items)
}

fn parse_locations(mut r: Reader) -> Result<Vec<(u32, Location)>> {
    let (version, _) = r.version_and_flags()?;
    if version > 2 {
        return Err(DecodeError::Unsupported("the version of the item locations"));
    }
    let sizes = r.u16()?;
    let size = |place: u32| usize::from(sizes >> place & 15);
    let (start_size, length_size, base_size) = (size(12), size(8), size(4));
    let index_size = if version > 0 { size(0) } else { 0 };
    if [start_size, length_size, base_size, index_size].iter().any(|&size| size > 8) {
        return Err(DecodeError::Invalid("the item locations have fields of a wrong size"));
    }
    let id_size = if version < 2 { 2 } else { 4 };
    let mut locations = Vec::new();
    for _ in 0..r.number(id_size)? {
        let id = r.number(id_size)? as u32;
        let method = if version > 0 { r.u16()? & 15 } else { 0 };
        let is_in_other_file = r.u16()? != 0;
        let base = r.number(base_size)?;
        let count = r.u16()?;
        let mut parts = Vec::new();
        if index_size + start_size + length_size == 0 {
            // All parts would be the same.
            parts.extend((count > 0).then_some((base, 0)));
        } else {
            for _ in 0..count {
                r.bytes(index_size)?;
                let start = base.checked_add(r.number(start_size)?).ok_or(CUT_OFF)?;
                parts.push((start, r.number(length_size)?));
            }
        }
        locations.push((id, Location { method, is_in_other_file, parts }));
    }
    Ok(locations)
}

fn parse_references(mut r: Reader) -> Result<BTreeMap<(Kind, u32), Vec<u32>>> {
    let (version, _) = r.version_and_flags()?;
    let id_size = if version == 0 { 2 } else { 4 };
    let mut references = BTreeMap::new();
    while !r.is_empty() {
        let (kind, mut r) = r.next_box()?;
        let from = r.number(id_size)? as u32;
        let count = r.u16()?;
        let to = (0..count).map(|_| Ok(r.number(id_size)? as u32)).collect::<Result<Vec<_>>>()?;
        references.entry((kind, from)).or_insert(to);
    }
    Ok(references)
}

fn parse_alternatives(mut r: Reader) -> Result<Vec<Vec<u32>>> {
    let mut groups = Vec::new();
    while !r.is_empty() {
        let (kind, mut r) = r.next_box()?;
        if &kind != b"altr" {
            continue;
        }
        r.version_and_flags()?;
        r.u32()?; // The number of the group
        let count = r.u32()?;
        groups.push((0..count).map(|_| r.u32()).collect::<Result<_>>()?);
    }
    Ok(groups)
}

/// The indices of the properties of each item, and whether each must be understood.
type Associations = Vec<(u32, Vec<(usize, bool)>)>;

fn parse_properties(mut r: Reader) -> Result<(Vec<Property>, Associations)> {
    let mut properties = Vec::new();
    let mut associations = Associations::new();
    while !r.is_empty() {
        let (kind, mut r) = r.next_box()?;
        match &kind {
            b"ipco" => {
                while !r.is_empty() {
                    let (kind, content) = r.next_box()?;
                    properties.push(Property::parse(kind, content)?);
                }
            }
            b"ipma" => {
                let (version, flags) = r.version_and_flags()?;
                for _ in 0..r.u32()? {
                    let id = r.number(if version == 0 { 2 } else { 4 })? as u32;
                    let mut list = Vec::new();
                    for _ in 0..r.u8()? {
                        let (is_essential, index) = if flags & 1 == 1 {
                            let value = r.u16()?;
                            (value >> 15 == 1, value & 0x7fff)
                        } else {
                            let value = r.u8()?;
                            (value >> 7 == 1, u16::from(value & 0x7f))
                        };
                        // The numbers start at 1, and 0 stands for no property.
                        if let Some(index) = usize::from(index).checked_sub(1) {
                            list.push((index, is_essential));
                        }
                    }
                    associations.push((id, list));
                }
            }
            _ => {}
        }
    }
    Ok((properties, associations))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes() {
        let data = b"\0\0\0\x0aabcdxy\0\0\0\x01efgh\0\0\0\0\0\0\0\x11z\0\0\0\0ijklrest";
        let mut r = Reader::new(data);
        for (kind, content) in [(b"abcd", &b"xy"[..]), (b"efgh", b"z"), (b"ijkl", b"rest")] {
            let (found, reader) = r.next_box().unwrap();
            assert_eq!((&found, reader.rest()), (kind, content));
        }
        assert!(r.is_empty());
        assert!(Reader::new(b"\0\0\0\x07abcd").next_box().is_err());
        assert!(Reader::new(b"\0\0\0\x09abcd").next_box().is_err());
        assert!(Reader::new(b"\0\0\0\x01abcd\xff\xff\xff\xff\xff\xff\xff\xff").next_box().is_err());
    }

    #[test]
    fn locations() {
        // Version 1 with starts and lengths of 4 bytes: item 7 lies in `idat`, in two parts.
        let data = [
            &[1, 0, 0, 0, 0x44, 0, 0, 1, 0, 7, 0, 1, 0, 0, 0, 2][..],
            &[0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 9, 0, 0, 0, 1],
        ];
        let locations = parse_locations(Reader::new(&data.concat())).unwrap();
        let [(7, location)] = &locations[..] else { panic!("{locations:?}") };
        assert_eq!((location.method, &location.parts[..]), (1, &[(3, 2), (9, 1)][..]));
    }

    #[test]
    fn av1_config() {
        let config = |bytes: [u8; 4]| {
            let config = Av1Config::parse(Reader::new(&bytes)).unwrap();
            (config.bit_depth, config.layout)
        };
        assert_eq!(config([0x81, 0x00, 0x0c, 0]), (8, ChromaLayout::Yuv420));
        assert_eq!(config([0x81, 0x20, 0x40, 0]), (10, ChromaLayout::Yuv444));
        assert_eq!(config([0x81, 0x40, 0x68, 0]), (12, ChromaLayout::Yuv422));
        assert_eq!(config([0x81, 0x00, 0x1c, 0]), (8, ChromaLayout::Monochrome));
        assert!(Av1Config::parse(Reader::new(&[0x82, 0, 0, 0])).is_err());
    }
}
