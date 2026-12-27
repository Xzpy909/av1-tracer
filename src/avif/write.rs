//! Writes the boxes that an AVIF file consists of.

use super::boxes::Kind;
use crate::error::EncodeError;
use crate::header::{ChromaLayout, ChromaPosition, ColorInfo, StreamInfo};

/// The name of the kind of images that hold transparency.
const ALPHA_NAME: &[u8] = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";

/// Something to store in a file: an image or metadata.
pub(super) struct NewItem {
    pub kind: Kind,
    /// The MIME type, for items of the kind `mime`.
    pub content_type: &'static [u8],
    pub data: Vec<u8>,
    pub properties: Vec<NewProperty>,
    /// Items that this one refers to, and in which way. The numbers are indices.
    pub references: Vec<(Kind, Vec<usize>)>,
    /// Whether this is an image that is not meant to be shown alone.
    pub is_hidden: bool,
}

impl NewItem {
    pub fn new(kind: &Kind, data: Vec<u8>, properties: Vec<NewProperty>) -> Self {
        NewItem {
            kind: *kind,
            content_type: b"",
            data,
            properties,
            references: Vec::new(),
            is_hidden: false,
        }
    }
}

/// A fact about an item, as a whole box.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct NewProperty {
    data: Vec<u8>,
    /// Whether nobody can show the image without understanding this.
    is_essential: bool,
}

impl NewProperty {
    fn new(kind: &Kind, is_essential: bool, write: impl FnOnce(&mut Vec<u8>)) -> Self {
        let mut data = Vec::new();
        write_box(&mut data, kind, write);
        NewProperty { data, is_essential }
    }

    pub fn size(width: u32, height: u32) -> Self {
        Self::new(b"ispe", false, |output| {
            output.extend([0; 4]);
            output.extend(width.to_be_bytes());
            output.extend(height.to_be_bytes());
        })
    }

    /// How many channels there are, and how many bits each of them has.
    pub fn channels(count: usize, bit_depth: u8) -> Self {
        Self::new(b"pixi", false, |output| {
            output.extend([0, 0, 0, 0, count as u8]);
            output.extend(vec![bit_depth; count]);
        })
    }

    /// What a decoder has to know before it starts.
    pub fn av1_config(info: &StreamInfo) -> Self {
        Self::new(b"av1C", true, |output| {
            let is_monochrome = info.layout == ChromaLayout::Monochrome;
            let (shift_x, shift_y) = if is_monochrome { (1, 1) } else { info.layout.shifts() };
            let position = match info.color.chroma_position {
                ChromaPosition::Unknown => 0,
                ChromaPosition::Vertical => 1,
                ChromaPosition::Colocated => 2,
            };
            let format = u8::from(info.high_tier) << 7
                | u8::from(info.bit_depth > 8) << 6
                | u8::from(info.bit_depth == 12) << 5
                | u8::from(is_monochrome) << 4
                | (shift_x as u8) << 3
                | (shift_y as u8) << 2
                | position;
            output.extend([0x81, info.profile << 5 | info.level, format, 0]);
        })
    }

    pub fn color(color: &ColorInfo) -> Self {
        Self::new(b"colr", false, |output| {
            output.extend(b"nclx");
            for number in [color.primaries, color.transfer, color.matrix] {
                output.extend([0, number]);
            }
            output.push(u8::from(color.full_range) << 7);
        })
    }

    pub fn icc_profile(profile: &[u8]) -> Self {
        Self::new(b"colr", false, |output| {
            output.extend(b"prof");
            output.extend(profile);
        })
    }

    /// Says that an image is the transparency of another one.
    pub fn is_alpha() -> Self {
        Self::new(b"auxC", false, |output| {
            output.extend([0; 4]);
            output.extend(ALPHA_NAME);
            output.push(0);
        })
    }
}

/// Adds a box whose content is written by a function.
fn write_box(output: &mut Vec<u8>, kind: &Kind, write: impl FnOnce(&mut Vec<u8>)) {
    let start = output.len();
    output.extend([0; 4]);
    output.extend(kind);
    write(output);
    let size = (output.len() - start) as u32;
    output[start..start + 4].copy_from_slice(&size.to_be_bytes());
}

/// The mark for files that simple decoders can read, if this image is simple enough.
fn profile_brand(info: &StreamInfo) -> Option<&'static Kind> {
    const LEVEL_5_1: u8 = 13;
    const LEVEL_6_0: u8 = 16;
    match info.profile {
        0 if info.level <= LEVEL_5_1 => Some(b"MA1B"),
        1 if info.level <= LEVEL_6_0 => Some(b"MA1A"),
        _ => None,
    }
}

/// Makes a file. The first item is the main image, and `info` describes it. If there is an item of
/// the kind `tmap`, it is a better version of the main image for programs that understand it.
pub(super) fn write_file(items: &[NewItem], info: &StreamInfo) -> Result<Vec<u8>, EncodeError> {
    let size: usize = items.iter().map(|item| item.data.len()).sum();
    // There is some room left for the boxes in front of the data.
    if size > (u32::MAX - (1 << 28)) as usize || items.len() > 100 {
        return Err(EncodeError::Unsupported("files of 4 GB"));
    }
    let number = |index: usize| (index as u16 + 1).to_be_bytes();
    let better_version = items.iter().position(|item| &item.kind == b"tmap");

    let mut file = Vec::new();
    write_box(&mut file, b"ftyp", |output| {
        output.extend(b"avif\0\0\0\0avifmif1miaf");
        output.extend(better_version.iter().flat_map(|_| b"tmap"));
        output.extend(profile_brand(info).into_iter().flatten());
    });
    // Where the file says where the data of each item starts
    let mut places = Vec::new();
    write_box(&mut file, b"meta", |output| {
        output.extend([0; 4]);
        write_box(output, b"hdlr", |output| {
            output.extend([0; 8]);
            output.extend(b"pict");
            output.extend([0; 13]);
        });
        write_box(output, b"pitm", |output| {
            output.extend([0; 4]);
            output.extend(number(0));
        });
        write_box(output, b"iloc", |output| {
            // The starts and lengths have 4 bytes, and nothing is added to them.
            output.extend([0, 0, 0, 0, 0x44, 0]);
            output.extend((items.len() as u16).to_be_bytes());
            for (i, item) in items.iter().enumerate() {
                output.extend(number(i));
                output.extend([0, 0, 0, 1]);
                places.push(output.len());
                output.extend([0; 4]);
                output.extend((item.data.len() as u32).to_be_bytes());
            }
        });
        write_box(output, b"iinf", |output| {
            output.extend([0; 4]);
            output.extend((items.len() as u16).to_be_bytes());
            for (i, item) in items.iter().enumerate() {
                write_box(output, b"infe", |output| {
                    output.extend([2, 0, 0, u8::from(item.is_hidden)]);
                    output.extend(number(i));
                    output.extend([0; 2]);
                    output.extend(item.kind);
                    output.push(0); // The name
                    if &item.kind == b"mime" {
                        output.extend(item.content_type);
                        output.push(0);
                    }
                });
            }
        });
        if items.iter().any(|item| !item.references.is_empty()) {
            write_box(output, b"iref", |output| {
                output.extend([0; 4]);
                for (i, item) in items.iter().enumerate() {
                    for (kind, to) in &item.references {
                        write_box(output, kind, |output| {
                            output.extend(number(i));
                            output.extend((to.len() as u16).to_be_bytes());
                            output.extend(to.iter().flat_map(|&to| number(to)));
                        });
                    }
                }
            });
        }
        write_box(output, b"iprp", |output| write_properties(output, items));
        if let Some(better_version) = better_version {
            write_box(output, b"grpl", |output| {
                // Images that replace each other. The best one comes first.
                write_box(output, b"altr", |output| {
                    // The number of the group must not be that of an item.
                    let numbers = [items.len(), 1, better_version, 0].map(|i| i as u32 + 1);
                    output.extend([0; 4]);
                    output.extend(numbers.iter().flat_map(|number| number.to_be_bytes()));
                });
            });
        }
    });
    write_box(&mut file, b"mdat", |output| {
        // The main image comes last. Programs can then show a part of it while the file is loading.
        for (item, place) in items.iter().zip(places).rev() {
            let start = output.len() as u32;
            output[place..place + 4].copy_from_slice(&start.to_be_bytes());
            output.extend(&item.data);
        }
    });
    Ok(file)
}

/// Writes a list of all properties, and which items have which of them.
fn write_properties(output: &mut Vec<u8>, items: &[NewItem]) {
    let mut list: Vec<&NewProperty> = Vec::new();
    for property in items.iter().flat_map(|item| &item.properties) {
        if !list.contains(&property) {
            list.push(property);
        }
    }
    write_box(output, b"ipco", |output| {
        for property in &list {
            output.extend(&property.data);
        }
    });
    write_box(output, b"ipma", |output| {
        output.extend([0; 4]);
        let count = items.iter().filter(|item| !item.properties.is_empty()).count();
        output.extend((count as u32).to_be_bytes());
        for (i, item) in items.iter().enumerate().filter(|(_, item)| !item.properties.is_empty()) {
            output.extend((i as u16 + 1).to_be_bytes());
            output.push(item.properties.len() as u8);
            for property in &item.properties {
                let index = list.iter().position(|&other| other == property).unwrap_or(0) as u8;
                output.push(u8::from(property.is_essential) << 7 | (index + 1));
            }
        }
    });
}
