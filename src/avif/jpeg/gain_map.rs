//! Finds the gain map in a JPEG file. It is another JPEG file behind the first one.

use super::headers::{is_alone, next_marker, segment, Entry, Headers, Tiff};
use super::is_jpeg;
use crate::avif::gain_map::Facts;
use crate::avif::profile::find_color;
use crate::avif::{GainMap, GainMapChannel, Image, Pixels};
use crate::error::{DecodeError, Result};
use crate::header::ColorInfo;

const ADOBE: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";
const APPLE: &str = "http://ns.apple.com/HDRGainMap/1.0/";

/// The offset of Adobe's format, if a file does not say another one.
const USUAL_OFFSET: f64 = 1.0 / 64.0;

/// A gain map that is not decoded yet.
pub(super) struct Found<'a> {
    /// The file with the map.
    pub file: &'a [u8],
    pub headers: Headers<'a>,
    facts: Facts,
    /// The map says how much light is added, as in photos from iPhones. In all other maps, it is a
    /// power of two.
    is_linear: bool,
}

/// Finds the gain map of a photo. Other pictures in the file are skipped, such as previews. So are
/// maps that change nothing.
pub(super) fn find(file: &[u8]) -> Result<Option<Found<'_>>> {
    /// More pictures would hardly make sense.
    const MAX_PICTURES: usize = 64;
    let main = Headers::read(file)?;
    let mut rest = after_image(file);
    for _ in 0..MAX_PICTURES {
        let Some(start) = rest.windows(3).position(is_jpeg) else { break };
        rest = &rest[start..];
        if let Ok(headers) = Headers::read(rest) {
            if let Some((facts, is_linear)) = read_facts(&headers, &main)? {
                let has_effect = facts.base_headroom != facts.alternate_headroom;
                return Ok(has_effect.then_some(Found { file: rest, headers, facts, is_linear }));
            }
            rest = after_image(rest);
        } else {
            rest = &rest[3..];
        }
    }
    Ok(None)
}

/// What follows the image that a file begins with.
fn after_image(file: &[u8]) -> &[u8] {
    let mut place = 2;
    while let Some((kind, start)) = next_marker(file, place) {
        place = start;
        if kind == 0xd9 {
            return &file[start..];
        }
        if !is_alone(kind) {
            let Ok((_, end)) = segment(file, start) else { break };
            place = end;
        }
    }
    &[]
}

/// Reads what the header of a picture says about gain maps. Gives nothing if it is not one, and also
/// tells whether the map is linear.
fn read_facts(headers: &Headers, main: &Headers) -> Result<Option<(Facts, bool)>> {
    if let Some(facts) = headers.iso_gain_map {
        return Ok(Some((Facts::parse_jpeg(facts)?, false)));
    }
    let Some(xmp) = headers.xmp.and_then(|xmp| std::str::from_utf8(xmp).ok()) else {
        return Ok(None);
    };
    if let Some(properties) = Properties::find(xmp, ADOBE, "Version") {
        return Ok(Some((properties.adobe_facts()?, false)));
    }
    let Some(properties) = Properties::find(xmp, APPLE, "HDRGainMapVersion") else {
        return Ok(None);
    };
    let headroom = match properties.numbers("HDRGainMapHeadroom")? {
        Some([headroom, ..]) => headroom.max(1.0).log2(),
        // Photos from older phones say it in the Exif data.
        None => main
            .exif
            .and_then(apple_headroom)
            .ok_or(DecodeError::Unsupported("gain maps from iPhones without a headroom"))?,
    };
    let channel = GainMapChannel {
        min: 0.0,
        max: headroom,
        gamma: 1.0,
        base_offset: 0.0,
        alternate_offset: 0.0,
    };
    let facts = Facts {
        channels: [channel; 3],
        base_headroom: 0.0,
        alternate_headroom: headroom,
        has_base_primaries: true,
    };
    Ok(Some((facts, true)))
}

impl Found<'_> {
    /// Puts the decoded map and its facts together. `profile` is the ICC profile of the photo.
    pub fn finish(self, mut map: Image, profile: Option<&[u8]>) -> Result<GainMap> {
        let Facts { channels, base_headroom, alternate_headroom, has_base_primaries } = self.facts;
        if self.is_linear {
            to_powers(&mut map, alternate_headroom);
        }
        // Without a known profile, the primaries are those of the photo.
        let primaries = |profile: Option<&[u8]>| match profile {
            Some(profile) => find_color(profile).map_or(2, |color| color.primaries),
            None => 1,
        };
        let mut color = ColorInfo { primaries: primaries(profile), ..ColorInfo::HDR };
        let mut icc_profile = None;
        // In files that follow ISO 21496-1, the profile of the map is that of the other version.
        if let (Some(_), Some(own)) = (self.headers.iso_gain_map, self.headers.icc_profile()) {
            match find_color(&own) {
                Some(own) => color.primaries = own.primaries,
                None if !has_base_primaries => icc_profile = Some(own),
                None => {}
            }
        }
        let image = Image {
            color: ColorInfo { full_range: true, ..ColorInfo::default() },
            icc_profile: None,
            ..map
        };
        Ok(GainMap {
            image,
            channels,
            base_headroom,
            alternate_headroom,
            has_base_primaries,
            color,
            icc_profile,
            bit_depth: 10,
        })
    }
}

/// Changes a map from an iPhone, so that its samples stand for powers of two. The map itself is stored
/// like the colors of a video, and says how far the light is from the lowest to the highest value.
fn to_powers(map: &mut Image, headroom: f64) {
    let table: [u8; 256] = std::array::from_fn(|sample| {
        let sample = sample as f64 / 255.0;
        let share = match sample < 0.081 {
            true => sample / 4.5,
            false => ((sample + 0.099) / 1.099).powf(1.0 / 0.45),
        };
        let power = (1.0 + (headroom.exp2() - 1.0) * share).log2();
        (power / headroom * 255.0).round() as u8
    });
    if let Pixels::U8(samples) = &mut map.pixels {
        samples.iter_mut().for_each(|sample| *sample = table[usize::from(*sample)]);
    }
}

/// Finds out how bright a photo from an iPhone can be, from what the camera has written into the Exif
/// data. The numbers are from Apple's guide "Applying Apple HDR effect to your photos".
fn apple_headroom(exif: &[u8]) -> Option<f64> {
    let (tiff, directory) = Tiff::new(exif)?;
    let camera = tiff.find(directory, 0x8769)?;
    let notes = tiff.find(tiff.u32(camera.place)? as usize, 0x927c)?;
    let notes = exif.get(tiff.u32(notes.place)? as usize..)?;
    if !notes.starts_with(b"Apple iOS\0") {
        return None;
    }
    let tiff = Tiff::big_endian(notes);
    let number = |tag: u16| {
        let Entry { place, .. } = tiff.find(14, tag).filter(|entry| entry.kind == 10)?;
        let place = tiff.u32(place)? as usize;
        let (numerator, denominator) = (tiff.u32(place)? as i32, tiff.u32(place.checked_add(4)?)?);
        (denominator != 0).then(|| f64::from(numerator) / f64::from(denominator))
    };
    let (first, second) = (number(33), number(48));
    first.or(second)?;
    let (first, second) = (first.unwrap_or(0.0), second.unwrap_or(0.0));
    let headroom = match (first < 1.0, second <= 0.01) {
        (true, true) => 1.8 - 20.0 * second,
        (true, false) => 1.601 - 0.101 * second,
        (false, true) => 3.0 - 70.0 * second,
        (false, false) => 2.303 - 0.303 * second,
    };
    Some(headroom.max(0.0))
}

/// The properties in XMP data that begin with a certain prefix.
struct Properties<'a> {
    xmp: &'a str,
    /// The prefix with its colon.
    prefix: String,
}

impl<'a> Properties<'a> {
    /// Finds the prefix that stands for an address. Gives nothing if there is no property `name`.
    fn find(xmp: &'a str, address: &str, name: &str) -> Option<Self> {
        let before = &xmp[..xmp.find(address)?];
        let before = before.strip_suffix(['"', '\''])?.trim_end().strip_suffix('=')?.trim_end();
        let (_, prefix) = before.rsplit_once("xmlns:")?;
        let properties = Properties { xmp, prefix: format!("{prefix}:") };
        properties.values(name).is_some().then_some(properties)
    }

    /// The values of a property. It can be an attribute, an element or a list.
    fn values(&self, name: &str) -> Option<Vec<&'a str>> {
        let name = format!("{}{name}", self.prefix);
        self.xmp.match_indices(&name).find_map(|(start, _)| {
            let rest = &self.xmp[start + name.len()..];
            if let Some(value) = rest.trim_start().strip_prefix('=') {
                let value = value.trim_start();
                let quote = value.chars().next().filter(|quote| "\"'".contains(*quote))?;
                return Some(vec![value[1..].split_once(quote)?.0]);
            }
            if !self.xmp[..start].ends_with('<') || !rest.starts_with(['>', ' ', '\n', '\r', '\t'])
            {
                return None;
            }
            let (_, content) = rest.split_once('>')?;
            let (content, _) = content.split_once(&format!("</{name}"))?;
            if !content.contains('<') {
                return Some(vec![content]);
            }
            let items = content.split('<').filter(|part| part.starts_with("rdf:li"));
            Some(items.filter_map(|item| Some(item.split_once('>')?.1)).collect())
        })
    }

    /// The values of a property for red, green and blue. A single one counts for all of them.
    fn numbers(&self, name: &str) -> Result<Option<[f64; 3]>> {
        const WRONG: DecodeError = DecodeError::Invalid("a number of the gain map is wrong");
        let Some(values) = self.values(name) else { return Ok(None) };
        let numbers: Result<Vec<f64>> =
            values.iter().map(|value| value.trim().parse().map_err(|_| WRONG)).collect();
        match numbers?[..] {
            [number] => Ok(Some([number; 3])),
            [red, green, blue] => Ok(Some([red, green, blue])),
            _ => Err(WRONG),
        }
    }

    fn adobe_facts(&self) -> Result<Facts> {
        let numbers = |name: &str, usual: f64| Ok(self.numbers(name)?.unwrap_or([usual; 3]));
        let (min, max) = (numbers("GainMapMin", 0.0)?, numbers("GainMapMax", 1.0)?);
        let gamma = numbers("Gamma", 1.0)?;
        let mut offsets =
            [numbers("OffsetSDR", USUAL_OFFSET)?, numbers("OffsetHDR", USUAL_OFFSET)?];
        let mut headrooms =
            [numbers("HDRCapacityMin", 0.0)?[0], numbers("HDRCapacityMax", 1.0)?[0]];
        if self.values("BaseRenditionIsHDR").is_some_and(|value| value == ["True"]) {
            offsets.reverse();
            headrooms.reverse();
        }
        Ok(Facts {
            channels: [0, 1, 2].map(|i| GainMapChannel {
                min: min[i],
                max: max[i],
                gamma: gamma[i],
                base_offset: offsets[0][i],
                alternate_offset: offsets[1][i],
            }),
            base_headroom: headrooms[0],
            alternate_headroom: headrooms[1],
            has_base_primaries: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn properties_in_all_forms() {
        let xmp = "<rdf:Description xmlns:g = 'http://ns.adobe.com/hdr-gain-map/1.0/'
            g:Version=\"1.0\" g:GainMapMin = '-0.5' g:HDRCapacityMax=\"3\">
            <g:GainMapMax><rdf:Seq><rdf:li>1</rdf:li> <rdf:li> 2.5 </rdf:li><rdf:li>3e0</rdf:li>
            </rdf:Seq></g:GainMapMax><g:Gamma>2</g:Gamma>
            <g:BaseRenditionIsHDR>True</g:BaseRenditionIsHDR><g:OffsetSDR>0</g:OffsetSDR>";
        let properties = Properties::find(xmp, ADOBE, "Version").unwrap();
        let facts = properties.adobe_facts().unwrap();
        let channel = |max| GainMapChannel {
            min: -0.5,
            max,
            gamma: 2.0,
            base_offset: USUAL_OFFSET,
            alternate_offset: 0.0,
        };
        assert_eq!(facts.channels, [channel(1.0), channel(2.5), channel(3.0)]);
        assert_eq!((facts.base_headroom, facts.alternate_headroom), (3.0, 0.0));

        assert!(Properties::find(xmp, APPLE, "Version").is_none());
        assert!(Properties::find(xmp, ADOBE, "Other").is_none());
        let wrong = xmp.replace("2.5", "many");
        assert!(Properties::find(&wrong, ADOBE, "Version").unwrap().adobe_facts().is_err());
    }

    #[test]
    fn headroom_from_an_iphone() {
        let entry = |tag: u16, kind: u16, value: u32| {
            let count = 1u32.to_be_bytes();
            [&tag.to_be_bytes()[..], &kind.to_be_bytes(), &count, &value.to_be_bytes()].concat()
        };
        let exif = |first: i32, second: i32| {
            // Two directories with one entry each, and then the notes with their own
            let directory = |entries: &[Vec<u8>]| {
                [&(entries.len() as u16).to_be_bytes()[..], &entries.concat(), &[0; 4]].concat()
            };
            let mut exif = b"MM\0*\0\0\0\x08".to_vec();
            exif.extend(directory(&[entry(0x8769, 4, 26)]));
            exif.extend(directory(&[entry(0x927c, 7, 44)]));
            exif.extend(b"Apple iOS\0\0\x01MM");
            exif.extend(directory(&[entry(33, 10, 44), entry(48, 10, 52)]));
            for number in [first, 1000, second, 1000] {
                exif.extend(number.to_be_bytes());
            }
            exif
        };
        let headroom = |first, second| apple_headroom(&exif(first, second)).unwrap();
        assert!((headroom(500, 0) - 1.8).abs() < 1e-9);
        assert!((headroom(500, 1000) - 1.5).abs() < 1e-9);
        assert!((headroom(1000, 5) - 2.65).abs() < 1e-9);
        assert!((headroom(1000, 1000) - 2.0).abs() < 1e-9);
        assert_eq!(headroom(1000, 100_000), 0.0);
        let exif = exif(1000, 5);
        for end in 0..exif.len() {
            apple_headroom(&exif[..end]);
        }
    }
}
