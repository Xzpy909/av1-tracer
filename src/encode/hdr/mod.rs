//! Facts for HDR screens that go into the video next to the frames: those about the whole video, and
//! those about each frame.

mod dolby_vision;
mod hdr10_plus;
mod json;
mod static_facts;

pub use dolby_vision::DolbyVision;
pub use hdr10_plus::Hdr10Plus;
pub use static_facts::{ContentLight, MasteringDisplay};

use super::bits::{write_obu, BitWriter};
use super::EncoderSettings;
use crate::obu::ObuKind;
use std::fmt::{self, Debug, Formatter};
use std::sync::Arc;

/// The kinds of metadata in the AV1 specification.
#[derive(Clone, Copy)]
enum Kind {
    ContentLight = 1,
    MasteringDisplay = 2,
    /// Messages in the format of ITU-T T.35, which other companies can define.
    T35 = 4,
}

/// Adds a unit with metadata.
fn write_metadata(kind: Kind, mut content: BitWriter, output: &mut Vec<u8>) {
    let mut payload = vec![kind as u8];
    // Messages of T.35 can end within a byte. Those here fill it up on their own.
    content.align();
    payload.extend(content.finish_with_one());
    write_obu(ObuKind::Metadata, &payload, output);
}

/// The units that belong to the frames of a video, one for each. Copies share the memory, because
/// films have more than 100 000 of them.
#[derive(Clone, PartialEq, Eq)]
struct Units(Arc<UnitList>);

#[derive(Default, PartialEq, Eq)]
struct UnitList {
    bytes: Vec<u8>,
    /// Where each unit ends.
    ends: Vec<usize>,
}

impl UnitList {
    fn add(&mut self, content: BitWriter) {
        write_metadata(Kind::T35, content, &mut self.bytes);
        self.ends.push(self.bytes.len());
    }

    /// Gives nothing if there are no units.
    fn finish(self) -> Option<Units> {
        (!self.ends.is_empty()).then(|| Units(Arc::new(self)))
    }
}

impl Units {
    fn len(&self) -> usize {
        self.0.ends.len()
    }

    /// The unit for a frame. After the end, the last one is used again.
    fn get(&self, number: usize) -> &[u8] {
        let UnitList { bytes, ends } = &*self.0;
        let number = number.min(ends.len() - 1);
        let start = number.checked_sub(1).map_or(0, |before| ends[before]);
        &bytes[start..ends[number]]
    }

    /// The number of bytes for so many frames.
    fn size(&self, frames: usize) -> usize {
        let known = self.0.ends[..frames.min(self.len())].last().copied().unwrap_or(0);
        known + frames.saturating_sub(self.len()) * self.get(self.len()).len()
    }
}

impl Debug for Units {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{} frames", self.len())
    }
}

/// The units for the whole video. They are repeated at each key frame, because players can start
/// there.
pub(super) fn write_static(settings: &EncoderSettings, output: &mut Vec<u8>) {
    if let Some(display) = &settings.mastering_display {
        display.write(output);
    }
    if let Some(light) = &settings.content_light {
        light.write(output);
    }
}

/// The units for the frames of a video.
fn all_units(settings: &EncoderSettings) -> impl Iterator<Item = &Units> {
    let hdr10_plus = settings.hdr10_plus.as_ref().map(|metadata| &metadata.0);
    hdr10_plus.into_iter().chain(settings.dolby_vision.as_ref().map(DolbyVision::units))
}

/// The units that go right before a frame. `number` is its place in the video as it is shown.
pub(super) fn frame_units(settings: &EncoderSettings, number: usize) -> Vec<u8> {
    all_units(settings).flat_map(|units| units.get(number)).copied().collect()
}

/// The number of bytes that [`frame_units`] gives for all frames of a video.
pub(super) fn size(settings: &EncoderSettings, frames: usize) -> usize {
    all_units(settings).map(|units| units.size(frames)).sum()
}

/// The average number of bytes that [`frame_units`] gives for a frame, if it is not known yet how
/// many there are.
pub(super) fn average_size(settings: &EncoderSettings) -> f64 {
    all_units(settings).map(|units| units.size(units.len()) as f64 / units.len() as f64).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obu::read_obu;

    /// The content of a unit with metadata, without the bit that ends it.
    pub fn content(unit: &[u8]) -> &[u8] {
        let (obu, rest) = read_obu(unit).unwrap();
        assert!(obu.kind == ObuKind::Metadata && rest.is_empty());
        let (&end, content) = obu.payload.split_last().unwrap();
        assert_eq!(end, 0x80);
        content
    }

    #[test]
    fn units_are_repeated_after_the_end() {
        let mut list = UnitList::default();
        for number in 0..3 {
            let mut content = BitWriter::default();
            (0..=number).for_each(|_| content.bits(number, 8));
            list.add(content);
        }
        let units = list.finish().unwrap();
        assert_eq!(content(units.get(0)), [4, 0]);
        assert_eq!(content(units.get(1)), [4, 1, 1]);
        assert_eq!(content(units.get(2)), [4, 2, 2, 2]);
        assert_eq!(units.get(9), units.get(2));
        for frames in 0..6 {
            let sum = (0..frames).map(|number| units.get(number).len()).sum();
            assert_eq!(units.size(frames), sum);
        }
        assert!(UnitList::default().finish().is_none());
    }
}
