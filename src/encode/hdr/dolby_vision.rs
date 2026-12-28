//! Dolby Vision: a message for each frame (RPU) that tells how to show it on a certain screen. AV1
//! has the same messages as HEVC, in another envelope (ETSI TS 103 572). Nothing in them is changed.

use super::{BitWriter, UnitList, Units};
use crate::bits::BitReader;
use crate::error::{EncodeError, Result};

/// The Dolby Vision metadata of a video, with one message (RPU) for each frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DolbyVision {
    units: Units,
    profile: Option<u8>,
}

/// The first byte of each message, which AV1 leaves out, and the last one.
const START: u8 = 0x19;
const END: u8 = 0x80;

impl DolbyVision {
    /// Reads a file with the messages of all frames, in the order in which the frames are shown.
    /// `dovi_tool extract-rpu` makes such files.
    pub fn from_rpu(file: &[u8]) -> Result<Self, EncodeError> {
        let mut list = UnitList::default();
        let mut profile = None;
        for data in split(file) {
            let message = read_message(data).ok_or(EncodeError::Invalid(
                "the RPU file is damaged, or it is not one of dovi_tool",
            ))?;
            if list.ends.is_empty() {
                profile = read_profile(&message).ok().flatten();
            }
            list.add(envelope(&message[1..]));
        }
        let units = list.finish();
        let units =
            units.ok_or(EncodeError::Invalid("the RPU file has no Dolby Vision metadata"))?;
        Ok(DolbyVision { units, profile })
    }

    /// The number of frames that have metadata. If the video is longer, the last one counts for the
    /// rest.
    pub fn frames(&self) -> usize {
        self.units.len()
    }

    /// The Dolby Vision profile that the metadata was made for, if it is known: 5, 8, or 4 and 7
    /// for videos with a second layer.
    ///
    /// AV1 has no second layer, so metadata with profile 7 from a disc should be converted to
    /// profile 8.1 first. `dovi_tool` can do that with `-m 2`.
    pub fn profile(&self) -> Option<u8> {
        self.profile
    }

    pub(super) fn units(&self) -> &Units {
        &self.units
    }
}

/// Splits a file at the codes in front of each message: 0, 0, 1, and often one more 0 before them.
fn split(file: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = file;
    std::iter::from_fn(move || {
        // Some files have nothing in front of the first message.
        let start = if rest.starts_with(&[0]) { find_code(rest)? + 3 } else { 0 };
        let data = &rest[start..];
        if data.is_empty() {
            return None;
        }
        let length = find_code(data).unwrap_or(data.len());
        rest = &data[length..];
        Some(&data[..length])
    })
}

fn find_code(data: &[u8]) -> Option<usize> {
    data.windows(3).position(|bytes| bytes == [0, 0, 1])
}

/// Gives a message without what HEVC adds to it, if it is complete.
fn read_message(data: &[u8]) -> Option<Vec<u8>> {
    // The header of a unit of HEVC can be there or not.
    let data = data.strip_prefix(&[0x7c, 0x01]).unwrap_or(data);
    // In HEVC, a 3 between small numbers keeps them from looking like the start of a unit.
    let mut message: Vec<u8> = Vec::with_capacity(data.len());
    let mut zeros = 0;
    for &byte in data {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        message.push(byte);
    }
    let length = message.iter().rposition(|&byte| byte != 0)? + 1;
    message.truncate(length);
    let (&start, rest) = message.split_first()?;
    let (&end, rest) = rest.split_last()?;
    let (content, sum) = rest.split_last_chunk()?;
    let is_right = start == START && end == END && checksum(content) == u32::from_be_bytes(*sum);
    is_right.then_some(message)
}

/// The checksum of a message (CRC-32/MPEG-2).
fn checksum(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut value = (i as u32) << 24;
            let mut bit = 0;
            while bit < 8 {
                value = (value << 1) ^ if value >> 31 == 1 { 0x04c1_1db7 } else { 0 };
                bit += 1;
            }
            table[i] = value;
            i += 1;
        }
        table
    };
    data.iter()
        .fold(u32::MAX, |sum, &byte| sum << 8 ^ TABLE[(sum >> 24) as usize ^ usize::from(byte)])
}

/// Finds out the profile from the header of a message.
fn read_profile(message: &[u8]) -> Result<Option<u8>> {
    let mut r = BitReader::new(&message[1..]);
    r.bits(6)?; // rpu_type
    let format = r.bits(11)?;
    let kind = r.bits(4)?; // vdr_rpu_profile
    r.bits(4)?; // vdr_rpu_level
    if !r.flag()? {
        return Ok(None);
    }
    r.flag()?; // chroma_resampling_explicit_filter_flag
    if r.bits(2)? == 0 {
        r.variable_length()?; // coefficient_log2_denom
    }
    r.bits(2)?; // vdr_rpu_normalized_idc
    let full_range = r.flag()?;
    if kind == 0 {
        return Ok(full_range.then_some(5));
    }
    if kind != 1 || format & 0x700 != 0 {
        return Ok(None);
    }
    r.variable_length()?; // bl_bit_depth_minus8
    r.variable_length()?; // el_bit_depth_minus8
    let depth = r.variable_length()?; // vdr_bit_depth_minus8
    r.bits(4)?; // spatial_resampling_filter_flag and reserved bits
    let is_scaled = r.flag()?; // el_spatial_resampling_filter_flag
    let has_one_layer = r.flag()?; // disable_residual_flag
    Ok(Some(match (is_scaled && !has_one_layer, depth) {
        (false, _) => 8,
        (true, 4) => 7,
        (true, _) => 4,
    }))
}

/// Puts a message into the envelope for AV1: the numbers of Dolby in T.35, and a container (EMDF).
fn envelope(message: &[u8]) -> BitWriter {
    let mut w = BitWriter::default();
    w.bits(0xb5, 8); // itu_t_t35_country_code
    w.bits(0x3b, 16); // itu_t_t35_terminal_provider_code
    w.bits(0x800, 32); // itu_t_t35_terminal_provider_oriented_code
    w.bits(0, 2); // emdf_version
    w.bits(6, 3); // key_id
    w.bits(31, 5); // emdf_payload_id
    write_variable(&mut w, 225, 5); // emdf_payload_id_ext
    w.bits(0, 4); // smploffste, duratione, groupide and codecdatae
    w.flag(true); // discard_unknown_payload
    write_variable(&mut w, message.len(), 8); // emdf_payload_size
    message.iter().for_each(|&byte| w.bits(u32::from(byte), 8));
    w.bits(0, 5); // emdf_payload_id, which ends the list
    w.bits(1, 2); // protection_length_primary
    w.bits(0, 2); // protection_length_secondary
    w.bits(0, 8); // protection_bits_primary
    while !w.is_aligned() {
        w.flag(true);
    }
    w
}

/// Writes a number in groups of bits, with the highest ones first. One is taken off for each group
/// that follows, so that there is only one way to write a number.
fn write_variable(w: &mut BitWriter, value: usize, count: u32) {
    if let Some(rest) = (value >> count).checked_sub(1) {
        write_groups(w, rest, count);
    }
    w.bits((value & ((1 << count) - 1)) as u32, count);
    w.flag(false);
}

/// Writes the groups in front of the last one.
fn write_groups(w: &mut BitWriter, value: usize, count: u32) {
    if let Some(rest) = (value >> count).checked_sub(1) {
        write_groups(w, rest, count);
    }
    w.bits((value & ((1 << count) - 1)) as u32, count);
    w.flag(true);
}

#[cfg(test)]
mod tests {
    use super::super::tests::content;
    use super::*;

    /// Four messages: two for profile 8, and one for profile 5 and 7 each. They were made with the
    /// library of dovi_tool, and so were the messages for AV1 in the second file.
    const FILE: &[u8] = include_bytes!("../../../tests/data/dolby-vision.rpu");
    const EXPECTED: &[u8] = include_bytes!("../../../tests/data/dolby-vision.t35");

    #[test]
    fn messages_are_put_into_another_envelope() {
        let metadata = DolbyVision::from_rpu(FILE).unwrap();
        assert_eq!((metadata.frames(), metadata.profile()), (4, Some(8)));
        let mut all = Vec::new();
        for number in 0..4 {
            let (&kind, message) = content(metadata.units.get(number)).split_first().unwrap();
            assert_eq!(kind, 4);
            all.extend_from_slice(message);
        }
        assert!(all == EXPECTED);

        let profiles = split(FILE).map(|data| DolbyVision::from_rpu(data).unwrap().profile());
        assert!(profiles.eq([8, 8, 5, 7].map(Some)));
        // Short codes, and units with their header
        let units = split(FILE).flat_map(|data| [&[0, 0, 1, 0x7c, 1], data].concat());
        assert_eq!(DolbyVision::from_rpu(&units.collect::<Vec<u8>>()), Ok(metadata));
    }

    #[test]
    fn damaged_files() {
        let last = FILE.len() - 1;
        for file in [&[][..], &[0; 9], b"G@", &FILE[..last], &FILE[1..last], &[FILE, &[7]].concat()]
        {
            assert!(DolbyVision::from_rpu(file).is_err());
        }
        for place in [4, 30, 700, last] {
            let mut file = FILE.to_vec();
            file[place] ^= 4;
            assert!(DolbyVision::from_rpu(&file).is_err(), "{place}");
        }
    }

    #[test]
    fn numbers_of_any_size() {
        // The last two are from the tests of dovi_tool.
        for (value, expected) in
            [(0, &[0, 0][..]), (255, &[255, 0]), (256, &[0, 0x80, 0]), (58472, &[227, 180, 0])]
        {
            let mut w = BitWriter::default();
            write_variable(&mut w, value, 8);
            assert_eq!(w.finish(), expected);
        }
        let mut w = BitWriter::default();
        write_variable(&mut w, 256 + (1 << 16), 8);
        let mut r = BitReader::new(&[0, 0x80, 0x40, 0]);
        assert_eq!(BitReader::new(&w.finish()).bits(27), r.bits(27));
    }
}
