//! Writes the parts of the stream that are not arithmetic coded: headers and sizes.

use crate::obu::ObuKind;

/// Writes bits from the highest to the lowest bit of each byte.
#[derive(Default)]
pub(super) struct BitWriter {
    bytes: Vec<u8>,
    /// How many bits of the last byte are not used yet.
    free: u32,
}

impl BitWriter {
    pub fn flag(&mut self, value: bool) {
        if self.free == 0 {
            self.bytes.push(0);
            self.free = 8;
        }
        self.free -= 1;
        if let Some(byte) = self.bytes.last_mut() {
            *byte |= u8::from(value) << self.free;
        }
    }

    /// An unsigned number of `count` bits, at most 32.
    pub fn bits(&mut self, value: u32, count: u32) {
        debug_assert!(count == 32 || value >> count == 0, "{value} needs more than {count} bits");
        for i in (0..count).rev() {
            self.flag(value >> i & 1 == 1);
        }
    }

    /// A signed number of `count` bits.
    pub fn signed(&mut self, value: i32, count: u32) {
        debug_assert!(value >= -1 << (count - 1) && value < 1 << (count - 1));
        self.bits(value as u32 & ((1 << count) - 1), count);
    }

    /// Whether the last byte is full.
    pub fn is_aligned(&self) -> bool {
        self.free == 0
    }

    /// Fills up the last byte with zeros.
    pub fn align(&mut self) {
        self.free = 0;
    }

    /// A number below `limit`. The first ones need one bit less.
    pub fn below(&mut self, value: u32, limit: u32) {
        let width = 32 - limit.leading_zeros();
        let short = (1 << width) - limit;
        if value < short {
            self.bits(value, width - 1);
        } else {
            self.bits(value + short, width);
        }
    }

    /// How many bits there are.
    pub fn count(&self) -> usize {
        8 * self.bytes.len() - self.free as usize
    }

    /// The bytes. The last one is filled up with zeros.
    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }

    /// Ends the header of a unit that has nothing behind it: with a one, and zeros after it.
    pub fn finish_with_one(mut self) -> Vec<u8> {
        self.flag(true);
        self.bytes
    }
}

/// Adds a unit of the stream (OBU) with its header and its size.
pub(super) fn write_obu(kind: ObuKind, payload: &[u8], output: &mut Vec<u8>) {
    let number = match kind {
        ObuKind::SequenceHeader => 1,
        ObuKind::TemporalDelimiter => 2,
        ObuKind::FrameHeader => 3,
        ObuKind::TileGroup => 4,
        ObuKind::Metadata => 5,
        ObuKind::Frame => 6,
        ObuKind::RedundantFrameHeader => 7,
        ObuKind::TileList => 8,
        ObuKind::Other => 15,
    };
    output.push(number << 3 | 2);
    let mut size = payload.len();
    while size >= 0x80 {
        output.push(size as u8 | 0x80);
        size >>= 7;
    }
    output.push(size as u8);
    output.extend_from_slice(payload);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::obu::read_obu;

    #[test]
    fn numbers_can_be_read_again() {
        let mut writer = BitWriter::default();
        writer.bits(5, 3);
        writer.signed(-3, 7);
        writer.flag(true);
        writer.bits(u32::MAX - 1, 32);
        writer.signed(63, 7);
        let bytes = writer.finish_with_one();
        assert_eq!(bytes.len(), 7);
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.bits(3), Ok(5));
        assert_eq!(reader.signed(7), Ok(-3));
        assert_eq!(reader.flag(), Ok(true));
        assert_eq!(reader.bits(32), Ok(u32::MAX - 1));
        assert_eq!(reader.signed(7), Ok(63));
        assert_eq!(reader.bits(6), Ok(0b10_0000));
    }

    #[test]
    fn units_can_be_read_again() {
        for size in [0, 1, 127, 128, 20_000] {
            let payload = vec![7; size];
            let mut data = Vec::new();
            write_obu(ObuKind::Frame, &payload, &mut data);
            write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
            let (obu, rest) = read_obu(&data).unwrap();
            assert_eq!((obu.kind, obu.payload), (ObuKind::Frame, &payload[..]));
            let (obu, rest) = read_obu(rest).unwrap();
            assert_eq!((obu.kind, obu.payload), (ObuKind::TemporalDelimiter, &[][..]));
            assert!(rest.is_empty());
        }
    }
}
