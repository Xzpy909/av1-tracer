//! Reading the coefficients of a JPEG file (ITU-T T.81).

use super::headers::{is_alone, next_marker, segment, Frame};
use crate::avif::boxes::Reader;
use crate::error::{DecodeError, Result};

/// The coefficients of an 8x8 block, row by row.
pub(super) type Block = [i16; 64];

/// Progressive files have about 10 scans. With a huge number, a small file could take hours.
const MAX_SCANS: usize = 256;

/// The order in which coefficients are stored.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The code tables of the JPEG standard (ITU-T T.81, K.3), in the form of a file. Files without tables
/// use them, such as pictures from videos. The first two are for luma and the others for colors.
const USUAL_TABLES: &[u8] = &[
    0x00, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
    0x07, 0x08, 0x09, 0x0a, 0x0b, 0x10, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 0x01,
    0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22,
    0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24,
    0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29,
    0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a,
    0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a,
    0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a,
    0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8,
    0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6,
    0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3,
    0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
    0xfa, 0x01, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
    0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x11, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119,
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// All coefficients of an image.
pub(super) struct Coefficients {
    pub planes: Vec<Plane>,
}

/// The coefficients of a color plane.
pub(super) struct Plane {
    /// The size in samples.
    pub width: usize,
    pub height: usize,
    /// The number of blocks in each row. There can be more than the size needs.
    pub stride: usize,
    pub blocks: Vec<Block>,
    /// What to multiply the coefficients with, row by row.
    pub quantization: Option<[u16; 64]>,
}

/// What a scan is about.
struct Scan {
    /// For each plane its number, and those of its two tables.
    planes: Vec<(usize, usize, usize)>,
    /// The first and the last coefficient.
    first: usize,
    last: usize,
    /// Whether the coefficients get another bit. Otherwise they are new.
    is_refined: bool,
    /// How many of the lowest bits are still missing after this scan.
    shift: u32,
}

impl Coefficients {
    pub fn read(file: &[u8], frame: &Frame) -> Result<Self> {
        let [width, height] = [(frame.width, 0), (frame.height, 1)]
            .map(|(size, i)| size.div_ceil(8 * frame.max_blocks[i]));
        let planes = frame.components.iter().map(|component| {
            let size =
                |size: usize, i: usize| (size * component.blocks[i]).div_ceil(frame.max_blocks[i]);
            let stride = width * component.blocks[0];
            Plane {
                width: size(frame.width, 0),
                height: size(frame.height, 1),
                stride,
                blocks: vec![[0; 64]; stride * height * component.blocks[1]],
                quantization: None,
            }
        });
        let mut coefficients = Coefficients { planes: planes.collect() };

        let mut quantization = [None; 4];
        let mut tables = Tables::default();
        tables.read(Reader::new(USUAL_TABLES))?;
        let mut restart_interval = 0;
        let (mut place, mut scans) = (2, 0);
        while let Some((kind, start)) = next_marker(file, place) {
            place = start;
            if is_alone(kind) {
                continue;
            }
            if kind == 0xd9 {
                break;
            }
            let (content, end) = segment(file, start)?;
            place = end;
            let mut r = Reader::new(content);
            match kind {
                0xdb => {
                    while !r.is_empty() {
                        let (bits, number) = split(r.u8()?);
                        let table = quantization.get_mut(number).ok_or(DecodeError::Invalid(
                            "there are too many quantization tables",
                        ))?;
                        let table = table.insert([0; 64]);
                        for place in ZIGZAG {
                            table[usize::from(place)] =
                                if bits == 0 { r.u8()?.into() } else { r.u16()? };
                        }
                    }
                }
                0xc4 => tables.read(r)?,
                0xdd => restart_interval = usize::from(r.u16()?),
                0xda => {
                    scans += 1;
                    if scans > MAX_SCANS {
                        return Err(DecodeError::Unsupported("JPEG files with so many scans"));
                    }
                    let scan = Scan::read(&mut r, frame)?;
                    for &(plane, ..) in &scan.planes {
                        let table = quantization[frame.components[plane].table];
                        let plane = &mut coefficients.planes[plane];
                        plane.quantization = plane.quantization.or(table);
                    }
                    let mut bits = Bits::new(file, place);
                    coefficients.read_scan(&mut bits, &scan, frame, &tables, restart_interval)?;
                    place = bits.place;
                }
                _ => {}
            }
        }
        if coefficients.planes.iter().any(|plane| plane.quantization.is_none()) {
            return Err(DecodeError::Invalid("a color plane is missing"));
        }
        Ok(coefficients)
    }

    fn read_scan(
        &mut self,
        bits: &mut Bits,
        scan: &Scan,
        frame: &Frame,
        tables: &Tables,
        restart_interval: usize,
    ) -> Result<()> {
        let mut state = State { last: [0; 3], zero_blocks: 0 };
        // Each unit has some blocks of all planes. With a single plane, it is a block.
        let is_single = scan.planes.len() == 1;
        let units = match scan.planes[..] {
            [(plane, ..)] => {
                let plane = &self.planes[plane];
                [plane.width.div_ceil(8), plane.height.div_ceil(8)]
            }
            _ => [
                frame.width.div_ceil(8 * frame.max_blocks[0]),
                frame.height.div_ceil(8 * frame.max_blocks[1]),
            ],
        };
        let mut left = restart_interval;
        for unit_y in 0..units[1] {
            for unit_x in 0..units[0] {
                if restart_interval > 0 {
                    if left == 0 {
                        bits.restart()?;
                        state = State { last: [0; 3], zero_blocks: 0 };
                        left = restart_interval;
                    }
                    left -= 1;
                }
                for &(plane, dc, ac) in &scan.planes {
                    let blocks = if is_single { [1, 1] } else { frame.components[plane].blocks };
                    let codes = (tables.0[0][dc].as_ref(), tables.0[1][ac].as_ref());
                    let last = &mut state.last[plane];
                    let plane = &mut self.planes[plane];
                    for y in unit_y * blocks[1]..(unit_y + 1) * blocks[1] {
                        let start = y * plane.stride + unit_x * blocks[0];
                        for block in &mut plane.blocks[start..start + blocks[0]] {
                            let zero_blocks = &mut state.zero_blocks;
                            if frame.is_progressive {
                                read_part(bits, block, scan, codes, last, zero_blocks)?;
                            } else {
                                read_block(bits, block, codes, last)?;
                            }
                        }
                    }
                }
            }
            // Zeros follow after the end, so this is soon enough.
            bits.check()?;
        }
        bits.finish();
        Ok(())
    }
}

fn split(byte: u8) -> (usize, usize) {
    ((byte >> 4).into(), (byte & 15).into())
}

impl Scan {
    fn read(r: &mut Reader, frame: &Frame) -> Result<Self> {
        const WRONG: DecodeError = DecodeError::Invalid("a scan has a wrong format");
        let count = r.u8()?;
        let mut planes: Vec<(usize, usize, usize)> = Vec::new();
        for _ in 0..count {
            let (id, (dc, ac)) = (r.u8()?, split(r.u8()?));
            let plane = frame.components.iter().position(|component| component.id == id);
            let plane = plane.ok_or(WRONG)?;
            if dc > 3 || ac > 3 || planes.iter().any(|&(other, ..)| other == plane) {
                return Err(WRONG);
            }
            planes.push((plane, dc, ac));
        }
        let (first, last, (high, low)) = (r.u8()?.into(), r.u8()?.into(), split(r.u8()?));
        if planes.is_empty() {
            return Err(WRONG);
        }
        if !frame.is_progressive {
            return Ok(Scan { planes, first: 0, last: 63, is_refined: false, shift: 0 });
        }
        let is_dc = first == 0 && last == 0;
        let is_ac = first > 0 && first <= last && last < 64 && planes.len() == 1;
        if !(is_dc || is_ac) || low > 13 || high > 0 && high != low + 1 {
            return Err(WRONG);
        }
        Ok(Scan { planes, first, last, is_refined: high > 0, shift: low as u32 })
    }
}

/// What is known from the blocks before.
struct State {
    /// The last average of each plane.
    last: [i32; 3],
    /// How many more blocks have no new coefficients.
    zero_blocks: u32,
}

/// The tables for averages, and those for the other coefficients.
#[derive(Default)]
struct Tables([[Option<Codes>; 4]; 2]);

impl Tables {
    fn read(&mut self, mut r: Reader) -> Result<()> {
        while !r.is_empty() {
            let (class, number) = split(r.u8()?);
            let table = self.0.get_mut(class).and_then(|tables| tables.get_mut(number));
            let table = table.ok_or(DecodeError::Invalid("there are too many code tables"))?;
            *table = Some(Codes::read(&mut r)?);
        }
        Ok(())
    }
}

type TwoCodes<'a> = (Option<&'a Codes>, Option<&'a Codes>);

const NO_CODES: DecodeError = DecodeError::Invalid("a code table is missing");

/// Reads all coefficients of a block.
fn read_block(bits: &mut Bits, block: &mut Block, codes: TwoCodes, last: &mut i32) -> Result<()> {
    let (Some(dc), Some(ac)) = codes else { return Err(NO_CODES) };
    *last = last.wrapping_add(read_difference(bits, dc)?);
    block[0] = *last as i16;
    let mut i = 1;
    while i < 64 {
        let (zeros, size) = split(bits.symbol(ac)?);
        if size == 0 {
            if zeros < 15 {
                break;
            }
            i += 16;
            continue;
        }
        i += zeros;
        let place = *ZIGZAG.get(i).ok_or(TOO_MANY)?;
        block[usize::from(place)] = bits.signed(size as u32) as i16;
        i += 1;
    }
    Ok(())
}

const TOO_MANY: DecodeError = DecodeError::Invalid("a block has too many coefficients");

fn read_difference(bits: &mut Bits, dc: &Codes) -> Result<i32> {
    match bits.symbol(dc)? {
        size @ 0..=15 => Ok(bits.signed(size.into())),
        _ => Err(DecodeError::Invalid("the average of a block is too large")),
    }
}

/// Reads what a scan of a progressive file says about a block.
fn read_part(
    bits: &mut Bits,
    block: &mut Block,
    scan: &Scan,
    codes: TwoCodes,
    last: &mut i32,
    zero_blocks: &mut u32,
) -> Result<()> {
    let bit = 1i16 << scan.shift;
    if scan.first == 0 {
        if scan.is_refined {
            block[0] |= bit * bits.take(1) as i16;
        } else {
            *last = last.wrapping_add(read_difference(bits, codes.0.ok_or(NO_CODES)?)?);
            block[0] = (*last << scan.shift) as i16;
        }
        return Ok(());
    }
    let codes = codes.1.ok_or(NO_CODES)?;
    let mut i = scan.first;
    if *zero_blocks == 0 {
        while i <= scan.last {
            let (mut zeros, size) = split(bits.symbol(codes)?);
            let mut new = 0;
            if size > 0 {
                new = match scan.is_refined {
                    true if bits.take(1) == 1 => bit,
                    true => -bit,
                    false => (bits.signed(size as u32) << scan.shift) as i16,
                };
            } else if zeros < 15 {
                *zero_blocks = (1 << zeros) + bits.take(zeros as u32);
                break;
            }
            if !scan.is_refined {
                i += zeros;
                if new != 0 {
                    block[usize::from(*ZIGZAG.get(i).ok_or(TOO_MANY)?)] = new;
                }
                i += 1;
                continue;
            }
            // Only coefficients that are still zero count. The others get another bit on the way.
            while i <= scan.last {
                let value = &mut block[usize::from(ZIGZAG[i])];
                i += 1;
                if *value != 0 {
                    refine(bits, value, bit);
                } else if zeros == 0 {
                    *value = new;
                    break;
                } else {
                    zeros -= 1;
                }
            }
        }
    }
    if *zero_blocks > 0 {
        *zero_blocks -= 1;
        if scan.is_refined {
            for &place in ZIGZAG[..=scan.last].iter().skip(i) {
                let value = &mut block[usize::from(place)];
                if *value != 0 {
                    refine(bits, value, bit);
                }
            }
        }
    }
    Ok(())
}

/// Adds a lower bit to a coefficient, away from zero.
#[inline]
fn refine(bits: &mut Bits, value: &mut i16, bit: i16) {
    if bits.take(1) == 1 && *value & bit == 0 {
        *value = value.wrapping_add(if *value > 0 { bit } else { -bit });
    }
}

/// Codes with up to this many bits are looked up at once.
const FAST_BITS: u32 = 9;

/// A code table.
struct Codes {
    /// For all possible next bits the length of the code and its symbol, or 0 for longer codes.
    fast: [u16; 1 << FAST_BITS],
    /// For each length what is larger than all of its codes, if these have 16 bits.
    ends: [u32; 17],
    /// For each length what to add to a code to get the place of its symbol.
    offsets: [i32; 17],
    symbols: Vec<u8>,
}

impl Codes {
    fn read(r: &mut Reader) -> Result<Self> {
        let counts = r.bytes(16)?;
        let count = counts.iter().map(|&count| usize::from(count)).sum();
        if count > 256 {
            return Err(DecodeError::Invalid("a code table is too large"));
        }
        let symbols = r.bytes(count)?.to_vec();
        let mut codes =
            Codes { fast: [0; 1 << FAST_BITS], ends: [0; 17], offsets: [0; 17], symbols };
        let (mut code, mut place) = (0u32, 0usize);
        for (length, &count) in (1u32..).zip(counts) {
            let count = u32::from(count);
            codes.offsets[length as usize] = place as i32 - code as i32;
            if code + count > 1 << length {
                return Err(DecodeError::Invalid("a code table has too many codes"));
            }
            for _ in 0..count {
                if length <= FAST_BITS {
                    let shift = FAST_BITS - length;
                    let entry = (length as u16) << 8 | u16::from(codes.symbols[place]);
                    let start = (code << shift) as usize;
                    codes.fast[start..start + (1 << shift)].fill(entry);
                }
                code += 1;
                place += 1;
            }
            codes.ends[length as usize] = code << (16 - length);
            code <<= 1;
        }
        Ok(codes)
    }
}

/// Reads the bits of a scan.
struct Bits<'a> {
    file: &'a [u8],
    /// The next byte of the file.
    place: usize,
    /// The next bits, from the highest one on.
    buffer: u64,
    count: u32,
    /// How many of the bits at the end of the buffer are made up, because the scan has ended.
    made_up: u32,
}

impl<'a> Bits<'a> {
    fn new(file: &'a [u8], place: usize) -> Self {
        Bits { file, place, buffer: 0, count: 0, made_up: 0 }
    }

    /// Makes sure that there are at least 48 bits, which is enough for a symbol and its value.
    #[inline]
    fn fill(&mut self) {
        if self.count >= 48 {
            return;
        }
        while self.count <= 56 {
            let byte = match self.file.get(self.place) {
                Some(0xff) if self.file.get(self.place + 1) == Some(&0) => {
                    self.place += 2;
                    0xff
                }
                None | Some(0xff) => {
                    self.made_up += 8;
                    0
                }
                Some(&byte) => {
                    self.place += 1;
                    byte
                }
            };
            self.buffer |= u64::from(byte) << (56 - self.count);
            self.count += 8;
        }
    }

    /// Reads a number with up to 16 bits.
    #[inline]
    fn take(&mut self, count: u32) -> u32 {
        self.fill();
        // Two steps, because there may be no bits at all.
        let value = (self.buffer >> 1 >> (63 - count)) as u32;
        self.skip(count);
        value
    }

    #[inline]
    fn skip(&mut self, count: u32) {
        self.buffer <<= count;
        self.count -= count;
        // Bits that were made up have been used if fewer are left.
    }

    /// Reads a number whose sign is in its highest bit.
    #[inline]
    fn signed(&mut self, size: u32) -> i32 {
        let value = self.take(size) as i32;
        let is_negative = size > 0 && value >> (size - 1) == 0;
        if is_negative {
            value - (1 << size) + 1
        } else {
            value
        }
    }

    #[inline]
    fn symbol(&mut self, codes: &Codes) -> Result<u8> {
        self.fill();
        let entry = codes.fast[(self.buffer >> (64 - FAST_BITS)) as usize];
        if entry > 0 {
            self.skip(u32::from(entry >> 8));
            return Ok(entry as u8);
        }
        let next = (self.buffer >> 48) as u32;
        for length in FAST_BITS + 1..=16 {
            if next < codes.ends[length as usize] {
                self.skip(length);
                let place = (next >> (16 - length)) as i32 + codes.offsets[length as usize];
                return Ok(codes.symbols[place as usize]);
            }
        }
        Err(DecodeError::Invalid("a code is not in its table"))
    }

    /// Makes sure that the scan did not end too early.
    fn check(&self) -> Result<()> {
        match self.count < self.made_up {
            true => Err(DecodeError::Invalid("a scan ends too early")),
            false => Ok(()),
        }
    }

    /// Forgets the rest of the bits, and goes to the next marker.
    fn finish(&mut self) {
        while !matches!(self.file.get(self.place..self.place + 2), None | Some([0xff, 1..=0xfe])) {
            self.place += 1;
        }
        (self.buffer, self.count, self.made_up) = (0, 0, 0);
    }

    /// Goes on after a restart marker.
    fn restart(&mut self) -> Result<()> {
        self.check()?;
        self.finish();
        match self.file.get(self.place + 1) {
            Some(0xd0..=0xd7) => {
                self.place += 2;
                Ok(())
            }
            _ => Err(DecodeError::Invalid("a restart marker is missing")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_and_short_codes() {
        // The codes are 0, 10, and 1100 0000 000 with 11 bits.
        let mut counts = [0; 16];
        (counts[0], counts[1], counts[10]) = (1, 1, 1);
        let table = [&counts[..], &[7, 8, 9]].concat();
        let codes = Codes::read(&mut Reader::new(&table)).unwrap();
        let mut bits = Bits::new(&[0b0101_1000, 0b0000_0010, 0xff, 0xd9], 0);
        let symbols = [(); 5].map(|()| bits.symbol(&codes).unwrap());
        assert_eq!(symbols, [7, 8, 9, 8, 7]);
        assert_eq!(bits.check(), Err(DecodeError::Invalid("a scan ends too early")));
        let mut wrong = Bits::new(&[0xe0, 0], 0);
        assert!(wrong.symbol(&codes).is_err());
        // Three codes with one bit are too many.
        let mut counts = [0; 16];
        counts[0] = 3;
        assert!(Codes::read(&mut Reader::new(&[&counts[..], &[1, 2, 3]].concat())).is_err());
    }

    #[test]
    fn signed_numbers() {
        let mut bits = Bits::new(&[0b0110_0010, 0b1000_0000], 0);
        assert_eq!([1, 1, 2, 3, 0].map(|size| bits.signed(size)), [-1, 1, 2, -6, 0]);
    }
}
