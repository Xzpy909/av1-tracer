//! What HDR10 says about a whole video: the screen that it was made on, and its brightest parts.

use super::{write_metadata, BitWriter, Kind};
use crate::error::EncodeError;
use std::str::FromStr;

/// The screen that a video was made on (SMPTE ST 2086). Screens that are not as good can adapt the
/// colors with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MasteringDisplay {
    /// Where red, green, blue and white are in the diagram of all colors, in 1/65536.
    colors: [[u16; 2]; 4],
    /// In 1/256 candela per square meter.
    max_luminance: u32,
    /// In 1/16384 candela per square meter.
    min_luminance: u32,
}

impl MasteringDisplay {
    /// Describes a screen by the places of red, green, blue and white in the diagram of all colors
    /// (CIE 1931 x and y), and the brightness of the darkest and the brightest pixels in candela per
    /// square meter.
    ///
    /// ```
    /// use av1_tracer::MasteringDisplay;
    ///
    /// // A screen with the colors of Display P3
    /// let colors = [[0.68, 0.32], [0.265, 0.69], [0.15, 0.06], [0.3127, 0.329]];
    /// let display = MasteringDisplay::new(colors, 0.0001, 1000.0)?;
    ///
    /// // The same as text, as x265 and SVT-AV1 write it
    /// let text = "G(0.265,0.69)B(0.15,0.06)R(0.68,0.32)WP(0.3127,0.329)L(1000,0.0001)";
    /// assert_eq!(text.parse(), Ok(display));
    /// let text = "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)";
    /// assert_eq!(text.parse(), Ok(display));
    /// # Ok::<(), av1_tracer::EncodeError>(())
    /// ```
    pub fn new(
        colors: [[f64; 2]; 4],
        min_luminance: f64,
        max_luminance: f64,
    ) -> Result<Self, EncodeError> {
        // This also finds numbers that are not a number.
        if !colors.as_flattened().iter().all(|place| (0.0..1.0).contains(place)) {
            return Err(EncodeError::Invalid("the colors of a screen must be from 0 to 1"));
        }
        if !(0.0..=10_000.0).contains(&max_luminance)
            || !(0.0..max_luminance).contains(&min_luminance)
        {
            return Err(EncodeError::Invalid(
                "a screen must be brighter than its black, and have at most 10000 cd/m²",
            ));
        }
        Ok(MasteringDisplay {
            colors: colors.map(|place| place.map(|x| (x * 65536.0).round().min(65535.0) as u16)),
            max_luminance: (max_luminance * 256.0).round() as u32,
            min_luminance: (min_luminance * 16384.0).round() as u32,
        })
    }

    pub(super) fn write(&self, output: &mut Vec<u8>) {
        let mut content = BitWriter::default();
        for &number in self.colors.as_flattened() {
            content.bits(u32::from(number), 16);
        }
        content.bits(self.max_luminance, 32);
        content.bits(self.min_luminance, 32);
        write_metadata(Kind::MasteringDisplay, content, output);
    }
}

impl FromStr for MasteringDisplay {
    type Err = EncodeError;

    /// Reads the text that x265 and SVT-AV1 have for this. The numbers can also be those of HEVC,
    /// which are 50000 times as large for colors and 10000 times for the brightness.
    fn from_str(text: &str) -> Result<Self, EncodeError> {
        let [red, green, blue, white, light] = read_display(text).ok_or(EncodeError::Invalid(
            "a screen looks like G(0.265,0.69)B(0.15,0.06)R(0.68,0.32)WP(0.3127,0.329)L(1000,0.0001)",
        ))?;
        let colors = [red, green, blue, white];
        if colors.as_flattened().iter().any(|&place| place > 1.0) {
            let colors = colors.map(|place| place.map(|number| number / 50_000.0));
            return Self::new(colors, light[1] / 10_000.0, light[0] / 10_000.0);
        }
        Self::new(colors, light[1], light[0])
    }
}

/// Gives the numbers for red, green, blue, white and the brightness. They can have any order.
fn read_display(text: &str) -> Option<[[f64; 2]; 5]> {
    let mut found = [None; 5];
    let text: String = text.chars().filter(|letter| !letter.is_whitespace()).collect();
    for part in text.strip_suffix(')')?.split(')') {
        let (name, numbers) = part.split_once('(')?;
        let index = ["R", "G", "B", "WP", "L"].iter().position(|&known| known == name)?;
        let (first, second) = numbers.split_once(',')?;
        let is_new = found[index].replace([first.parse().ok()?, second.parse().ok()?]).is_none();
        if !is_new {
            return None;
        }
    }
    let [red, green, blue, white, light] = found;
    Some([red?, green?, blue?, white?, light?])
}

/// How bright a video gets (CTA-861.3). In both numbers, 0 stands for unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContentLight {
    /// The brightest pixel of all frames (MaxCLL), in candela per square meter.
    pub max_pixel: u16,
    /// The average of the brightest frame (MaxFALL), in candela per square meter.
    pub max_frame_average: u16,
}

impl ContentLight {
    pub(super) fn write(&self, output: &mut Vec<u8>) {
        let mut content = BitWriter::default();
        content.bits(u32::from(self.max_pixel), 16);
        content.bits(u32::from(self.max_frame_average), 16);
        write_metadata(Kind::ContentLight, content, output);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::content;
    use super::*;

    #[test]
    fn units_have_the_right_numbers() {
        let text = "G(0.265,0.690)B(0.15,0.06)R(0.68,0.32)WP(0.3127,0.329)L(1000,0.0001)";
        let mut data = Vec::new();
        text.parse::<MasteringDisplay>().unwrap().write(&mut data);
        // Red, green, blue, white, and the brightness
        let expected = [44564, 20972, 17367, 45220, 9830, 3932, 20493, 21561];
        let mut bytes: Vec<u8> = expected.iter().flat_map(|n: &u16| n.to_be_bytes()).collect();
        bytes.extend(256_000_u32.to_be_bytes());
        bytes.extend(2_u32.to_be_bytes());
        assert_eq!(content(&data), [&[2], &bytes[..]].concat());

        data.clear();
        ContentLight { max_pixel: 1000, max_frame_average: 400 }.write(&mut data);
        assert_eq!(data, [0x2a, 6, 1, 3, 0xe8, 1, 0x90, 0x80]);
    }

    #[test]
    fn wrong_screens() {
        let good = "R(0.68,0.32) G(0.265,0.69) B(0.15,0.06) WP(0.3127,0.329) L(1000,0.0001)";
        assert!(good.parse::<MasteringDisplay>().is_ok());
        for (from, to) in [
            (good, ""),
            ("G(0.265,0.69)", ""),
            ("G(", "R("),
            ("0.68", "x"),
            ("0.68", "NaN"),
            ("0.68", "-0.68"),
            ("0.68", "68000"),
            ("1000", "10001"),
            ("1000,", "0.00001,"),
            ("0.0001)", "0.0001"),
            ("0.0001", "inf"),
        ] {
            assert!(good.replacen(from, to, 1).parse::<MasteringDisplay>().is_err(), "{to}");
        }
    }
}
