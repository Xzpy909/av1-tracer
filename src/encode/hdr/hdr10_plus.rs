//! HDR10+ (SMPTE ST 2094-40): how bright each scene is, and how to show it on darker screens.

use super::json::{JsonReader, Result};
use super::{BitWriter, UnitList, Units};
use crate::error::EncodeError;

/// The HDR10+ metadata of a video.
///
/// The HDR10+ specification for AV1 asks for colors with BT.2020 and PQ, limited range, and a
/// [`MasteringDisplay`](super::MasteringDisplay).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hdr10Plus(pub(super) Units);

impl Hdr10Plus {
    /// Reads a JSON file, as `hdr10plus_tool` makes it. It has an entry for each frame.
    pub fn from_json(text: &str) -> Result<Self, EncodeError> {
        read_file(text).map_err(EncodeError::Invalid)
    }

    /// The number of frames that have metadata. If the video is longer, the last one counts for the
    /// rest.
    pub fn frames(&self) -> usize {
        self.0.len()
    }
}

fn read_file(text: &str) -> Result<Hdr10Plus> {
    let mut reader = JsonReader::new(text.trim_start_matches('\u{feff}'));
    let mut list = UnitList::default();
    reader.object(|name, reader| match name {
        "SceneInfo" => reader.list(|reader| {
            list.add(Facts::read(reader)?.message());
            Ok(())
        }),
        _ => reader.skip(),
    })?;
    reader.finish()?;
    list.finish().map(Hdr10Plus).ok_or("the JSON file has no HDR10+ metadata (SceneInfo)")
}

/// The brightness of colors can be up to 10000 candela per square meter. It is stored in tenths.
const MAX_LIGHT: u32 = 100_000;

/// What is known about a frame.
#[derive(Default)]
struct Facts {
    /// The brightness of the screen that the curve is for.
    target: u32,
    /// The largest values of red, green and blue.
    max_rgb: Vec<u32>,
    /// The average of the largest color of each pixel.
    average: Option<u32>,
    /// So many percent of the pixels are not brighter than a value.
    percents: Vec<u32>,
    values: Vec<u32>,
    curve: Option<Curve>,
}

/// How to make bright parts darker: a line up to the knee, and a Bézier curve behind it.
#[derive(Default)]
struct Curve {
    knee: [Option<u32>; 2],
    anchors: Vec<u32>,
}

impl Facts {
    fn read(reader: &mut JsonReader) -> Result<Self> {
        let mut facts = Facts::default();
        let mut windows = 1;
        reader.object(|name, reader| {
            match name {
                "TargetedSystemDisplayMaximumLuminance" => facts.target = reader.number(10_000)?,
                "NumberOfWindows" => windows = reader.number(3)?,
                "LuminanceParameters" => facts.read_light(reader)?,
                "BezierCurveData" => facts.curve = Some(Curve::read(reader)?),
                _ => reader.skip()?,
            }
            Ok(())
        })?;
        if windows != 1 {
            return Err("HDR10+ metadata with several windows is not supported");
        }
        // There are 4 bits for the number of values.
        let count = facts.percents.len();
        if facts.max_rgb.len() != 3 || facts.average.is_none() || count != facts.values.len() {
            return Err("the HDR10+ metadata of a frame is incomplete");
        }
        if !(1..16).contains(&count) {
            return Err("the HDR10+ metadata of a frame has a wrong number of percentiles");
        }
        Ok(facts)
    }

    fn read_light(&mut self, reader: &mut JsonReader) -> Result<()> {
        reader.object(|name, reader| {
            match name {
                "AverageRGB" => self.average = Some(reader.number(MAX_LIGHT)?),
                "MaxScl" => self.max_rgb = reader.numbers(MAX_LIGHT)?,
                "LuminanceDistributions" => reader.object(|name, reader| {
                    match name {
                        "DistributionIndex" => self.percents = reader.numbers(100)?,
                        "DistributionValues" => self.values = reader.numbers(MAX_LIGHT)?,
                        _ => reader.skip()?,
                    }
                    Ok(())
                })?,
                _ => reader.skip()?,
            }
            Ok(())
        })
    }

    /// The message of T.35.
    fn message(&self) -> BitWriter {
        let mut w = BitWriter::default();
        w.bits(0xb5, 8); // itu_t_t35_country_code
        w.bits(0x3c, 16); // itu_t_t35_terminal_provider_code
        w.bits(1, 16); // itu_t_t35_terminal_provider_oriented_code
        w.bits(4, 8); // application_identifier
        w.bits(1, 8); // application_version
        w.bits(1, 2); // num_windows
        w.bits(self.target, 27);
        w.flag(false); // targeted_system_display_actual_peak_luminance_flag
        self.max_rgb.iter().chain(&self.average).for_each(|&value| w.bits(value, 17));
        w.bits(self.percents.len() as u32, 4);
        for (&percent, &value) in self.percents.iter().zip(&self.values) {
            w.bits(percent, 7);
            w.bits(value, 17);
        }
        w.bits(0, 10); // fraction_bright_pixels
        w.flag(false); // mastering_display_actual_peak_luminance_flag
        w.flag(self.curve.is_some());
        if let Some(Curve { knee, anchors }) = &self.curve {
            knee.iter().flatten().for_each(|&place| w.bits(place, 12));
            w.bits(anchors.len() as u32, 4);
            anchors.iter().for_each(|&anchor| w.bits(anchor, 10));
        }
        w.flag(false); // color_saturation_mapping_flag
        w
    }
}

impl Curve {
    fn read(reader: &mut JsonReader) -> Result<Self> {
        let mut curve = Curve::default();
        reader.object(|name, reader| {
            match name {
                "KneePointX" => curve.knee[0] = Some(reader.number(4095)?),
                "KneePointY" => curve.knee[1] = Some(reader.number(4095)?),
                "Anchors" => curve.anchors = reader.numbers(1023)?,
                _ => reader.skip()?,
            }
            Ok(())
        })?;
        if curve.knee.contains(&None) || curve.anchors.len() > 15 {
            return Err("the curve in the HDR10+ metadata of a frame is damaged");
        }
        Ok(curve)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::content;
    use super::*;

    const FILE: &str = r#"{
        "JSONInfo": { "HDR10plusProfile": "B", "Version": "1.0" },
        "SceneInfo": [
            {
                "BezierCurveData": {
                    "Anchors": [265, 666, 741, 800, 848, 887, 920, 945, 957],
                    "KneePointX": 17,
                    "KneePointY": 64
                },
                "LuminanceParameters": {
                    "AverageRGB": 1037,
                    "LuminanceDistributions": {
                        "DistributionIndex": [1, 5, 10, 25, 50, 75, 90, 95, 99],
                        "DistributionValues": [3, 14024, 43, 56, 219, 1036, 2714, 4668, 14445]
                    },
                    "MaxScl": [17830, 16895, 14252]
                },
                "NumberOfWindows": 1,
                "TargetedSystemDisplayMaximumLuminance": 500,
                "SceneFrameIndex": 0,
                "SceneId": 0,
                "SequenceFrameIndex": 0
            },
            {
                "LuminanceParameters": {
                    "AverageRGB": 7,
                    "LuminanceDistributions": {
                        "DistributionIndex": [1, 99],
                        "DistributionValues": [0, 100000]
                    },
                    "MaxScl": [1, 2, 3]
                },
                "NumberOfWindows": 1,
                "TargetedSystemDisplayMaximumLuminance": 0
            }
        ],
        "ToolInfo": { "Tool": "hdr10plus_tool", "Version": "1.0" }
    }"#;

    /// What the library of hdr10plus_tool 2.1.5 makes of the same numbers, behind the kind of the unit.
    const EXPECTED: [&[u8]; 2] = [
        &[
            4, 181, 0, 60, 0, 1, 4, 1, 64, 0, 15, 160, 139, 76, 65, 255, 27, 214, 1, 3, 100, 8, 0,
            12, 40, 219, 32, 80, 0, 172, 200, 0, 225, 144, 3, 110, 88, 16, 50, 208, 42, 106, 248,
            72, 243, 24, 225, 180, 0, 64, 68, 16, 37, 9, 166, 174, 92, 131, 80, 221, 249, 142, 199,
            189, 0,
        ],
        &[
            4, 181, 0, 60, 0, 1, 4, 1, 64, 0, 0, 0, 0, 2, 0, 2, 0, 1, 128, 1, 200, 8, 0, 3, 30, 26,
            128, 0, 0,
        ],
    ];

    #[test]
    fn frames_get_their_metadata() {
        let metadata = Hdr10Plus::from_json(FILE).unwrap();
        assert_eq!(metadata.frames(), 2);
        assert_eq!([0, 1].map(|number| content(metadata.0.get(number))), EXPECTED);
        assert_eq!(Hdr10Plus::from_json(&format!("\u{feff}{FILE}")), Ok(metadata));
    }

    #[test]
    fn wrong_files() {
        for (from, to) in [
            (FILE, ""),
            (FILE, "{}"),
            ("SceneInfo", "Scenes"),
            ("AverageRGB", "Average"),
            ("KneePointY", "Knee"),
            ("17830, ", ""),
            ("[1, 5,", "[5,"),
            ("[1, 5,", "[101, 5,"),
            ("14024", "100001"),
            ("[265", "[1024"),
            ("Windows\": 1", "Windows\": 2"),
            ("500", "50000"),
            ("\"1.0\" }\n    }", "\"1.0\" }"),
        ] {
            let text = FILE.replacen(from, to, 1);
            assert!(text != FILE && Hdr10Plus::from_json(&text).is_err(), "{to}");
        }
    }
}
