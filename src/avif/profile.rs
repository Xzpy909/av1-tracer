//! Reads ICC color profiles that consist of three colors and three curves, or of a few numbers.

use super::boxes::Reader;
use super::light::{inverse, Curve};
use crate::header::ColorInfo;

/// Red, green and blue in the color space of profiles (XYZ), for sRGB, Display P3 and BT.2020.
const PRIMARIES: [(u8, [[f64; 3]; 3]); 3] = [
    (1, [[0.4361, 0.2225, 0.0139], [0.3851, 0.7169, 0.0971], [0.1431, 0.0606, 0.7141]]),
    (12, [[0.5151, 0.2412, -0.0011], [0.2920, 0.6922, 0.0419], [0.1571, 0.0666, 0.7841]]),
    (9, [[0.6735, 0.2790, -0.0019], [0.1657, 0.6753, 0.0300], [0.1251, 0.0456, 0.7969]]),
];

/// Changes colors for the white of profiles (D50) to those for the usual white of screens (D65),
/// with the method that profiles use for this (Bradford).
const TO_D65: [[f64; 3]; 3] = [
    [0.9555766, -0.0230393, 0.0631636],
    [-0.0282895, 1.0099416, 0.0210077],
    [0.0122982, -0.0204830, 1.3299098],
];

/// A profile for red, green and blue without any tables for whole colors.
#[derive(Clone, Debug)]
pub(super) struct Profile {
    /// The matrix that turns light into the colors of the CIE (XYZ), for the usual white (D65).
    pub to_xyz: [[f64; 3]; 3],
    pub curves: [Curve; 3],
}

impl Profile {
    /// Gives nothing for other kinds of profiles, and for damaged ones.
    pub fn parse(profile: &[u8]) -> Option<Self> {
        let (colors, curves) = colors_and_curves(profile)?;
        let to_xyz = TO_D65
            .map(|row| colors.map(|color| row.iter().zip(color).map(|(a, b)| a * b).sum::<f64>()));
        // Without a usable inverse, there is no way back from other colors.
        let factors = inverse(&to_xyz);
        let is_usable = factors.as_flattened().iter().all(|factor| factor.abs() < 1000.0);
        is_usable.then_some(Profile { to_xyz, curves })
    }
}

/// The colors of a profile, if a few numbers say the same. These can be in the profile itself, which
/// is usual for HDR. Otherwise, it needs known primaries and the transfer function of sRGB. This
/// covers the profiles of most photos.
pub(super) fn find_color(profile: &[u8]) -> Option<ColorInfo> {
    if let Some(&[primaries, transfer, ..]) =
        find_tag(profile, b"cicp").and_then(|tag| tag.strip_prefix(b"cicp\0\0\0\0"))
    {
        // 2 stands for something unknown.
        if profile.get(16..20)? == b"RGB " && primaries != 2 && transfer != 2 {
            return Some(ColorInfo { primaries, transfer, ..ColorInfo::SRGB });
        }
    }
    let (colors, curves) = colors_and_curves(profile)?;
    if !curves.iter().all(is_srgb) {
        return None;
    }
    let is_close = |expected: &[[f64; 3]; 3]| {
        let pairs = colors.as_flattened().iter().zip(expected.as_flattened());
        pairs.into_iter().all(|(a, b)| (a - b).abs() < 0.002)
    };
    let (primaries, _) = PRIMARIES.iter().find(|(_, expected)| is_close(expected))?;
    Some(ColorInfo { primaries: *primaries, ..ColorInfo::SRGB })
}

fn find_tag<'a>(profile: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    let mut r = Reader::new(profile.get(128..)?);
    for _ in 0..r.u32().ok()?.min(100) {
        let (kind, start, size) = (r.kind().ok()?, r.u32().ok()?, r.u32().ok()?);
        if &kind == name {
            return profile.get(start as usize..)?.get(..size as usize);
        }
    }
    None
}

/// Red, green and blue in the color space of profiles, and their curves.
fn colors_and_curves(profile: &[u8]) -> Option<([[f64; 3]; 3], [Curve; 3])> {
    if profile.get(16..24)? != b"RGB XYZ " {
        return None;
    }
    if find_tag(profile, b"A2B0").is_some() || find_tag(profile, b"A2B1").is_some() {
        // Tables count more than the numbers here.
        return None;
    }
    let color = |name| {
        let mut r = Reader::new(find_tag(profile, name)?.strip_prefix(b"XYZ \0\0\0\0")?);
        Some([fixed(&mut r)?, fixed(&mut r)?, fixed(&mut r)?])
    };
    let curve = |name| parse_curve(find_tag(profile, name)?);
    Some((
        [color(b"rXYZ")?, color(b"gXYZ")?, color(b"bXYZ")?],
        [curve(b"rTRC")?, curve(b"gTRC")?, curve(b"bTRC")?],
    ))
}

/// A number with 16 bits after the point.
fn fixed(r: &mut Reader) -> Option<f64> {
    Some(f64::from(r.u32().ok()? as i32) / 65536.0)
}

fn parse_curve(data: &[u8]) -> Option<Curve> {
    let mut r = Reader::new(data.get(8..)?);
    // The names of the numbers are those of the standard.
    let [gamma, a, b, c, d, e, f] = match &data[..4] {
        b"para" => {
            let kind = r.u16().ok()?;
            r.u16().ok()?;
            let count = *[1, 3, 4, 5, 7].get(usize::from(kind))?;
            let mut values = [0.0; 7];
            for value in &mut values[..count] {
                *value = fixed(&mut r)?;
            }
            let [gamma, a, b, c, ..] = values;
            match kind {
                0 => [gamma, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                1 | 2 if a > 0.0 => [gamma, a, b, 0.0, -b / a, c, c],
                _ => values,
            }
        }
        b"curv" => match r.u32().ok()? as usize {
            0 => [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            1 => [f64::from(r.u16().ok()?) / 256.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            count => {
                let values = r.rest().get(..count.checked_mul(2)?)?.chunks_exact(2);
                let table: Vec<_> = values
                    .map(|bytes| f32::from(u16::from_be_bytes([bytes[0], bytes[1]])) / 65535.0)
                    .collect();
                return table.is_sorted().then_some(Curve::Table(table));
            }
        },
        _ => return None,
    };
    let is_rising = gamma > 0.0 && a > 0.0 && c >= 0.0;
    let [gamma, scale, offset, slope, start, high, low] =
        [gamma, a, b, c, d, e, f].map(|value| value as f32);
    is_rising.then_some(Curve::Power { gamma, scale, offset, high, start, slope, low })
}

/// Whether a curve is close to that of sRGB.
fn is_srgb(curve: &Curve) -> bool {
    (0..=32).all(|i| {
        let sample = i as f32 / 32.0;
        let expected = match sample <= 0.04045 {
            true => sample / 12.92,
            false => ((sample + 0.055) / 1.055).powf(2.4),
        };
        (curve.decode(sample) - expected).abs() < 0.002
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Makes a small profile with the primaries at a place in the list above.
    pub fn profile(primaries: usize, gamma: f64) -> Vec<u8> {
        let number = |value: f64| ((value * 65536.0).round() as i32).to_be_bytes();
        let mut tags: Vec<(&[u8; 4], Vec<u8>)> = Vec::new();
        for (name, color) in [b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().zip(PRIMARIES[primaries].1) {
            tags.push((name, [&b"XYZ \0\0\0\0"[..], &color.map(number).concat()].concat()));
        }
        for name in [b"rTRC", b"gTRC", b"bTRC"] {
            let values = [gamma, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045];
            let values = values.map(number).concat();
            tags.push((name, [&b"para\0\0\0\0\0\x03\0\0"[..], &values].concat()));
        }
        let mut profile = vec![0; 128];
        profile[16..24].copy_from_slice(b"RGB XYZ ");
        profile.extend((tags.len() as u32).to_be_bytes());
        let mut place = 132 + 12 * tags.len();
        for (name, content) in &tags {
            profile.extend(*name);
            profile.extend((place as u32).to_be_bytes());
            profile.extend((content.len() as u32).to_be_bytes());
            place += content.len();
        }
        tags.iter().for_each(|(_, content)| profile.extend(content));
        profile
    }

    #[test]
    fn known_profiles() {
        for (i, (primaries, _)) in PRIMARIES.iter().enumerate() {
            let color = find_color(&profile(i, 2.4)).unwrap();
            assert_eq!((color.primaries, color.transfer), (*primaries, 13));
            assert_eq!(find_color(&profile(i, 2.2)), None);
        }
        let profile = profile(0, 2.4);
        for end in 0..profile.len() {
            assert_eq!(find_color(&profile[..end]), None);
        }
    }
}
