//! Recognizes ICC color profiles that say the same as a few numbers.

use super::boxes::Reader;
use crate::header::ColorInfo;

/// Red, green and blue in the color space of profiles (XYZ), for sRGB, Display P3 and BT.2020.
const PRIMARIES: [(u8, [[f64; 3]; 3]); 3] = [
    (1, [[0.4361, 0.2225, 0.0139], [0.3851, 0.7169, 0.0971], [0.1431, 0.0606, 0.7141]]),
    (12, [[0.5151, 0.2412, -0.0011], [0.2920, 0.6922, 0.0419], [0.1571, 0.0666, 0.7841]]),
    (9, [[0.6735, 0.2790, -0.0019], [0.1657, 0.6753, 0.0300], [0.1251, 0.0456, 0.7969]]),
];

/// The colors of a profile, if it has known primaries and the transfer function of sRGB. This covers
/// the profiles of most photos.
pub(super) fn find_color(profile: &[u8]) -> Option<ColorInfo> {
    if profile.get(16..24)? != b"RGB XYZ " {
        return None;
    }
    let tag = |name: &[u8; 4]| {
        let mut r = Reader::new(profile.get(128..)?);
        for _ in 0..r.u32().ok()?.min(100) {
            let (kind, start, size) = (r.kind().ok()?, r.u32().ok()?, r.u32().ok()?);
            if &kind == name {
                return profile.get(start as usize..)?.get(..size as usize);
            }
        }
        None
    };
    if tag(b"A2B0").is_some() || tag(b"A2B1").is_some() {
        // Tables count more than the numbers here.
        return None;
    }
    let mut colors = [[0.0; 3]; 3];
    for (color, name) in colors.iter_mut().zip([b"rXYZ", b"gXYZ", b"bXYZ"]) {
        let mut r = Reader::new(tag(name)?.strip_prefix(b"XYZ \0\0\0\0")?);
        for value in color {
            *value = fixed(&mut r)?;
        }
    }
    for name in [b"rTRC", b"gTRC", b"bTRC"] {
        if !is_srgb(tag(name)?)? {
            return None;
        }
    }
    let is_close = |expected: &[[f64; 3]; 3]| {
        let pairs = colors.as_flattened().iter().zip(expected.as_flattened());
        pairs.into_iter().all(|(a, b)| (a - b).abs() < 0.002)
    };
    let (primaries, _) = PRIMARIES.iter().find(|(_, expected)| is_close(expected))?;
    Some(ColorInfo { primaries: *primaries, ..ColorInfo::SRGB })
}

/// A number with 16 bits after the point.
fn fixed(r: &mut Reader) -> Option<f64> {
    Some(f64::from(r.u32().ok()? as i32) / 65536.0)
}

/// Whether a curve is close to that of sRGB.
fn is_srgb(curve: &[u8]) -> Option<bool> {
    let mut r = Reader::new(curve.get(8..)?);
    let is_close = |light: &dyn Fn(f64) -> Option<f64>| {
        (0..=32).try_fold(true, |is_close, i| {
            let sample = f64::from(i) / 32.0;
            let expected = match sample <= 0.04045 {
                true => sample / 12.92,
                false => ((sample + 0.055) / 1.055).powf(2.4),
            };
            Some(is_close && (light(sample)? - expected).abs() < 0.002)
        })
    };
    match &curve[..4] {
        b"para" => {
            let kind = r.u16().ok()?;
            r.u16().ok()?;
            if kind != 3 {
                return Some(false);
            }
            let mut values = [0.0; 5];
            for value in &mut values {
                *value = fixed(&mut r)?;
            }
            let [gamma, a, b, c, d] = values;
            is_close(&|sample| {
                Some(if sample >= d { (a * sample + b).powf(gamma) } else { c * sample })
            })
        }
        b"curv" => {
            let count = r.u32().ok()? as usize;
            if count < 16 {
                // Nothing, or a single power
                return Some(false);
            }
            let values = r.rest().get(..count.checked_mul(2)?)?;
            is_close(&|sample| {
                let place = sample * (count - 1) as f64;
                let value = |i: usize| {
                    let bytes = values.get(2 * i..2 * i + 2)?;
                    Some(f64::from(u16::from_be_bytes([bytes[0], bytes[1]])) / 65535.0)
                };
                let (low, high) = (value(place as usize)?, value(place.ceil() as usize)?);
                Some(low + (high - low) * place.fract())
            })
        }
        _ => Some(false),
    }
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
