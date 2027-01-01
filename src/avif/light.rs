//! Turning samples into amounts of light and back, and changing the color primaries.
//!
//! A value of 1 is the white of a normal screen. Pictures for HDR screens go beyond it.

use super::profile::Profile;
use crate::header::ColorInfo;
use std::sync::Arc;

/// How bright white is in PQ and HLG, in candela per square meter (ITU-R BT.2408).
const WHITE: f32 = 203.0;
/// The brightest value of PQ, and that of HLG on the usual screen for it.
const PQ_PEAK: f32 = 10000.0;
const HLG_PEAK: f32 = 1000.0;
/// By how much a screen for HLG raises the contrast.
const HLG_GAMMA: f32 = 1.2;

/// How samples from 0 to 1 depend on the light.
#[derive(Clone, Debug, PartialEq)]
enum Transfer {
    Bt709,
    Srgb,
    Gamma22,
    Gamma28,
    Linear,
    Pq,
    Hlg,
    /// Curves for red, green and blue.
    Curves(Arc<[Curve; 3]>),
}

/// A curve of an ICC profile, which gives the light for a sample. Both go from 0 to 1.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Curve {
    /// `(scale * sample + offset) ^ gamma + high` from `start` on, and `slope * sample + low` below.
    Power { gamma: f32, scale: f32, offset: f32, high: f32, start: f32, slope: f32, low: f32 },
    /// The light for samples with the same distance from each other. It never gets less.
    Table(Vec<f32>),
}

impl Curve {
    pub fn decode(&self, sample: f32) -> f32 {
        let light = match self {
            &Curve::Power { gamma, scale, offset, high, start, .. } if sample >= start => {
                (scale * sample + offset).max(0.0).powf(gamma) + high
            }
            Curve::Power { slope, low, .. } => slope * sample + low,
            Curve::Table(table) => {
                let place = sample * (table.len() - 1) as f32;
                let first = place as usize;
                let next = table[(first + 1).min(table.len() - 1)];
                table[first] + (next - table[first]) * place.fract()
            }
        };
        light.clamp(0.0, 1.0)
    }

    /// The opposite of [`Curve::decode`].
    fn encode(&self, light: f32) -> f32 {
        let sample = match self {
            &Curve::Power { gamma, scale, offset, high, start, slope, low } => {
                let upper = ((light - high).max(0.0).powf(1.0 / gamma) - offset) / scale;
                if upper >= start || slope <= 0.0 {
                    upper.max(start)
                } else {
                    // There can be a small gap between both parts.
                    ((light - low) / slope).min(start)
                }
            }
            Curve::Table(table) => {
                let next = table.partition_point(|&value| value < light).min(table.len() - 1);
                let first = next.saturating_sub(1);
                let step = table[next] - table[first];
                let share = if step > 0.0 { (light - table[first]) / step } else { 0.0 };
                (first as f32 + share.clamp(0.0, 1.0)) / (table.len() - 1) as f32
            }
        };
        sample.clamp(0.0, 1.0)
    }
}

/// What a [`ColorInfo`] or an ICC profile says about light.
#[derive(Clone, Debug)]
pub(crate) struct Light {
    transfer: Transfer,
    /// The matrix that turns light into the colors of the CIE (XYZ), with the usual white (D65).
    to_xyz: [[f64; 3]; 3],
}

impl Light {
    /// Gives nothing for colors that are not known here. Without information, they are those of
    /// normal screens.
    pub fn new(color: &ColorInfo) -> Option<Self> {
        let transfer = match color.transfer {
            1 | 6 | 14 | 15 => Transfer::Bt709,
            2 | 13 => Transfer::Srgb,
            4 => Transfer::Gamma22,
            5 => Transfer::Gamma28,
            8 => Transfer::Linear,
            16 => Transfer::Pq,
            18 => Transfer::Hlg,
            _ => return None,
        };
        let primaries = if color.primaries == 2 { 1 } else { color.primaries };
        Some(Light { transfer, to_xyz: to_xyz(chromaticities(primaries)?) })
    }

    /// Uses the numbers of an ICC profile.
    pub(super) fn from_profile(profile: Profile) -> Self {
        Light { transfer: Transfer::Curves(Arc::new(profile.curves)), to_xyz: profile.to_xyz }
    }

    /// The light for a sample of a channel from 0 to 1. HLG also needs [`Light::finish`].
    fn decode(&self, channel: usize, sample: f32) -> f32 {
        match &self.transfer {
            Transfer::Bt709 if sample < 0.081 => sample / 4.5,
            Transfer::Bt709 => ((sample + 0.099) / 1.099).powf(1.0 / 0.45),
            Transfer::Srgb if sample <= 0.04045 => sample / 12.92,
            Transfer::Srgb => ((sample + 0.055) / 1.055).powf(2.4),
            Transfer::Gamma22 => sample.powf(2.2),
            Transfer::Gamma28 => sample.powf(2.8),
            Transfer::Linear => sample,
            Transfer::Pq => {
                let power = sample.powf(32.0 / 2523.0);
                let ratio =
                    (power - 107.0 / 128.0).max(0.0) / (2413.0 / 128.0 - 2392.0 / 128.0 * power);
                ratio.powf(8192.0 / 1305.0) * (PQ_PEAK / WHITE)
            }
            Transfer::Hlg if sample <= 0.5 => sample * sample / 3.0,
            Transfer::Hlg => (((sample - 0.559_910_7) / 0.178_832_77).exp() + 0.284_668_92) / 12.0,
            Transfer::Curves(curves) => curves[channel].decode(sample),
        }
    }

    /// The opposite of [`Light::decode`].
    fn encode(&self, channel: usize, light: f32) -> f32 {
        let light = light.max(0.0);
        let sample = match &self.transfer {
            Transfer::Bt709 if light < 0.018 => light * 4.5,
            Transfer::Bt709 => 1.099 * light.powf(0.45) - 0.099,
            Transfer::Srgb if light <= 0.003_130_8 => light * 12.92,
            Transfer::Srgb => 1.055 * light.powf(1.0 / 2.4) - 0.055,
            Transfer::Gamma22 => light.powf(1.0 / 2.2),
            Transfer::Gamma28 => light.powf(1.0 / 2.8),
            Transfer::Linear => light,
            Transfer::Pq => {
                let power = (light * (WHITE / PQ_PEAK)).min(1.0).powf(1305.0 / 8192.0);
                let ratio =
                    (107.0 / 128.0 + 2413.0 / 128.0 * power) / (1.0 + 2392.0 / 128.0 * power);
                ratio.powf(2523.0 / 32.0)
            }
            Transfer::Hlg if light <= 1.0 / 12.0 => (3.0 * light).sqrt(),
            Transfer::Hlg => 0.178_832_77 * (12.0 * light - 0.284_668_92).ln() + 0.559_910_7,
            Transfer::Curves(curves) => curves[channel].encode(light),
        };
        sample.min(1.0)
    }

    /// The light for all samples with a number of bits, for red, green and blue.
    pub fn tables(&self, bit_depth: u32) -> [Arc<[f32]>; 3] {
        let max = (1u32 << bit_depth) - 1;
        let table = |channel| -> Arc<[f32]> {
            (0..=max).map(|sample| self.decode(channel, sample as f32 / max as f32)).collect()
        };
        match self.transfer {
            Transfer::Curves(_) => [0, 1, 2].map(table),
            _ => {
                let table = table(0);
                [table.clone(), table.clone(), table]
            }
        }
    }

    /// Finishes a pixel whose samples were looked up in the table.
    #[inline]
    pub fn finish(&self, rgb: [f32; 3]) -> [f32; 3] {
        if self.transfer != Transfer::Hlg {
            return rgb;
        }
        // Screens for HLG make bright pixels brighter, but do not change their hue.
        let factor = luminance(rgb).powf(HLG_GAMMA - 1.0) * (HLG_PEAK / WHITE);
        rgb.map(|light| light * factor)
    }

    /// The samples from 0 to 1 for a pixel.
    #[inline]
    pub fn samples(&self, mut rgb: [f32; 3]) -> [f32; 3] {
        if self.transfer == Transfer::Hlg {
            rgb = rgb.map(|light| light.max(0.0) * (WHITE / HLG_PEAK));
            let factor = luminance(rgb).max(1e-6).powf(1.0 / HLG_GAMMA - 1.0);
            rgb = rgb.map(|light| light * factor);
        }
        let [red, green, blue] = rgb;
        [self.encode(0, red), self.encode(1, green), self.encode(2, blue)]
    }

    /// How much red, green and blue count for the brightness.
    pub fn weights(&self) -> [f32; 3] {
        self.to_xyz[1].map(|weight| weight as f32)
    }

    /// What to multiply colors with to get them with other primaries. Gives nothing if they are the
    /// same.
    pub fn conversion(&self, to: &Light) -> Option<Matrix> {
        (self.to_xyz != to.to_xyz).then(|| {
            let (from, to) = (self.to_xyz, inverse(&to.to_xyz));
            Matrix([0, 1, 2].map(|row| {
                [0, 1, 2]
                    .map(|column| (0..3).map(|i| to[row][i] * from[i][column]).sum::<f64>() as f32)
            }))
        })
    }

    /// Whether these primaries have more colors than others. It counts how far the most saturated
    /// colors of one are outside of the other.
    pub fn is_wider_than(&self, other: &Light) -> bool {
        let lowest = |matrix: Option<Matrix>| {
            let factors = matrix.iter().flat_map(|matrix| matrix.0.as_flattened());
            factors.fold(0.0, |lowest: f32, &factor| lowest.min(factor))
        };
        lowest(other.conversion(self)) > lowest(self.conversion(other))
    }
}

/// The brightness of a pixel in HLG, which always has the weights of BT.2020.
fn luminance([red, green, blue]: [f32; 3]) -> f32 {
    0.2627 * red + 0.678 * green + 0.0593 * blue
}

/// Changes the primaries of colors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Matrix([[f32; 3]; 3]);

impl Matrix {
    #[inline]
    pub fn apply(&self, [red, green, blue]: [f32; 3]) -> [f32; 3] {
        self.0.map(|[a, b, c]| a * red + b * green + c * blue)
    }
}

/// Where red, green and blue are in the diagram of all colors. Primaries with another white than
/// the usual one (D65) are left out, because colors would need another kind of conversion.
fn chromaticities(primaries: u8) -> Option<[[f64; 2]; 3]> {
    Some(match primaries {
        1 => [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
        5 => [[0.64, 0.33], [0.29, 0.60], [0.15, 0.06]],
        6 | 7 => [[0.63, 0.34], [0.31, 0.595], [0.155, 0.07]],
        9 => [[0.708, 0.292], [0.17, 0.797], [0.131, 0.046]],
        12 => [[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]],
        22 => [[0.63, 0.34], [0.295, 0.605], [0.155, 0.077]],
        _ => return None,
    })
}

/// The matrix that turns colors into those of the CIE (XYZ).
fn to_xyz(chromaticities: [[f64; 2]; 3]) -> [[f64; 3]; 3] {
    const WHITE: [f64; 2] = [0.3127, 0.329];
    let all = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
    let [red, green, blue] = chromaticities.map(all);
    let columns = [0, 1, 2].map(|i| [red[i], green[i], blue[i]]);
    let white = all(WHITE);
    let scale = inverse(&columns).map(|row| (0..3).map(|i| row[i] * white[i]).sum::<f64>());
    columns.map(|row| [0, 1, 2].map(|i| row[i] * scale[i]))
}

pub(super) fn inverse(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let minor = |row: usize, column: usize| {
        let (r, c) = ([(row + 1) % 3, (row + 2) % 3], [(column + 1) % 3, (column + 2) % 3]);
        m[r[0]][c[0]] * m[r[1]][c[1]] - m[r[0]][c[1]] * m[r[1]][c[0]]
    };
    let determinant: f64 = (0..3).map(|i| m[0][i] * minor(0, i)).sum();
    [0, 1, 2].map(|row| [0, 1, 2].map(|column| minor(column, row) / determinant))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn light(primaries: u8, transfer: u8) -> Light {
        Light::new(&ColorInfo { primaries, transfer, ..ColorInfo::SRGB }).unwrap()
    }

    fn is_close(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
    }

    #[test]
    fn known_values() {
        // From ITU-R BT.2408: white is at 58 % of PQ and 75 % of HLG.
        assert!((light(9, 16).decode(0, 0.5807) - 1.0).abs() < 0.002);
        assert!((light(9, 16).decode(0, 1.0) - 10000.0 / 203.0).abs() < 0.001);
        let hlg = light(9, 18);
        let white = hlg.finish([hlg.decode(0, 0.75); 3]);
        assert!(is_close(white, [1.0; 3], 0.005), "{white:?}");
        let peak = hlg.finish([hlg.decode(0, 1.0); 3]);
        assert!(is_close(peak, [1000.0 / 203.0; 3], 0.001), "{peak:?}");
        assert!((light(1, 13).decode(0, 0.5) - 0.21404).abs() < 0.0001);
        assert!((light(1, 1).decode(0, 0.5) - 0.2596).abs() < 0.0001);
    }

    #[test]
    fn there_and_back() {
        for transfer in [1, 4, 5, 8, 13, 16, 18] {
            let light = light(9, transfer);
            let [table, ..] = light.tables(10);
            for samples in [[0, 0, 0], [1023, 1023, 1023], [5, 300, 700], [1023, 2, 90]] {
                let rgb = light.finish(samples.map(|sample| table[sample]));
                let again = light.samples(rgb).map(|sample| (sample * 1023.0).round() as usize);
                assert_eq!(again, samples, "{transfer}");
            }
        }
    }

    #[test]
    fn primaries() {
        let [srgb, p3, bt2020] = [1, 12, 9].map(|primaries| light(primaries, 13));
        let red = srgb.conversion(&bt2020).unwrap().apply([1.0, 0.0, 0.0]);
        assert!(is_close(red, [0.6274, 0.0691, 0.0164], 0.0002), "{red:?}");
        let white = p3.conversion(&srgb).unwrap().apply([1.0; 3]);
        assert!(is_close(white, [1.0; 3], 0.0001), "{white:?}");
        assert!(is_close(srgb.weights(), [0.2126, 0.7152, 0.0722], 0.0001));
        assert!(srgb.conversion(&srgb).is_none());
        assert!(
            p3.is_wider_than(&srgb) && bt2020.is_wider_than(&p3) && bt2020.is_wider_than(&srgb)
        );
        assert!(!srgb.is_wider_than(&p3) && !srgb.is_wider_than(&srgb));
        assert!(Light::new(&ColorInfo { primaries: 8, ..ColorInfo::SRGB }).is_none());
        assert!(Light::new(&ColorInfo { transfer: 9, ..ColorInfo::SRGB }).is_none());
    }
}
