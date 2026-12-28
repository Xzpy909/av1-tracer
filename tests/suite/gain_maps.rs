//! AVIF images with a version for HDR screens.

use crate::image_encoder::picture;
use av1_tracer::avif::{
    self, EncodeOptions, GainMap, GainMapOptions, Image, ImageProgress, Options, Pixels,
};
use av1_tracer::{ColorInfo, DecodeError, EncodeError};

/// Made with libavif: 80x60 pixels, turned by a quarter. The version for HDR screens is as bright as
/// the image at the left, and four times as bright at the right.
pub const GAIN_MAP: &[u8] = include_bytes!("../data/gain-map.avif");

/// The sample of PQ from 0 to 1 for an amount of light, where 1 is normal white.
pub fn pq(light: f64) -> f64 {
    let power = (light * 203.0 / 10000.0).powf(1305.0 / 8192.0);
    ((107.0 + 2413.0 * power) / (128.0 + 2392.0 * power)).powf(2523.0 / 32.0)
}

/// The light for a sample of sRGB with 8 bits.
pub fn light(sample: u8) -> f64 {
    let sample = f64::from(sample) / 255.0;
    if sample <= 0.04045 {
        sample / 12.92
    } else {
        ((sample + 0.055) / 1.055).powf(2.4)
    }
}

/// All samples from 0 to 1.
pub fn samples(image: &Image) -> Vec<f64> {
    let max = f64::from((1 << image.bit_depth) - 1);
    match &image.pixels {
        Pixels::U8(samples) => samples.iter().map(|&sample| f64::from(sample) / max).collect(),
        Pixels::U16(samples) => samples.iter().map(|&sample| f64::from(sample) / max).collect(),
    }
}

/// How much brighter the version for HDR screens is, as a power of two.
fn power(x: u32, width: u32) -> f64 {
    2.0 * f64::from(x) / f64::from(width - 1)
}

/// Makes a version for HDR screens with 10 bits. `strength` is 1 for the whole range.
fn brighter(image: &Image, strength: f64) -> Image {
    let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
    let channels = image.channels as usize;
    let brighter = samples.iter().enumerate().map(|(i, &sample)| {
        let x = (i / channels) as u32 % image.width;
        let value = match channels % 2 == 0 && i % channels == channels - 1 {
            true => f64::from(sample) / 255.0,
            false => pq(light(sample) * (strength * power(x, image.width)).exp2()),
        };
        (value * 1023.0).round() as u16
    });
    let pixels = Pixels::U16(brighter.collect());
    let color = ColorInfo { primaries: 1, ..ColorInfo::HDR };
    Image { bit_depth: 10, pixels, color, ..image.clone() }
}

/// Checks that the samples are close, on average and in the worst case.
fn check(image: &Image, expected: &Image, [average, worst]: [f64; 2], name: &str) {
    assert_eq!((image.width, image.height), (expected.width, expected.height), "{name}");
    assert_eq!(
        (image.channels, image.bit_depth),
        (expected.channels, expected.bit_depth),
        "{name}"
    );
    let color = |image: &Image| (image.color.primaries, image.color.transfer);
    assert_eq!(color(image), color(expected), "{name}");
    let (image, expected) = (samples(image), samples(expected));
    assert_eq!(image.len(), expected.len(), "{name}");
    let errors: Vec<_> = image.iter().zip(&expected).map(|(a, b)| (a - b).abs()).collect();
    let sum: f64 = errors.iter().sum();
    let error = [sum / errors.len() as f64, errors.iter().copied().fold(0.0, f64::max)];
    assert!(error[0] <= average && error[1] <= worst, "{name}: {error:?}");
}

fn options(quality: u8, gain_map: GainMap) -> EncodeOptions {
    let mut options = EncodeOptions::default();
    (options.quality, options.gain_map) = (quality, Some(gain_map));
    options
}

fn new_map(base: &Image, alternate: &Image) -> GainMap {
    GainMap::new(base, alternate, &GainMapOptions::default()).unwrap()
}

#[test]
fn both_versions_come_back() {
    for channels in [3, 4] {
        for (width, height) in [(120, 90), (97, 61)] {
            let name = format!("{width}x{height}, {channels} channels");
            let image = picture(width, height, channels);
            let hdr = brighter(&image, 1.0);
            let gain_map = new_map(&image, &hdr);
            let file = avif::encode(&image, &options(95, gain_map)).unwrap();

            let info = avif::read_info(&file).unwrap();
            assert!(info.has_gain_map && info.has_alpha == (channels == 4), "{name}");
            let decoded = avif::decode(&file).unwrap();
            let mut without = options(95, new_map(&image, &hdr));
            without.gain_map = None;
            let without = avif::encode(&image, &without).unwrap();
            assert!(!avif::read_info(&without).unwrap().has_gain_map, "{name}");
            assert!(avif::decode(&without).unwrap() == decoded, "{name}");
            assert_eq!(avif::decode_gain_map(&without), Ok(None), "{name}");

            let gain_map = avif::decode_gain_map(&file).unwrap().unwrap();
            assert_eq!(gain_map.image.width, width.div_ceil(2), "{name}");
            let all = gain_map.apply(&decoded, f64::INFINITY).unwrap();
            check(&all, &hdr, [0.004, 0.1], &name);
            let half = gain_map.apply(&decoded, gain_map.alternate_headroom / 2.0).unwrap();
            check(&half, &brighter(&image, 0.5), [0.004, 0.1], &format!("half of {name}"));
            assert!(gain_map.apply(&decoded, 0.0).unwrap() == decoded, "{name}");
            for threads in [1, 3] {
                let again = gain_map.apply_with(&decoded, f64::INFINITY, threads).unwrap();
                assert!(again == all, "{name}");
            }
        }
    }
}

/// The base can also be the version for HDR screens.
#[test]
fn bright_base() {
    let image = picture(120, 90, 3);
    let hdr = brighter(&image, 1.0);
    let gain_map = new_map(&hdr, &image);
    assert!(gain_map.base_headroom > gain_map.alternate_headroom);
    let file = avif::encode(&hdr, &options(97, gain_map)).unwrap();
    let decoded = avif::decode(&file).unwrap();
    let gain_map = avif::decode_gain_map(&file).unwrap().unwrap();
    check(&gain_map.apply(&decoded, 0.0).unwrap(), &image, [0.008, 0.1], "normal version");
    let half = gain_map.apply(&decoded, gain_map.base_headroom / 2.0).unwrap();
    check(&half, &brighter(&image, 0.5), [0.004, 0.06], "half");
    assert!(gain_map.apply(&decoded, 5.0).unwrap() == decoded);
}

/// All numbers and samples stay the same without loss.
#[test]
fn exact_map() {
    let image = picture(90, 70, 3);
    let hdr = brighter(&image, 1.0);
    for has_color in [true, false] {
        let mut settings = GainMapOptions::default();
        (settings.has_color, settings.reduction) = (has_color, 3);
        let gain_map = GainMap::new(&image, &hdr, &settings).unwrap();
        assert_eq!(gain_map.image.channels, if has_color { 3 } else { 1 });
        settings.threads = 1;
        assert!(GainMap::new(&image, &hdr, &settings).unwrap() == gain_map);

        let progress = ImageProgress::default();
        let options = options(100, gain_map.clone());
        let file = avif::encode_with_progress(&image, &options, &progress).unwrap();
        assert!(progress.format().unwrap().has_gain_map);
        assert_eq!(progress.share(), 1.0);
        let decoded = avif::decode_gain_map(&file).unwrap().unwrap();
        for (a, b) in decoded.channels.iter().zip(&gain_map.channels) {
            assert!((a.min - b.min).abs() < 1e-9 && (a.max - b.max).abs() < 1e-9);
            assert_eq!((a.gamma, a.base_offset, a.alternate_offset), (1.0, 1.0 / 64.0, 1.0 / 64.0));
        }
        assert_eq!(decoded.base_headroom, 0.0);
        assert_eq!(decoded.alternate_headroom, gain_map.alternate_headroom);
        assert_eq!((decoded.color, decoded.bit_depth), (hdr.color, 10));
        assert_eq!(decoded.has_base_primaries, gain_map.has_base_primaries);
        let expected = samples(&gain_map.image);
        let expected: Vec<_> = match has_color {
            true => expected,
            false => expected.into_iter().flat_map(|sample| [sample; 3]).collect(),
        };
        assert!(samples(&decoded.image) == expected);
        assert!(avif::decode(&file).unwrap().pixels == image.pixels);

        // Another file with the same map
        let again = avif::encode(&image, &self::options(100, decoded.clone())).unwrap();
        assert!(avif::decode_gain_map(&again).unwrap().unwrap() == decoded);
    }
}

/// The version for HDR screens can have colors that normal screens do not have.
#[test]
fn wider_primaries() {
    let image = picture(64, 48, 3);
    // White and gray are the same with all primaries.
    let gray = Image { pixels: Pixels::U8(vec![180; 64 * 48 * 3]), ..image.clone() };
    for primaries in [9, 12] {
        let hdr = brighter(&gray, 1.0);
        let hdr = Image { color: ColorInfo { primaries, ..ColorInfo::HDR }, ..hdr };
        let gain_map = new_map(&gray, &hdr);
        assert!(!gain_map.has_base_primaries);
        let all = gain_map.apply(&gray, f64::INFINITY).unwrap();
        check(&all, &hdr, [0.002, 0.02], &format!("primaries {primaries}"));
        // Saturated colors, which only the wider primaries have
        let hdr = Image { color: hdr.color, ..brighter(&image, 1.0) };
        let all = new_map(&image, &hdr).apply(&image, f64::INFINITY).unwrap();
        check(&all, &hdr, [0.008, 0.2], &format!("saturated with primaries {primaries}"));
    }
}

#[test]
fn file_from_libavif() {
    let info = avif::read_info(GAIN_MAP).unwrap();
    assert!(info.has_gain_map);
    let pixels = (0..60 * 80).flat_map(|i| {
        let (x, y) = (79 - i / 60, i % 60);
        [2 * x, 3 * y, 255 - x - y].map(|sample| sample as u8)
    });
    let expected = Image::srgb(60, 80, 3, pixels.collect());
    let image = avif::decode(GAIN_MAP).unwrap();
    check(&image, &expected, [0.01, 0.06], "normal version");
    let gain_map = avif::decode_gain_map(GAIN_MAP).unwrap().unwrap();
    assert_eq!((gain_map.image.width, gain_map.image.height), (30, 40));
    let hdr = gain_map.apply(&image, f64::INFINITY).unwrap();
    assert_eq!((hdr.bit_depth, hdr.color.transfer), (10, 16));
    let (hdr, base) = (samples(&hdr), samples(&expected));
    for (i, (pixel, base)) in hdr.chunks_exact(3).zip(base.chunks_exact(3)).enumerate() {
        let x = 79 - i as u32 / 60;
        // Tiny errors in dark colors are large in PQ.
        for (sample, base) in pixel.iter().zip(base).filter(|(_, &base)| base > 0.2) {
            let expected = pq(light((base * 255.0).round() as u8) * power(x, 80).exp2());
            assert!((sample - expected).abs() < 0.03, "column {x}: {sample} and {expected}");
        }
    }

    // It is only a better version if the file says so.
    let mut file = GAIN_MAP.to_vec();
    let at = file.windows(4).position(|kind| kind == b"altr").unwrap();
    file[at..at + 4].copy_from_slice(b"free");
    assert_eq!(avif::decode_gain_map(&file), Ok(None));
    assert!(avif::decode(&file).unwrap() == image);

    // The image can be decoded without a gain map that is not known.
    let mut file = GAIN_MAP.to_vec();
    let facts = [0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0, 1];
    let at = file.windows(facts.len()).position(|data| data == facts).unwrap();
    file[at] = 1;
    assert!(matches!(avif::decode_gain_map(&file), Err(DecodeError::Unsupported(_))));
    assert!(avif::decode(&file).unwrap() == image);

    let mut options = Options::default();
    options.max_pixels = 1000;
    let result = avif::decode_gain_map_with(GAIN_MAP, &options);
    assert!(matches!(result, Err(DecodeError::Unsupported(_))), "{result:?}");
}

#[test]
fn wrong_input() {
    let image = picture(40, 30, 3);
    let hdr = brighter(&image, 1.0);
    let error = |base: &Image, alternate: &Image| {
        GainMap::new(base, alternate, &GainMapOptions::default()).unwrap_err()
    };
    assert!(matches!(error(&image, &picture(30, 40, 3)), EncodeError::Invalid(_)));
    assert!(matches!(error(&image, &image), EncodeError::Invalid(_)));
    assert!(matches!(error(&Image { width: 41, ..image.clone() }, &hdr), EncodeError::Invalid(_)));
    let with_profile = Image { icc_profile: Some(b"a profile".to_vec()), ..image.clone() };
    assert!(matches!(error(&with_profile, &hdr), EncodeError::Unsupported(_)));
    let color = ColorInfo { transfer: 11, ..hdr.color };
    let unknown = Image { color, ..hdr.clone() };
    assert!(matches!(error(&image, &unknown), EncodeError::Unsupported(_)));

    let gain_map = new_map(&image, &hdr);
    assert!(matches!(gain_map.apply(&image, f64::NAN), Err(DecodeError::Invalid(_))));
    assert!(matches!(gain_map.apply(&with_profile, 1.0), Err(DecodeError::Unsupported(_))));
    let mut wrong = [(); 5].map(|()| gain_map.clone());
    wrong[0].channels[1].gamma = 0.0;
    wrong[1].channels[2].max = f64::INFINITY;
    wrong[2].channels[0].min = 100.0;
    wrong[3].alternate_headroom = 0.0;
    wrong[4].image.width += 1;
    for gain_map in wrong {
        assert!(matches!(gain_map.apply(&image, 1.0), Err(DecodeError::Invalid(_))));
        let result = avif::encode(&image, &options(80, gain_map));
        assert!(matches!(result, Err(EncodeError::Invalid(_))), "{result:?}");
    }
}

/// Red, green and blue of a profile with wide colors that no number stands for.
const WIDE: [[f64; 3]; 3] =
    [[0.6097, 0.3111, 0.0195], [0.2053, 0.6257, 0.0609], [0.1492, 0.0632, 0.7446]];

/// Makes a profile for [`WIDE`]. The curve is a power, or a table with a slightly different one.
fn wide_profile(has_table: bool) -> Vec<u8> {
    let mut curve = b"curv\0\0\0\0".to_vec();
    if has_table {
        curve.extend(1024u32.to_be_bytes());
        let power = |i: u32| ((f64::from(i) / 1023.0).powf(1.8) * 65535.0).round() as u16;
        curve.extend((0..1024).flat_map(|i| power(i).to_be_bytes()));
    } else {
        curve.extend([0, 0, 0, 1, 2, 0x33]);
    }
    let mut profile = vec![0; 128];
    profile[16..24].copy_from_slice(b"RGB XYZ ");
    profile.extend(6u32.to_be_bytes());
    let place = 132 + 6 * 12;
    let names = [b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC"];
    for (i, name) in (0..).zip(names) {
        let (start, size) = if i < 3 { (20 * i, 20) } else { (60, curve.len() as u32) };
        profile.extend(name);
        profile.extend([place + start, size].map(u32::to_be_bytes).concat());
    }
    for color in WIDE {
        profile.extend(b"XYZ \0\0\0\0");
        profile.extend(color.map(|n| ((n * 65536.0).round() as i32).to_be_bytes()).concat());
    }
    [profile, curve].concat()
}

/// Many cameras store photos with a profile that numbers cannot tell.
#[test]
fn unusual_profiles() {
    // Gray has the same light with all primaries, only the curve is different.
    let ramp = |power: Option<f64>| {
        let sample = |i: u32| {
            let sample = (4 * (i % 64) + i / 64 % 4) as u8;
            let own = |power: f64| (light(sample).powf(1.0 / power) * 255.0).round() as u8;
            [power.map_or(sample, own); 3]
        };
        Image::srgb(64, 48, 3, (0..64 * 48).flat_map(sample).collect())
    };
    let hdr = brighter(&ramp(None), 1.0);
    for (has_table, power) in [(false, 563.0 / 256.0), (true, 1.8)] {
        let icc_profile = Some(wide_profile(has_table));
        let base = Image { icc_profile, ..ramp(Some(power)) };
        let gain_map = new_map(&base, &hdr);
        let result = gain_map.apply(&base, f64::INFINITY).unwrap();
        // The base has the wider colors, and numbers have to tell what the result means.
        assert_eq!(result.icc_profile, None);
        check(&result, &hdr, [0.004, 0.06], "bright version");

        // The other way around, the result has the profile.
        let gain_map = new_map(&hdr, &base);
        assert_eq!(gain_map.icc_profile, base.icc_profile);
        let mut options = options(100, gain_map);
        options.speed = 9;
        let file = avif::encode(&hdr, &options).unwrap();
        let gain_map = avif::decode_gain_map(&file).unwrap().unwrap();
        let result = gain_map.apply(&hdr, 0.0).unwrap();
        assert_eq!(result.icc_profile, base.icc_profile);
        let (result, expected) = (samples(&result), samples(&base));
        let errors = result.iter().zip(&expected).map(|(a, b)| (a - b).abs());
        let mean = errors.sum::<f64>() / expected.len() as f64;
        assert!(mean < 0.01, "normal version: {mean}");
    }

    // Damaged profiles
    let base = ramp(None);
    let mut random = crate::damage::Random(1);
    for i in 0..600 {
        let mut profile = wide_profile(i % 2 == 0);
        if i % 3 == 0 {
            profile.truncate(random.below(profile.len()));
        }
        let end = profile.len().min(340);
        for _ in 0..(i % 4).min(end) {
            profile[random.below(end)] = random.below(256) as u8;
        }
        let base = Image { icc_profile: Some(profile), ..base.clone() };
        for (one, other) in [(&base, &hdr), (&hdr, &base)] {
            if let Ok(gain_map) = GainMap::new(one, other, &GainMapOptions::default()) {
                let _ = gain_map.apply(one, 1.0);
            }
        }
    }
}
