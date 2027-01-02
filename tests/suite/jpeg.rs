//! JPEG photos to encode, with everything that belongs to them.
//!
//! The files show pictures that the tests calculate. The checksums are those of the samples from
//! libjpeg.

use crate::damage::Random;
use crate::gain_maps::{light, pq, samples};
use av1_tracer::avif::{self, jpeg, EncodeOptions, GainMap, Image, Options, Pixels, Upsampling};
use av1_tracer::{ChromaLayout, DecodeError};

/// As from an Android phone: 98x60 pixels with 4:2:0 in Display P3, restart markers, and a quarter
/// turn. The version for HDR screens is four times as bright at the right of the stored image.
const ULTRA_HDR: &[u8] = include_bytes!("../data/ultra-hdr.jpg");
/// 75x53 pixels, progressive, with a gain map after ISO 21496-1 that has its own values for red, green
/// and blue. In front of it, there is a small preview.
const ISO: &[u8] = include_bytes!("../data/iso.jpg");
/// As from an iPhone, but gray: 80x40 pixels, progressive.
const IPHONE: &[u8] = include_bytes!("../data/iphone.jpg");

/// The pixel of the test picture in column `x` and row `y`.
fn color(x: u32, y: u32) -> [u8; 3] {
    [2 * x, 3 * y, 255 - x - y].map(|sample| sample as u8)
}

fn checksum(image: &Image) -> u64 {
    let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
    samples.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Checks the version for HDR screens. `expected` gives the light of a pixel. In dark places, a tiny
/// bit of light is a large step in PQ.
fn check_hdr(image: &Image, expected: impl Fn(u32, u32) -> [f64; 3]) {
    assert_eq!((image.channels, image.bit_depth, image.color.transfer), (3, 10, 16));
    let samples = samples(image);
    let errors = (0..).zip(samples.chunks_exact(3)).flat_map(|(i, pixel)| {
        let expected = expected(i % image.width, i / image.width).map(pq);
        [0, 1, 2].map(|c| (pixel[c] - expected[c]).abs())
    });
    let errors: Vec<f64> = errors.collect();
    let average = errors.iter().sum::<f64>() / errors.len() as f64;
    let worst = errors.iter().copied().fold(0.0, f64::max);
    assert!(average < 0.006 && worst < 0.1, "{average} on average, {worst} at most");
}

/// Where a pixel is, from 0 at the first one to 1 at the last one.
fn share(x: u32, width: u32) -> f64 {
    f64::from(x) / f64::from(width - 1)
}

#[test]
fn same_pixels_as_libjpeg() {
    let all = [
        (ULTRA_HDR, (60, 98), 3, ChromaLayout::Yuv420, 0xcc51_c966_10b3_2499),
        (ISO, (75, 53), 3, ChromaLayout::Yuv444, 0xfe2c_0fe0_3bd4_31e7),
        (IPHONE, (80, 40), 1, ChromaLayout::Monochrome, 0x1f57_7984_9963_c6c5),
    ];
    for (file, size, channels, layout, expected) in all {
        let info = jpeg::read_info(file).unwrap();
        assert_eq!(((info.width, info.height), info.layout), (size, layout));
        assert!(info.has_gain_map && jpeg::is_jpeg(file));
        for threads in [1, 3] {
            let mut options = Options::default();
            options.threads = threads;
            let image = jpeg::decode_with(file, &options).unwrap();
            assert_eq!(((image.width, image.height), image.channels), (size, channels));
            assert_eq!(checksum(&image), expected, "{size:?}");

            options.rgba = true;
            let rgba = jpeg::decode_with(file, &options).unwrap();
            let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
            let pixels = samples.chunks_exact(channels as usize);
            let pixels = pixels.flat_map(|p| [p[0], p[p.len() / 2], p[p.len() - 1], 255]);
            assert_eq!((rgba.channels, rgba.pixels), (4, Pixels::U8(pixels.collect())));
        }
    }
}

#[test]
fn turned_photo_with_metadata() {
    let image = jpeg::decode(ULTRA_HDR).unwrap();
    assert_eq!((image.color.primaries, image.color.transfer), (12, 13));
    assert!(image.icc_profile.is_some());
    let exif = jpeg::read_exif(ULTRA_HDR).unwrap().unwrap();
    assert!(exif.windows(14).any(|text| text == b"a test picture"));
    let xmp = jpeg::read_xmp(ULTRA_HDR).unwrap().unwrap();
    assert!(xmp.starts_with(b"<x:xmpmeta") && xmp.ends_with(b"</x:xmpmeta>"));
    assert_eq!(jpeg::read_exif(ISO), Ok(None));
    assert_eq!(jpeg::read_xmp(ISO), Ok(None));

    let mut options = Options::default();
    options.apply_transforms = false;
    options.upsampling = Upsampling::Nearest;
    let image = jpeg::decode_with(ULTRA_HDR, &options).unwrap();
    assert_eq!((image.width, image.height), (98, 60));
    let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
    for (i, pixel) in (0..).zip(samples.chunks_exact(3)) {
        let expected = color(i % 98, i / 98);
        let is_close = pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 8);
        assert!(is_close, "pixel {i} is {pixel:?} instead of {expected:?}");
    }
}

/// The gain map lands in the AVIF file, and leads to the same version for HDR screens.
#[test]
fn photo_becomes_avif() {
    let image = jpeg::decode(ULTRA_HDR).unwrap();
    let gain_map = jpeg::decode_gain_map(ULTRA_HDR).unwrap().unwrap();
    assert_eq!((gain_map.image.width, gain_map.image.height), (30, 49));
    let expected = |x: u32, y: u32| {
        let (x, y) = (y, 59 - x);
        color(x, y).map(|sample| light(sample) * (2.0 * share(x, 98)).exp2())
    };
    let hdr = gain_map.apply(&image, 2.0).unwrap();
    assert_eq!((hdr.color.primaries, &hdr.icc_profile), (12, &None));
    check_hdr(&hdr, expected);

    let mut options = EncodeOptions::default();
    options.quality = 100;
    options.exif = jpeg::read_exif(ULTRA_HDR).unwrap();
    options.xmp = jpeg::read_xmp(ULTRA_HDR).unwrap();
    options.gain_map = Some(gain_map.clone());
    let file = avif::encode(&image, &options).unwrap();
    assert_eq!(avif::read_exif(&file), Ok(options.exif));
    assert_eq!(avif::read_xmp(&file), Ok(options.xmp));
    let decoded = avif::decode(&file).unwrap();
    assert!(decoded.pixels == image.pixels && decoded.icc_profile == image.icc_profile);
    let again = avif::decode_gain_map(&file).unwrap().unwrap();
    assert_eq!((again.channels, again.color.primaries), (gain_map.channels, 12));
    assert!(again.apply(&decoded, 2.0).unwrap().pixels == hdr.pixels);
}

#[test]
fn own_values_for_each_color() {
    let gain_map = jpeg::decode_gain_map(ISO).unwrap().unwrap();
    assert_eq!((gain_map.base_headroom, gain_map.alternate_headroom), (0.0, 1.5));
    assert_eq!(
        gain_map.channels.map(|channel| (channel.min, channel.max)),
        [(-0.5, 1.5), (-0.5, 1.0), (-0.5, 0.5)]
    );
    let hdr = gain_map.apply(&jpeg::decode(ISO).unwrap(), 9.0).unwrap();
    check_hdr(&hdr, |x, y| {
        let place = share(x, 75);
        let powers = [2.0 * place - 0.5, 1.5 * (1.0 - place) - 0.5, place - 0.5];
        let pixel = color(x, y).map(light);
        [0, 1, 2].map(|c| ((pixel[c] + 1.0 / 64.0) * powers[c].exp2() - 1.0 / 64.0).max(0.0))
    });
}

/// These maps say how much light is added, so their samples have to be changed.
#[test]
fn iphone_map() {
    let gain_map = jpeg::decode_gain_map(IPHONE).unwrap().unwrap();
    assert_eq!((gain_map.base_headroom, gain_map.alternate_headroom), (0.0, 2.0));
    let hdr = gain_map.apply(&jpeg::decode(IPHONE).unwrap(), 2.0).unwrap();
    check_hdr(&hdr, |x, _| {
        let sample = share(x, 80);
        let added =
            if sample < 0.081 { sample / 4.5 } else { ((sample + 0.099) / 1.099).powf(1.0 / 0.45) };
        [light((sample * 255.0).round() as u8) * (1.0 + 3.0 * added); 3]
    });
}

#[test]
fn files_without_a_map() {
    let start = ISO.windows(3).rposition(|bytes| bytes == [0xff, 0xd8, 0xff]).unwrap();
    let main = &ISO[..start];
    assert!(!jpeg::read_info(main).unwrap().has_gain_map);
    assert_eq!(jpeg::decode_gain_map(main), Ok(None));
    assert!(jpeg::decode(main).unwrap() == jpeg::decode(ISO).unwrap());

    let file = include_bytes!("../data/photo.avif");
    assert!(!jpeg::is_jpeg(file));
    assert!(matches!(jpeg::decode(file), Err(DecodeError::Invalid(_))));
    let mut options = Options::default();
    options.max_pixels = 75 * 53 - 1;
    assert!(matches!(jpeg::decode_with(ISO, &options), Err(DecodeError::TooLarge)));
}

#[test]
fn damaged_files() {
    let read = |file: &[u8]| {
        let mut options = Options::default();
        options.max_pixels = 1 << 16;
        let image = jpeg::decode_with(file, &options);
        let gain_map: Result<Option<GainMap>, _> = jpeg::decode_gain_map_with(file, &options);
        let _ = (jpeg::read_info(file), jpeg::read_exif(file), jpeg::read_xmp(file));
        if let (Ok(image), Ok(Some(gain_map))) = (&image, gain_map) {
            let _ = gain_map.apply(image, 1.0);
        }
        image.is_ok()
    };
    let mut random = Random(3);
    for file in [ULTRA_HDR, ISO, IPHONE] {
        assert!(read(file));
        for i in 0..600 {
            let mut damaged = file.to_vec();
            let end = if i % 2 == 0 { damaged.len() } else { 1000 };
            damaged[random.below(end)] ^= 1 << random.below(8);
            read(&damaged);
        }
        for end in (0..file.len()).step_by(7) {
            read(&file[..end]);
        }
        let scan = file.windows(2).position(|bytes| bytes == [0xff, 0xda]).unwrap();
        assert!(!read(&file[..scan + 20]), "the pixels are cut off");
    }
}
