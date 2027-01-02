//! AVIF images and animations.
//!
//! The files show a picture that [`color`] calculates, so no other decoder is needed to check them.
//! `grid.avif` and `animation.avif` are lossless.

use crate::damage::Random;
use crate::gain_maps::GAIN_MAP;
use crate::image_encoder::{noisy, text};
use av1_tracer::avif::{self, Animation, EncodeOptions, Image, ImageDecoder};
use av1_tracer::avif::{Options, Pixels, Upsampling};
use av1_tracer::DecodeError;

/// Made with libavif: 4:2:0 with transparency, metadata, and a quarter turn.
const PHOTO: &[u8] = include_bytes!("../data/photo.avif");
/// Made with FFmpeg: 4:2:2 in BT.2020, with a limited range.
const TEN_BITS: &[u8] = include_bytes!("../data/10-bits.avif");
/// Six tiles for the colors and six for the transparency, cut off at the right and at the bottom.
/// The main image is derived from them. It is cropped, turned and flipped. The data of each tile is
/// in two parts, and lies in the `meta` box.
const GRID: &[u8] = include_bytes!("../data/grid.avif");
/// Made with FFmpeg: five frames, shown three times.
const ANIMATION: &[u8] = include_bytes!("../data/animation.avif");

/// The pixel of the test picture in column `x` and row `y`.
fn color(x: u32, y: u32) -> [u8; 4] {
    [2 * x, 3 * y, 255 - x - y, x + y + 40].map(|sample| sample as u8)
}

/// Checks the size, and that all samples are as close to the expected ones as they should be.
fn check(image: &Image, size: (u32, u32), tolerance: u8, expected: impl Fn(u32, u32) -> [u8; 4]) {
    assert_eq!((image.width, image.height), size);
    assert_eq!((image.channels, image.bit_depth), (4, 8));
    let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
    assert_eq!(samples.len(), image.width as usize * image.height as usize * 4);
    for (i, pixel) in (0..).zip(samples.chunks_exact(4)) {
        let (x, y) = (i % image.width, i / image.width);
        let expected = expected(x, y);
        let is_close = pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= tolerance);
        assert!(is_close, "({x}, {y}) is {pixel:?} instead of {expected:?}");
    }
}

/// Checks that the information without decoding is the same as for the image.
fn check_info(file: &[u8], image: &Image, is_animated: bool) {
    let info = avif::read_info(file).unwrap();
    assert_eq!((info.width, info.height), (image.width, image.height));
    assert_eq!((info.bit_depth, info.has_alpha), (image.bit_depth, image.channels % 2 == 0));
    assert_eq!((info.is_animated, &info.icc_profile), (is_animated, &image.icc_profile));
    if let Some(color) = info.color {
        assert_eq!(color.matrix, image.color.matrix);
    }
}

#[test]
fn photo_with_metadata() {
    let image = avif::decode(PHOTO).unwrap();
    check(&image, (74, 99), 4, |x, y| color(y, 73 - x));
    check_info(PHOTO, &image, false);
    assert!(!image.premultiplied_alpha);
    assert_eq!(image.icc_profile.as_deref(), Some(&b"a made-up color profile"[..]));

    let exif = avif::read_exif(PHOTO).unwrap().unwrap();
    assert!(exif.starts_with(b"MM\0*") || exif.starts_with(b"II*\0"), "{exif:?}");
    assert!(exif.windows(14).any(|text| text == b"a test picture"));
    let xmp = avif::read_xmp(PHOTO).unwrap().unwrap();
    assert_eq!(xmp, b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>");
    assert_eq!(avif::read_exif(GRID), Ok(None));
    assert_eq!(avif::read_xmp(GRID), Ok(None));

    let mut options = Options::default();
    options.upsampling = Upsampling::Nearest;
    let image = avif::decode_with(PHOTO, &options).unwrap();
    check(&image, (74, 99), 8, |x, y| color(y, 73 - x));
}

#[test]
fn ten_bits() {
    let image = avif::decode(TEN_BITS).unwrap();
    assert_eq!((image.width, image.height, image.channels, image.bit_depth), (96, 64, 3, 10));
    assert_eq!((image.color.primaries, image.color.transfer, image.color.matrix), (9, 16, 9));
    check_info(TEN_BITS, &image, false);
    let Pixels::U16(samples) = &image.pixels else { panic!("there should be 10 bits") };
    let mut options = Options::default();
    options.eight_bit = true;
    let small = avif::decode_with(TEN_BITS, &options).unwrap();
    let Pixels::U8(small) = &small.pixels else { panic!("there should be 8 bits") };

    assert_eq!((samples.len(), small.len()), (96 * 64 * 3, 96 * 64 * 3));
    for (i, (pixel, small)) in samples.chunks_exact(3).zip(small.chunks_exact(3)).enumerate() {
        let (x, y) = (i as u16 % 96, i as u16 / 96);
        let expected = [10 * x, 15 * y, 1023 - 5 * x - 7 * y];
        for ((&sample, &small), expected) in pixel.iter().zip(small).zip(expected) {
            assert!(sample.abs_diff(expected) <= 12, "({x}, {y}) is {pixel:?}");
            let small = f32::from(small) * 1023.0 / 255.0;
            assert!((small - f32::from(sample)).abs() < 3.0, "({x}, {y}) is different");
        }
    }

    options.eight_bit = false;
    options.rgba = true;
    let rgba = avif::decode_with(TEN_BITS, &options).unwrap();
    assert_eq!((rgba.channels, rgba.bit_depth), (4, 10));
    let pixels = samples.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 1023]);
    assert_eq!(rgba.pixels, Pixels::U16(pixels.collect()));
}

#[test]
fn grid_with_transforms() {
    let image = avif::decode(GRID).unwrap();
    check(&image, (50, 100), 0, |x, y| color(5 + y, 10 + x));
    check_info(GRID, &image, false);

    let mut options = Options::default();
    options.apply_transforms = false;
    let image = avif::decode_with(GRID, &options).unwrap();
    check(&image, (120, 64), 0, color);
}

#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn animation() {
    let animation = Animation::open(ANIMATION).unwrap();
    assert_eq!((animation.width(), animation.height()), (64, 48));
    assert_eq!((animation.frame_count(), animation.loop_count()), (5, 3));
    assert!(animation.has_alpha());
    let frames: Vec<_> = animation.frames().map(Result::unwrap).collect();
    let durations: Vec<_> = frames.iter().map(|frame| frame.duration.as_millis()).collect();
    assert_eq!(durations, [80, 120, 160, 200, 40]);
    assert_eq!(animation.duration().as_millis(), 600);
    for (i, frame) in (0..).zip(&frames) {
        check(&frame.image, (64, 48), 0, |x, y| color(x + 8 * i, y));
    }

    // The still image in the file is the first frame.
    let image = avif::decode(ANIMATION).unwrap();
    assert!(image.pixels == frames[0].image.pixels);
    check_info(ANIMATION, &image, true);

    // Without it, the first frame comes from the animation.
    let mut file = ANIMATION.to_vec();
    let at = file.windows(4).position(|kind| kind == b"meta").unwrap();
    file[at..at + 4].copy_from_slice(b"free");
    assert!(avif::decode(&file).unwrap().pixels == image.pixels);
    check_info(&file, &image, true);
}

/// Images come out the same from a decoder that has decoded others before, with their memory or not.
#[test]
fn one_decoder_for_many_images() {
    let encode = |image: &Image, bit_depth: u8| {
        let mut options = EncodeOptions::default();
        (options.speed, options.bit_depth) = (10, Some(bit_depth));
        avif::encode(image, &options).unwrap()
    };
    let new_files = [
        encode(&text(400, 300, 20), 8),
        encode(&noisy(390, 250, 4), 8),
        encode(&noisy(300, 250, 3), 10),
        encode(&noisy(320, 240, 1), 8),
        encode(&text(900, 700, 30), 8),
    ];
    let mut files = vec![PHOTO, TEN_BITS, GRID, ANIMATION, GAIN_MAP];
    files.extend(new_files.iter().map(Vec::as_slice));
    for (threads, rgba) in [(1, false), (3, true), (4, false)] {
        let mut options = Options::default();
        (options.threads, options.rgba) = (threads, rgba);
        let mut decoder = ImageDecoder::new(options.clone());
        for round in 0..6 {
            for (i, file) in files.iter().enumerate() {
                // Most of those without their end give an error. It has to go on after this.
                for file in [&file[..file.len() * (round + 1) / 8], file] {
                    let image = decoder.decode(file);
                    let is_same = image == avif::decode_with(file, &options);
                    assert!(is_same, "file {i}, {threads} threads, {} bytes", file.len());
                    if (round + i) % 3 > 0 {
                        image.into_iter().for_each(|image| decoder.reuse(image));
                    }
                }
            }
        }
    }
}

#[test]
fn refused_files() {
    for file in [&b""[..], b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR", b"\0\0\0\x08ftyp"] {
        assert!(avif::decode(file).is_err());
        assert!(avif::read_info(file).is_err());
    }
    assert!(matches!(Animation::open(PHOTO), Err(DecodeError::Unsupported(_))));
    let mut options = Options::default();
    options.max_pixels = 1000;
    for file in [PHOTO, TEN_BITS, GRID, ANIMATION] {
        let result = avif::decode_with(file, &options);
        assert!(matches!(result, Err(DecodeError::TooLarge)), "{result:?}");
    }
}

/// Uses all functions, whatever happens.
fn decode_all(file: &[u8]) {
    let mut options = Options::default();
    options.max_pixels = 1 << 16;
    let _ = (avif::decode_with(file, &options), avif::read_info(file));
    let _ = (avif::read_exif(file), avif::read_xmp(file));
    if let Ok(Some(gain_map)) = avif::decode_gain_map_with(file, &options) {
        let _ = avif::decode_with(file, &options).map(|image| gain_map.apply(&image, 1.0));
    }
    if let Ok(animation) = Animation::open_with(file, &options) {
        animation.frames().take(3).for_each(drop);
    }
}

#[test]
fn damaged_files() {
    let mut random = Random(1);
    for file in [PHOTO, TEN_BITS, GRID, ANIMATION, GAIN_MAP] {
        for length in (0..file.len()).step_by(7) {
            decode_all(&file[..length]);
        }
        for i in 0..400 {
            let mut file = file.to_vec();
            // Mostly in the boxes, which come before the images
            let end = if i % 4 == 0 { file.len() } else { file.len().min(1500) };
            for _ in 0..=i % 3 {
                let at = random.below(end);
                file[at] = if i % 2 == 0 { file[at] ^ 1 << random.below(8) } else { 0xff };
            }
            decode_all(&file);
        }
    }
}
