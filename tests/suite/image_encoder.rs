//! Encoding AVIF images and decoding them again.

use av1_tracer::avif::{self, EncodeOptions, Image, ImageContent, ImageProgress, Options, Pixels};
use av1_tracer::{ChromaLayout, ColorInfo, EncodeError, EncoderSettings};

/// The first channels of a picture with smooth colors. One or two channels are gray, and alpha.
pub fn picture(width: u32, height: u32, channels: u32) -> Image {
    let pixel = |i: u32| {
        let (x, y) = (i % width, i / width);
        let [red, green, blue, alpha] = [2 * x, 255 - 2 * y, x + y, 250 - x - y].map(|v| v as u8);
        match channels {
            1 => vec![red],
            2 => vec![red, alpha],
            3 => vec![red, green, blue],
            _ => vec![red, green, blue, alpha],
        }
    };
    Image::srgb(width, height, channels, (0..width * height).flat_map(pixel).collect())
}

/// Lines of text on paper, with a certain number of different letters.
pub fn text(width: u32, height: u32, letters: u32) -> Image {
    let is_ink = |x: u32, y: u32| {
        let place = y / 18 * 97 + x / 11;
        let letter = place.wrapping_mul(0x9e37_79b9) / 8 % letters;
        // Each letter has 5x7 dots with 2x2 samples each.
        let dot = y % 18 / 2 * 5 + x % 11 / 2;
        let is_letter = x % 11 < 10 && y % 18 < 14;
        is_letter && (letter * 35 + dot + 1).wrapping_mul(0x9e37_79b9) >> 30 == 0
    };
    let pixel = |i: u32| match is_ink(i % width, i / width) {
        true => [40, 30, 90],
        false => [250, 240, 220],
    };
    Image::srgb(width, height, 3, (0..width * height).flat_map(pixel).collect())
}

/// The first channels of a picture that gets more yellow to the right and more transparent to the
/// bottom, with noise like that of old films.
pub fn noisy(width: u32, height: u32, channels: usize) -> Image {
    let Pixels::U16(noise) = noise(width, height, 1, 4).pixels else { unreachable!() };
    let pixel = |(&noise, i): (&u16, u32)| {
        let (x, y, noise) = ((i % width / 4) as u8, (i / width) as u8, noise as u8);
        [60 + x + noise, 60 + x + noise, 140 - x + noise, 255 - y].into_iter().take(channels)
    };
    Image::srgb(width, height, channels as u32, noise.iter().zip(0..).flat_map(pixel).collect())
}

fn options(quality: u8) -> EncodeOptions {
    let mut options = EncodeOptions::default();
    options.quality = quality;
    options
}

/// The samples with 8 bits.
fn samples(image: &Image) -> &[u8] {
    match &image.pixels {
        Pixels::U8(samples) => samples,
        Pixels::U16(_) => panic!("there should be 8 bits"),
    }
}

/// Decodes a file to 8 bits, and gives the differences from the image that was encoded.
fn errors(file: &[u8], image: &Image) -> Vec<u8> {
    let mut options = Options::default();
    options.eight_bit = true;
    let decoded = avif::decode_with(file, &options).unwrap();
    assert_eq!((decoded.width, decoded.height), (image.width, image.height));
    // Decoded images always have three colors.
    let has_alpha = image.channels % 2 == 0;
    assert_eq!(decoded.channels, 3 + u32::from(has_alpha));
    let pixels = samples(image).chunks_exact(image.channels as usize);
    let expected = pixels.flat_map(|pixel| match *pixel {
        [gray] => vec![gray; 3],
        [gray, alpha] => vec![gray, gray, gray, alpha],
        _ => pixel.to_vec(),
    });
    samples(&decoded).iter().zip(expected).map(|(a, b)| a.abs_diff(b)).collect()
}

fn largest_error(file: &[u8], image: &Image) -> u8 {
    errors(file, image).into_iter().max().unwrap()
}

/// Whether the file says that there is no color.
fn is_monochrome(file: &[u8]) -> bool {
    let at = file.windows(4).position(|kind| kind == b"av1C").unwrap();
    file[at + 6] >> 4 & 1 == 1
}

#[test]
fn all_formats() {
    use ChromaLayout::*;
    for channels in 1..=4 {
        for (width, height) in [(1, 1), (7, 50), (96, 65)] {
            let image = picture(width, height, channels);
            for layout in [None, Some(Monochrome), Some(Yuv420), Some(Yuv422), Some(Yuv444)] {
                if channels > 2 && layout == Some(Monochrome) {
                    continue;
                }
                for bit_depth in [None, Some(10), Some(12)] {
                    let mut options = options(95);
                    (options.layout, options.bit_depth) = (layout, bit_depth);
                    let file = avif::encode(&image, &options).unwrap();
                    let error = largest_error(&file, &image);
                    let name = format!("{width}x{height}, {channels} channels, {options:?}");
                    assert!(error <= 6, "{name}: {error}");

                    let info = avif::read_info(&file).unwrap();
                    assert_eq!((info.width, info.height), (width, height), "{name}");
                    assert_eq!(info.bit_depth, u32::from(bit_depth.unwrap_or(8)), "{name}");
                    let has_alpha = channels % 2 == 0;
                    assert_eq!((info.has_alpha, info.is_animated), (has_alpha, false), "{name}");
                    assert_eq!(info.color, Some(ColorInfo::SRGB), "{name}");
                }
            }
        }
    }
}

#[test]
fn quality() {
    let image = picture(120, 90, 3);
    let mut last = (0, u32::MAX);
    let mut largest = [0; 2];
    for quality in [0, 30, 60, 90, 99, 100] {
        let file = avif::encode(&image, &options(quality)).unwrap();
        let errors = errors(&file, &image);
        let squares = errors.iter().map(|&error| u32::from(error).pow(2)).sum();
        // Without any loss, such simple images can get even smaller.
        let is_larger = file.len() > last.0 || quality == 100;
        assert!(is_larger && squares < last.1, "quality {quality}: {squares}");
        last = (file.len(), squares);
        largest = [largest[1], errors.into_iter().max().unwrap()];
    }
    // Below 100, this comes mostly from rounding while the colors are converted.
    assert!((1..=3).contains(&largest[0]) && largest[1] == 0, "{largest:?}");
}

/// Samples without any pattern
fn noise(width: u32, height: u32, channels: u32, bit_depth: u32) -> Image {
    let mut state = 1u32;
    let mut sample = || {
        state = state.wrapping_mul(0x915f_77f5).wrapping_add(1);
        (state >> (32 - bit_depth)) as u16
    };
    let samples = (0..width * height * channels).map(|_| sample()).collect();
    let image = Image::srgb(width, height, channels, Vec::new());
    Image { bit_depth, pixels: Pixels::U16(samples), ..image }
}

/// The samples with any number of bits, and with three colors for gray images.
fn all_samples(image: &Image) -> Vec<u16> {
    let samples: Vec<u16> = match &image.pixels {
        Pixels::U8(samples) => samples.iter().map(|&sample| sample.into()).collect(),
        Pixels::U16(samples) => samples.clone(),
    };
    let pixels = samples.chunks_exact(image.channels as usize);
    let colors = pixels.flat_map(|pixel| match *pixel {
        [gray] => vec![gray; 3],
        [gray, alpha] => vec![gray, gray, gray, alpha],
        _ => pixel.to_vec(),
    });
    colors.collect()
}

/// Encodes an image without any loss, and checks each sample.
fn check_lossless(image: &Image, options: &EncodeOptions, name: &str) -> Vec<u8> {
    let progress = ImageProgress::default();
    let file = avif::encode_with_progress(image, options, &progress).unwrap();
    assert!(progress.format().unwrap().is_lossless, "{name}");
    assert_eq!(progress.share(), 1.0, "{name}");
    let decoded = avif::decode(&file).unwrap();
    assert_eq!((decoded.width, decoded.height), (image.width, image.height), "{name}");
    // With more bits in the file, each value has another one that belongs only to it.
    let max = |depth: u32| (1u32 << depth) - 1;
    let (from, to) = (max(image.bit_depth), max(decoded.bit_depth));
    let expected = all_samples(image).into_iter();
    let expected = expected.map(|sample| ((u32::from(sample) * to + from / 2) / from) as u16);
    assert!(all_samples(&decoded) == expected.collect::<Vec<_>>(), "{name}");
    file
}

fn lossless() -> EncodeOptions {
    let mut options = EncodeOptions::default();
    options.lossless = true;
    options
}

#[test]
fn lossless_in_all_formats() {
    for channels in 1..=4 {
        for (width, height) in [(1, 1), (7, 50), (96, 65), (130, 3)] {
            let name = format!("{width}x{height}, {channels} channels");
            for bit_depth in [None, Some(10), Some(12)] {
                let mut options = lossless();
                options.bit_depth = bit_depth;
                let name = format!("{name}, stored with {bit_depth:?}");
                check_lossless(&picture(width, height, channels), &options, &name);
            }
            for bit_depth in 8..=12 {
                let mut image = noise(width, height, channels, bit_depth);
                if bit_depth == 8 {
                    let samples = all_samples(&noise(width, height, 3, 8));
                    image.channels = 3;
                    image.pixels = Pixels::U8(samples.into_iter().map(|s| s as u8).collect());
                }
                check_lossless(&image, &lossless(), &format!("{name}, {bit_depth} bits"));
            }
        }
    }
}

#[test]
fn lossless_at_all_speeds() {
    let mut images = vec![picture(150, 90, 4), text(400, 130, 12), text(200, 150, 1000)];
    // Two very different halves
    let mut mixed = text(256, 100, 30);
    let (Pixels::U8(samples), Pixels::U16(noise)) =
        (&mut mixed.pixels, noise(256, 100, 3, 8).pixels)
    else {
        panic!("there should be 8 bits")
    };
    let half = samples.len() / 2;
    samples[half..].iter_mut().zip(noise).for_each(|(sample, noise)| *sample = noise as u8);
    images.push(mixed);
    for speed in 0..=EncoderSettings::MAX_SPEED {
        for (i, image) in images.iter().enumerate() {
            let mut options = options(100);
            options.speed = speed;
            let files = [1, 3].map(|threads| {
                options.threads = threads;
                check_lossless(image, &options, &format!("image {i}, speed {speed}"))
            });
            assert!(files[0] == files[1], "image {i}, speed {speed}");
        }
    }
}

/// A window with letters, soft edges and slow changes, like in a screenshot.
pub fn window(width: u32, height: u32, channels: u32) -> Image {
    let letters = text(width, height, 40);
    let letters = samples(&letters);
    let mut output = Vec::new();
    for i in 0..width * height {
        let (x, y) = (i % width, i / width);
        let letter = &letters[i as usize * 3..][..3];
        // Discs in rows, whose edges have many colors
        let from_center = |place: u32| (place % 64).abs_diff(32).pow(2);
        let disc = (from_center(x) + from_center(y)).clamp(300, 420) - 300;
        let mut pixel = match y / 32 % 4 {
            0 => [(x / 9) as u8, (y / 5) as u8, 90],
            1 => [letter[0], letter[1], letter[2]],
            2 => [(255 - disc * 2) as u8, (disc + 40) as u8, 200],
            _ if x % 50 < 25 => [letter[2]; 3],
            _ => [20, 20, 25],
        };
        if x % 37 == 0 && y % 3 == 0 {
            pixel[1] ^= 1;
        }
        match channels {
            1 | 2 => output.push(pixel[0]),
            _ => output.extend(pixel),
        }
        if channels % 2 == 0 {
            output.push((255 - disc) as u8);
        }
    }
    Image::srgb(width, height, channels, output)
}

#[test]
fn lossless_screenshots() {
    for channels in 1..=4 {
        for (width, height) in [(1, 40), (37, 5), (75, 130), (330, 201)] {
            let image = window(width, height, channels);
            let encode = |speed, bit_depth| {
                let mut options = lossless();
                (options.speed, options.bit_depth) = (speed, Some(bit_depth));
                let name = format!("{width}x{height}, {channels} channels");
                let name = format!("{name}, speed {speed}, {bit_depth} bits");
                check_lossless(&image, &options, &name).len()
            };
            let lengths = [0, 2, 5, 9].map(|speed| encode(speed, 8));
            let deep = [10, 12].map(|bit_depth| encode(2, bit_depth));
            // Only with 8 bits can transforms leave the samples as they are.
            if width == 330 {
                let is_smaller = lengths.iter().all(|&length| length < deep[0] * 9 / 10);
                assert!(is_smaller, "{channels} channels: {lengths:?} and {deep:?}");
            }
        }
    }
}

/// A gray image with a profile for RGB has color planes, but there is nothing in them.
#[test]
fn lossless_gray_with_profile() {
    let mut image = picture(90, 70, 1);
    let small = check_lossless(&image, &lossless(), "without a profile");
    image.icc_profile = Some(b"................RGB ".to_vec());
    let file = check_lossless(&image, &lossless(), "with a profile");
    assert!(is_monochrome(&small) && !is_monochrome(&file));
    assert!(file.len() < small.len() * 11 / 10 + 100, "{} and {}", small.len(), file.len());
}

/// Some options do not go together with an exact copy. A quality of 100 is still allowed then.
#[test]
fn impossible_lossless() {
    let image = picture(40, 30, 3);
    let deep = |bit_depth| noise(40, 30, 3, bit_depth);
    let cases = [
        (image.clone(), Some(ChromaLayout::Yuv420), None),
        (image.clone(), Some(ChromaLayout::Monochrome), None),
        (deep(10), None, Some(8)),
        (deep(16), None, None),
    ];
    for (i, (image, layout, bit_depth)) in cases.into_iter().enumerate() {
        let mut options = lossless();
        (options.layout, options.bit_depth) = (layout, bit_depth);
        let result = avif::encode(&image, &options);
        assert!(matches!(result, Err(EncodeError::Unsupported(_))), "case {i}: {result:?}");
        (options.lossless, options.quality) = (false, 100);
        let progress = ImageProgress::default();
        let result = avif::encode_with_progress(&image, &options, &progress);
        // There is no gray version of an image with color.
        if layout != Some(ChromaLayout::Monochrome) {
            result.unwrap();
            assert!(!progress.format().unwrap().is_lossless, "case {i}");
        }
    }
}

/// Letters that come again are copied.
#[test]
fn few_different_letters_are_small() {
    let sizes = [12, 1000].map(|letters| {
        let image = text(500, 400, letters);
        let file = avif::encode(&image, &options(90)).unwrap();
        let error = largest_error(&file, &image);
        assert!(error <= 20, "{letters} letters: {error}");
        file.len()
    });
    assert!(sizes[0] * 3 < sizes[1] * 2, "{sizes:?}");
}

/// The color of letters has hard edges too.
#[test]
fn colored_letters() {
    let mut image = text(256, 180, 12);
    let Pixels::U8(samples) = &mut image.pixels else { panic!("there should be 8 bits") };
    for (i, pixel) in samples.chunks_exact_mut(3).enumerate() {
        if pixel[0] < 100 {
            let line = i / 256 / 18;
            pixel.copy_from_slice(&[[200, 30, 60], [20, 110, 40], [40, 80, 220]][line % 3]);
        }
    }
    let mut options = options(80);
    options.layout = Some(ChromaLayout::Yuv444);
    let error = largest_error(&avif::encode(&image, &options).unwrap(), &image);
    assert!(error <= 23, "{error}");
}

#[test]
fn metadata() {
    let mut image = picture(40, 30, 4);
    image.icc_profile = Some(b"a made-up color profile".to_vec());
    image.premultiplied_alpha = true;
    image.color.transfer = 16;
    let mut options = options(70);
    options.exif = Some(b"Exif\0\0MM\0*\0\0\0\x08".to_vec());
    options.xmp = Some(b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>".to_vec());
    let file = avif::encode(&image, &options).unwrap();

    let decoded = avif::decode(&file).unwrap();
    assert_eq!(decoded.icc_profile, image.icc_profile);
    assert_eq!(decoded.color, image.color);
    assert!(decoded.premultiplied_alpha);
    assert_eq!(avif::read_exif(&file).unwrap().unwrap(), b"MM\0*\0\0\0\x08");
    assert_eq!(avif::read_xmp(&file).unwrap(), options.xmp);

    // Without all of this, the file is smaller, but the image is the same.
    let plain = Image { icc_profile: None, ..image };
    let plain = avif::encode(&plain, &self::options(70)).unwrap();
    assert!(plain.len() + 100 < file.len());
    assert!(avif::decode(&plain).unwrap().pixels == decoded.pixels);
    assert_eq!((avif::read_exif(&plain), avif::read_xmp(&plain)), (Ok(None), Ok(None)));
}

/// Without color or transparency, there is less to store.
#[test]
fn automatic_choices() {
    let file = |image: &Image| avif::encode(image, &EncodeOptions::default()).unwrap();
    let mut gray = picture(30, 20, 3);
    let Pixels::U8(samples) = &mut gray.pixels else { panic!("there should be 8 bits") };
    for pixel in samples.chunks_exact_mut(3) {
        pixel.fill(pixel[0]);
    }
    assert!(is_monochrome(&file(&gray)));
    assert!(!is_monochrome(&file(&picture(30, 20, 3))));
    // The profile can say that it is only for gray, or that it is for RGB.
    gray.icc_profile = Some(b"................GRAY".to_vec());
    assert!(is_monochrome(&file(&gray)));
    gray.icc_profile = Some(b"................RGB ".to_vec());
    assert!(!is_monochrome(&file(&gray)));

    let mut opaque = picture(30, 20, 4);
    let Pixels::U8(samples) = &mut opaque.pixels else { panic!("there should be 8 bits") };
    samples.chunks_exact_mut(4).for_each(|pixel| pixel[3] = 255);
    assert!(!avif::read_info(&file(&opaque)).unwrap().has_alpha);
}

#[test]
fn more_bits() {
    for (bit_depth, stored) in [(9, 10), (10, 10), (12, 12), (16, 12)] {
        let small = picture(64, 40, 3);
        let max = (1 << bit_depth) - 1;
        let scaled = samples(&small).iter().map(|&s| (u32::from(s) * max / 255) as u16);
        let image = Image { bit_depth, pixels: Pixels::U16(scaled.collect()), ..small.clone() };
        let file = avif::encode(&image, &options(95)).unwrap();
        assert_eq!(avif::read_info(&file).unwrap().bit_depth, stored);
        assert!(largest_error(&file, &small) <= 6, "{bit_depth} bits");
    }
}

/// Lost noise can come back as grain that is as strong. It is only for colors.
#[test]
fn film_grain() {
    let image = noisy(256, 192, 4);
    // The differences between neighbors only show the noise.
    let strength = |image: &Image| {
        let greens: Vec<f32> = samples(image).chunks_exact(4).map(|p| p[1].into()).collect();
        let squares =
            greens.windows(2).map(|pair| (pair[0] - pair[1]).powi(2)).filter(|&s| s < 1e3);
        (squares.sum::<f32>() / greens.len() as f32 / 2.0).sqrt()
    };
    let decoded = [0, 50, 100].map(|film_grain| {
        let mut options = options(40);
        options.film_grain = film_grain;
        avif::decode(&avif::encode(&image, &options).unwrap()).unwrap()
    });
    let wanted = strength(&image);
    let [without, half, full] = decoded.each_ref().map(|image| strength(image) / wanted);
    assert!(without < 0.3 && (0.4..0.7).contains(&half), "{without}, {half}");
    assert!((0.85..1.15).contains(&full), "{full}");
    let alpha =
        |image: &Image| samples(image).chunks_exact(4).map(|pixel| pixel[3]).collect::<Vec<_>>();
    assert!(alpha(&decoded[0]) == alpha(&decoded[2]));
}

#[test]
fn wrong_input() {
    let good = picture(4, 3, 3);
    let is_invalid = |image: &Image, options: &EncodeOptions| {
        matches!(avif::encode(image, options), Err(EncodeError::Invalid(_)))
    };
    let default = EncodeOptions::default();
    assert!(!is_invalid(&good, &default));
    let wrong_images = [
        Image { width: 5, ..good.clone() },
        Image { width: 0, height: 0, pixels: Pixels::U8(Vec::new()), ..good.clone() },
        Image { width: 1 << 17, height: 1, ..good.clone() },
        Image { channels: 0, ..good.clone() },
        Image { width: 2, channels: 6, ..good.clone() },
        Image { bit_depth: 10, ..good.clone() },
        Image { bit_depth: 10, pixels: Pixels::U16(vec![1024; 36]), ..good.clone() },
        Image { bit_depth: 17, pixels: Pixels::U16(vec![1; 36]), ..good.clone() },
    ];
    for image in &wrong_images {
        assert!(is_invalid(image, &default), "{image:?}");
    }
    let mut options = default.clone();
    options.quality = 101;
    assert!(is_invalid(&good, &options));
    options = default.clone();
    options.speed = EncoderSettings::MAX_SPEED + 1;
    assert!(is_invalid(&good, &options));
    options = default.clone();
    options.bit_depth = Some(9);
    assert!(is_invalid(&good, &options));
    options = default.clone();
    options.film_grain = 101;
    assert!(is_invalid(&good, &options));
    options = default;
    options.exif = Some(b"something else".to_vec());
    assert!(is_invalid(&good, &options));
}

#[test]
fn progress_ends_with_the_whole_image() {
    let images = [
        (picture(150, 100, 3), ImageContent::Photo, false),
        (picture(150, 100, 4), ImageContent::Photo, true),
        (text(400, 200, 30), ImageContent::Screenshot, false),
    ];
    for (image, content, has_alpha) in images {
        let progress = ImageProgress::default();
        assert_eq!((progress.share(), progress.format(), progress.content()), (0.0, None, None));
        let file = avif::encode_with_progress(&image, &options(60), &progress).unwrap();
        assert_eq!(file, avif::encode(&image, &options(60)).unwrap());
        assert_eq!((progress.share(), progress.content()), (1.0, Some(content)));
        let format = progress.format().unwrap();
        assert_eq!((format.layout, format.bit_depth), (ChromaLayout::Yuv444, 8));
        assert_eq!(format.has_alpha, has_alpha);
    }
}
