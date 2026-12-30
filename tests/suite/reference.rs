//! Compares every pixel with dav1d. These tests need an `ffmpeg` that has libdav1d, libaom and
//! SVT-AV1: `cargo test -- --ignored`.

use crate::encoder::{cut, encode, encode_video, ivf, noise, FORMATS};
use crate::image_encoder::{noisy, picture, text, window};
use crate::videos::{decode, raw_samples, video};
use av1_tracer::avif::{self, EncodeOptions, Image};
use av1_tracer::{ChromaLayout, Decoder, EncoderSettings, Frame, Packet};
use std::process::Command;

fn ffmpeg(arguments: &[&str]) -> Vec<u8> {
    let mut command = Command::new("ffmpeg");
    let output = command.args(["-nostdin", "-v", "error"]).args(arguments).output().unwrap();
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "ffmpeg {arguments:?}: {message}");
    output.stdout
}

fn ffprobe(arguments: &[&str]) -> String {
    let output = Command::new("ffprobe").args(["-v", "error"]).args(arguments).output().unwrap();
    String::from_utf8(output.stdout).unwrap()
}

/// Encodes a generated video, and compares the frames of both decoders.
fn compare(name: &str, source: &str, frames: &str, options: &[&str]) {
    let folder = env!("CARGO_TARGET_TMPDIR");
    let path = format!("{folder}/{name}.ivf");
    let input = ["-y", "-f", "lavfi", "-i", source, "-frames:v", frames];
    ffmpeg(&[&input, options, &[path.as_str()]].concat());
    let expected = ffmpeg(&["-c:v", "libdav1d", "-i", &path, "-f", "rawvideo", "-"]);

    let data = std::fs::read(&path).unwrap();
    let mut rest = &expected[..];
    for (i, frame) in decode(&data).unwrap().iter().enumerate() {
        let samples = raw_samples(frame);
        assert!(rest.starts_with(&samples), "{name}: frame {i} is different");
        rest = &rest[samples.len()..];
    }
    assert!(rest.is_empty(), "{name}: some frames are missing");
}

const ZOOM: &str = "mandelbrot=size=352x288:rate=10:start_scale=0.4:end_scale=0.05:end_pts=60";
const SHAPES: &str = "testsrc2=size=320x240:rate=5";
const NOISE: &str = "mandelbrot=size=352x288:rate=10,noise=alls=20:allf=t";

#[test]
#[ignore = "needs ffmpeg"]
fn libaom() {
    std::thread::scope(|scope| {
        for (kind, source) in [("zoom", ZOOM), ("shapes", SHAPES), ("noise", NOISE)] {
            scope.spawn(move || {
                for format in
                    ["yuv420p", "yuv422p", "yuv444p", "gray", "yuv420p10le", "yuv444p12le"]
                {
                    let options =
                        ["-pix_fmt", format, "-c:v", "libaom-av1", "-crf", "35", "-cpu-used", "4"];
                    compare(&format!("libaom-{kind}-{format}"), source, "12", &options);
                }
            });
        }
    });
}

#[test]
#[ignore = "needs ffmpeg"]
fn libaom_film_grain() {
    let options = ["-pix_fmt", "yuv420p", "-c:v", "libaom-av1", "-crf", "40", "-cpu-used", "5"];
    let grain = ["-denoise-noise-level", "40"];
    compare("libaom-grain", NOISE, "12", &[&options[..], &grain].concat());
}

#[test]
#[ignore = "needs ffmpeg"]
fn svt_av1() {
    for format in ["yuv420p", "yuv420p10le"] {
        for (kind, source) in [("zoom", ZOOM), ("shapes", SHAPES), ("noise", NOISE)] {
            let options = ["-pix_fmt", format, "-c:v", "libsvtav1", "-crf", "35", "-preset", "6"];
            compare(&format!("svt-{kind}-{format}"), source, "24", &options);
        }
    }
}

/// Encodes a frame once with each quantizer, and makes sure that dav1d and libaom get the same as
/// our own encoder.
fn compare_encoder(name: &str, frame: &Frame, quantizers: &[u8]) {
    compare_packets(name, frame, &encode(frame, quantizers));
}

fn compare_packets(name: &str, frame: &Frame, packets: &[Packet]) {
    let expected: Vec<u8> = packets.iter().flat_map(|p| raw_samples(&p.frame)).collect();
    let name = format!("encoder-{}x{}-{name}", frame.width(), frame.height());
    let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, ivf(frame, packets)).unwrap();
    for decoder in ["libdav1d", "libaom-av1"] {
        let samples = ffmpeg(&["-c:v", decoder, "-i", &path, "-f", "rawvideo", "-"]);
        assert!(samples == expected, "{name}: {decoder} gives something else");
    }
}

#[test]
#[ignore = "needs ffmpeg"]
fn encoder_with_many_sizes() {
    let sizes = [
        (1, 1),
        (2, 3),
        (3, 130),
        (8, 8),
        (16, 16),
        (17, 9),
        (25, 40),
        (64, 64),
        (65, 63),
        (150, 7),
        (127, 129),
        (176, 144),
    ];
    std::thread::scope(|scope| {
        for format in FORMATS {
            scope.spawn(move || {
                let source = &decode(video(format)).unwrap()[0];
                for (width, height) in sizes {
                    compare_encoder(format, &cut(source, width, height), &[1, 90, 255]);
                }
                let all: Vec<u8> = (1..=255).collect();
                compare_encoder(&format!("noise-{format}"), &noise(&cut(source, 70, 50)), &all);
            });
        }
    });
}

#[test]
#[ignore = "needs ffmpeg"]
fn encoded_videos() {
    let encode = |name: &str, frames: &[Frame], quantizer: u8| {
        let mut settings = EncoderSettings::default();
        (settings.quantizer, settings.key_distance) = (quantizer, 23);
        settings.speed = quantizer % (EncoderSettings::MAX_SPEED + 1);
        settings.bit_depth = Some(frames[0].bit_depth());
        let packets = encode_video(frames, settings);
        compare_packets(&format!("{quantizer}-{name}"), &frames[0], &packets);
    };
    std::thread::scope(|scope| {
        for (kind, source) in [("zoom", ZOOM), ("shapes", SHAPES), ("noise", NOISE)] {
            for (format, layout, bit_depth, quantizers) in [
                ("yuv420p", ChromaLayout::Yuv420, 8, [60, 255]),
                ("yuv444p10le", ChromaLayout::Yuv444, 10, [1, 130]),
            ] {
                scope.spawn(move || {
                    let path = format!("{}/{kind}-{format}.ivf", env!("CARGO_TARGET_TMPDIR"));
                    let input = ["-y", "-f", "lavfi", "-i", source, "-frames:v", "27"];
                    let options =
                        ["-pix_fmt", format, "-c:v", "libaom-av1", "-crf", "10", "-cpu-used", "8"];
                    ffmpeg(&[&input[..], &options, &[path.as_str()]].concat());
                    let frames = decode(&std::fs::read(&path).unwrap()).unwrap();
                    assert_eq!((frames[0].layout(), frames[0].bit_depth()), (layout, bit_depth));
                    for quantizer in quantizers {
                        encode(&format!("{kind}-{format}"), &frames, quantizer);
                    }
                });
            }
        }
        for name in FORMATS {
            scope.spawn(move || encode(name, &decode(video(name)).unwrap(), 100));
        }
    });
}

#[test]
#[ignore = "needs ffmpeg"]
fn encoder_with_tiles() {
    for (name, width, height) in [("intra.ivf", 4097, 70), ("inter-10-bits-grain.ivf", 4096, 2310)]
    {
        compare_encoder(name, &cut(&decode(video(name)).unwrap()[0], width, height), &[120]);
    }
}

/// Encodes an image in all formats. FFmpeg finds it in our files, and gets the same planes as our
/// own decoder.
fn compare_image(name: &str, image: &Image, film_grain: u8) {
    use ChromaLayout::*;
    // Without any loss, the planes are green, blue and red.
    let layouts = [
        (Monochrome, "gray", false),
        (Yuv420, "yuv420p", false),
        (Yuv422, "yuv422p", false),
        (Yuv444, "yuv444p", false),
        (Yuv444, "gbrp", true),
    ];
    for (layout, format, lossless) in layouts {
        for (bit_depth, ending) in [(8, ""), (10, "10le"), (12, "12le")] {
            let mut options = EncodeOptions::default();
            (options.layout, options.bit_depth) = (Some(layout), Some(bit_depth));
            (options.lossless, options.film_grain) = (lossless, film_grain);
            options.speed = image.width as u8 % (EncoderSettings::MAX_SPEED + 1);
            let file = avif::encode(image, &options).unwrap();
            let name = format!("{name}-{}x{}-{format}{ending}.avif", image.width, image.height);
            let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
            std::fs::write(&path, &file).unwrap();
            let samples = ffmpeg(&["-i", &path, "-f", "rawvideo", "-"]);

            // Nothing but the data of the image is in the last box.
            let start = file.windows(4).position(|kind| kind == b"mdat").unwrap() + 4;
            let frames = Decoder::new().decode(&file[start..]).unwrap();
            assert!(samples == raw_samples(&frames[0]), "{name} is different");
            let found = ffprobe(&["-show_entries", "stream=pix_fmt", "-of", "csv=p=0", &path]);
            assert_eq!(found.trim(), format!("{format}{ending}"), "{name}");
        }
    }
}

#[test]
#[ignore = "needs ffmpeg"]
fn encoded_images() {
    for (width, height) in [(1, 1), (33, 50), (120, 81)] {
        compare_image("picture", &picture(width, height, 3), 0);
    }
    // The encoder uses palettes and copies for these.
    for (width, height, letters) in [(500, 400, 12), (800, 90, 5), (90, 500, 5), (200, 90, 1000)] {
        compare_image("text", &text(width, height, letters), 0);
    }
    // Without any loss, it leaves the samples of these as they are.
    for (width, height) in [(330, 201), (75, 130), (142, 90)] {
        compare_image("window", &window(width, height, 3), 0);
    }
    for (width, height) in [(200, 130), (97, 161)] {
        compare_image("noisy", &noisy(width, height, 3), 100);
    }
}
