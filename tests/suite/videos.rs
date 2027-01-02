//! The small videos in `tests/data`.
//!
//! They show pictures that FFmpeg generates (`mandelbrot` and `testsrc2`), encoded with libaom and
//! SVT-AV1.

use av1_tracer::{DecodeError, Decoder, Frame, StreamReader};

/// The name of each video, its data, and the checksum of what dav1d decodes from it.
pub const VIDEOS: &[(&str, &[u8], u64)] = &[
    (
        "inter-10-bits-grain.ivf",
        include_bytes!("../data/inter-10-bits-grain.ivf"),
        0x05b3_da7a_e3ee_7e11,
    ),
    (
        "inter-422-12-bits.ivf",
        include_bytes!("../data/inter-422-12-bits.ivf"),
        0x0cac_5709_1450_a4e0,
    ),
    ("inter-444.ivf", include_bytes!("../data/inter-444.ivf"), 0x5fe9_5d42_14c3_3d41),
    ("inter.ivf", include_bytes!("../data/inter.ivf"), 0xe0a4_cf81_029a_4cc0),
    ("intra.ivf", include_bytes!("../data/intra.ivf"), 0x8137_6b10_a300_f045),
    ("lossless.ivf", include_bytes!("../data/lossless.ivf"), 0x6784_5149_9b35_eadd),
    ("monochrome.ivf", include_bytes!("../data/monochrome.ivf"), 0x3c17_ed20_4dee_cd59),
    ("odd-size.ivf", include_bytes!("../data/odd-size.ivf"), 0x19d1_ac6f_5846_c6c5),
    ("resize.ivf", include_bytes!("../data/resize.ivf"), 0x7fdf_cc52_1e34_228e),
    ("screen.ivf", include_bytes!("../data/screen.ivf"), 0x6f64_01e4_829a_634b),
    ("super-resolution.ivf", include_bytes!("../data/super-resolution.ivf"), 0x7a62_7125_5fc3_6b53),
    ("tiles.ivf", include_bytes!("../data/tiles.ivf"), 0xdbf4_5e75_24fb_4245),
];

pub fn video(name: &str) -> &'static [u8] {
    VIDEOS.iter().find(|video| video.0 == name).expect("no such video").1
}

/// The packets of a video.
pub fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    StreamReader::new(data).unwrap().map(|packet| packet.unwrap().into_owned()).collect()
}

pub fn decode(data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
    let mut decoder = Decoder::new();
    let mut frames = Vec::new();
    for packet in StreamReader::new(data)? {
        frames.extend(decoder.decode(&packet?)?);
    }
    Ok(frames)
}

/// The samples of a frame as FFmpeg writes them: one or two bytes each, the lower one first.
pub fn raw_samples(frame: &Frame) -> Vec<u8> {
    let size = if frame.bit_depth() == 8 { 1 } else { 2 };
    let mut bytes = Vec::new();
    for plane in frame.planes() {
        for &sample in plane.rows().flatten() {
            bytes.extend_from_slice(&sample.to_le_bytes()[..size]);
        }
    }
    bytes
}

/// The FNV-1a checksum of all samples.
pub fn checksum(frames: &[Frame]) -> u64 {
    frames.iter().flat_map(raw_samples).fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The threads change nothing about the samples, even if a frame outlives the decoder.
#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn any_number_of_threads() {
    for (name, data, expected) in VIDEOS {
        for threads in [1, 2, 7] {
            let mut decoder = Decoder::new();
            decoder.set_threads(threads);
            let packets = packets(data);
            let frames: Vec<Frame> =
                packets.iter().flat_map(|packet| decoder.decode(packet).unwrap()).collect();
            drop(decoder);
            assert_eq!(checksum(&frames), *expected, "{name} with {threads} threads");
        }
    }
}

/// With a delay, each call gives the frames of an earlier packet.
#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn any_delay() {
    for (name, data, expected) in VIDEOS {
        let packets = packets(data);
        let usual: Vec<_> = {
            let mut decoder = Decoder::new();
            packets.iter().map(|packet| decoder.decode(packet).unwrap().len()).collect()
        };
        for (threads, delay) in [(1, 2), (2, 1), (4, 3), (3, 100)] {
            let mut decoder = Decoder::new();
            decoder.set_threads(threads);
            decoder.set_delay(delay);
            let mut results: Vec<Vec<Frame>> =
                packets.iter().map(|packet| decoder.decode(packet).unwrap()).collect();
            results.extend(decoder.finish().into_iter().map(|frames| frames.unwrap()));
            assert!(decoder.finish().is_empty());
            let first = delay.min(packets.len());
            assert!(results[..first].iter().all(|frames| frames.is_empty()));
            let counts: Vec<_> = results[first..].iter().map(|frames| frames.len()).collect();
            assert_eq!(counts, usual, "{name} with {threads} threads, delay {delay}");
            let frames: Vec<Frame> = results.into_iter().flatten().collect();
            drop(decoder);
            let sum = checksum(&frames);
            assert_eq!(sum, *expected, "{name} with {threads} threads, delay {delay}");
        }
    }
}

/// Frames that were given out are finished even if the decoder is dropped while it reads ahead.
#[test]
fn stop_while_reading_ahead() {
    for &(name, data, _) in VIDEOS {
        let packets = packets(data);
        let usual = Decoder::new().decode(&packets[0]).unwrap();
        for count in 1..packets.len().min(5) {
            let mut decoder = Decoder::new();
            decoder.set_threads(4);
            decoder.set_delay(count);
            let mut frames = Vec::new();
            for packet in &packets[..=count] {
                frames = decoder.decode(packet).unwrap();
            }
            drop(decoder);
            assert_eq!(checksum(&frames), checksum(&usual), "{name}");
        }
    }
}
