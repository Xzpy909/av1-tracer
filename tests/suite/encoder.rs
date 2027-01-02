//! Encoding frames and decoding them again.

use crate::damage::Random;
use crate::videos::{decode, raw_samples, video};
use av1_tracer::{
    Analysis, ChromaLayout, ColorInfo, ContentLight, DolbyVision, EncodeError, Encoder,
    EncoderSettings, FirstPass, Frame, Hdr10Plus, IvfWriter, Packet, Zone, ZoneQuality,
};

/// Videos in all formats: with 8 bits, 10 bits, 12 bits and 4:2:2, 4:4:4, and without color.
pub const FORMATS: [&str; 5] = [
    "intra.ivf",
    "inter-10-bits-grain.ivf",
    "inter-422-12-bits.ivf",
    "inter-444.ivf",
    "monochrome.ivf",
];

fn settings(quantizer: u8) -> EncoderSettings {
    let mut settings = EncoderSettings::default();
    settings.quantizer = quantizer;
    settings
}

/// Encodes the same frame once with each quantizer. It keeps its number of bits per sample.
pub fn encode(frame: &Frame, quantizers: &[u8]) -> Vec<Packet> {
    let encode = |&quantizer| {
        let mut settings = settings(quantizer);
        settings.bit_depth = Some(frame.bit_depth());
        encode_video(std::slice::from_ref(frame), settings)
    };
    quantizers.iter().flat_map(encode).collect()
}

/// Encodes all frames of a video.
pub fn encode_video(frames: &[Frame], settings: EncoderSettings) -> Vec<Packet> {
    encode_with(Encoder::new(settings).unwrap(), frames)
}

fn encode_with(mut encoder: Encoder, frames: &[Frame]) -> Vec<Packet> {
    let mut packets = Vec::new();
    for frame in frames {
        packets.extend(encoder.encode(frame).unwrap());
    }
    packets.extend(encoder.finish().unwrap());
    assert_eq!(packets.len(), frames.len());
    packets
}

/// The upper left corner of a frame. If that is too small, its edges are repeated.
pub fn cut(frame: &Frame, width: usize, height: usize) -> Frame {
    let layout = frame.layout();
    let planes = frame.planes().enumerate().map(|(i, plane)| {
        let (shift_x, shift_y) = if i > 0 { layout.shifts() } else { (0, 0) };
        let (width, height) = ((width + shift_x) >> shift_x, (height + shift_y) >> shift_y);
        let row = |y: usize| {
            let row = plane.row(y.min(plane.height() - 1));
            (0..width).map(move |x| row[x.min(row.len() - 1)])
        };
        (0..height).flat_map(row).collect()
    });
    let planes: Vec<Vec<u16>> = planes.collect();
    let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
    Frame::new(width, height, frame.bit_depth(), layout, frame.color(), &planes).unwrap()
}

/// Replaces all samples with noise that is as strong as possible: they are only black or white.
pub fn noise(frame: &Frame) -> Frame {
    let mut random = Random(1);
    let max = (1 << frame.bit_depth()) - 1;
    let planes = frame.planes().map(|plane| {
        (0..plane.width() * plane.height()).map(|_| max * random.below(2) as u16).collect()
    });
    let planes: Vec<Vec<u16>> = planes.collect();
    let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
    let (width, height, bit_depth) = (frame.width(), frame.height(), frame.bit_depth());
    Frame::new(width, height, bit_depth, frame.layout(), frame.color(), &planes).unwrap()
}

pub fn ivf(frame: &Frame, packets: &[Packet]) -> Vec<u8> {
    let mut writer = IvfWriter::new(Vec::new(), frame.width(), frame.height(), (10, 1)).unwrap();
    for packet in packets {
        writer.write(&packet.data).unwrap();
    }
    writer.finish().unwrap()
}

/// The mean squared difference of all samples, for 8 bits per sample.
fn error(a: &Frame, b: &Frame) -> f64 {
    let samples = |frame: &Frame| -> Vec<u16> {
        frame.planes().flat_map(|p| p.rows().flatten().copied().collect::<Vec<_>>()).collect()
    };
    let (a, b) = (samples(a), samples(b));
    let sum: f64 = a.iter().zip(&b).map(|(&a, &b)| f64::from(a.abs_diff(b)).powi(2)).sum();
    sum / a.len() as f64
}

#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn videos_stay_similar() {
    for name in FORMATS {
        for (quantizer, limit) in [(1, 0.7), (50, 7.0), (150, 40.0)] {
            let frames = decode(video(name)).unwrap();
            let packets = encode_video(&frames, settings(quantizer));
            let decoded = decode(&ivf(&frames[0], &packets)).unwrap();
            assert_eq!(decoded.len(), frames.len());
            for ((frame, packet), decoded) in frames.iter().zip(&packets).zip(&decoded) {
                assert!(raw_samples(decoded) == raw_samples(&packet.frame), "{name}");
                assert_eq!(decoded.color(), frame.color());
                assert_eq!(decoded.bit_depth(), frame.bit_depth().max(10));
                let decoded = decoded.with_bit_depth(frame.bit_depth()).unwrap();
                let scale = f64::from(1u32 << (frame.bit_depth() - 8)).powi(2);
                let error = error(frame, &decoded) / scale;
                assert!(error < limit, "{name} with quantizer {quantizer}: {error}");
            }
        }
    }
}

/// Frames that are predicted from others need less data than those that are not.
#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn prediction_between_frames() {
    let frames = decode(video("inter.ivf")).unwrap();
    let size = |key_distance: usize| {
        let mut settings = EncoderSettings::default();
        settings.key_distance = key_distance;
        encode_video(&frames, settings).iter().map(|packet| packet.data.len()).sum::<usize>()
    };
    let (with, without) = (size(240), size(1));
    assert!(3 * with < 2 * without, "{with} bytes instead of {without}");
}

/// Higher speeds need more data, although they also lose a bit more.
#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn speeds() {
    let frames = &decode(video("inter.ivf")).unwrap();
    let results: Vec<(usize, f64)> = [0, 2, 4, 7, 9]
        .into_iter()
        .map(|speed| {
            let mut settings = settings(60);
            (settings.speed, settings.bit_depth) = (speed, Some(frames[0].bit_depth()));
            let packets = encode_video(frames, settings);
            let errors = packets.iter().zip(frames).map(|(p, frame)| error(frame, &p.frame));
            let size = packets.iter().map(|packet| packet.data.len()).sum();
            (size, errors.sum::<f64>() / frames.len() as f64)
        })
        .collect();
    assert!(results.windows(2).all(|pair| pair[0].0 < pair[1].0), "{results:?}");
    assert!(results.iter().all(|result| result.1 < 1.5 * results[0].1), "{results:?}");
}

#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn any_number_of_threads() {
    let frames = &decode(video("inter.ivf")).unwrap();
    let encode = |threads| {
        let mut settings = EncoderSettings::default();
        // Threads work on several key frames and groups at the same time.
        settings.key_distance = 5;
        settings.threads = threads;
        let packets = encode_video(frames, settings);
        packets.into_iter().map(|packet| packet.data).collect::<Vec<_>>()
    };
    let data = encode(1);
    for threads in [0, 2, 3, 20] {
        assert!(encode(threads) == data, "{threads} threads");
    }
}

/// Three scenes with 90 frames. The second one moves faster.
fn scenes() -> Vec<Frame> {
    let frames = decode(video("inter.ivf")).unwrap();
    let place = |i: usize| match i {
        0..40 => i / 4,
        40..60 => i % 10,
        _ => 9 - (i - 60) / 4,
    };
    (0..90).map(|i| frames[place(i) % frames.len()].clone()).collect()
}

fn analyze(frames: &[Frame], settings: &EncoderSettings, bits_per_second: u64) -> Analysis {
    let mut first_pass = FirstPass::new(settings.clone(), bits_per_second, (30, 1)).unwrap();
    let progress = first_pass.progress();
    for frame in frames {
        first_pass.add(frame).unwrap();
    }
    let analysis = first_pass.finish().unwrap();
    assert_eq!((analysis.frames(), progress.frames()), (frames.len(), frames.len()));
    analysis
}

/// The size gets close to the bitrate, and does not depend on the number of threads.
#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn two_passes_reach_a_bitrate() {
    let frames = scenes();
    let mut settings = EncoderSettings::default();
    settings.speed = 9;
    // This is far from what the first pass knows.
    let mut other = analyze(&frames, &settings, 100_000);
    for bits_per_second in [100_000, 300_000] {
        let encode = |threads, analysis: Option<&Analysis>| {
            let mut settings = settings.clone();
            settings.threads = threads;
            let own = analyze(&frames, &settings, bits_per_second);
            let encoder = Encoder::with_analysis(settings, analysis.unwrap_or(&own)).unwrap();
            encode_with(encoder, &frames)
        };
        let packets = encode(1, None);
        let data = ivf(&frames[0], &packets);
        assert!(data == ivf(&frames[0], &encode(5, None)), "threads change the result");
        for (packet, decoded) in packets.iter().zip(decode(&data).unwrap()) {
            assert!(raw_samples(&packet.frame) == raw_samples(&decoded));
        }
        let ratio = |packets: &[Packet]| {
            let bytes: usize = packets.iter().map(|packet| packet.data.len()).sum();
            (bytes * 8 * 30) as f64 / (packets.len() as u64 * bits_per_second) as f64
        };
        let exact = ratio(&packets);
        assert!((0.9..1.1).contains(&exact), "{bits_per_second}: {exact}");
        other.set_bits_per_second(bits_per_second).unwrap();
        let far = ratio(&encode(2, Some(&other)));
        assert!((0.8..1.25).contains(&far), "{bits_per_second}: {far}");
    }

    let mut encoder = Encoder::with_analysis(settings, &other).unwrap();
    for frame in &frames[..80] {
        encoder.encode(frame).unwrap();
    }
    assert!(matches!(encoder.finish(), Err(EncodeError::Invalid(_))), "some frames are missing");
}

/// Zones start and end exactly at their frames, and do not change the others much.
#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn zones_change_the_quality() {
    let frames = scenes();
    let sizes = |zones: &[(usize, usize, ZoneQuality)]| {
        let mut settings = settings(110);
        settings.speed = 9;
        let zone = |&(first, last, quality)| Zone { first, last, quality };
        settings.zones = zones.iter().map(zone).collect();
        let packets = encode_video(&frames, settings);
        let decoded = decode(&ivf(&frames[0], &packets)).unwrap();
        for (packet, decoded) in packets.iter().zip(&decoded) {
            assert!(raw_samples(&packet.frame) == raw_samples(decoded));
        }
        let size = |range: std::ops::Range<usize>| {
            packets[range].iter().map(|packet| packet.data.len()).sum::<usize>() as f64
        };
        [size(0..41), size(41..57), size(57..90)]
    };
    let usual = sizes(&[]);
    let more = sizes(&[(41, 56, ZoneQuality::Percent(200))]);
    let fewer =
        sizes(&[(0, 500, ZoneQuality::Percent(200)), (41, 56, ZoneQuality::Quantizer(200))]);
    assert!(more[1] > 1.5 * usual[1], "{usual:?}, {more:?}");
    assert!((more[0] / usual[0] - 1.0).abs() < 0.1, "{usual:?}, {more:?}");
    assert!(fewer[1] < 0.7 * usual[1] && fewer[0] > 1.3 * usual[0], "{usual:?}, {fewer:?}");
}

/// The kind and the content of each unit in a packet.
fn units(mut packet: &[u8]) -> Vec<(u8, &[u8])> {
    let mut units = Vec::new();
    while let Some((&header, mut rest)) = packet.split_first() {
        let (mut size, mut shift) = (0, 0);
        while let Some((&byte, after)) = rest.split_first() {
            rest = after;
            size |= usize::from(byte & 0x7f) << shift;
            shift += 7;
            if byte < 0x80 {
                break;
            }
        }
        let (content, after) = rest.split_at(size);
        units.push((header >> 3, content));
        packet = after;
    }
    units
}

/// HDR10+ metadata for so many frames. The largest value of red is different in each of them.
fn hdr10_plus(frames: usize) -> Hdr10Plus {
    let frame = |number: usize| {
        format!(
            r#"{{"LuminanceParameters": {{"AverageRGB": 1, "MaxScl": [{number}, 0, 0],
                "LuminanceDistributions": {{"DistributionIndex": [99],
                "DistributionValues": [5]}}}}}}"#
        )
    };
    let list: Vec<String> = (0..frames).map(frame).collect();
    Hdr10Plus::from_json(&format!(r#"{{"SceneInfo": [{}]}}"#, list.join(","))).unwrap()
}

/// Metadata is right before the frame that it belongs to, although frames are encoded in another
/// order. It changes nothing about the frames.
#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn metadata_follows_the_frames() {
    let frames = scenes();
    let mut settings = settings(110);
    settings.speed = 9;
    settings.key_distance = 37;
    settings.zones = vec![Zone { first: 11, last: 13, quality: ZoneQuality::Percent(150) }];
    let usual = encode_video(&frames, settings.clone());
    settings.content_light = Some(ContentLight { max_pixel: 1000, max_frame_average: 400 });
    // There is less metadata than frames.
    settings.hdr10_plus = Some(hdr10_plus(85));
    let dolby_vision = DolbyVision::from_rpu(include_bytes!("../data/dolby-vision.rpu")).unwrap();
    settings.dolby_vision = Some(dolby_vision);

    let check = |packets: &[Packet]| {
        let mut last = Vec::new();
        for (number, packet) in packets.iter().enumerate() {
            let units = units(&packet.data);
            let is_key = packet.contents.iter().any(|frame| frame.layer == 0);
            let light = [1, 3, 0xe8, 1, 0x90, 0x80];
            assert_eq!(units.contains(&(5, &light)), is_key, "frame {number}");
            let [.., hdr10_plus, dolby_vision, shown] = units[..] else { panic!() };
            assert!(matches!(shown.0, 3 | 6), "frame {number}");
            assert!(dolby_vision.0 == 5 && dolby_vision.1.starts_with(&[4, 0xb5, 0, 0x3b]));
            assert!(hdr10_plus.0 == 5 && hdr10_plus.1.starts_with(&[4, 0xb5, 0, 0x3c]));
            // Behind 8 bytes for the format and 30 bits, there are 17 bits for red.
            let bytes = hdr10_plus.1[8..16].try_into().unwrap();
            let red = u64::from_be_bytes(bytes) << 30 >> 47;
            assert_eq!(red, number.min(84) as u64);
            if number > 4 {
                assert!(dolby_vision.1 == last, "frame {number}");
            }
            last = dolby_vision.1.to_vec();
        }
    };
    let packets = encode_video(&frames, settings.clone());
    check(&packets);
    let decoded = decode(&ivf(&frames[0], &packets)).unwrap();
    for ((usual, packet), decoded) in usual.iter().zip(&packets).zip(&decoded) {
        assert!(raw_samples(&packet.frame) == raw_samples(&usual.frame));
        assert!(raw_samples(&packet.frame) == raw_samples(decoded));
    }

    // Metadata is a part of the bitrate, also if the first pass does not know it.
    let mut without = settings.clone();
    (without.hdr10_plus, without.dolby_vision) = (None, None);
    let bits_per_second = 200_000;
    for first_settings in [&settings, &without] {
        let analysis = analyze(&frames, first_settings, bits_per_second);
        let encoder = Encoder::with_analysis(settings.clone(), &analysis).unwrap();
        let packets = encode_with(encoder, &frames);
        check(&packets);
        let bytes: usize = packets.iter().map(|packet| packet.data.len()).sum();
        let ratio = (bytes * 8 * 30) as f64 / (packets.len() as u64 * bits_per_second) as f64;
        // More than a quarter of the data is metadata, so it would be far off without that.
        assert!((0.85..1.15).contains(&ratio), "{ratio}");
    }
}

/// Threads may still be busy when nobody needs the results any more.
#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn encoder_can_stop_early() {
    let frame = &decode(video("inter.ivf")).unwrap()[0];
    let mut settings = EncoderSettings::default();
    settings.key_distance = 2;
    settings.threads = 3;
    let mut encoder = Encoder::new(settings).unwrap();
    for _ in 0..30 {
        encoder.encode(frame).unwrap();
    }
}

/// Larger frames have to be divided into tiles.
#[test]
fn tiles() {
    let source = &decode(video("intra.ivf")).unwrap()[0];
    for (width, height) in [(4097, 70), (4096, 2310)] {
        let frame = cut(source, width, height);
        let packets = encode(&frame, &[120]);
        let decoded = decode(&ivf(&frame, &packets)).unwrap();
        assert!(raw_samples(&decoded[0]) == raw_samples(&packets[0].frame));
    }
}

#[test]
fn wrong_input() {
    let color = ColorInfo::default();
    let new = |width, height, bit_depth, layout, planes: &[&[u16]]| {
        Frame::new(width, height, bit_depth, layout, color, planes)
    };
    let is_invalid = |result| matches!(result, Err(EncodeError::Invalid(_)));
    let (gray, yuv) = (ChromaLayout::Monochrome, ChromaLayout::Yuv420);
    assert!(new(3, 1, 8, gray, &[&[0, 9, 255]]).is_ok());
    assert!(new(3, 1, 8, yuv, &[&[0, 9, 255], &[1, 2], &[3, 4]]).is_ok());
    assert!(is_invalid(new(3, 1, 8, yuv, &[&[0, 9, 255], &[1, 2], &[3]])));
    assert!(is_invalid(new(3, 1, 8, yuv, &[&[0, 9, 255]])));
    assert!(is_invalid(new(3, 1, 8, gray, &[&[0, 9, 256]])));
    assert!(is_invalid(new(3, 1, 9, gray, &[&[0, 9, 255]])));
    assert!(is_invalid(new(0, 1, 8, gray, &[&[]])));
    assert!(is_invalid(new(1 << 17, 1, 8, gray, &[&[0; 1 << 17]])));
    let from_bytes = Frame::new(3, 1, 8, gray, color, &[&[0_u8, 9, 255]]).unwrap();
    let same = new(3, 1, 8, gray, &[&[0, 9, 255]]).unwrap();
    assert!(raw_samples(&from_bytes) == raw_samples(&same));

    assert!(matches!(Encoder::new(settings(0)), Err(EncodeError::Unsupported(_))));
    let mut with_9_bits = settings(100);
    with_9_bits.bit_depth = Some(9);
    assert!(matches!(Encoder::new(with_9_bits), Err(EncodeError::Invalid(_))));
    let mut too_much_grain = settings(100);
    too_much_grain.film_grain = 101;
    assert!(matches!(Encoder::new(too_much_grain), Err(EncodeError::Invalid(_))));
    let mut too_fast = settings(100);
    too_fast.speed = EncoderSettings::MAX_SPEED + 1;
    assert!(matches!(Encoder::new(too_fast), Err(EncodeError::Invalid(_))));

    let mut backwards = settings(100);
    backwards.zones = vec![Zone { first: 5, last: 4, quality: ZoneQuality::Quantizer(9) }];
    assert!(matches!(Encoder::new(backwards), Err(EncodeError::Invalid(_))));
    for (bits, rate) in [(0, (24, 1)), (1000, (0, 1)), (1000, (24, 0))] {
        assert!(matches!(FirstPass::new(settings(100), bits, rate), Err(EncodeError::Invalid(_))));
    }

    let mut encoder = Encoder::new(settings(100)).unwrap();
    encoder.encode(&new(3, 1, 8, gray, &[&[0, 9, 255]]).unwrap()).unwrap();
    let other = encoder.encode(&new(1, 3, 8, gray, &[&[0, 9, 255]]).unwrap());
    assert!(matches!(other, Err(EncodeError::Invalid(_))));
    encoder.encode(&new(3, 1, 8, gray, &[&[9, 9, 9]]).unwrap()).unwrap();

    let rgb = ColorInfo { matrix: 0, ..color };
    let frame = Frame::new::<u16>(1, 1, 8, yuv, rgb, &[&[0], &[0], &[0]]).unwrap();
    assert!(Encoder::new(settings(100)).unwrap().encode(&frame).is_err());
}

#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn packets_tell_what_they_contain() {
    let frames = decode(video("inter.ivf")).unwrap();
    // With all 8 of them, those at the start, in the middle and at the end of the group would be the
    // same, and only the first one would have data.
    let frames: Vec<Frame> = (0..20).map(|i| frames[i % 7].clone()).collect();
    let mut encoder = Encoder::new(settings(100)).unwrap();
    let progress = encoder.progress();
    assert!(encoder.info().is_none());
    let mut packets = Vec::new();
    for frame in &frames {
        packets.extend(encoder.encode(frame).unwrap());
        assert!(progress.frames() >= packets.len());
    }
    let info = encoder.info().unwrap();
    assert_eq!((info.max_width as usize, info.bit_depth), (frames[0].width(), 10));
    packets.extend(encoder.finish().unwrap());

    assert_eq!(progress.frames(), frames.len());
    let contents = |packet: &Packet| packet.contents.iter().map(|frame| frame.size).sum::<usize>();
    assert!(packets.iter().all(|packet| contents(packet) < packet.data.len()));
    assert_eq!(packets.iter().map(|packet| packet.contents.len()).sum::<usize>(), frames.len());
    assert_eq!(packets[0].contents[0].layer, 0);
    // The last frame of the group comes first, and has more data than those that nobody needs.
    let group = &packets[1].contents;
    assert_eq!(group[0].layer, 1);
    assert!(group[0].quantizer < group[group.len() - 1].quantizer);
}
