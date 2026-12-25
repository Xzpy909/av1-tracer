//! Encoding frames and decoding them again.

use crate::damage::Random;
use crate::videos::{decode, raw_samples, video};
use av1_tracer::{
    ChromaLayout, ColorInfo, Decoder, EncodeError, Encoder, EncoderSettings, Frame, IvfWriter,
    Packet,
};

/// Videos in all formats: with 8 bits, 10 bits, 12 bits and 4:2:2, 4:4:4, and without color.
pub const FORMATS: [&str; 5] = [
    "intra.ivf",
    "inter-10-bits-grain.ivf",
    "inter-422-12-bits.ivf",
    "inter-444.ivf",
    "monochrome.ivf",
];

fn encoder(quantizer: u8) -> Encoder {
    let mut settings = EncoderSettings::default();
    settings.quantizer = quantizer;
    Encoder::new(settings).unwrap()
}

/// Encodes the same frame once with each quantizer.
pub fn encode(frame: &Frame, quantizers: &[u8]) -> Vec<Packet> {
    quantizers.iter().flat_map(|&quantizer| encoder(quantizer).encode(frame).unwrap()).collect()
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
fn videos_stay_similar() {
    for name in FORMATS {
        for (quantizer, limit) in [(1, 0.7), (50, 6.0), (150, 40.0)] {
            let mut encoder = encoder(quantizer);
            let mut decoder = Decoder::new();
            for frame in decode(video(name)).unwrap().iter().take(2) {
                let packets = encoder.encode(frame).unwrap();
                assert_eq!(packets.len(), 1);
                let decoded = decoder.decode(&packets[0].data).unwrap();
                assert_eq!(decoded.len(), 1);
                assert!(raw_samples(&decoded[0]) == raw_samples(&packets[0].frame), "{name}");
                assert_eq!(decoded[0].color(), frame.color());
                let scale = f64::from(1u32 << (frame.bit_depth() - 8)).powi(2);
                let error = error(frame, &decoded[0]) / scale;
                assert!(error < limit, "{name} with quantizer {quantizer}: {error}");
            }
            assert!(encoder.finish().unwrap().is_empty());
        }
    }
}

#[test]
fn any_number_of_threads() {
    let source = &decode(video("intra.ivf")).unwrap()[0];
    let encode = |threads| {
        let mut settings = EncoderSettings::default();
        settings.threads = threads;
        Encoder::new(settings).unwrap().encode(source).unwrap().remove(0).data
    };
    let data = encode(1);
    for threads in [0, 2, 3, 20] {
        assert!(encode(threads) == data, "{threads} threads");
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

    let mut settings = EncoderSettings::default();
    settings.quantizer = 0;
    assert!(matches!(Encoder::new(settings), Err(EncodeError::Unsupported(_))));

    let mut encoder = encoder(100);
    encoder.encode(&new(3, 1, 8, gray, &[&[0, 9, 255]]).unwrap()).unwrap();
    let other = encoder.encode(&new(1, 3, 8, gray, &[&[0, 9, 255]]).unwrap());
    assert!(matches!(other, Err(EncodeError::Invalid(_))));
    encoder.encode(&new(3, 1, 8, gray, &[&[9, 9, 9]]).unwrap()).unwrap();

    let rgb = ColorInfo { matrix: 0, ..color };
    let frame = Frame::new(1, 1, 8, yuv, rgb, &[&[0], &[0], &[0]]).unwrap();
    assert!(self::encoder(100).encode(&frame).is_err());
}
