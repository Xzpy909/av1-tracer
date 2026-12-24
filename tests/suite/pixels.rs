//! Whether the pixels are right.

use crate::videos::{checksum, decode, packets, video, VIDEOS};
use av1_tracer::{read_info, ChromaLayout, Decoder};

#[test]
fn same_pixels_as_dav1d() {
    for &(name, data, expected) in VIDEOS {
        let frames = decode(data).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(checksum(&frames), expected, "{name}");
    }
}

#[test]
fn film_grain_can_be_switched_off() {
    let data = video("inter-10-bits-grain.ivf");
    let mut decoder = Decoder::new();
    decoder.set_film_grain(false);
    let mut frames = Vec::new();
    for packet in packets(data) {
        frames.extend(decoder.decode(&packet).unwrap());
    }
    let with_grain = decode(data).unwrap();
    assert_eq!(frames.len(), with_grain.len());
    assert_ne!(checksum(&frames), checksum(&with_grain));
}

#[test]
fn frame_properties() {
    let data = video("inter-422-12-bits.ivf");
    let info = read_info(&packets(data)[0]).unwrap();
    assert_eq!((info.max_width, info.max_height), (176, 144));
    assert_eq!((info.layout, info.bit_depth), (ChromaLayout::Yuv422, 12));

    let frame = &decode(data).unwrap()[0];
    assert_eq!((frame.width(), frame.height(), frame.bit_depth()), (176, 144, 12));
    let sizes: Vec<_> = frame.planes().map(|p| (p.width(), p.height(), p.rows().len())).collect();
    assert_eq!(sizes, [(176, 144, 144), (88, 144, 144), (88, 144, 144)]);

    let frame = &decode(video("odd-size.ivf")).unwrap()[0];
    let sizes: Vec<_> = frame.planes().map(|p| (p.width(), p.height())).collect();
    assert_eq!(sizes, [(99, 61), (50, 31), (50, 31)]);
    assert_eq!(decode(video("monochrome.ivf")).unwrap()[0].planes().len(), 1);
}
