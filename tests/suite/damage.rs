//! Damaged videos must give errors, and never a panic.

use crate::videos::{checksum, decode, packets, video, VIDEOS};
use av1_tracer::{DecodeError, Decoder};

/// Decodes all packets, whatever happens.
fn decode_all(packets: &[Vec<u8>]) {
    let mut decoder = Decoder::new();
    decoder.set_max_samples(1 << 18);
    for packet in packets {
        let _ = decoder.decode(packet);
    }
}

/// Numbers that look random, but are the same each time.
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % limit
    }
}

#[test]
fn changed_bits() {
    let mut random = Random(1);
    for &(_, data, _) in VIDEOS {
        let packets = packets(data);
        for i in 0..40 {
            let mut packets = packets.clone();
            let at = random.below(packets.len());
            let packet = &mut packets[at];
            // Often in the headers
            let end = if i % 2 == 0 { packet.len().min(40) } else { packet.len() };
            packet[random.below(end)] ^= 1 << random.below(8);
            decode_all(&packets);
        }
    }
}

#[test]
fn cut_off_packets() {
    for &(name, data, _) in VIDEOS {
        let packet = &packets(data)[0];
        for length in (1..packet.len()).step_by(packet.len() / 30) {
            decode_all(&[packet[..length].to_vec()]);
        }
        let cut = &packet[..packet.len() - 1];
        assert!(Decoder::new().decode(cut).is_err(), "{name}");
    }
}

#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn missing_key_frame() {
    let packets = packets(video("inter.ivf"));
    // The later packets do not have the sequence header.
    assert!(matches!(Decoder::new().decode(&packets[1]), Err(DecodeError::Invalid(_))));

    // With a damaged key frame, the frames after it cannot be decoded either.
    let mut decoder = Decoder::new();
    let key_frame = &packets[0];
    assert!(decoder.decode(&key_frame[..key_frame.len() - 1]).is_err());
    assert!(decoder.decode(&packets[1]).is_err());

    // Everything is fine again from the next key frame on.
    let mut frames = Vec::new();
    for packet in &packets {
        frames.extend(decoder.decode(packet).unwrap());
    }
    assert_eq!(checksum(&frames), checksum(&decode(video("inter.ivf")).unwrap()));
}

/// Frames cannot be predicted from others with more bits per sample.
#[test]
fn other_kind_of_reference() {
    let (first, second) = (packets(video("inter.ivf")), packets(video("inter-10-bits-grain.ivf")));
    for (first, second) in [(&first, &second), (&second, &first)] {
        // The new sequence header starts behind the two bytes of a temporal delimiter.
        let start = &second[0][..4 + usize::from(second[0][3])];
        assert_eq!((start[0], start[2]), (0x12, 0x0a));
        for threads in [1, 4] {
            let mut decoder = Decoder::new();
            decoder.set_threads(threads);
            decoder.decode(&first[0]).unwrap();
            let result = decoder.decode(&[start, &second[1][2..]].concat());
            assert!(matches!(result, Err(DecodeError::MissingReference)));
        }
    }
}

#[test]
fn large_frames_can_be_refused() {
    let mut decoder = Decoder::new();
    decoder.set_max_samples(1000);
    let result = decoder.decode(&packets(video("intra.ivf"))[0]);
    assert!(matches!(result, Err(DecodeError::TooLarge)));
}

/// Tiles are read at the same time, but the error is always that of the first damaged one.
#[test]
fn threads_find_the_same_errors() {
    let mut random = Random(2);
    let packets = packets(video("tiles.ivf"));
    let decode = |packets: &[Vec<u8>], threads| {
        let mut decoder = Decoder::new();
        decoder.set_threads(threads);
        let results = packets.iter().map(|packet| decoder.decode(packet));
        results.map(|frames| frames.map(|frames| checksum(&frames))).collect::<Vec<_>>()
    };
    for i in 0..60 {
        let mut packets = packets.clone();
        for packet in &mut packets {
            let at = random.below(packet.len());
            packet[at] ^= 1 << random.below(8);
        }
        assert_eq!(decode(&packets, 1), decode(&packets, [2, 3, 4, 8][i % 4]));
    }
}

/// A delay changes neither the errors nor the frames between them.
#[test]
fn delay_gives_the_same_results() {
    let decode = |packets: &[Vec<u8>], threads, delay| {
        let mut decoder = Decoder::new();
        decoder.set_max_samples(1 << 18);
        decoder.set_threads(threads);
        decoder.set_delay(delay);
        let mut results: Vec<_> = packets.iter().map(|packet| decoder.decode(packet)).collect();
        results.extend(decoder.finish());
        let results = results.into_iter().skip(delay.min(packets.len()));
        results.map(|frames| frames.map(|frames| checksum(&frames))).collect::<Vec<_>>()
    };
    let mut random = Random(3);
    for &(name, data, _) in VIDEOS {
        let packets = packets(data);
        // Most other damaged videos only give errors in the headers, and not in the tiles.
        let runs = if name.starts_with("inter-422") { 60 } else { 12 };
        for i in 0..runs {
            let mut packets = packets.clone();
            for _ in 0..1 + i % 3 {
                let at = random.below(packets.len());
                match random.below(4) {
                    // Later packets refer to this one.
                    0 => drop(packets.remove(at)),
                    1 => packets[at].clear(),
                    kind => {
                        let packet = &mut packets[at];
                        let end = if kind == 2 { packet.len().min(40) } else { packet.len() };
                        if end > 0 {
                            packet[random.below(end)] ^= 1 << random.below(8);
                        }
                    }
                }
                packets.extend(packets.is_empty().then(Vec::new));
            }
            let expected = decode(&packets, 1, 0);
            assert_eq!(expected.len(), packets.len());
            for (threads, delay) in [(1, 1), (4, 1 + i % 5)] {
                let results = decode(&packets, threads, delay);
                assert_eq!(results, expected, "{name}, run {i}, {threads} threads, delay {delay}");
            }
        }
    }
}
