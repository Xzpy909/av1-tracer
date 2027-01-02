//! The same video in different file formats.

use crate::videos::{checksum, decode, packets, video};

/// Appends a number in groups of seven bits.
fn push_size(out: &mut Vec<u8>, mut size: usize) {
    while size >= 0x80 {
        out.push(size as u8 | 0x80);
        size >>= 7;
    }
    out.push(size as u8);
}

/// Puts a length in front of some data.
fn sized(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    push_size(&mut out, data.len());
    out.extend_from_slice(data);
    out
}

/// Turns a packet into a temporal unit of Annex B, with one OBU in each frame unit.
fn to_annex_b(mut packet: &[u8]) -> Vec<u8> {
    let mut unit = Vec::new();
    while !packet.is_empty() {
        let (header, mut at, mut size) = (packet[0], 1, 0);
        assert_eq!(header & 0b110, 0b010, "the OBUs have sizes and no layers");
        for shift in (0..).step_by(7) {
            size |= usize::from(packet[at] & 0x7f) << shift;
            at += 1;
            if packet[at - 1] < 0x80 {
                break;
            }
        }
        let mut obu = vec![header & !0b010];
        obu.extend_from_slice(&packet[at..at + size]);
        unit.extend(sized(&sized(&obu)));
        packet = &packet[at + size..];
    }
    sized(&unit)
}

#[test]
#[cfg_attr(not(feature = "video"), ignore = "needs the feature `video`")]
fn obu_and_annex_b_files() {
    let data = video("inter.ivf");
    let expected = checksum(&decode(data).unwrap());
    let packets = packets(data);
    assert_eq!(checksum(&decode(&packets.concat()).unwrap()), expected);
    let annex_b: Vec<u8> = packets.iter().flat_map(|packet| to_annex_b(packet)).collect();
    assert_eq!(checksum(&decode(&annex_b).unwrap()), expected);
}
