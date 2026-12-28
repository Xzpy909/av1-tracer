//! The names of colors, as FFmpeg, x265 and SVT-AV1 have them. The numbers are those of ITU-T H.273.

/// The number of a name in one of the lists below. The number itself is also fine.
pub fn number(option: &str, names: &[(&str, u8)], text: &str) -> Result<u8, String> {
    let known = names.iter().find(|(name, _)| *name == text).map(|name| name.1);
    known.or_else(|| text.parse().ok()).ok_or_else(|| {
        // Other names for the same number come later.
        let mut list: Vec<&(&str, u8)> = Vec::new();
        for name in names {
            if list.iter().all(|other| other.1 != name.1) {
                list.push(name);
            }
        }
        let list: Vec<&str> = list.iter().map(|name| name.0).collect();
        format!("{option} is a number or one of these, not {text}:\n{}", list.join(", "))
    })
}

pub const PRIMARIES: &[(&str, u8)] = &[
    ("bt709", 1),
    ("unknown", 2),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("bt601", 6),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("film", 8),
    ("bt2020", 9),
    ("bt2100", 9),
    ("xyz", 10),
    ("smpte428", 10),
    ("smpte431", 11),
    ("smpte432", 12),
    ("ebu3213", 22),
];

pub const TRANSFERS: &[(&str, u8)] = &[
    ("bt709", 1),
    ("unknown", 2),
    ("gamma22", 4),
    ("bt470m", 4),
    ("gamma28", 5),
    ("bt470bg", 5),
    ("bt601", 6),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("linear", 8),
    ("srgb", 13),
    ("iec61966-2-1", 13),
    ("bt2020-10", 14),
    ("bt2020-12", 15),
    ("pq", 16),
    ("smpte2084", 16),
    ("smpte428", 17),
    ("hlg", 18),
    ("arib-std-b67", 18),
];

pub const MATRICES: &[(&str, u8)] = &[
    ("rgb", 0),
    ("identity", 0),
    ("gbr", 0),
    ("bt709", 1),
    ("unknown", 2),
    ("fcc", 4),
    ("bt470bg", 5),
    ("bt601", 6),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("ycgco", 8),
    ("bt2020nc", 9),
    ("bt2020-ncl", 9),
    ("bt2020c", 10),
    ("bt2020-cl", 10),
    ("smpte2085", 11),
    ("ictcp", 14),
];
