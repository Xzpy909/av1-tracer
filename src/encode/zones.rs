//! Parts of a video that the user wants to look better or worse than the rest.

use crate::error::EncodeError;

/// Some frames of a video that should look better or worse than the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Zone {
    /// The numbers of the first and the last frame, which both belong to the zone. The first frame of
    /// the video has the number 0. A zone can go on after the end of the video.
    pub first: usize,
    /// See `first`.
    pub last: usize,
    /// How good the frames should look.
    pub quality: ZoneQuality,
}

/// How good the frames of a [`Zone`] should look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ZoneQuality {
    /// This takes the place of [`EncoderSettings::quantizer`](crate::EncoderSettings::quantizer).
    Quantizer(u8),
    /// About how much data the frames get, in percent of what they would get without the zone. This
    /// is not exact, because it depends on the video how much data a better quality needs.
    Percent(u16),
}

pub(super) fn check(zones: &[Zone]) -> Result<(), EncodeError> {
    for zone in zones {
        if zone.first > zone.last {
            return Err(EncodeError::Invalid("a zone ends before it starts"));
        }
        match zone.quality {
            ZoneQuality::Quantizer(0) => {
                return Err(EncodeError::Unsupported("zones without any loss"));
            }
            ZoneQuality::Percent(0) => {
                return Err(EncodeError::Invalid("a zone needs some data"));
            }
            _ => {}
        }
    }
    Ok(())
}

/// The quality of a frame, if it is in a zone. If it is in several, the last one in the list counts.
pub(super) fn quality_at(zones: &[Zone], number: usize) -> Option<ZoneQuality> {
    let zone = zones.iter().rev().find(|zone| (zone.first..=zone.last).contains(&number));
    zone.map(|zone| zone.quality)
}

/// The number of frames until the next place where a zone starts or ends. Groups of frames end there,
/// so that all of their frames have the same quality.
pub(super) fn count_until_edge(zones: &[Zone], number: usize) -> usize {
    let edges = zones.iter().flat_map(|zone| [zone.first, zone.last.saturating_add(1)]);
    edges.filter_map(|edge| edge.checked_sub(number)).filter(|&n| n > 0).min().unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zones_have_edges() {
        let zone =
            |first, last, percent| Zone { first, last, quality: ZoneQuality::Percent(percent) };
        let zones = [zone(5, 9, 50), zone(8, usize::MAX, 200)];
        assert_eq!(check(&zones), Ok(()));
        let percents = [0, 5, 7, 8, 9, 10, 1000].map(|number| quality_at(&zones, number));
        let expected = [0, 50, 50, 200, 200, 200, 200].map(|percent| match percent {
            0 => None,
            _ => Some(ZoneQuality::Percent(percent)),
        });
        assert_eq!(percents, expected);
        let counts = [0, 4, 5, 8, 9].map(|number| count_until_edge(&zones, number));
        assert_eq!(counts, [5, 1, 3, 2, 1]);
        assert!(count_until_edge(&zones, 10) > 1 << 40);

        assert!(check(&[zone(3, 2, 100)]).is_err());
        assert!(check(&[zone(3, 3, 0)]).is_err());
        let lossless = Zone { first: 0, last: 1, quality: ZoneQuality::Quantizer(0) };
        assert!(check(&[lossless]).is_err());
    }
}
