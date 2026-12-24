//! Filters that improve a frame after all of its blocks are decoded.

mod cdef;
mod deblock;
mod restoration;
mod superres;

use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader};
use crate::tile::Decoded;

/// Runs all filters that a frame uses, and gives the final samples.
pub(crate) fn finish_planes(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    decoded: &mut Decoded,
) -> Vec<Grid<u16>> {
    deblock::deblock(sequence, header, decoded);
    let mut deblocked = std::mem::take(&mut decoded.planes);
    let cdef = cdef::filter_directions(sequence, header, decoded, &deblocked);
    if decoded.restoration.is_empty() && !header.size.uses_superres() {
        return cdef.unwrap_or(deblocked);
    }
    let mut filtered = cdef.unwrap_or_else(|| deblocked.clone());
    if header.size.uses_superres() {
        filtered = superres::upscale(sequence, header, &filtered);
        if decoded.restoration.is_empty() {
            return filtered;
        }
        deblocked = superres::upscale(sequence, header, &deblocked);
    }
    restoration::restore(sequence, header, &decoded.restoration, &deblocked, &filtered)
}
