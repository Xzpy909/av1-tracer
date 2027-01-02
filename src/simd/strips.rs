//! Strips of 8 columns, for filters that look at the samples around a block.

use super::Offset;

/// 8 columns of 12 rows: those of a row of blocks, and 2 above and below them. The columns start 2
/// before those of a block.
///
/// There are 8 rows for each distance from the block: first those from 2 above it, and last those
/// from 2 below its first one. So each of them starts at a cache line.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct ColumnStrip(pub(super) [[u8; 64]; 5]);

impl ColumnStrip {
    pub const EMPTY: Self = ColumnStrip([[0; 64]; 5]);
}

/// A distance of up to 2 rows and 2 columns in strips.
#[derive(Clone, Copy)]
pub(crate) struct Step {
    /// Which rows of a strip to take. This is below 5.
    pub(super) rows: usize,
    /// How many bits of each row come before the first sample.
    pub(super) bits: u64,
}

impl Step {
    pub const fn new(offset: Offset) -> Self {
        let (y, x) = offset.position();
        Step { rows: (2 + y) as usize, bits: (8 * (2 + x)) as u64 }
    }
}
