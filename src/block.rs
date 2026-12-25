//! Sizes of blocks and transforms, prediction modes, and what is kept about each block.

use crate::header::{INTRA_FRAME, LAST_FRAME, NONE};

/// The size of a block in luma samples, or of the matching area of a color plane.
///
/// The order is the one of the specification, because the size selects probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum BlockSize {
    B4x4,
    B4x8,
    B8x4,
    B8x8,
    B8x16,
    B16x8,
    B16x16,
    B16x32,
    B32x16,
    B32x32,
    B32x64,
    B64x32,
    B64x64,
    B64x128,
    B128x64,
    B128x128,
    B4x16,
    B16x4,
    B8x32,
    B32x8,
    B16x64,
    B64x16,
}

use BlockSize::*;

impl BlockSize {
    /// The base 2 logarithm of the width in samples.
    pub const fn width_log2(self) -> usize {
        const TABLE: [u8; 22] = [2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 2, 4, 3, 5, 4, 6];
        TABLE[self as usize] as usize
    }

    /// The base 2 logarithm of the height in samples.
    pub const fn height_log2(self) -> usize {
        const TABLE: [u8; 22] = [2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6, 7, 6, 7, 4, 2, 5, 3, 6, 4];
        TABLE[self as usize] as usize
    }

    pub const fn width(self) -> usize {
        1 << self.width_log2()
    }

    pub const fn height(self) -> usize {
        1 << self.height_log2()
    }

    /// The width in units of 4 samples.
    pub const fn width4(self) -> usize {
        1 << (self.width_log2() - 2)
    }

    /// The height in units of 4 samples.
    pub const fn height4(self) -> usize {
        1 << (self.height_log2() - 2)
    }

    /// There is no block with one side more than four times the other.
    pub fn from_log2(width_log2: usize, height_log2: usize) -> Option<Self> {
        Some(match (width_log2, height_log2) {
            (2, 2) => B4x4,
            (2, 3) => B4x8,
            (2, 4) => B4x16,
            (3, 2) => B8x4,
            (3, 3) => B8x8,
            (3, 4) => B8x16,
            (3, 5) => B8x32,
            (4, 2) => B16x4,
            (4, 3) => B16x8,
            (4, 4) => B16x16,
            (4, 5) => B16x32,
            (4, 6) => B16x64,
            (5, 3) => B32x8,
            (5, 4) => B32x16,
            (5, 5) => B32x32,
            (5, 6) => B32x64,
            (6, 4) => B64x16,
            (6, 5) => B64x32,
            (6, 6) => B64x64,
            (6, 7) => B64x128,
            (7, 6) => B128x64,
            (7, 7) => B128x128,
            _ => return None,
        })
    }

    /// The size of the matching area of a plane that is smaller by the given shifts. There is none
    /// if it would be too narrow. Each side has at least 4 samples.
    pub fn subsampled(self, shift_x: usize, shift_y: usize) -> Option<Self> {
        let (width, height) = (self.width_log2(), self.height_log2());
        if shift_x > shift_y && width < height {
            return None;
        }
        Self::from_log2((width - shift_x).max(2), (height - shift_y).max(2))
    }

    /// Selects probabilities by the smaller side: 4, 8, 16, or more.
    pub fn group(self) -> usize {
        self.width_log2().min(self.height_log2()).min(5) - 2
    }

    /// The largest transform that fits.
    pub fn max_tx_size(self) -> TxSize {
        TxSize::from_log2(self.width_log2().min(6), self.height_log2().min(6))
    }

    /// The transform size for the color planes, given the size of the block there.
    pub fn uv_tx_size(self) -> TxSize {
        TxSize::from_log2(self.width_log2().min(5), self.height_log2().min(5))
    }

    /// How often the largest transform can be split until it is 4x4.
    pub fn max_tx_depth(self) -> usize {
        self.width_log2().max(self.height_log2()).min(6) - 2
    }

    /// Whether two predictions can be combined along a line.
    pub fn has_wedges(self) -> bool {
        (3..=5).contains(&self.width_log2()) && (3..=5).contains(&self.height_log2())
    }
}

/// The size of a transform, in the order of the specification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TxSize {
    #[default]
    T4x4,
    T8x8,
    T16x16,
    T32x32,
    T64x64,
    T4x8,
    T8x4,
    T8x16,
    T16x8,
    T16x32,
    T32x16,
    T32x64,
    T64x32,
    T4x16,
    T16x4,
    T8x32,
    T32x8,
    T16x64,
    T64x16,
}

use TxSize::*;

impl TxSize {
    /// The base 2 logarithm of the width in samples.
    pub const fn width_log2(self) -> usize {
        const TABLE: [u8; 19] = [2, 3, 4, 5, 6, 2, 3, 3, 4, 4, 5, 5, 6, 2, 4, 3, 5, 4, 6];
        TABLE[self as usize] as usize
    }

    /// The base 2 logarithm of the height in samples.
    pub const fn height_log2(self) -> usize {
        const TABLE: [u8; 19] = [2, 3, 4, 5, 6, 3, 2, 4, 3, 5, 4, 6, 5, 4, 2, 5, 3, 6, 4];
        TABLE[self as usize] as usize
    }

    pub const fn width(self) -> usize {
        1 << self.width_log2()
    }

    pub const fn height(self) -> usize {
        1 << self.height_log2()
    }

    /// The width in units of 4 samples.
    pub const fn width4(self) -> usize {
        1 << (self.width_log2() - 2)
    }

    /// The height in units of 4 samples.
    pub const fn height4(self) -> usize {
        1 << (self.height_log2() - 2)
    }

    /// The sides must be between 4 and 64, and one at most four times the other.
    pub fn from_log2(width_log2: usize, height_log2: usize) -> Self {
        const NO: TxSize = T4x4;
        const TABLE: [[TxSize; 5]; 5] = [
            [T4x4, T4x8, T4x16, NO, NO],
            [T8x4, T8x8, T8x16, T8x32, NO],
            [T16x4, T16x8, T16x16, T16x32, T16x64],
            [NO, T32x8, T32x16, T32x32, T32x64],
            [NO, NO, T64x16, T64x32, T64x64],
        ];
        TABLE[width_log2 - 2][height_log2 - 2]
    }

    /// The size one step smaller: the longer side is halved, or both sides of a square.
    pub fn split(self) -> Self {
        let (width, height) = (self.width_log2(), self.height_log2());
        match width.cmp(&height) {
            std::cmp::Ordering::Less => Self::from_log2(width, height - 1),
            std::cmp::Ordering::Greater => Self::from_log2(width - 1, height),
            std::cmp::Ordering::Equal if self == T4x4 => self,
            std::cmp::Ordering::Equal => Self::from_log2(width - 1, height - 1),
        }
    }

    /// The base 2 logarithm of the shorter side, minus 2.
    pub fn shorter(self) -> usize {
        self.width_log2().min(self.height_log2()) - 2
    }

    /// The base 2 logarithm of the longer side, minus 2.
    pub fn longer(self) -> usize {
        self.width_log2().max(self.height_log2()) - 2
    }
}

/// Prediction modes, as they are numbered in the specification. Modes from `NEAREST_MV` on
/// predict from other frames.
pub(crate) mod mode {
    pub const DC: u8 = 0;
    pub const V: u8 = 1;
    pub const H: u8 = 2;
    pub const D135: u8 = 4;
    pub const D113: u8 = 5;
    pub const D157: u8 = 6;
    pub const D203: u8 = 7;
    pub const D67: u8 = 8;
    pub const SMOOTH: u8 = 9;
    pub const SMOOTH_V: u8 = 10;
    pub const SMOOTH_H: u8 = 11;
    pub const PAETH: u8 = 12;
    /// Color samples are predicted from luma samples.
    pub const CFL: u8 = 13;
    pub const NEAREST_MV: u8 = 14;
    pub const NEAR_MV: u8 = 15;
    pub const GLOBAL_MV: u8 = 16;
    pub const NEW_MV: u8 = 17;
    pub const NEAREST_NEAREST_MV: u8 = 18;
    pub const NEAR_NEAR_MV: u8 = 19;
    pub const NEAREST_NEW_MV: u8 = 20;
    pub const NEW_NEAREST_MV: u8 = 21;
    pub const NEAR_NEW_MV: u8 = 22;
    pub const NEW_NEAR_MV: u8 = 23;
    pub const GLOBAL_GLOBAL_MV: u8 = 24;
    pub const NEW_NEW_MV: u8 = 25;

    /// Whether an intra mode copies samples along a direction.
    pub fn is_directional(mode: u8) -> bool {
        (V..=D67).contains(&mode)
    }

    /// Whether an intra mode mixes samples from both sides, or lets one side fade.
    pub fn is_smooth(mode: u8) -> bool {
        (SMOOTH..=SMOOTH_H).contains(&mode)
    }

    /// How one of the vectors of a block is written.
    pub fn single(mode: u8, list: usize) -> u8 {
        let modes = match mode {
            NEAREST_NEAREST_MV => [NEAREST_MV, NEAREST_MV],
            NEAR_NEAR_MV => [NEAR_MV, NEAR_MV],
            NEAREST_NEW_MV => [NEAREST_MV, NEW_MV],
            NEW_NEAREST_MV => [NEW_MV, NEAREST_MV],
            NEAR_NEW_MV => [NEAR_MV, NEW_MV],
            NEW_NEAR_MV => [NEW_MV, NEAR_MV],
            GLOBAL_GLOBAL_MV => [GLOBAL_MV, GLOBAL_MV],
            NEW_NEW_MV => [NEW_MV, NEW_MV],
            single => [single, single],
        };
        modes[list]
    }

    /// The first of the candidates that a mode can choose from. There are up to three of them.
    pub fn first_candidate(mode: u8) -> Option<usize> {
        match mode {
            NEW_MV | NEW_NEW_MV => Some(0),
            NEAR_MV | NEAR_NEAR_MV | NEAR_NEW_MV | NEW_NEAR_MV => Some(1),
            _ => None,
        }
    }

    /// Selects the probabilities for the mode of a block with two reference frames.
    pub fn compound_context(new_mv_context: usize, ref_mv_context: usize) -> usize {
        const CONTEXTS: [[u8; 5]; 3] = [[0, 1, 1, 1, 1], [1, 2, 3, 4, 4], [4, 4, 5, 6, 7]];
        usize::from(CONTEXTS[ref_mv_context / 2][new_mv_context.min(4)])
    }

    /// Whether a motion vector of the block was written as difference from a candidate.
    pub fn has_new_mv(mode: u8) -> bool {
        matches!(
            mode,
            NEW_MV | NEAREST_NEW_MV | NEW_NEAREST_MV | NEAR_NEW_MV | NEW_NEAR_MV | NEW_NEW_MV
        )
    }
}

/// A motion vector in units of 1/8 sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mv {
    pub row: i16,
    pub col: i16,
}

impl Mv {
    pub const ZERO: Mv = Mv { row: 0, col: 0 };

    pub fn new(row: i32, col: i32) -> Self {
        Mv { row: row as i16, col: col as i16 }
    }
}

/// What later blocks and the filters need to know about a block. It is kept for each 4x4 luma
/// samples.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockInfo {
    pub mv: [Mv; 2],
    /// Reference frames. The first is `INTRA_FRAME` for intra blocks. The second is `NONE` with a
    /// single reference, and `INTRA_FRAME` if an intra prediction is mixed in.
    pub references: [i8; 2],
    pub size: BlockSize,
    pub mode: u8,
    pub uv_mode: u8,
    pub segment_id: u8,
    /// Interpolation filters in the vertical and horizontal direction.
    pub filters: [u8; 2],
    /// The number of palette colors for luma and for the color planes.
    pub palette_sizes: [u8; 2],
    /// Changes of the loop filter strengths.
    pub delta_lf: [i8; 4],
    pub is_inter: bool,
    pub skip: bool,
    pub skip_mode: bool,
    pub comp_group_idx: bool,
    pub compound_idx: bool,
    /// Whether this place has been decoded at all.
    pub is_decoded: bool,
}

impl Default for BlockInfo {
    fn default() -> Self {
        BlockInfo {
            mv: [Mv::ZERO; 2],
            references: [INTRA_FRAME, NONE],
            size: B4x4,
            mode: mode::DC,
            uv_mode: mode::DC,
            segment_id: 0,
            filters: [0; 2],
            palette_sizes: [0; 2],
            delta_lf: [0; 4],
            is_inter: false,
            skip: false,
            skip_mode: false,
            comp_group_idx: false,
            compound_idx: false,
            is_decoded: false,
        }
    }
}

impl BlockInfo {
    /// Whether the block is predicted without another frame.
    pub fn is_intra(&self) -> bool {
        self.references[0] <= INTRA_FRAME
    }

    /// Whether the block is predicted from two frames.
    pub fn is_compound(&self) -> bool {
        self.references[1] >= LAST_FRAME
    }

    /// Whether the block uses one of the smooth modes in a plane.
    pub fn is_smooth(&self, plane: usize) -> bool {
        match plane {
            0 => mode::is_smooth(self.mode),
            _ => self.is_intra() && mode::is_smooth(self.uv_mode),
        }
    }
}

/// The places of the blocks above and to the left of a block that matter for a plane, or nothing
/// outside of the frame. Color samples of small blocks belong to the last of them, at an odd
/// position.
pub(crate) fn neighbors(
    (row, column): (usize, usize),
    (shift_x, shift_y): (usize, usize),
) -> [(Option<usize>, Option<usize>); 2] {
    let first_row = row >> shift_y << shift_y;
    let first_column = column >> shift_x << shift_x;
    [
        (first_row.checked_sub(1), Some(first_column + shift_x)),
        (Some(first_row + shift_y), first_column.checked_sub(1)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes() {
        assert_eq!((B16x64.width(), B16x64.height()), (16, 64));
        assert_eq!((B128x64.width4(), B128x64.height4()), (32, 16));
        assert_eq!(B4x4.subsampled(1, 1), Some(B4x4));
        assert_eq!(B4x16.subsampled(1, 1), Some(B4x8));
        assert_eq!(B32x16.subsampled(1, 0), Some(B16x16));
        assert_eq!(B8x16.subsampled(1, 0), None);
        assert_eq!(B128x64.max_tx_size(), T64x64);
        assert_eq!(B8x32.max_tx_depth(), 3);
        assert_eq!([B4x16.group(), B16x8.group(), B128x128.group()], [0, 1, 3]);
        for width in 2..=7 {
            for height in 2..=7 {
                if let Some(size) = BlockSize::from_log2(width, height) {
                    assert_eq!((size.width_log2(), size.height_log2()), (width, height));
                }
            }
        }
    }

    #[test]
    fn transform_sizes() {
        assert_eq!(T4x4.split(), T4x4);
        assert_eq!(T64x64.split(), T32x32);
        assert_eq!(T16x64.split(), T16x32);
        assert_eq!(T8x4.split(), T4x4);
        assert_eq!((T64x16.shorter(), T64x16.longer()), (2, 4));
    }
}
