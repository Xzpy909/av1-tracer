//! How a frame is divided into tiles.

use super::size::FrameSize;
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

const MAX_TILE_WIDTH: usize = 4096;
const MAX_TILE_AREA: usize = 4096 * 2304;
const MAX_TILES: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TileInfo {
    /// Where each column starts, in units of 4x4 luma samples, and the end of the last one.
    pub column_starts: Vec<usize>,
    pub row_starts: Vec<usize>,
    pub columns_log2: u32,
    pub rows_log2: u32,
    /// The tile whose symbol statistics are kept for later frames.
    pub context_update_tile: usize,
    /// The number of bytes that hold the size of a tile.
    pub size_bytes: usize,
}

/// How many tiles a frame can have if all have the same size, as base 2 logarithms.
pub(crate) struct TileLimits {
    pub min_columns_log2: u32,
    pub max_columns_log2: u32,
    pub max_rows_log2: u32,
    min_tiles_log2: u32,
}

impl TileLimits {
    pub fn new(size: &FrameSize, superblock_128: bool) -> Self {
        let shift = superblock_shift(superblock_128);
        let columns = size.mi_cols.div_ceil(1 << shift);
        let rows = size.mi_rows.div_ceil(1 << shift);
        let sample_shift = shift + 2;
        let max_area = MAX_TILE_AREA >> (2 * sample_shift);
        let min_columns_log2 = tile_log2(MAX_TILE_WIDTH >> sample_shift, columns);
        TileLimits {
            min_columns_log2,
            max_columns_log2: tile_log2(1, columns.min(MAX_TILES)),
            max_rows_log2: tile_log2(1, rows.min(MAX_TILES)),
            min_tiles_log2: min_columns_log2.max(tile_log2(max_area, rows * columns)),
        }
    }

    /// The more columns there are, the fewer rows are needed.
    pub fn min_rows_log2(&self, columns_log2: u32) -> u32 {
        self.min_tiles_log2.saturating_sub(columns_log2)
    }
}

/// The base 2 logarithm of the size of a superblock in units of 4 samples.
fn superblock_shift(superblock_128: bool) -> usize {
    if superblock_128 {
        5
    } else {
        4
    }
}

/// The smallest `k` for which `size << k` is at least `target`.
fn tile_log2(size: usize, target: usize) -> u32 {
    let mut k = 0;
    while size << k < target {
        k += 1;
    }
    k
}

impl TileInfo {
    pub fn parse(r: &mut BitReader, size: &FrameSize, superblock_128: bool) -> Result<Self> {
        let shift = superblock_shift(superblock_128);
        let columns = size.mi_cols.div_ceil(1 << shift);
        let rows = size.mi_rows.div_ceil(1 << shift);
        let limits = TileLimits::new(size, superblock_128);

        let column_starts;
        let row_starts;
        let columns_log2;
        let rows_log2;
        if r.flag()? {
            // Tiles of equal size.
            columns_log2 = read_increments(r, limits.min_columns_log2, limits.max_columns_log2)?;
            column_starts = equal_steps(columns, columns_log2, shift, size.mi_cols);
            let min_rows_log2 = limits.min_rows_log2(columns_log2);
            rows_log2 = read_increments(r, min_rows_log2, limits.max_rows_log2)?;
            row_starts = equal_steps(rows, rows_log2, shift, size.mi_rows);
        } else {
            let widest;
            let max_width = MAX_TILE_WIDTH >> (shift + 2);
            (column_starts, widest) = read_steps(r, columns, max_width, shift, size.mi_cols)?;
            columns_log2 = tile_log2(1, column_starts.len() - 1);
            let mut max_area = rows * columns;
            if limits.min_tiles_log2 > 0 {
                max_area >>= limits.min_tiles_log2 + 1;
            }
            let max_height = (max_area / widest).max(1);
            (row_starts, _) = read_steps(r, rows, max_height, shift, size.mi_rows)?;
            rows_log2 = tile_log2(1, row_starts.len() - 1);
        }

        let mut context_update_tile = 0;
        let mut size_bytes = 0;
        if columns_log2 + rows_log2 > 0 {
            context_update_tile = r.bits(columns_log2 + rows_log2)? as usize;
            size_bytes = r.bits(2)? as usize + 1;
        }
        let tiles = TileInfo {
            column_starts,
            row_starts,
            columns_log2,
            rows_log2,
            context_update_tile,
            size_bytes,
        };
        if context_update_tile >= tiles.count() {
            return Err(DecodeError::Invalid("the tile to learn from does not exist"));
        }
        Ok(tiles)
    }

    /// Divides a frame into tiles of equal size, as few as possible. Nothing is known yet about
    /// the sizes of their data.
    pub fn fewest(size: &FrameSize, superblock_128: bool) -> Self {
        let limits = TileLimits::new(size, superblock_128);
        let columns_log2 = limits.min_columns_log2;
        Self::equal(size, superblock_128, columns_log2, limits.min_rows_log2(columns_log2))
    }

    /// Divides a frame into as many tiles as possible that have at least `area` samples on average, up
    /// to a power of two. They are about as wide as high.
    pub fn with_area(size: &FrameSize, superblock_128: bool, area: usize) -> Self {
        let limits = TileLimits::new(size, superblock_128);
        let (mut columns_log2, mut rows_log2) = (limits.min_columns_log2, 0);
        while (size.width * size.height) >> (columns_log2 + rows_log2 + 1) >= area {
            let is_wide = size.width >> columns_log2 >= size.height >> rows_log2;
            if is_wide && columns_log2 < limits.max_columns_log2 {
                columns_log2 += 1;
            } else if rows_log2 < limits.max_rows_log2 {
                rows_log2 += 1;
            } else {
                break;
            }
        }
        let rows_log2 = rows_log2.max(limits.min_rows_log2(columns_log2));
        Self::equal(size, superblock_128, columns_log2, rows_log2)
    }

    /// The same for other numbers of tiles, which are given as base 2 logarithms.
    pub fn equal(
        size: &FrameSize,
        superblock_128: bool,
        columns_log2: u32,
        rows_log2: u32,
    ) -> Self {
        let shift = superblock_shift(superblock_128);
        let starts =
            |length: usize, log2| equal_steps(length.div_ceil(1 << shift), log2, shift, length);
        TileInfo {
            column_starts: starts(size.mi_cols, columns_log2),
            row_starts: starts(size.mi_rows, rows_log2),
            columns_log2,
            rows_log2,
            context_update_tile: 0,
            size_bytes: 0,
        }
    }

    pub fn columns(&self) -> usize {
        self.column_starts.len() - 1
    }

    pub fn rows(&self) -> usize {
        self.row_starts.len() - 1
    }

    pub fn count(&self) -> usize {
        self.columns() * self.rows()
    }
}

fn read_increments(r: &mut BitReader, min: u32, max: u32) -> Result<u32> {
    let mut value = min;
    while value < max && r.flag()? {
        value += 1;
    }
    Ok(value)
}

/// Starts of tiles that all have the same size, except for the last one.
fn equal_steps(superblocks: usize, log2: u32, shift: usize, end: usize) -> Vec<usize> {
    let step = superblocks.div_ceil(1 << log2);
    let mut starts: Vec<usize> = (0..superblocks).step_by(step).map(|s| s << shift).collect();
    starts.push(end);
    starts
}

/// Starts of tiles whose sizes are in the header, and the largest of these sizes.
fn read_steps(
    r: &mut BitReader,
    superblocks: usize,
    max: usize,
    shift: usize,
    end: usize,
) -> Result<(Vec<usize>, usize)> {
    let mut starts = Vec::new();
    let mut start = 0;
    let mut widest = 0;
    while start < superblocks {
        starts.push(start << shift);
        let size = r.below((superblocks - start).min(max) as u32)? as usize + 1;
        widest = widest.max(size);
        start += size;
    }
    if starts.len() > MAX_TILES {
        return Err(DecodeError::Invalid("there are too many tiles"));
    }
    starts.push(end);
    Ok((starts, widest))
}
