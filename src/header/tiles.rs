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
        let shift = if superblock_128 { 5 } else { 4 };
        let columns = size.mi_cols.div_ceil(1 << shift);
        let rows = size.mi_rows.div_ceil(1 << shift);
        let sample_shift = shift + 2;
        let max_width = MAX_TILE_WIDTH >> sample_shift;
        let max_area = MAX_TILE_AREA >> (2 * sample_shift);
        let min_columns_log2 = tile_log2(max_width, columns);
        let max_columns_log2 = tile_log2(1, columns.min(MAX_TILES));
        let max_rows_log2 = tile_log2(1, rows.min(MAX_TILES));
        let min_tiles_log2 = min_columns_log2.max(tile_log2(max_area, rows * columns));

        let column_starts;
        let row_starts;
        let columns_log2;
        let rows_log2;
        if r.flag()? {
            // Tiles of equal size.
            columns_log2 = read_increments(r, min_columns_log2, max_columns_log2)?;
            column_starts = equal_steps(columns, columns_log2, shift, size.mi_cols);
            let min_rows_log2 = min_tiles_log2.saturating_sub(columns_log2);
            rows_log2 = read_increments(r, min_rows_log2, max_rows_log2)?;
            row_starts = equal_steps(rows, rows_log2, shift, size.mi_rows);
        } else {
            let widest;
            (column_starts, widest) = read_steps(r, columns, max_width, shift, size.mi_cols)?;
            columns_log2 = tile_log2(1, column_starts.len() - 1);
            let mut max_area = rows * columns;
            if min_tiles_log2 > 0 {
                max_area >>= min_tiles_log2 + 1;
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
