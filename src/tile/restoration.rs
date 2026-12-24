//! Reading the parameters of the loop restoration filter.

use super::Tile;
use crate::header::{inverse_recenter, RestorationKind, SUPERRES_NUMERATOR};
use crate::symbol::SymbolDecoder;

/// The filter for a square part of a plane.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RestorationUnit {
    pub plane: usize,
    /// The place of the unit, counted in units.
    pub row: usize,
    pub column: usize,
    pub filter: RestorationFilter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestorationFilter {
    /// The first three of seven factors, in the vertical and horizontal direction. The filters
    /// are symmetric.
    Wiener([[i8; 3]; 2]),
    /// Which set of parameters to use, and weights for the two filters.
    SelfGuided(u8, [i8; 2]),
}

/// The last filters of each kind. New ones are written as differences from them.
#[derive(Clone, Copy)]
pub(super) struct Previous {
    wiener: [[i8; 3]; 2],
    self_guided: [i8; 2],
}

impl Default for Previous {
    fn default() -> Self {
        Previous { wiener: [[3, -7, 15]; 2], self_guided: [-32, 31] }
    }
}

/// The radius of both filters for each parameter set.
const RADII: [[u8; 2]; 16] = {
    let mut radii = [[2, 1]; 16];
    let mut i = 10;
    while i < 14 {
        radii[i] = [0, 1];
        i += 1;
    }
    radii[14] = [2, 0];
    radii[15] = [2, 0];
    radii
};

impl Tile<'_> {
    /// Reads the filters of all units that start in a superblock.
    pub(super) fn read_restoration_units(&mut self, row: usize, column: usize, size: usize) {
        let header = self.frame.header;
        if header.intrabc {
            return;
        }
        for plane in 0..self.planes {
            let restoration = &header.restoration[plane];
            if restoration.kind == RestorationKind::None {
                continue;
            }
            let (shift_x, shift_y) = self.shifts(plane);
            let unit = 1usize << restoration.unit_size_log2;
            let (width, height) = header.size.plane_size(shift_x, shift_y);
            let count = |length: usize| ((length + unit / 2) / unit).max(1);
            let rows = {
                let start = |row: usize| (row * (4 >> shift_y)).div_ceil(unit);
                start(row)..start(row + size).min(count(height))
            };
            let columns = {
                // The units are in the frame as it is after scaling it up.
                let (numerator, denominator) = match header.size.uses_superres() {
                    true => (header.size.superres_denominator, unit * SUPERRES_NUMERATOR),
                    false => (1, unit),
                };
                let start =
                    |column: usize| (column * (4 >> shift_x) * numerator).div_ceil(denominator);
                start(column)..start(column + size).min(count(width))
            };
            for row in rows {
                for column in columns.clone() {
                    if let Some(filter) = self.read_restoration_filter(plane, restoration.kind) {
                        let unit = RestorationUnit { plane, row, column, filter };
                        self.output.restoration.push(unit);
                    }
                }
            }
        }
    }

    fn read_restoration_filter(
        &mut self,
        plane: usize,
        kind: RestorationKind,
    ) -> Option<RestorationFilter> {
        let modes = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        let kind = match kind {
            RestorationKind::Switchable => symbols.symbol(&mut modes.restoration_type),
            RestorationKind::Wiener => usize::from(symbols.flag(&mut modes.use_wiener)),
            _ => 2 * usize::from(symbols.flag(&mut modes.use_sgrproj)),
        };
        let previous = &mut self.restoration[plane];
        match kind {
            0 => None,
            1 => {
                const LIMITS: [(i8, i8, u32); 3] = [(-5, 10, 1), (-23, 8, 2), (-17, 46, 3)];
                for filter in &mut previous.wiener {
                    // The filters for the color planes are shorter.
                    let first = usize::from(plane > 0);
                    for (factor, (min, max, bits)) in filter.iter_mut().zip(LIMITS).skip(first) {
                        *factor = read_near(symbols, min, max, bits, *factor);
                    }
                }
                let mut filter = previous.wiener;
                if plane > 0 {
                    filter[0][0] = 0;
                    filter[1][0] = 0;
                }
                Some(RestorationFilter::Wiener(filter))
            }
            _ => {
                let set = symbols.bits(4) as u8;
                let radii = RADII[usize::from(set)];
                let weights = &mut previous.self_guided;
                weights[0] = match radii[0] {
                    0 => 0,
                    _ => read_near(symbols, -96, 31, 4, weights[0]),
                };
                weights[1] = match radii[1] {
                    0 => (128 - i32::from(weights[0])).clamp(-32, 95) as i8,
                    _ => read_near(symbols, -32, 95, 4, weights[1]),
                };
                Some(RestorationFilter::SelfGuided(set, *weights))
            }
        }
    }
}

/// Reads a number from `min` to `max` that is likely to be close to `reference`.
fn read_near(symbols: &mut SymbolDecoder, min: i8, max: i8, bits: u32, reference: i8) -> i8 {
    let (min, max, reference) = (i32::from(min), i32::from(max), i32::from(reference));
    let last = max - min;
    let reference = reference - min;
    let value = read_subexponential(symbols, last as u32 + 1, bits) as i32;
    let value = if 2 * reference <= last + 1 {
        inverse_recenter(reference, value)
    } else {
        last - inverse_recenter(last - reference, value)
    };
    (value + min) as i8
}

/// Reads a number below `count`. Small numbers take fewer bits.
fn read_subexponential(symbols: &mut SymbolDecoder, count: u32, bits: u32) -> u32 {
    let mut start = 0;
    let mut width = bits;
    loop {
        if count <= start + 3 * (1 << width) {
            return start + symbols.below(count - start);
        }
        if !symbols.bit() {
            return start + symbols.bits(width);
        }
        start += 1 << width;
        if start > 1 << bits {
            width += 1;
        }
    }
}
