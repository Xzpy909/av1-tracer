//! Writing the parameters of the loop restoration filter.

use super::filters::UnitFilters;
use super::frame::FrameContext;
use super::search::SUPERBLOCK_LOG2;
use super::symbol::SymbolSink;
use crate::cdf::Cdfs;
use crate::header::RestorationKind;
use crate::tile::restoration::{Previous, WIENER_LIMITS};

/// The first three of seven factors, in the vertical and horizontal direction. The filters are
/// symmetric.
pub(super) type WienerFilter = [[i8; 3]; 2];

impl FrameContext<'_> {
    /// Writes the filters of all units that start in a superblock.
    pub fn write_restoration_units(
        &self,
        (row, column): (usize, usize),
        filters: &[UnitFilters],
        previous: &mut [Previous; 3],
        symbols: &mut impl SymbolSink,
        cdfs: &mut Cdfs,
    ) {
        let size = 1 << (SUPERBLOCK_LOG2 - 2);
        for (plane, (filters, previous)) in filters.iter().zip(previous).enumerate() {
            let restoration = &self.header.restoration[plane];
            if restoration.kind == RestorationKind::None {
                continue;
            }
            let (shift_x, shift_y) = self.shifts(plane);
            let (width, height) = self.header.size.plane_size(shift_x, shift_y);
            let area =
                |start: usize, shift: usize| start * (4 >> shift)..(start + size) * (4 >> shift);
            let columns = restoration.units_from(area(column, shift_x), (1, 1), width);
            for row in restoration.units_from(area(row, shift_y), (1, 1), height) {
                for column in columns.clone() {
                    let filter = &filters[(row, column)];
                    write_filter(symbols, &mut cdfs.modes.use_wiener, plane, filter, previous);
                }
            }
        }
    }
}

/// Writes the filter of a unit, or that it has none. The factors are written as differences from
/// those of the last filter in the same plane.
pub(super) fn write_filter(
    symbols: &mut impl SymbolSink,
    cdf: &mut [u16; 3],
    plane: usize,
    filter: &Option<WienerFilter>,
    previous: &mut Previous,
) {
    symbols.flag(filter.is_some(), cdf);
    let Some(filter) = filter else { return };
    // The filters for the color planes are shorter.
    let first = usize::from(plane > 0);
    for (factors, previous) in filter.iter().zip(&mut previous.wiener) {
        let factors = factors.iter().zip(previous).zip(WIENER_LIMITS);
        for ((&factor, previous), limits) in factors.skip(first) {
            write_near(symbols, factor, limits, *previous);
            *previous = factor;
        }
    }
}

/// Writes a number from `min` to `max`. It takes fewer bits if it is close to `reference`.
fn write_near(
    symbols: &mut impl SymbolSink,
    value: i8,
    (min, max, bits): (i8, i8, u32),
    reference: i8,
) {
    let from_min = |value: i8| i32::from(value) - i32::from(min);
    let (last, value, reference) = (from_min(max), from_min(value), from_min(reference));
    let value = if 2 * reference <= last + 1 {
        recenter(reference, value)
    } else {
        recenter(last - reference, last - value)
    };
    write_subexponential(symbols, value as u32, last as u32 + 1, bits);
}

/// Changes the order of numbers so that those around `reference` come first.
fn recenter(reference: i32, value: i32) -> i32 {
    if value > 2 * reference {
        value
    } else if value >= reference {
        2 * (value - reference)
    } else {
        2 * (reference - value) - 1
    }
}

/// Writes a number below `count`. Small numbers take fewer bits.
fn write_subexponential(symbols: &mut impl SymbolSink, value: u32, count: u32, bits: u32) {
    let mut start = 0;
    let mut width = bits;
    while count > start + 3 * (1 << width) {
        let end = start + (1 << width);
        symbols.bit(value >= end);
        if value < end {
            return symbols.bits(value - start, width);
        }
        start = end;
        if start > 1 << bits {
            width += 1;
        }
    }
    symbols.below(value - start, count - start);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::symbol::SymbolEncoder;
    use crate::symbol::SymbolDecoder;
    use crate::tile::restoration::read_near;

    #[test]
    fn writes_all_factors() {
        let mut symbols = SymbolEncoder::new();
        let mut written = Vec::new();
        for limits @ (min, max, _) in WIENER_LIMITS {
            for (reference, value) in (min..=max).flat_map(|r| (min..=max).map(move |v| (r, v))) {
                write_near(&mut symbols, value, limits, reference);
                written.push((limits, reference, value));
            }
        }
        let bytes = symbols.finish();
        let mut symbols = SymbolDecoder::new(&bytes, false);
        for (limits, reference, value) in written {
            assert_eq!(read_near(&mut symbols, limits, reference), value);
        }
    }
}
