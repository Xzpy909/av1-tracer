//! Choosing filters that bring the parts of a frame closer to the source (loop restoration). Only
//! the Wiener filter is used, which goes over the rows and then over the columns of a part.

use super::Filters;
use crate::cdf::Cdfs;
use crate::encode::costs::BitCounter;
use crate::encode::restoration::{write_filter, WienerFilter};
use crate::encode::search::squared_error;
use crate::filter::restoration::{Buffers, Units, REACH, STRIDE};
use crate::grid::Grid;
use crate::header::{FrameHeader, Restoration, RestorationKind};
use crate::pool::in_parallel;
use crate::tile::restoration::{Previous, RestorationFilter, WIENER_LIMITS};

/// The places of the two directions in a filter
const VERTICAL: usize = 0;
const HORIZONTAL: usize = 1;

/// The filters of the units in a plane.
pub(in crate::encode) type UnitFilters = Grid<Option<WienerFilter>>;

impl Filters<'_> {
    /// Finds the filters that bring the frame closest to the source, and runs them. `deblocked` is
    /// the frame before the directional filter. Returns the filters of each plane.
    pub(super) fn restore(
        &self,
        header: &mut FrameHeader,
        cdfs: &Cdfs,
        deblocked: &[Grid<u16>],
        planes: &mut [Grid<u16>],
    ) -> Vec<UnitFilters> {
        // Small units fit better, which pays off if there are many bits anyway.
        let unit_size_log2 = if header.quantization.base_index < 100 { 7 } else { 8 };
        header.restoration = [Restoration { kind: RestorationKind::None, unit_size_log2 }; 3];
        let work = planes.iter_mut().zip(deblocked).enumerate().collect();
        let all = in_parallel(self.threads, work, |(plane, (samples, deblocked))| {
            let mut buffers = Buffers::default();
            let mut units = Units::without_filters(self.sequence, header, plane);
            let search = UnitSearch { plane, deblocked, samples, source: &self.source[plane] };
            let filters = search.find_filters(&units, &mut buffers);
            for (unit, &filter) in units.filters.data_mut().iter_mut().zip(filters.data()) {
                *unit = Some(RestorationFilter::Wiener(filter));
            }
            let mut restored = samples.clone();
            units.restore(deblocked, samples, &mut restored, &mut buffers);
            let price = self.bit_price / self.weights[plane.min(1)];
            let filters = search.choose(&units, &filters, &mut restored, cdfs, price);
            *samples = restored;
            filters
        });
        for (restoration, filters) in header.restoration.iter_mut().zip(&all) {
            if filters.data().iter().any(Option::is_some) {
                restoration.kind = RestorationKind::Wiener;
            }
        }
        all
    }
}

/// Looks for the filters of a plane.
struct UnitSearch<'a> {
    plane: usize,
    deblocked: &'a Grid<u16>,
    samples: &'a Grid<u16>,
    source: &'a Grid<u16>,
}

impl UnitSearch<'_> {
    /// Finds the filter with the smallest squared error for each unit: first the best one for the
    /// horizontal direction alone, and then a vertical one for what comes out of it.
    fn find_filters(&self, units: &Units, buffers: &mut Buffers) -> Grid<WienerFilter> {
        let (rows, columns) = (units.filters.rows(), units.filters.columns());
        let mut filters = Grid::new(rows.clone(), columns.clone(), WienerFilter::default());
        let mut lines = vec![0.0; buffers.input().len()];
        for direction in [HORIZONTAL, VERTICAL] {
            let mut sums = Grid::new(rows.clone(), columns.clone(), Sums::default());
            for part in units.parts(0..self.samples.rows().end) {
                units.load(&part, self.deblocked, self.samples, buffers);
                let input = buffers.input();
                if direction == VERTICAL {
                    let factors = filters[part.unit][HORIZONTAL];
                    let lines = lines.chunks_exact_mut(STRIDE).zip(input.chunks_exact(STRIDE));
                    for (line, input) in lines.take(part.rows.len() + 2 * REACH) {
                        filter_line(input, factors, &mut line[..part.columns.len()]);
                    }
                }
                let sums = &mut sums[part.unit];
                for (y, row) in part.rows.enumerate() {
                    let source = self.source.row(row, part.columns.clone());
                    if direction == HORIZONTAL {
                        let line = &input[(y + REACH) * STRIDE..];
                        sums.add_line(std::array::from_fn(|i| &line[i..]), source);
                    } else {
                        let lines = &lines[y * STRIDE..];
                        sums.add_line(std::array::from_fn(|i| &lines[i * STRIDE..]), source);
                    }
                }
            }
            for (filter, sums) in filters.data_mut().iter_mut().zip(sums.data()) {
                filter[direction] = sums.best_factors(self.plane);
            }
        }
        filters
    }

    /// Decides which units get their filters. The samples of the others are copied to the output
    /// again.
    fn choose(
        &self,
        units: &Units,
        filters: &Grid<WienerFilter>,
        output: &mut Grid<u16>,
        cdfs: &Cdfs,
        bit_price: f32,
    ) -> UnitFilters {
        // By how much each filter makes the error smaller
        let mut gains = Grid::new(filters.rows(), filters.columns(), 0.0);
        let all = 0..self.samples.rows().end;
        for part in units.parts(all.clone()) {
            for row in part.rows {
                let source = self.source.row(row, part.columns.clone());
                let error = |samples: &Grid<u16>| {
                    squared_error(samples.row(row, part.columns.clone()), source) as f32
                };
                gains[part.unit] += error(self.samples) - error(output);
            }
        }
        let mut cdf = cdfs.modes.use_wiener;
        let mut previous = Previous::default();
        let mut chosen = Grid::new(filters.rows(), filters.columns(), None);
        let places = gains.data().iter().zip(filters.data()).zip(chosen.data_mut());
        for ((gain, &filter), chosen) in places {
            let bits = |filter: Option<WienerFilter>| {
                let mut counter = BitCounter::default();
                write_filter(&mut counter, &mut { cdf }, self.plane, &filter, &mut { previous });
                counter.bits()
            };
            if gain - bit_price * bits(Some(filter)) > -bit_price * bits(None) {
                *chosen = Some(filter);
            }
            let counter = &mut BitCounter::default();
            write_filter(counter, &mut cdf, self.plane, chosen, &mut previous);
        }
        for part in units.parts(all).filter(|part| chosen[part.unit].is_none()) {
            for row in part.rows {
                let samples = self.samples.row(row, part.columns.clone());
                output.row_mut(row, part.columns.clone()).copy_from_slice(samples);
            }
        }
        chosen
    }
}

/// Runs a filter along a line. The result for a sample goes three places to the left.
fn filter_line(input: &[u16], factors: [i8; 3], output: &mut [f32]) {
    let [a, b, c] = factors.map(|factor| f32::from(factor) / 128.0);
    let center = 1.0 - 2.0 * (a + b + c);
    let parts: [&[u16]; 7] = std::array::from_fn(|i| &input[i..i + output.len()]);
    for (x, output) in output.iter_mut().enumerate() {
        let pair = |i: usize| f32::from(parts[i][x] + parts[6 - i][x]);
        *output = a * pair(0) + b * pair(1) + c * pair(2) + center * f32::from(parts[3][x]);
    }
}

/// Three linear equations for the factors that make the squared error smallest. The factors belong
/// to the differences between the neighbors of a sample and the sample itself.
#[derive(Clone, Copy, Default)]
struct Sums([[f64; 4]; 3]);

impl Sums {
    /// Adds the samples of a line. `parts` are the samples at the seven places of the filter.
    fn add_line<T: Copy + Into<f32>>(&mut self, parts: [&[T]; 7], source: &[u16]) {
        let parts = parts.map(|part| &part[..source.len()]);
        let mut sums = [[0f32; 4]; 3];
        for (x, &source) in source.iter().enumerate() {
            let [a, b, c, center, d, e, f] = parts.map(|part| part[x].into());
            let target = f32::from(source) - center;
            let values = [a + f - 2.0 * center, b + e - 2.0 * center, c + d - 2.0 * center, target];
            for (sums, factor) in sums.iter_mut().zip(values) {
                for (sum, value) in sums.iter_mut().zip(values) {
                    *sum += factor * value;
                }
            }
        }
        for (sum, part) in self.0.iter_mut().flatten().zip(sums.iter().flatten()) {
            *sum += f64::from(*part);
        }
    }

    /// Solves the equations, and rounds the factors to the values that a file can have.
    fn best_factors(&self, plane: usize) -> [i8; 3] {
        let mut rows = self.0;
        // The first factor for color planes is always zero.
        let first = usize::from(plane > 0);
        for (i, row) in rows.iter_mut().enumerate() {
            // Keeps the factors small if there are hardly any differences.
            row[i] = row[i] * 1.0001 + 1.0;
        }
        for i in first..3 {
            let pivot = rows[i];
            for (_, row) in rows.iter_mut().enumerate().filter(|&(j, _)| j != i) {
                let factor = row[i] / pivot[i];
                row.iter_mut().zip(pivot).for_each(|(value, pivot)| *value -= factor * pivot);
            }
        }
        std::array::from_fn(|i| {
            let factor = if i < first { 0.0 } else { rows[i][3] / rows[i][i] };
            let (min, max, _) = WIENER_LIMITS[i];
            (factor * 128.0).round().clamp(f64::from(min), f64::from(max)) as i8
        })
    }
}
