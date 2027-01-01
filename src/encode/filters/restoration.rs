//! Choosing filters that bring the parts of a frame closer to the source (loop restoration). Only
//! the Wiener filter is used, which goes over the rows and then over the columns of a part.

use super::{Filters, BAND};
use crate::cdf::Cdfs;
use crate::encode::costs::BitCounter;
use crate::encode::quality::BIT_PRICE;
use crate::encode::restoration::{write_filter, WienerFilter};
use crate::filter::restoration::{Buffers, Part, Units, REACH, STRIDE};
use crate::grid::Grid;
use crate::header::{FrameHeader, Restoration, RestorationKind};
use crate::simd::{dispatch, Ints, Short, Shorts, Simd};
use crate::tile::restoration::{Previous, RestorationFilter, WIENER_LIMITS};
use std::ops::Range;

/// The places of the two directions in a filter
const VERTICAL: usize = 0;
const HORIZONTAL: usize = 1;

/// The filters of the units in a plane.
pub(in crate::encode) type UnitFilters = Grid<Option<WienerFilter>>;

impl Filters<'_> {
    /// Finds the filters that bring the frame closest to the source, and puts their results into the
    /// planes if someone needs them. `deblocked` is the frame before the directional filter. Returns
    /// the filters of each plane.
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
        let units = |plane: usize| Units::new(self.sequence, header, plane);
        let mut search = UnitSearch {
            filters: self,
            units: (0..planes.len()).map(units).collect(),
            deblocked,
            samples: planes,
        };
        let bands = search.bands();
        search.find_filters(&bands);
        let results = self.threads.in_parallel(bands.clone(), |band| search.restore_band(band));
        let chosen = search.choose(cdfs, &bands, &results);
        for (restoration, filters) in header.restoration.iter_mut().zip(&chosen) {
            if filters.data().iter().any(Option::is_some) {
                restoration.kind = RestorationKind::Wiener;
            }
        }
        if !self.needs_samples {
            return chosen;
        }
        let units = search.units;
        let outputs = planes.iter_mut().enumerate().flat_map(|(plane, output)| {
            let height = (BAND * 4) >> self.sequence.shifts(plane).1;
            let stride = output.stride();
            output.data_mut().chunks_mut(height * stride)
        });
        let work = bands.into_iter().zip(results).zip(outputs).collect();
        self.threads.in_parallel(
            work,
            |(((plane, rows), (restored, _)), output): (_, &mut [u16])| {
                for part in units[plane].parts(rows.clone()) {
                    if chosen[plane][part.unit].is_some() {
                        for row in part.rows {
                            let samples = restored.row(row, part.columns.clone());
                            let start = (row - rows.start) * restored.stride() + part.columns.start;
                            output[start..start + samples.len()].copy_from_slice(samples);
                        }
                    }
                }
            },
        );
        chosen
    }
}

/// Some rows of a plane, which has a number.
type Band = (usize, Range<usize>);

/// Looks for the filters of all planes.
struct UnitSearch<'a> {
    filters: &'a Filters<'a>,
    units: Vec<Units>,
    deblocked: &'a [Grid<u16>],
    samples: &'a [Grid<u16>],
}

impl UnitSearch<'_> {
    /// Divides the planes into parts for several threads.
    fn bands(&self) -> Vec<Band> {
        let planes = self.samples.iter().enumerate();
        let bands = planes.flat_map(|(plane, samples)| {
            let height = (BAND * 4) >> self.filters.sequence.shifts(plane).1;
            let end = samples.rows().end;
            (0..end).step_by(height).map(move |row| (plane, row..(row + height).min(end)))
        });
        bands.collect()
    }

    /// Finds the filter with the smallest squared error for each unit: first the best one for the
    /// horizontal direction alone, and then a vertical one for what comes out of it.
    fn find_filters(&mut self, bands: &[Band]) {
        for direction in [HORIZONTAL, VERTICAL] {
            let measure = |(plane, rows): Band| (plane, self.measure(plane, rows, direction));
            let results = self.filters.threads.in_parallel(bands.to_vec(), measure);
            let mut all: Vec<Grid<Sums>> = Vec::new();
            for units in &self.units {
                let (rows, columns) = (units.filters.rows(), units.filters.columns());
                all.push(Grid::new(rows, columns, Sums::default()));
            }
            for (plane, sums) in results {
                sums.into_iter().for_each(|(unit, sums)| all[plane][unit].add(&sums));
            }
            for (plane, (units, sums)) in self.units.iter_mut().zip(all).enumerate() {
                for (unit, sums) in units.filters.data_mut().iter_mut().zip(sums.data()) {
                    let mut filter = wiener(unit);
                    filter[direction] = sums.best_factors(plane);
                    *unit = Some(RestorationFilter::Wiener(filter));
                }
            }
        }
    }

    /// Finds out how the samples of a band depend on the ones around them in one direction. Before
    /// the vertical one, the horizontal filters are used.
    fn measure(
        &self,
        plane: usize,
        rows: Range<usize>,
        direction: usize,
    ) -> Vec<((usize, usize), Sums)> {
        let bit_depth = u32::from(self.filters.sequence.info.bit_depth);
        let units = &self.units[plane];
        let mut buffers = Buffers::default();
        let mut lines = vec![0; buffers.input().len()];
        let measure = |part: Part| {
            units.load(&part, &self.deblocked[plane], &self.samples[plane], &mut buffers);
            let input = buffers.input();
            let width = part.columns.len();
            if direction == VERTICAL {
                let factors = wiener(&units.filters[part.unit])[HORIZONTAL];
                let lines = lines.chunks_exact_mut(STRIDE).zip(input.chunks_exact(STRIDE));
                for (line, input) in lines.take(part.rows.len() + 2 * REACH) {
                    filter_line(input, factors, bit_depth + 7 - LINE_BITS, &mut line[..width]);
                }
            }
            let mut sums = Sums::default();
            for (y, row) in part.rows.enumerate() {
                let source = self.filters.source[plane].row(row, part.columns.clone());
                if direction == HORIZONTAL {
                    let line = &input[(y + REACH) * STRIDE..];
                    let parts = std::array::from_fn(|i| &line[i..i + width]);
                    add_products(parts, source, [0; 2], &mut sums.0);
                } else {
                    let line = |i: usize| &lines[(y + i) * STRIDE..(y + i) * STRIDE + width];
                    let shifts =
                        [LINE_BITS.saturating_sub(bit_depth), bit_depth.saturating_sub(LINE_BITS)];
                    add_products(std::array::from_fn(line), source, shifts, &mut sums.0);
                }
            }
            (part.unit, sums)
        };
        units.parts(rows).map(measure).collect()
    }

    /// Runs the filters in a band. Returns the samples, and by how much each part gets better.
    fn restore_band(&self, (plane, rows): Band) -> (Grid<u16>, Vec<f32>) {
        let (deblocked, samples) = (&self.deblocked[plane], &self.samples[plane]);
        // The filters change a copy, and look at some rows more.
        let more_rows =
            rows.start.saturating_sub(REACH)..(rows.end + REACH).min(samples.rows().end);
        let mut restored = Grid::new(more_rows.clone(), samples.columns(), 0);
        for row in more_rows {
            restored.copy_row(samples, row, samples.columns());
        }
        let (units, output) = (&self.units[plane], &mut restored.view_mut());
        units.restore(deblocked, output, rows.clone(), &mut Buffers::default());
        let gain = |part: Part| {
            let error = |samples: &Grid<u16>| {
                let (rows, columns) = (part.rows.clone(), part.columns.clone());
                self.filters.area_error(plane, rows, columns, samples)
            };
            error(samples) - error(&restored)
        };
        let gains = self.units[plane].parts(rows).map(gain).collect();
        (restored, gains)
    }

    /// Decides which units get their filters.
    fn choose(
        &self,
        cdfs: &Cdfs,
        bands: &[Band],
        results: &[(Grid<u16>, Vec<f32>)],
    ) -> Vec<UnitFilters> {
        let choose = |(plane, units): (usize, &Units)| {
            let mut gains = Grid::new(units.filters.rows(), units.filters.columns(), 0.0);
            for ((_, rows), (_, all)) in
                bands.iter().zip(results).filter(|(band, _)| band.0 == plane)
            {
                for (part, gain) in units.parts(rows.clone()).zip(all) {
                    gains[part.unit] += gain;
                }
            }
            let bit_price = BIT_PRICE / self.filters.weights[plane];
            let mut cdf = cdfs.modes.use_wiener;
            let mut previous = Previous::default();
            let decide = |(gain, filter): (&f32, &Option<RestorationFilter>)| {
                let bits = |filter: Option<WienerFilter>| {
                    let mut counter = BitCounter::default();
                    write_filter(&mut counter, &mut { cdf }, plane, &filter, &mut { previous });
                    counter.bits()
                };
                let filter = Some(wiener(filter));
                let is_better = gain - bit_price * bits(filter) > -bit_price * bits(None);
                let chosen = filter.filter(|_| is_better);
                write_filter(&mut BitCounter::default(), &mut cdf, plane, &chosen, &mut previous);
                chosen
            };
            let chosen = gains.data().iter().zip(units.filters.data()).map(decide).collect();
            Grid::from_data(gains.rows(), gains.columns(), chosen)
        };
        self.units.iter().enumerate().map(choose).collect()
    }
}

/// The filter of a unit, which does nothing if there is none yet.
fn wiener(filter: &Option<RestorationFilter>) -> WienerFilter {
    match filter {
        Some(RestorationFilter::Wiener(filter)) => *filter,
        _ => WienerFilter::default(),
    }
}

/// The samples between the horizontal and the vertical filter have so many bits. With more, the
/// sums of `add_products` could become too large.
const LINE_BITS: u32 = 11;

/// The length of the vectors here.
const LANES: usize = 16;

dispatch! {
    /// Runs a filter along a line, and divides the result by a power of two. The result for a sample
    /// goes three places to the left.
    fn filter_line(
        input: &[u16],
        factors: [i8; 3],
        shift: u32,
        output: &mut [i16],
    ) = filter_with_vectors;

    /// Adds the products of the differences that `Sums` needs for a line. `parts` are the samples at
    /// the seven places of the filter. The source is shifted to the left and to the right to get as
    /// many bits as these.
    fn add_products[T: Short](
        parts: [&[T]; 7],
        source: &[u16],
        shifts: [u32; 2],
        sums: &mut [[i64; 4]; 3],
    ) = add_with_vectors;
}

#[inline(always)]
fn filter_with_vectors<S: Simd>(
    simd: S,
    input: &[u16],
    factors: [i8; 3],
    shift: u32,
    output: &mut [i16],
) {
    let simd = simd.eight();
    let [a, b, c] = factors.map(i16::from);
    let outer = simd.short_pairs(a, b);
    let inner = simd.short_pairs(c, 128 - 2 * (a + b + c));
    let round = 1 << shift >> 1;
    for (i, output) in output.chunks_mut(LANES).enumerate() {
        let mut parts = [simd.shorts(0); 7];
        for (k, part) in parts.iter_mut().enumerate() {
            *part = simd.load_shorts::<_, LANES>(&input[i * LANES + k..]);
        }
        let outside = (parts[0] + parts[6]).interleave(parts[1] + parts[5]);
        let inside = (parts[2] + parts[4]).interleave(parts[3]);
        let mut halves = [simd.ints(0); 2];
        for (half, (outside, inside)) in halves.iter_mut().zip(outside.into_iter().zip(inside)) {
            let sum = outside.multiply_pairs(outer) + inside.multiply_pairs(inner);
            *half = sum.offset(round).shift_right(shift);
        }
        let result = halves[0].pack(halves[1]);
        if output.len() == LANES {
            result.store::<_, LANES>(output);
        } else {
            let mut all = [0; LANES];
            result.store::<_, LANES>(&mut all);
            output.copy_from_slice(&all[..output.len()]);
        }
    }
}

#[inline(always)]
fn add_with_vectors<S: Simd, T: Short>(
    simd: S,
    parts: [&[T]; 7],
    source: &[u16],
    shifts: [u32; 2],
    sums: &mut [[i64; 4]; 3],
) {
    /// So many vectors can be added up: with 12 bits, differences have up to 14 bits, and 32
    /// products of them fit into 32 bits.
    const COUNT: usize = 16;
    let simd = simd.eight();
    let scale = simd.shorts(1 << shifts[0]);
    let mut done = 0;
    while done < source.len() {
        let end = (done + COUNT * LANES).min(source.len());
        let mut totals = [[simd.ints(0); 4]; 3];
        while done < end {
            let mut loaded = [simd.shorts(0); 7];
            let wanted = if done + LANES <= end {
                for (loaded, part) in loaded.iter_mut().zip(parts) {
                    *loaded = simd.load_shorts::<_, LANES>(&part[done..]);
                }
                simd.load_shorts::<_, LANES>(&source[done..])
            } else {
                // Zeros at the end change nothing.
                let count = end - done;
                for (loaded, part) in loaded.iter_mut().zip(parts) {
                    let mut line = [T::default(); LANES];
                    line[..count].copy_from_slice(&part[done..end]);
                    *loaded = simd.load_shorts::<_, LANES>(&line);
                }
                let mut line = [0; LANES];
                line[..count].copy_from_slice(&source[done..end]);
                simd.load_shorts::<_, LANES>(&line)
            };
            let center = loaded[3];
            let twice = center + center;
            let values = [
                loaded[0] + loaded[6] - twice,
                loaded[1] + loaded[5] - twice,
                loaded[2] + loaded[4] - twice,
                wanted.multiply(scale).shift_right_unsigned(shifts[1]) - center,
            ];
            for (i, totals) in totals.iter_mut().enumerate() {
                for k in i..4 {
                    totals[k] = totals[k] + values[i].multiply_pairs(values[k]);
                }
            }
            done += LANES;
        }
        for (i, totals) in totals.iter().enumerate() {
            for k in i..4 {
                let mut total = [0; LANES / 2];
                totals[k].store(&mut total);
                for value in total {
                    sums[i][k] += i64::from(value);
                }
            }
        }
    }
}

/// Three linear equations for the factors that make the squared error smallest. The factors belong
/// to the differences between the neighbors of a sample and the sample itself. The part to the left
/// of the diagonal is not filled in, because the equations are symmetric.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sums([[i64; 4]; 3]);

impl Sums {
    fn add(&mut self, other: &Self) {
        for (sum, other) in self.0.iter_mut().flatten().zip(other.0.iter().flatten()) {
            *sum += other;
        }
    }

    /// Solves the equations, and rounds the factors to the values that a file can have.
    fn best_factors(&self, plane: usize) -> [i8; 3] {
        let mut rows = self.0.map(|row| row.map(|sum| sum as f64));
        for (i, k) in [(1, 0), (2, 0), (2, 1)] {
            rows[i][k] = rows[k][i];
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;

    /// The products are the same as those of a simple loop, for all lengths and up to the largest
    /// samples.
    #[test]
    fn adds_all_products() {
        fn check<S: Simd>(simd: S, max: u16, shifts: [u32; 2]) {
            let mut random = Random::new(1);
            let mut line = || -> Vec<u16> {
                // Only extreme values
                (0..400).map(|_| if random.below(2) > 0 { max } else { 0 }).collect()
            };
            let (parts, source): ([Vec<u16>; 7], _) = (std::array::from_fn(|_| line()), line());
            for width in [1, 15, 16, 17, 100, 256, 384] {
                let mut expected = Sums::default();
                for x in 0..width {
                    let part = |i: usize| i64::from(parts[i][x]);
                    let value = |i: usize| part(i) + part(6 - i) - 2 * part(3);
                    let target = (i64::from(source[x]) << shifts[0] >> shifts[1]) - part(3);
                    let values = [value(0), value(1), value(2), target];
                    for (i, k) in (0..3).flat_map(|i| (i..4).map(move |k| (i, k))) {
                        expected.0[i][k] += values[i] * values[k];
                    }
                }
                let mut sums = Sums::default();
                let parts = parts.each_ref().map(|part| &part[..width]);
                add_with_vectors(simd, parts, &source[..width], shifts, &mut sums.0);
                assert_eq!(sums, expected, "{width}");
            }
        }
        with_all_vectors!(check(4095, [0; 2]));
        with_all_vectors!(check(255, [3, 0]));
        with_all_vectors!(check(2047, [0, 1]));
    }

    #[test]
    fn filters_lines() {
        fn check<S: Simd>(simd: S) {
            let mut random = Random::new(1);
            let input: Vec<u16> = (0..64).map(|_| random.below(1024) as u16).collect();
            for (width, factors) in [(48, [3, -7, 15]), (5, [-5, 8, 46]), (17, [10, -23, -17])] {
                let mut output = vec![0; width];
                filter_with_vectors(simd, &input, factors, 6, &mut output);
                for (x, &output) in output.iter().enumerate() {
                    let sample = |i: usize| i32::from(input[x + i]);
                    let sum = |i: usize| {
                        let factor = i32::from(factors[i]);
                        factor * (sample(i) + sample(6 - i) - 2 * sample(3))
                    };
                    let all = 128 * sample(3) + sum(0) + sum(1) + sum(2);
                    assert_eq!(i32::from(output), (all + 32) >> 6, "{x} of {width}");
                }
            }
        }
        with_all_vectors!(check());
    }

    /// Finds the filter that has made the target.
    #[test]
    fn finds_factors() {
        let mut random = Random::new(1);
        let input: Vec<u16> = (0..390).map(|_| random.below(1000) as u16).collect();
        let factors = [5, -12, 30];
        let mut target = vec![0; 384];
        filter_line(&input, factors, 7, &mut target);
        let target: Vec<u16> = target.iter().map(|&sample| sample.max(0) as u16).collect();
        let mut sums = Sums::default();
        add_products(std::array::from_fn(|i| &input[i..i + 384]), &target, [0; 2], &mut sums.0);
        let found = sums.best_factors(0);
        for (found, factor) in found.into_iter().zip(factors) {
            assert!((found - factor).abs() <= 2, "{found} instead of {factor}");
        }
        assert_eq!(sums.best_factors(1)[0], 0);
    }
}
