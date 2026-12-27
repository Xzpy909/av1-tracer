//! Choosing the strengths of the directional filter (CDEF).

use super::Filters;
use crate::encode::quality::{BIT_PRICE, WEIGHT_SIZE};
use crate::filter::cdef::{
    add_blocks, add_primary, add_secondary, change, mark_outside, neighbors, Block, Filter, Kernel,
    CLARITIES,
};
use crate::filter::CodedFrame;
use crate::grid::Grid;
use crate::header::{Cdef, CdefStrength, FrameHeader};
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd};

/// The strengths to choose from: along the lines in a block, and across them. Others are rarely
/// better than these. `try_rows` depends on their order.
const STRENGTHS: [(u8, u8); 16] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 4),
    (1, 0),
    (1, 1),
    (1, 2),
    (1, 4),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (7, 0),
    (9, 0),
    (12, 0),
    (15, 0),
];

/// The first one that filters along the lines.
const FIRST_ALONG: usize = 4;

/// The errors of 64x64 areas after filtering them, for luma and color and for each strength. Each
/// entry has the errors of all areas.
type Errors = [[Vec<f32>; STRENGTHS.len()]; 2];

/// The filters with all strengths. Their direction is missing.
type Kernels = [Kernel; STRENGTHS.len()];

/// How to filter the blocks of a plane with each strength.
struct PlaneFilters {
    /// One of those with a strength along the lines.
    along: Filter,
    /// The filters for each clarity of blocks.
    kernels: [Kernels; CLARITIES],
}

impl PlaneFilters {
    fn new(frame: &CodedFrame, plane: usize) -> Self {
        let filters = STRENGTHS.map(|strength| Filter::new(frame, plane, to_header(strength)));
        PlaneFilters {
            kernels: std::array::from_fn(|clarity| {
                filters.each_ref().map(|filter| filter.kernel_for(clarity))
            }),
            along: Filter::new(frame, plane, to_header(STRENGTHS[FIRST_ALONG])),
        }
    }
}

impl Filters<'_> {
    /// Finds the strengths that bring the frame closest to the source. Returns the choice for
    /// each area of 64x64 samples, or -1 if it is not filtered.
    pub(super) fn choose_directions(
        &self,
        header: &mut FrameHeader,
        planes: &mut [Grid<u16>],
    ) -> Grid<i8> {
        let size = header.size;
        header.cdef.damping = 3 + (header.quantization.base_index >> 6);
        let (rows, columns) = (size.mi_rows.div_ceil(16), size.mi_cols.div_ceil(16));
        let mut choices = Grid::new(0..rows, 0..columns, -1);
        let frame = self.frame(header, &choices);
        mark_outside(&frame, 0..size.mi_rows * 4, planes);
        let planes = &*planes;
        let filters = (0..planes.len()).map(|plane| PlaneFilters::new(&frame, plane));
        let filters: Vec<PlaneFilters> = filters.collect();
        let results = self.threads.in_parallel((0..rows).collect(), |row| {
            let mut errors = Errors::default();
            let mut areas = Vec::new();
            let mut blocks = Vec::new();
            for column in 0..columns {
                blocks.clear();
                for row in (row * 16..size.mi_rows.min(row * 16 + 16)).step_by(2) {
                    add_blocks(&frame, row, column * 16, &mut blocks);
                }
                if !blocks.is_empty() {
                    areas.push((row, column));
                    self.measure_area(&frame, planes, &filters, &mut blocks, &mut errors);
                }
            }
            (areas, errors)
        });
        let (mut areas, mut errors) = (Vec::new(), Errors::default());
        for (more_areas, more_errors) in results {
            areas.extend(more_areas);
            for (errors, more) in errors.iter_mut().flatten().zip(more_errors.iter().flatten()) {
                errors.extend(more);
            }
        }
        let (cdef, chosen) = choose_strengths(&errors, self.effort.color_strengths);
        header.cdef = Cdef { damping: header.cdef.damping, ..cdef };
        for (area, choice) in areas.into_iter().zip(chosen) {
            choices[area] = choice as i8;
        }
        choices
    }

    /// Adds the errors for the blocks of an area.
    fn measure_area(
        &self,
        frame: &CodedFrame,
        planes: &[Grid<u16>],
        filters: &[PlaneFilters],
        blocks: &mut Vec<Block>,
        errors: &mut Errors,
    ) {
        // A part of the blocks is enough. If there are all of them, this moves the pattern a bit
        // from row to row.
        let (count, step) = (blocks.len(), self.effort.direction_blocks);
        let mut number = 0..;
        let mut is_measured = |i: usize| (i + i / 8 * (step / 2)) % step == 0;
        blocks.retain(|_| number.next().is_some_and(&mut is_measured));
        let share = count as f32 / blocks.len() as f32;
        for block in blocks.iter_mut() {
            block.find_direction(&planes[0], frame.sequence.info.bit_depth);
        }
        let mut sums = [[0.0; STRENGTHS.len()]; 2];
        let measured = if self.effort.color_strengths { planes.len() } else { 1 };
        for (plane, (samples, filters)) in planes.iter().zip(filters).enumerate().take(measured) {
            let shifts = frame.shifts(plane);
            let height = 8 >> shifts.1;
            let input = (samples.data(), samples.stride());
            for block in blocks.iter() {
                let (row, column) = block.place((0, 0));
                let weight = self.quality.weights[(row / WEIGHT_SIZE, column / WEIGHT_SIZE)];
                let (y, x) = block.place(shifts);
                let source = (self.source[plane].tail(y, x), self.source[plane].stride());
                let place = samples.index(y, x);
                let kernels = &filters.kernels[block.clarity()];
                let direction = filters.along.direction(block);
                let results = match shifts.0 {
                    0 => try_strengths(
                        kernels,
                        direction,
                        Rows::<_, 8>::new(source, height),
                        input,
                        place,
                        height,
                    ),
                    _ => try_strengths(
                        kernels,
                        direction,
                        Rows::<_, 4>::new(source, height),
                        input,
                        place,
                        height,
                    ),
                };
                for (result, sum) in results.outputs.iter().zip(&mut sums[plane.min(1)]) {
                    let error = match plane {
                        0 => texture_error(results.source, *result, frame.sequence.info.bit_depth),
                        _ => result.error as f32,
                    };
                    *sum += error * weight * self.weights[plane] * share;
                }
            }
        }
        for (errors, sums) in errors.iter_mut().flatten().zip(sums.iter().flatten()) {
            errors.push(*sums);
        }
    }
}

fn to_header((primary, secondary): (u8, u8)) -> CdefStrength {
    CdefStrength { primary, secondary }
}

/// The error of a block with 8x8 samples, which counts more if there is less texture than in the
/// source, or more. The filter could otherwise smooth too much.
fn texture_error(source: Sums, output: Sums, bit_depth: u8) -> f32 {
    let variance = |Sums { samples, squares, .. }: Sums| {
        squares as f32 - samples as f32 * samples as f32 / 64.0
    };
    let (a, b) = (variance(source), variance(output));
    let scale = (1 << (2 * (bit_depth - 8))) as f32;
    let factor = 0.5 * (a + b + 400.0 * scale) / (a * b + 20_000.0 * scale * scale).sqrt();
    output.error as f32 * factor
}

/// Sums for all samples of a block.
#[derive(Clone, Copy, Default)]
struct Sums {
    samples: i32,
    squares: i32,
    /// The squared differences from the source.
    error: i32,
}

/// What came out of the filter with each strength.
struct Results {
    source: Sums,
    outputs: [Sums; STRENGTHS.len()],
}

dispatch! {
    /// Filters a block with all strengths. The color planes only need the errors.
    fn try_strengths[const W: usize](
        kernels: &Kernels,
        direction: usize,
        source: Rows<u16, W>,
        input: (&[u16], usize),
        place: usize,
        height: usize,
    ) -> Results = try_block;
}

#[inline(always)]
fn try_block<S: Simd, const W: usize>(
    simd: S,
    kernels: &Kernels,
    direction: usize,
    source: Rows<u16, W>,
    input: (&[u16], usize),
    place: usize,
    height: usize,
) -> Results {
    // The smallest blocks have 16 samples.
    if W == 4 {
        try_rows(simd.eight(), kernels, direction, source, input, place, height)
    } else {
        try_rows(simd, kernels, direction, source, input, place, height)
    }
}

/// Everything that several strengths have in common is only done once: the differences between
/// samples, and the influence of others with the same strength along the lines or across them.
#[inline(always)]
fn try_rows<S: Simd, const W: usize>(
    simd: S,
    kernels: &Kernels,
    direction: usize,
    source: Rows<u16, W>,
    input: (&[u16], usize),
    place: usize,
    height: usize,
) -> Results {
    let zero = simd.shorts(0);
    let samples = Rows::<_, W>::new((&input.0[place..], input.1), height);
    // Without a filter along the lines, their direction does not matter.
    let directions = [0, direction];
    let along = neighbors::<W>(input, place, height, directions[1]);
    let across = directions
        .map(|direction| [2, 6].map(|turn| neighbors::<W>(input, place, height, direction + turn)));
    let mut source_sums = [simd.ints(0); 3];
    let mut sums = [[simd.ints(0); 3]; STRENGTHS.len()];
    for y in (0..height).step_by(2 * S::LANES / W) {
        let samples = simd.load_rows(samples, y);
        let source = simd.load_rows(source, y);
        add(simd, &mut source_sums, source, source);
        // The range of all samples around a sample
        let (mut min, mut max) = (samples, samples);

        // The influence along the lines, for the 9 strengths there are
        let mut differences = [(zero, zero); 4];
        for (difference, rows) in differences.iter_mut().zip(along) {
            let others = simd.load_rows(rows, y);
            (min, max) = (min.min_unsigned(others), max.max(others));
            *difference = (others - samples, (others - samples).abs());
        }
        let mut primary = [zero; 9];
        for (i, primary) in primary.iter_mut().enumerate() {
            let kernel = &kernels[if i > 0 { i + 7 } else { 4 }];
            let mut sums = [zero; 2];
            for (i, &(difference, size)) in differences.iter().enumerate() {
                sums[i / 2] = sums[i / 2] + kernel.primary.apply(simd, difference, size);
            }
            *primary = add_primary(simd, sums, kernel.primary_taps);
        }

        // The influence across the lines, for both directions and 3 strengths
        let mut secondary = [[zero; 3]; 2];
        for (i, secondary) in secondary.iter_mut().enumerate() {
            let mut differences = [(zero, zero); 8];
            for (difference, rows) in differences.iter_mut().zip(across[i].as_flattened()) {
                let others = simd.load_rows(*rows, y);
                if i == 1 {
                    (min, max) = (min.min_unsigned(others), max.max(others));
                }
                *difference = (others - samples, (others - samples).abs());
            }
            for (i, secondary) in secondary.iter_mut().enumerate() {
                let mut sums = [zero; 2];
                for (k, &(difference, size)) in differences.iter().enumerate() {
                    let influence = kernels[i + 1].secondary.apply(simd, difference, size);
                    sums[k % 4 / 2] = sums[k % 4 / 2] + influence;
                }
                *secondary = add_secondary(sums);
            }
        }

        add(simd, &mut sums[0], samples, source);
        for i in 0..3 {
            add(simd, &mut sums[1 + i], change(simd, samples, secondary[0][i]), source);
            let result = change(simd, samples, primary[0] + secondary[1][i]);
            add(simd, &mut sums[5 + i], result.max(min).min(max), source);
        }
        add(simd, &mut sums[4], change(simd, samples, primary[0]), source);
        for i in 1..9 {
            add(simd, &mut sums[7 + i], change(simd, samples, primary[i]), source);
        }
    }
    let mut results = Results { source: total(source_sums), outputs: Default::default() };
    for (output, sums) in results.outputs.iter_mut().zip(sums) {
        *output = total(sums);
    }
    results
}

/// Adds some samples to the sums for a block.
#[inline(always)]
fn add<S: Simd>(simd: S, sums: &mut [S::Ints; 3], samples: S::Shorts, source: S::Shorts) {
    let difference = samples - source;
    sums[0] = sums[0] + samples.multiply_pairs(simd.shorts(1));
    sums[1] = sums[1] + samples.multiply_pairs(samples);
    sums[2] = sums[2] + difference.multiply_pairs(difference);
}

#[inline(always)]
fn total<V: Ints>(sums: [V; 3]) -> Sums {
    Sums { samples: sums[0].sum(), squares: sums[1].sum(), error: sums[2].sum() }
}

dispatch! {
    /// Adds up the errors of all areas with the same strengths for luma and color, or with others if
    /// `before` is lower.
    fn add_smallest(luma: &[f32], chroma: &[f32], before: &[f32]) -> f32 = add_with_vectors;
}

/// The compiler turns the first loop into vector instructions.
#[inline(always)]
fn add_with_vectors<S: Simd>(_: S, luma: &[f32], chroma: &[f32], before: &[f32]) -> f32 {
    const LANES: usize = 16;
    let mut sums = [0.0; LANES];
    let [luma, chroma, before] = [luma, chroma, before].map(<[f32]>::as_chunks::<LANES>);
    for ((luma, chroma), before) in luma.0.iter().zip(chroma.0).zip(before.0) {
        for (i, sum) in sums.iter_mut().enumerate() {
            let error = luma[i] + chroma[i];
            *sum += if error < before[i] { error } else { before[i] };
        }
    }
    for ((luma, chroma), before) in luma.1.iter().zip(chroma.1).zip(before.1) {
        sums[0] += (luma + chroma).min(*before);
    }
    sums.iter().sum()
}

/// Chooses up to 8 pairs of strengths for luma and color, and one of them for each area. Both have
/// the same strength in each pair unless `is_apart` is set.
fn choose_strengths(errors: &Errors, is_apart: bool) -> (Cdef, Vec<usize>) {
    let areas = errors[0][0].len();
    let error_of = |(luma, chroma): (usize, usize), area: usize| {
        errors[0][luma][area] + errors[1][chroma][area]
    };
    // The smallest error of each area with some of the pairs
    let smallest = |pairs: &[(usize, usize)]| -> Vec<f32> {
        let error = |area| pairs.iter().map(|&pair| error_of(pair, area)).fold(f32::MAX, f32::min);
        (0..areas).map(error).collect()
    };
    // The pair that helps most in addition to others
    let find_next = |pairs: &[(usize, usize)]| {
        let before = smallest(pairs);
        let total = |&(luma, chroma): &(usize, usize)| {
            add_smallest(&errors[0][luma], &errors[1][chroma], &before)
        };
        let all = (0..STRENGTHS.len() * STRENGTHS.len())
            .map(|i| (i / STRENGTHS.len(), i % STRENGTHS.len()))
            .filter(|&(luma, chroma)| is_apart || luma == chroma);
        let totals = all.map(|pair| (total(&pair), pair));
        totals.min_by(|a, b| a.0.total_cmp(&b.0)).expect("there are several strengths").1
    };
    let mut pairs = Vec::new();
    let mut best = (f32::INFINITY, Vec::new());
    for bits in 0..4 {
        while pairs.len() < 1 << bits {
            pairs.push(find_next(&pairs));
        }
        // Each pair may have a better replacement, now that the others are known.
        for _ in 0..pairs.len() {
            pairs.remove(0);
            pairs.push(find_next(&pairs));
        }
        let all_bits = areas * bits + 12 * pairs.len();
        let cost = smallest(&pairs).iter().sum::<f32>() + BIT_PRICE * all_bits as f32;
        if cost < best.0 {
            best = (cost, pairs.clone());
        }
    }
    let pairs = best.1;
    let mut cdef = Cdef { bits: pairs.len().ilog2() as u8, ..Cdef::default() };
    for (i, &(luma, chroma)) in pairs.iter().enumerate() {
        cdef.luma[i] = to_header(STRENGTHS[luma]);
        cdef.chroma[i] = to_header(STRENGTHS[chroma]);
    }
    let choose = |area| {
        let error = |&i: &usize| error_of(pairs[i], area);
        (0..pairs.len()).min_by(|a, b| error(a).total_cmp(&error(b))).unwrap_or(0)
    };
    (cdef, (0..areas).map(choose).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::filter::cdef::tests::{slow_filter, surroundings, PLACE, STRIDE};
    use crate::simd::with_all_vectors;

    /// The results are the same as with one strength after the other.
    #[test]
    fn tries_all_strengths() {
        // The last argument is only there to choose the width.
        fn check<S: Simd, const W: usize>(
            simd: S,
            kernels: &Kernels,
            direction: usize,
            source: &[u16],
            input: &[u16],
            height: usize,
            _: [(); W],
        ) {
            let rows = Rows::<_, W>::new((source, 9), height);
            let results = try_block(simd, kernels, direction, rows, (input, STRIDE), PLACE, height);
            for (kernel, result) in kernels.iter().zip(results.outputs) {
                let (mut samples, mut squares, mut error) = (0, 0, 0);
                for (y, x) in (0..height).flat_map(|y| (0..W).map(move |x| (y, x))) {
                    let sample = slow_filter(kernel, input, PLACE + y * STRIDE + x);
                    let sample = i32::from(sample);
                    samples += sample;
                    squares += sample * sample;
                    error += (sample - i32::from(source[y * 9 + x])).pow(2);
                }
                let result = (result.samples, result.squares, result.error);
                assert_eq!(result, (samples, squares, error));
            }
            let source: Vec<_> = (0..height).flat_map(|y| rows.row(y).map(i32::from)).collect();
            assert_eq!(results.source.samples, source.iter().sum());
            assert_eq!(results.source.squares, source.iter().map(|sample| sample * sample).sum());
            assert_eq!(results.source.error, 0);
        }

        let mut random = Random::new(1);
        for i in 0..60 {
            let bit_depth = [8, 10, 12][i % 3];
            let (damping, direction) = (3 + random.below(4) as u8, random.below(8));
            let kernels = STRENGTHS.map(|(primary, secondary)| {
                let strengths = [primary, secondary].map(|v| i32::from(v) << (bit_depth - 8));
                let direction = if primary > 0 { direction } else { 0 };
                Kernel::new(strengths, damping, bit_depth, direction)
            });
            let input = surroundings(bit_depth, &mut random);
            let source: Vec<_> = (0..72).map(|_| random.below(1 << bit_depth) as u16).collect();
            with_all_vectors!(check(&kernels, direction, &source, &input, 8, [(); 8]));
            with_all_vectors!(check(&kernels, direction, &source, &input, [4, 8][i % 2], [(); 4]));
        }
    }
}
