//! Choosing the strengths of the directional filter (CDEF).

use super::Filters;
use crate::block::flag;
use crate::encode::quality::{BIT_PRICE, WEIGHT_SIZE};
use crate::filter::cdef::{
    add_blocks, add_primary, add_secondary, change, find_directions, neighbors, Block, CodedFrame,
    Constraint, Filter, Kernel, CLARITIES, REACH,
};
use crate::grid::Grid;
use crate::header::{Cdef, CdefStrength, FrameHeader};
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd, Surroundings};

/// The strengths to choose from for luma: along the lines in a block, and across them. Others are
/// rarely better than these.
const LUMA: [(u8, u8); 9] =
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 4), (2, 0), (8, 0), (13, 1), (15, 4)];

/// The same for color.
const COLOR: [(u8, u8); 6] = [(0, 0), (0, 4), (3, 0), (3, 4), (14, 0), (15, 2)];

/// What is most often good for color with each of the strengths for luma, if there is no time to find
/// out.
const USUAL_COLOR: [(u8, u8); LUMA.len()] =
    [(0, 0), (0, 1), (0, 1), (0, 1), (1, 0), (0, 1), (1, 0), (1, 1), (3, 1)];

/// Stands for samples outside of the frame. It is so different from all others that it has no
/// influence on them. With a sign it is below all of them, and without one it is above.
const OUTSIDE: u16 = 0x8000;

/// The errors of 64x64 areas after filtering them with each strength, for luma and color. Each entry
/// has the errors of all areas.
type Errors = [Vec<Vec<f32>>; 2];

/// How to filter a block with each of several strengths. What they have in common is there only once.
#[derive(Default)]
struct Kernels {
    /// Whether they are for luma, which needs more results than the error.
    is_luma: bool,
    /// Those for strengths that are only across the lines. Then the direction does not matter. The
    /// first strength is none at all, and has no kernel.
    flat: Vec<Constraint>,
    /// Those along the lines, for the other strengths.
    along: Vec<Kernel>,
    /// Those across the lines for them. The first one stands for none.
    across: Vec<Constraint>,
    /// Which of these two belong to each of them.
    pairs: Vec<(usize, usize)>,
}

impl Kernels {
    fn new(is_luma: bool, kernel: impl Fn((u8, u8)) -> Kernel) -> Self {
        /// The place of a number in a list, which gets it if it is not there.
        fn place(list: &mut Vec<u8>, number: u8) -> usize {
            list.iter().position(|&other| other == number).unwrap_or_else(|| {
                list.push(number);
                list.len() - 1
            })
        }

        let mut kernels = Kernels { is_luma, ..Kernels::default() };
        let (mut along, mut across) = (Vec::new(), vec![0]);
        for &(primary, secondary) in &strengths(is_luma)[1..] {
            if primary == 0 {
                kernels.flat.push(kernel((0, secondary)).secondary);
            } else {
                kernels.pairs.push((place(&mut along, primary), place(&mut across, secondary)));
            }
        }
        kernels.along = along.into_iter().map(|primary| kernel((primary, 0))).collect();
        kernels.across =
            across.into_iter().map(|strength| kernel((0, strength)).secondary).collect();
        kernels
    }
}

/// How to filter the blocks of a plane.
struct PlaneFilters {
    /// A filter along the lines, which knows how the direction changes if color planes are smaller.
    along: Filter,
    /// The kernels for each clarity of blocks.
    kernels: [Kernels; CLARITIES],
}

impl PlaneFilters {
    fn new(frame: &CodedFrame, plane: usize) -> Self {
        let filter =
            |strength| Filter::new(frame.sequence, frame.header, plane, to_header(strength));
        PlaneFilters {
            along: filter((1, 0)),
            kernels: std::array::from_fn(|clarity| {
                Kernels::new(plane == 0, |strength| filter(strength).kernel_for(clarity))
            }),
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
        mark_outside(&frame, planes);
        let planes = &*planes;
        let filters = (0..planes.len()).map(|plane| PlaneFilters::new(&frame, plane));
        let filters: Vec<PlaneFilters> = filters.collect();
        let results = self.threads.in_parallel((0..rows).collect(), |row| {
            let mut errors = no_errors();
            let mut areas = Vec::new();
            let mut blocks = Vec::new();
            for column in 0..columns {
                blocks.clear();
                for row in (row * 16..size.mi_rows.min(row * 16 + 16)).step_by(2) {
                    add_blocks(&frame, row, column * 16, 0, &mut blocks);
                }
                if !blocks.is_empty() {
                    areas.push((row, column));
                    let area = (row, column);
                    self.measure_area(&frame, planes, &filters, area, &mut blocks, &mut errors);
                }
            }
            (areas, errors)
        });
        let (mut areas, mut errors) = (Vec::new(), no_errors());
        for (more_areas, more_errors) in results {
            areas.extend(more_areas);
            for (errors, more) in errors.iter_mut().flatten().zip(more_errors.iter().flatten()) {
                errors.extend(more);
            }
        }
        let groups = self.join_large_blocks(&areas, &mut errors);
        let (cdef, chosen) = choose_strengths(&errors, self.effort.color_strengths);
        header.cdef = Cdef { damping: header.cdef.damping, ..cdef };
        for (area, group) in areas.into_iter().zip(groups) {
            choices[area] = chosen[group] as i8;
        }
        choices
    }

    /// Blocks with coefficients that are larger than an area have the same strengths everywhere.
    /// Adds up the errors of their areas, and returns where to find those for each area.
    fn join_large_blocks(&self, areas: &[(usize, usize)], errors: &mut Errors) -> Vec<usize> {
        let mut groups = Vec::new();
        let find_group = |&(row, column): &(usize, usize)| {
            let block = &self.grids.blocks[(row * 16, column * 16)];
            // Blocks start at multiples of their size.
            let first = match block.has(flag::SKIP) {
                true => (row, column),
                false => (row & !(block.size.height4() / 32), column & !(block.size.width4() / 32)),
            };
            if first == (row, column) {
                groups.push(first);
            }
            groups.iter().rposition(|&group| group == first).expect("the first area comes first")
        };
        let numbers: Vec<usize> = areas.iter().map(find_group).collect();
        for errors in errors.iter_mut().flatten() {
            let mut sums = vec![0.0; groups.len()];
            numbers.iter().zip(&*errors).for_each(|(&group, error)| sums[group] += error);
            *errors = sums;
        }
        numbers
    }

    /// Adds the errors for the blocks of an area.
    fn measure_area(
        &self,
        frame: &CodedFrame,
        planes: &[Grid<u16>],
        filters: &[PlaneFilters],
        area: (usize, usize),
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
        find_directions(blocks, &planes[0], frame.sequence.info.bit_depth);
        let mut sums = [[0.0; LUMA.len()]; 2];
        let measured = if self.effort.color_strengths { planes.len() } else { 1 };
        for (plane, (samples, filters)) in planes.iter().zip(filters).enumerate().take(measured) {
            let shifts = frame.shifts(plane);
            let height = 8 >> shifts.1;
            let input = (samples.data(), samples.stride());
            let weights = self.quality.weights_of(plane);
            for block in blocks.iter() {
                let (row, column) = block.place((0, 0));
                let weight = weights[(row / WEIGHT_SIZE, column / WEIGHT_SIZE)];
                let (y, x) = block.place(shifts);
                let source = (self.source[plane].tail(y, x), self.source[plane].stride());
                let place = samples.index(y, x);
                let kernels = &filters.kernels[block.clarity];
                let direction = filters.along.direction(block);
                let results = match shifts.0 {
                    0 => {
                        let source = Rows::<_, 8>::new(source, height);
                        try_strengths(kernels, direction, source, input, place, height)
                    }
                    _ => {
                        let source = Rows::<_, 4>::new(source, height);
                        try_strengths(kernels, direction, source, input, place, height)
                    }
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
        if self.quality.has_lines(area) {
            // Smoothing across weak lines would remove a bit more of them with each frame.
            for (sum, (_, across)) in sums[0].iter_mut().zip(LUMA) {
                *sum = if across > 0 { f32::INFINITY } else { *sum };
            }
        }
        for (errors, sums) in errors.iter_mut().zip(sums) {
            errors.iter_mut().zip(sums).for_each(|(errors, sum)| errors.push(sum));
        }
    }
}

/// Marks the samples around a frame, as far as the filter looks.
fn mark_outside(frame: &CodedFrame, planes: &mut [Grid<u16>]) {
    let size = &frame.header.size;
    for (plane, samples) in planes.iter_mut().enumerate() {
        let (shift_x, shift_y) = frame.shifts(plane);
        let (width, height) = ((size.mi_cols * 4) >> shift_x, (size.mi_rows * 4) >> shift_y);
        for i in 0..height + 2 * REACH {
            let start = samples.index(i.wrapping_sub(REACH), 0) - REACH;
            let row = &mut samples.data_mut()[start..][..width + 2 * REACH];
            if (REACH..REACH + height).contains(&i) {
                row[..REACH].fill(OUTSIDE);
                row[REACH + width..].fill(OUTSIDE);
            } else {
                row.fill(OUTSIDE);
            }
        }
    }
}

fn strengths(is_luma: bool) -> &'static [(u8, u8)] {
    if is_luma {
        &LUMA
    } else {
        &COLOR
    }
}

fn no_errors() -> Errors {
    [LUMA.len(), COLOR.len()].map(|count| vec![Vec::new(); count])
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

/// What came out of the filter with each strength. For color there are fewer of them.
struct Results {
    source: Sums,
    outputs: [Sums; LUMA.len()],
}

dispatch! {
    /// Filters a block with all strengths.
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
    if kernels.is_luma {
        try_rows::<_, W, true>(simd, kernels, direction, source, input, place, height)
    } else if W == 8 {
        try_rows::<_, W, false>(simd, kernels, direction, source, input, place, height)
    } else {
        // The smallest blocks have 16 samples.
        try_rows::<_, W, false>(simd.eight(), kernels, direction, source, input, place, height)
    }
}

/// The differences between some samples and others, and their absolute values.
type Differences<V, const N: usize> = [(V, V); N];

/// Everything that several strengths have in common is only done once: the differences between
/// samples, and the influence of others with the same strength along the lines or across them.
#[inline(always)]
fn try_rows<S: Simd, const W: usize, const IS_LUMA: bool>(
    simd: S,
    kernels: &Kernels,
    direction: usize,
    source: Rows<u16, W>,
    input: (&[u16], usize),
    place: usize,
    height: usize,
) -> Results {
    let zero = simd.shorts(0);
    let input = Surroundings::<_, W>::new(input, place, height);
    let samples = input.block();
    let along = neighbors(&input, direction);
    let across = [neighbors(&input, direction + 2), neighbors(&input, direction + 6)];
    let flat = [neighbors(&input, 2), neighbors(&input, 6)];
    let mut source_sums = [simd.ints(0); 3];
    let mut sums = [[simd.ints(0); 3]; LUMA.len()];
    for y in (0..height).step_by(2 * S::LANES / W) {
        let samples = simd.load_rows(samples, y);
        let source = simd.load_rows(source, y);
        add::<_, IS_LUMA>(simd, &mut source_sums, source, source);
        add::<_, IS_LUMA>(simd, &mut sums[0], samples, source);
        let (first, others) = sums[1..].split_at_mut(kernels.flat.len());

        let mut differences: Differences<_, 8> = [(zero, zero); 8];
        for (difference, rows) in differences.iter_mut().zip(flat.as_flattened()) {
            let others = simd.load_rows(*rows, y);
            *difference = (others - samples, (others - samples).abs());
        }
        for (constraint, sums) in kernels.flat.iter().zip(first) {
            let influence = influence_across(simd, *constraint, &differences);
            add::<_, IS_LUMA>(simd, sums, change(simd, samples, influence), source);
        }

        // The range of all samples that can have an influence. If only some of them have one, the
        // result is between these anyway.
        let (mut min, mut max) = (samples, samples);
        let mut primary = [zero; LUMA.len()];
        let mut close: Differences<_, 4> = [(zero, zero); 4];
        for (difference, rows) in close.iter_mut().zip(along) {
            let others = simd.load_rows(rows, y);
            (min, max) = (min.min_unsigned(others), max.max(others));
            *difference = (others - samples, (others - samples).abs());
        }
        for (kernel, primary) in kernels.along.iter().zip(&mut primary) {
            let mut sums = [zero; 2];
            for (i, &(difference, size)) in close.iter().enumerate() {
                sums[i / 2] = sums[i / 2] + kernel.primary.apply(simd, difference, size);
            }
            *primary = add_primary(simd, sums, kernel.primary_taps);
        }
        let mut secondary = [zero; LUMA.len()];
        for (difference, rows) in differences.iter_mut().zip(across.as_flattened()) {
            let others = simd.load_rows(*rows, y);
            (min, max) = (min.min_unsigned(others), max.max(others));
            *difference = (others - samples, (others - samples).abs());
        }
        for (constraint, secondary) in kernels.across.iter().zip(&mut secondary).skip(1) {
            *secondary = influence_across(simd, *constraint, &differences);
        }
        for (&(along, across), sums) in kernels.pairs.iter().zip(others) {
            let result = change(simd, samples, primary[along] + secondary[across]);
            add::<_, IS_LUMA>(simd, sums, result.max(min).min(max), source);
        }
    }
    let mut results = Results { source: total(source_sums), outputs: Default::default() };
    for (output, sums) in results.outputs.iter_mut().zip(sums) {
        *output = total(sums);
    }
    results
}

/// The influence of the samples across the lines.
#[inline(always)]
fn influence_across<S: Simd>(
    simd: S,
    constraint: Constraint,
    differences: &Differences<S::Shorts, 8>,
) -> S::Shorts {
    let mut sums = [simd.shorts(0); 2];
    for (i, &(difference, size)) in differences.iter().enumerate() {
        sums[i % 4 / 2] = sums[i % 4 / 2] + constraint.apply(simd, difference, size);
    }
    add_secondary(sums)
}

/// Adds some samples to the sums for a block. Only luma needs more than the error.
#[inline(always)]
fn add<S: Simd, const IS_LUMA: bool>(
    simd: S,
    sums: &mut [S::Ints; 3],
    samples: S::Shorts,
    source: S::Shorts,
) {
    if IS_LUMA {
        sums[0] = sums[0] + samples.multiply_pairs(simd.shorts(1));
        sums[1] = sums[1] + samples.multiply_pairs(samples);
    }
    let difference = samples - source;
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

/// Chooses up to 8 pairs of strengths for luma and color, and one of them for each area. If the errors
/// of color are not known, it gets what is usual for the strength of luma.
fn choose_strengths(errors: &Errors, knows_color: bool) -> (Cdef, Vec<usize>) {
    let areas = errors[0][0].len();
    let colors = if knows_color { COLOR.len() } else { 1 };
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
        let all = (0..LUMA.len() * colors).map(|i| (i / colors, i % colors));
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
        cdef.luma[i] = to_header(LUMA[luma]);
        cdef.chroma[i] = to_header(if knows_color { COLOR[chroma] } else { USUAL_COLOR[luma] });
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
    use crate::filter::cdef::tests::slow_filter;
    use crate::simd::with_all_vectors;

    /// The distance between rows of the samples for a test.
    const STRIDE: usize = 20;
    /// Where the block starts in them.
    const PLACE: usize = 3 * STRIDE + 3;

    /// Samples in and around a block, some of them outside of the frame.
    fn surroundings(bit_depth: u8, random: &mut Random) -> Vec<u16> {
        let max = (1 << bit_depth) - 1;
        // Differences of all sizes are likely.
        let (start, range) = (random.below(max), [4, 40, max][random.below(3)]);
        let mut sample = || (start + random.below(range + 1)).min(max) as u16;
        let mut samples: Vec<u16> = (0..14 * STRIDE).map(|_| sample()).collect();
        for (row, samples) in samples.chunks_mut(STRIDE).enumerate() {
            if start % 3 == 0 && row < 3 {
                samples.fill(OUTSIDE);
            }
            if start % 5 == 0 {
                samples[..3].fill(OUTSIDE);
            }
        }
        samples
    }

    /// The results are the same as with one strength after the other.
    #[test]
    fn tries_all_strengths() {
        // The last argument is only there to choose the width.
        fn check<S: Simd, const W: usize>(
            simd: S,
            (kernel, direction): (impl Fn((u8, u8)) -> Kernel, usize),
            source: &[u16],
            input: &[u16],
            (height, is_luma): (usize, bool),
            _: [(); W],
        ) {
            let kernels = Kernels::new(is_luma, &kernel);
            let rows = Rows::<_, W>::new((source, 9), height);
            let input = (input, STRIDE);
            let results = try_block(simd, &kernels, direction, rows, input, PLACE, height);
            for (&strength, result) in strengths(is_luma).iter().zip(results.outputs) {
                let direction = if strength.0 > 0 { direction } else { 0 };
                let (mut samples, mut squares, mut error) = (0, 0, 0);
                for (y, x) in (0..height).flat_map(|y| (0..W).map(move |x| (y, x))) {
                    let place = PLACE + y * STRIDE + x;
                    let sample = slow_filter(&kernel(strength), direction, |y, x| {
                        let place = place.wrapping_add_signed(y * STRIDE as isize + x);
                        Some(input.0[place]).filter(|&sample| sample != OUTSIDE)
                    });
                    let sample = i32::from(sample);
                    samples += sample;
                    squares += sample * sample;
                    error += (sample - i32::from(source[y * 9 + x])).pow(2);
                }
                assert_eq!(result.error, error);
                if is_luma {
                    assert_eq!((result.samples, result.squares), (samples, squares));
                }
            }
            let source: Vec<_> = (0..height).flat_map(|y| rows.row(y).map(i32::from)).collect();
            if is_luma {
                assert_eq!(results.source.samples, source.iter().sum());
                assert_eq!(
                    results.source.squares,
                    source.iter().map(|sample| sample * sample).sum()
                );
            }
        }

        let mut random = Random::new(1);
        for i in 0..60 {
            let bit_depth = [8, 10, 12][i % 3];
            let (damping, direction) = (3 + random.below(4) as u8, random.below(8));
            let kernel = |(primary, secondary): (u8, u8)| {
                let strengths = [primary, secondary].map(|v| i32::from(v) << (bit_depth - 8));
                Kernel::new(strengths, damping, bit_depth)
            };
            let input = surroundings(bit_depth, &mut random);
            let source: Vec<_> = (0..72).map(|_| random.below(1 << bit_depth) as u16).collect();
            with_all_vectors!(check((kernel, direction), &source, &input, (8, true), [(); 8]));
            with_all_vectors!(check((kernel, direction), &source, &input, (8, false), [(); 8]));
            with_all_vectors!(check(
                (kernel, direction),
                &source,
                &input,
                ([4, 8][i % 2], false),
                [(); 4]
            ));
        }
    }
}
