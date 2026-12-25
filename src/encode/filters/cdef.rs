//! Choosing the strengths of the directional filter (CDEF).

use super::Filters;
use crate::encode::quality::{squared_error, BIT_PRICE, WEIGHT_SIZE};
use crate::filter::cdef::{add_blocks, mark_outside, Block, Filter};
use crate::filter::CodedFrame;
use crate::grid::Grid;
use crate::header::{Cdef, CdefStrength, FrameHeader};
use crate::pool::in_parallel;

/// The strengths to choose from: along the lines in a block, and across them. Others are rarely
/// better than these.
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

/// The errors of 64x64 areas after filtering them, for luma and color and for each strength. Each
/// entry has the errors of all areas.
type Errors = [[Vec<f32>; STRENGTHS.len()]; 2];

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
        let results = in_parallel(self.threads, (0..rows).collect(), |row| {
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
                    self.measure_area(&frame, planes, &mut blocks, &mut errors);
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
        let (cdef, chosen) = choose_strengths(&errors);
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
        blocks: &mut [Block],
        errors: &mut Errors,
    ) {
        for block in blocks.iter_mut() {
            block.find_direction(&planes[0], frame.sequence.info.bit_depth);
        }
        let mut sums = [[0.0; STRENGTHS.len()]; 2];
        for (plane, samples) in planes.iter().enumerate() {
            let filters = STRENGTHS.map(|strength| Filter::new(frame, plane, to_header(strength)));
            let shifts = frame.shifts(plane);
            let (width, height) = (8 >> shifts.0, 8 >> shifts.1);
            let load = |samples: &Grid<u16>, (y, x): (usize, usize)| {
                let mut output = [0; 64];
                for (y, row) in (y..y + height).zip(output.chunks_exact_mut(width)) {
                    row.copy_from_slice(samples.row(y, x..x + width));
                }
                output
            };
            for block in blocks.iter() {
                let (row, column) = block.place((0, 0));
                let weight = self.quality.weights[(row / WEIGHT_SIZE, column / WEIGHT_SIZE)];
                let place = block.place(shifts);
                let source = load(&self.source[plane], place);
                let unfiltered = load(samples, place);
                for (filter, sum) in filters.iter().zip(&mut sums[plane.min(1)]) {
                    let mut output = unfiltered;
                    filter.apply(block, samples, &mut output, width);
                    let error = match plane {
                        0 => texture_error(&source, &output, frame.sequence.info.bit_depth),
                        _ => squared_error(&source, &output) as f32,
                    };
                    *sum += error * weight * self.weights[plane];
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

/// The squared error of a block with 8x8 samples, which counts more if there is less texture than
/// in the source, or more. The filter could otherwise smooth too much.
pub(super) fn texture_error(source: &[u16; 64], output: &[u16; 64], bit_depth: u8) -> f32 {
    let variance = |samples: &[u16; 64]| {
        let sum: u32 = samples.iter().map(|&v| u32::from(v)).sum();
        let squares: u32 = samples.iter().map(|&v| (i32::from(v as i16)).pow(2) as u32).sum();
        squares as f32 - sum as f32 * sum as f32 / 64.0
    };
    let (a, b) = (variance(source), variance(output));
    let scale = (1 << (2 * (bit_depth - 8))) as f32;
    let factor = 0.5 * (a + b + 400.0 * scale) / (a * b + 20_000.0 * scale * scale).sqrt();
    squared_error(source, output) as f32 * factor
}

/// Chooses up to 8 pairs of strengths for luma and color, and one of them for each area.
fn choose_strengths(errors: &Errors) -> (Cdef, Vec<usize>) {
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
        let total = |&(luma, chroma): &(usize, usize)| -> f32 {
            let parts = errors[0][luma].iter().zip(&errors[1][chroma]).zip(&before);
            parts.map(|((&luma, &chroma), &before)| (luma + chroma).min(before)).sum()
        };
        let all = (0..STRENGTHS.len() * STRENGTHS.len())
            .map(|i| (i / STRENGTHS.len(), i % STRENGTHS.len()));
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
