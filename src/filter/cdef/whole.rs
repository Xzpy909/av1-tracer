//! The filter for processors whose vectors have room for all samples of a block.
//!
//! The samples on one side of those in a block are 8x8 others. In strips with 8 columns, these take
//! two vectors. Parts of a picture with 64 columns are turned into strips at once.

use super::{Block, Constraint, InBytes, Kernel, Kind, Numbers, PlaneFilters, Samples, OFFSETS};
use crate::simd::{Aligned, Bytes, ColumnStrip, Offset, Rows, RowsMut, Short, Simd, Step};

/// How many strips come from a part of the picture.
const STRIPS: usize = 8;

/// The strips of two parts of a row of blocks that are next to each other.
pub(super) struct Strips {
    strips: [[ColumnStrip; STRIPS]; 2],
    /// The number of each part in the row.
    parts: [usize; 2],
}

impl Strips {
    pub const EMPTY: Self =
        Strips { strips: [[ColumnStrip::EMPTY; STRIPS]; 2], parts: [usize::MAX; 2] };

    /// The strip with the first columns of a block and the next one. The row of blocks starts at
    /// `place`.
    #[inline(always)]
    pub fn around<S: Simd, T: Short + Default>(
        &mut self,
        simd: S,
        input: Samples<T>,
        place: usize,
        column: usize,
    ) -> [&ColumnStrip; 2] {
        let first = column / 8;
        for strip in [first, first + 1] {
            let part = strip / STRIPS;
            if self.parts[part % 2] != part {
                self.parts[part % 2] = part;
                // The first column of a strip is two before that of the block.
                let start = place + part * STRIPS * 8 - 2 * input.1 - 2;
                load(simd, (&input.0[start..], input.1), &mut self.strips[part % 2]);
            }
        }
        [first, first + 1].map(|strip| &self.strips[strip / STRIPS % 2][strip % STRIPS])
    }
}

/// Turns 64 columns at the start of an array into strips.
#[inline(always)]
fn load<S: Simd, T: Short + Default>(
    simd: S,
    (values, stride): Samples<T>,
    strips: &mut [ColumnStrip; STRIPS],
) {
    if values.len() >= 11 * stride + 64 {
        return simd.fill_strips(Rows::new((values, stride), 12), strips);
    }
    // The last columns are not there, and they do not matter.
    let mut copy = [T::default(); 12 * 64];
    for (row, copy) in values.chunks(stride).zip(copy.chunks_exact_mut(64)) {
        let count = row.len().min(64);
        copy[..count].copy_from_slice(&row[..count]);
    }
    simd.fill_strips(Rows::new((&copy, 64), 12), strips);
}

/// Filters a block with 8 rows and columns. The strips are those around it.
#[inline(always)]
pub(super) fn filter_whole<S: Simd, T: Short, const W: usize, const PLANES: usize>(
    simd: S,
    filters: &PlaneFilters,
    block: &Block,
    kind: Kind,
    strips: [&ColumnStrip; 2],
    output: &mut RowsMut<T, W, PLANES>,
) {
    let strength = block.strength & 7;
    let kernel = &filters.kernels[strength][block.clarity & 15];
    let direction = usize::from(filters.directions[strength][block.direction & 7]);
    macro_rules! filter {
        ($secondary:literal, $tables:literal) => {
            filter_samples::<_, _, _, W, PLANES, $secondary>(
                (simd, InBytes::<_, $tables>(simd)),
                kernel,
                direction,
                strips,
                output,
            )
        };
    }
    let has_tables = kernel.primary.has_table() && kernel.secondary.has_table();
    match (kind, has_tables) {
        (Kind::Along, true) => filter!(false, true),
        (Kind::Along, false) => filter!(false, false),
        (_, true) => filter!(true, true),
        (_, false) => filter!(true, false),
    }
}

/// See [`filter_block`](super::filter_block).
#[inline(always)]
fn filter_samples<
    S: Simd,
    N: Numbers<Vector = S::Bytes>,
    T: Short,
    const W: usize,
    const PLANES: usize,
    const SECONDARY: bool,
>(
    (simd, numbers): (S, N),
    kernel: &Kernel,
    direction: usize,
    strips: [&ColumnStrip; 2],
    output: &mut RowsMut<T, W, PLANES>,
) {
    let samples = simd.load_from_strips(strips, const { &Step::new(Offset::new(0, 0)) });
    let (mut min, mut max) = (samples, samples);
    macro_rules! influence {
        ($constraint:expr, $step:expr) => {{
            let others = simd.load_from_strips(strips, $step);
            if SECONDARY {
                min = min.min(others);
                max = max.max(others);
            }
            numbers.influence($constraint, samples, others)
        }};
    }
    macro_rules! both_sides {
        ($constraint:expr, $turn:literal, $number:literal) => {{
            let [step, turned] = &STEPS[(direction + $turn) % 8][$number];
            influence!($constraint, step) + influence!($constraint, turned)
        }};
    }
    let mut sums = [numbers.zero(); 4];
    sums[0] = both_sides!(kernel.primary, 0, 0);
    sums[1] = both_sides!(kernel.primary, 0, 1);
    if SECONDARY {
        sums[2] = both_sides!(kernel.secondary, 2, 0) + both_sides!(kernel.secondary, 6, 0);
        sums[3] = both_sides!(kernel.secondary, 2, 1) + both_sides!(kernel.secondary, 6, 1);
    }
    let mut result = numbers.change::<true, SECONDARY>(samples, sums, kernel.primary_taps);
    if SECONDARY {
        result = result.max(min).min(max);
    }
    numbers.store_rows(result, output, 0);
}

/// [`OFFSETS`] and the same distances on the other side.
static STEPS: [[[Step; 2]; 2]; 8] = {
    let mut steps = [[[Step::new(Offset::new(0, 0)); 2]; 2]; 8];
    let mut i = 0;
    while i < 16 {
        let offset = OFFSETS[i / 2][i % 2];
        steps[i / 2][i % 2] = [Step::new(offset), Step::new(offset.turned())];
        i += 1;
    }
    steps
};

impl Constraint {
    /// Whether only differences below 32 have an influence. Then there is a table for it.
    #[inline(always)]
    pub(super) fn has_table(self) -> bool {
        i32::from(self.threshold) << self.shift <= 32
    }

    /// The influence of differences from -32 to 31.
    #[inline(always)]
    pub(super) fn table(self) -> &'static [u8; 64] {
        &INFLUENCES[self.shift as usize % 8].0[self.threshold as usize % 16]
    }
}

/// See [`Constraint::table`]. The first index is the shift, and the second one the threshold.
static INFLUENCES: [Aligned<[[u8; 64]; 16]>; 8] = {
    let mut tables = [Aligned([[0; 64]; 16]); 8];
    let mut i = 0;
    while i < 8 * 16 * 64 {
        let (shift, threshold, difference) = (i / 1024, (i / 64 % 16) as i32, (i % 64) as i32 - 32);
        let size = difference.abs();
        let limit = threshold - (size >> shift);
        let influence = if limit < 0 {
            0
        } else if limit < size {
            limit
        } else {
            size
        };
        let influence = if difference < 0 { -influence } else { influence };
        tables[shift].0[threshold as usize][i % 64] = influence as u8;
        i += 1;
    }
    tables
};
