//! Quick estimates of how much it takes to encode differences.

/// So many values are transformed at once: two squares of 8x8.
const COUNT: usize = 128;

/// Eight values that are next to each other in two squares of 4x4.
type Row = [i16; 8];

/// Samples, and how far apart their rows are.
type Samples<'a> = (&'a [u16], usize);

/// Adds up the sizes of the coefficients after a Hadamard transform, which is similar to the real
/// ones, but much faster. The differences between the samples and their prediction are transformed
/// in squares of 8x8, or 4x4 if one of the sides is shorter.
pub(super) fn estimate(
    samples: Samples,
    predicted: Samples,
    size: (usize, usize),
    bit_depth: u8,
) -> f32 {
    if size.0.min(size.1) < 8 {
        let shift = shift(bit_depth);
        return (estimate_small(samples, predicted, size, shift) << shift) as f32 / 4.0;
    }
    let mut squares = [0.0; 64];
    let squares = &mut squares[..size.0 * size.1 / 64];
    estimate_squares(samples, predicted, size.0, bit_depth, squares);
    squares.iter().sum()
}

/// The same for each square of 8x8 samples in a block, row by row.
pub(super) fn estimate_squares(
    (samples, stride): Samples,
    (predicted, predicted_stride): Samples,
    width: usize,
    bit_depth: u8,
    squares: &mut [f32],
) {
    let shift = shift(bit_depth);
    let mut values = [0; COUNT];
    let (mut y, mut x) = (0, 0);
    for pair in squares.chunks_mut(2) {
        for values in values.chunks_exact_mut(64).take(pair.len()) {
            for (i, row) in values.chunks_exact_mut(8).enumerate() {
                let a = &samples[(y + i) * stride + x..];
                let b = &predicted[(y + i) * predicted_stride + x..];
                subtract::<8>(row, a, b, shift);
            }
            x += 8;
            if x == width {
                (y, x) = (y + 8, 0);
            }
        }
        for (square, sum) in pair.iter_mut().zip(transform_large(&values)) {
            *square = (sum << shift) as f32 / 8.0;
        }
    }
}

/// By how many bits differences are shortened, because the numbers have only 16 bits.
fn shift(bit_depth: u8) -> u32 {
    u32::from(bit_depth.max(10) - 10)
}

/// The sum for squares of 4x4.
fn estimate_small(
    (samples, stride): Samples,
    (predicted, predicted_stride): Samples,
    (width, height): (usize, usize),
    shift: u32,
) -> u32 {
    // Two squares are transformed together: first those next to each other, then the ones below.
    let (columns, step) = if width > 4 { (8, 4) } else { (4, 8) };
    let mut total = 0;
    for y in (0..height).step_by(step) {
        for x in (0..width).step_by(columns) {
            let mut rows = [[0; 8]; 4];
            for (i, row) in rows.iter_mut().enumerate() {
                for (half, part) in row.chunks_exact_mut(4).enumerate() {
                    let (y, x) =
                        if width > 4 { (y + i, x + 4 * half) } else { (y + i + 4 * half, x) };
                    if y < height {
                        let a = &samples[y * stride + x..];
                        let b = &predicted[y * predicted_stride + x..];
                        subtract::<4>(part, a, b, shift);
                    }
                }
            }
            total += transform_small(rows);
        }
    }
    total
}

#[inline(always)]
fn subtract<const N: usize>(output: &mut [i16], a: &[u16], b: &[u16], shift: u32) {
    let (output, a, b) = (&mut output[..N], &a[..N], &b[..N]);
    for i in 0..N {
        output[i] = (a[i] as i16).wrapping_sub(b[i] as i16) >> shift;
    }
}

/// Transforms two squares of 8x8 values that follow each other, and adds up the sizes of the
/// results of each.
fn transform_large(values: &[i16; COUNT]) -> [u32; 2] {
    // Each step combines the values from both halves, and puts the results next to each other. So
    // the next step takes those that are half as far apart. First, both squares are mixed.
    let mut values = interleave(values);
    for _ in 0..5 {
        values = interleave(&combine(&values));
    }
    let (a, b) = values.split_at(COUNT / 2);
    [0, 32].map(|start| sum_of_last_step(&a[start..start + 32], &b[start..start + 32]))
}

/// The sums of the values from both halves, and then their differences.
#[inline(always)]
fn combine(values: &[i16; COUNT]) -> [i16; COUNT] {
    let mut output = [0; COUNT];
    let (sums, differences) = output.split_at_mut(COUNT / 2);
    let (a, b) = values.split_at(COUNT / 2);
    for i in 0..COUNT / 2 {
        sums[i] = a[i].wrapping_add(b[i]);
        differences[i] = a[i].wrapping_sub(b[i]);
    }
    output
}

/// Puts the values from the second half between those from the first one.
#[inline(always)]
fn interleave(values: &[i16; COUNT]) -> [i16; COUNT] {
    let mut output = [0; COUNT];
    let (a, b) = values.split_at(COUNT / 2);
    for i in 0..COUNT / 2 {
        output[2 * i] = a[i];
        output[2 * i + 1] = b[i];
    }
    output
}

/// The last step would give a + b and a - b. The sum of their sizes is twice the larger one of a
/// and b.
#[inline(always)]
fn sum_of_last_step(a: &[i16], b: &[i16]) -> u32 {
    let larger = |(a, b): (&i16, &i16)| u32::from(a.unsigned_abs().max(b.unsigned_abs()));
    2 * a.iter().zip(b).map(larger).sum::<u32>()
}

/// Transforms two squares of 4x4 values next to each other, and adds up the sizes of the results.
fn transform_small(mut rows: [Row; 4]) -> u32 {
    combine_rows(&mut rows, 2);
    combine_rows(&mut rows, 1);
    // Turns columns into rows. Both squares are mixed by this, but values from both never get into
    // the same column.
    for _ in 0..3 {
        rows = interleave_rows(&rows);
    }
    combine_rows(&mut rows, 2);
    sum_of_last_step(&rows[0], &rows[1]) + sum_of_last_step(&rows[2], &rows[3])
}

/// Replaces each two rows at a distance with their sum and their difference.
#[inline(always)]
fn combine_rows(rows: &mut [Row; 4], distance: usize) {
    for i in (0..4).filter(|i| i & distance == 0) {
        let (a, b) = (rows[i], rows[i + distance]);
        for j in 0..8 {
            rows[i][j] = a[j].wrapping_add(b[j]);
            rows[i + distance][j] = a[j].wrapping_sub(b[j]);
        }
    }
}

/// Puts the values from the second half of the rows between those from the first one.
#[inline(always)]
fn interleave_rows(rows: &[Row; 4]) -> [Row; 4] {
    let mut output = [[0; 8]; 4];
    for i in 0..2 {
        let (a, b) = (rows[i], rows[i + 2]);
        for j in 0..4 {
            output[2 * i][2 * j] = a[j];
            output[2 * i][2 * j + 1] = b[j];
            output[2 * i + 1][2 * j] = a[j + 4];
            output[2 * i + 1][2 * j + 1] = b[j + 4];
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sum of the sizes of all coefficients, computed one by one.
    fn exact(differences: &[i32], width: usize, size: usize) -> f32 {
        let height = differences.len() / width;
        let mut total = 0;
        for (y, x) in (0..height * width).map(|i| (i / width, i % width)) {
            // Each coefficient is a sum with a pattern of signs.
            let mut sum = 0;
            for i in 0..size * size {
                let (row, column) = (i / size, i % size);
                let signs = (row & (y % size)).count_ones() + (column & (x % size)).count_ones();
                let place = (y / size * size + row) * width + x / size * size + column;
                sum += if signs % 2 == 0 { differences[place] } else { -differences[place] };
            }
            total += sum.abs();
        }
        total as f32 / size as f32
    }

    #[test]
    fn matches_exact_sum() {
        let mut random = crate::encode::tests::Random::new(1);
        for (width, height, size) in [(8, 8, 8), (16, 8, 8), (4, 4, 4), (16, 4, 4), (4, 8, 4)] {
            let mut samples = || (0..width * height).map(|_| random.below(1024) as u16).collect();
            let (a, b): (Vec<u16>, Vec<u16>) = (samples(), samples());
            let differences: Vec<i32> =
                a.iter().zip(&b).map(|(&a, &b)| i32::from(a) - i32::from(b)).collect();
            let result = estimate((&a, width), (&b, width), (width, height), 10);
            assert_eq!(result, exact(&differences, width, size), "{width}x{height}");
        }
    }
}
