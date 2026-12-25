//! Quick estimates of how much it takes to encode differences.

/// Eight values that are processed at once.
type Row = [i16; 8];

/// Adds up the sizes of the coefficients after a Hadamard transform, which is similar to the real
/// ones, but much faster. The differences between the samples and their prediction are transformed
/// in squares of 8x8, or 4x4 if one of the sides is shorter.
pub(super) fn estimate(
    (samples, stride): (&[u16], usize),
    (predicted, predicted_stride): (&[u16], usize),
    (width, height): (usize, usize),
    bit_depth: u8,
) -> f32 {
    // The numbers have only 16 bits.
    let shift = u32::from(bit_depth.max(10) - 10);
    let mut total = 0;
    if width.min(height) >= 8 {
        for y in (0..height).step_by(8) {
            let samples: [&[u16]; 8] = rows(samples, stride, y, width);
            let predicted: [&[u16]; 8] = rows(predicted, predicted_stride, y, width);
            for x in (0..width).step_by(8) {
                let mut values = [[0; 8]; 8];
                for (row, (a, b)) in values.iter_mut().zip(samples.iter().zip(predicted)) {
                    subtract::<8>(row, &a[x..x + 8], &b[x..x + 8], shift);
                }
                total += sum_of_coefficients(values);
            }
        }
        return (total << shift) as f32 / 8.0;
    }
    // Two squares are transformed together: first those next to each other, then the ones below.
    let (columns, step) = if width > 4 { (8, 4) } else { (4, 8) };
    for y in (0..height).step_by(step) {
        for x in (0..width).step_by(columns) {
            let mut values = [[0; 8]; 4];
            for (i, row) in values.iter_mut().enumerate() {
                for (half, part) in row.chunks_exact_mut(4).enumerate() {
                    let (y, x) =
                        if width > 4 { (y + i, x + 4 * half) } else { (y + i + 4 * half, x) };
                    if y < height {
                        let a = &samples[y * stride + x..][..4];
                        let b = &predicted[y * predicted_stride + x..][..4];
                        subtract::<4>(part, a, b, shift);
                    }
                }
            }
            total += sum_of_coefficients(values);
        }
    }
    (total << shift) as f32 / 4.0
}

/// The next rows from `y` on.
#[inline(always)]
fn rows<const N: usize>(samples: &[u16], stride: usize, y: usize, width: usize) -> [&[u16]; N] {
    std::array::from_fn(|i| &samples[(y + i) * stride..][..width])
}

#[inline(always)]
fn subtract<const N: usize>(output: &mut [i16], a: &[u16], b: &[u16], shift: u32) {
    let (output, a, b) = (&mut output[..N], &a[..N], &b[..N]);
    for i in 0..N {
        output[i] = (a[i] as i16).wrapping_sub(b[i] as i16) >> shift;
    }
}

/// Transforms a square of 8x8 values, or two of 4x4 next to each other, and adds up the sizes of
/// the results.
#[inline(always)]
fn sum_of_coefficients<const N: usize>(mut rows: [Row; N]) -> u32 {
    let mut distance = N / 2;
    while distance > 0 {
        combine_rows(&mut rows, distance);
        distance /= 2;
    }
    // Turns columns into rows. Two squares are mixed by this, but values from both never get into
    // the same column.
    for _ in 0..3 {
        rows = interleave(&rows);
    }
    distance = N / 2;
    while distance > 1 {
        combine_rows(&mut rows, distance);
        distance /= 2;
    }
    // The last step would give a + b and a - b. The sum of their sizes is twice the larger one of
    // a and b.
    let mut total = 0;
    for pair in rows.chunks_exact(2) {
        for (a, b) in pair[0].iter().zip(&pair[1]) {
            total += u32::from(a.unsigned_abs().max(b.unsigned_abs()));
        }
    }
    2 * total
}

/// Replaces each two rows at a distance with their sum and their difference.
#[inline(always)]
fn combine_rows<const N: usize>(rows: &mut [Row; N], distance: usize) {
    for i in (0..N).filter(|i| i & distance == 0) {
        let (a, b) = (rows[i], rows[i + distance]);
        for j in 0..8 {
            rows[i][j] = a[j].wrapping_add(b[j]);
            rows[i + distance][j] = a[j].wrapping_sub(b[j]);
        }
    }
}

/// Puts the values from the first half of the rows between those from the second half.
#[inline(always)]
fn interleave<const N: usize>(rows: &[Row; N]) -> [Row; N] {
    let mut output = [[0; 8]; N];
    for i in 0..N / 2 {
        let (a, b) = (rows[i], rows[i + N / 2]);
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
