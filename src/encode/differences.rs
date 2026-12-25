//! The differences between samples and their prediction.

use crate::simd::{dispatch, Ints, Shorts, Simd};

/// Samples, and the distance between their rows.
type Samples<'a> = (&'a [u16], usize);

dispatch! {
    /// Writes the differences between two blocks of samples, row by row without gaps. Returns the
    /// sum of their squares. Width and height are powers of two from 4 to 64.
    pub(super) fn subtract(
        a: Samples,
        b: Samples,
        size: (usize, usize),
        output: &mut [i16],
    ) -> f32 = subtract_any;
}

#[inline(always)]
fn subtract_any<S: Simd>(
    simd: S,
    a: Samples,
    b: Samples,
    (width, height): (usize, usize),
    output: &mut [i16],
) -> f32 {
    match width {
        4 => subtract_rows::<_, 4, 4>(simd.four(), a, b, height, output),
        8 => subtract_rows::<_, 8, 8>(simd.four(), a, b, height, output),
        16 => subtract_rows::<_, 16, 16>(simd.eight(), a, b, height, output),
        32 if S::LANES == 16 => subtract_rows::<_, 32, 32>(simd, a, b, height, output),
        32 => subtract_rows::<_, 32, 16>(simd.eight(), a, b, height, output),
        _ if S::LANES == 16 => subtract_rows::<_, 64, 32>(simd, a, b, height, output),
        _ => subtract_rows::<_, 64, 16>(simd.eight(), a, b, height, output),
    }
}

/// Does the work for rows with `W` samples, `N` at a time.
#[inline(always)]
fn subtract_rows<S: Simd, const W: usize, const N: usize>(
    simd: S,
    (a, a_stride): Samples,
    (b, b_stride): Samples,
    height: usize,
    output: &mut [i16],
) -> f32 {
    let mut total = 0.0;
    // The sum for 64 samples fits into 32 bits.
    let rows = (64 / W).min(height);
    for (part, output) in output[..W * height].chunks_exact_mut(W * rows).enumerate() {
        let mut sum = simd.ints(0);
        for (i, output) in output.chunks_exact_mut(W).enumerate() {
            let y = part * rows + i;
            let (a, b) = (&a[y * a_stride..][..W], &b[y * b_stride..][..W]);
            for x in (0..W).step_by(N) {
                let difference =
                    simd.load_shorts::<_, N>(&a[x..]) - simd.load_shorts::<_, N>(&b[x..]);
                difference.store::<_, N>(&mut output[x..]);
                sum = sum + difference.multiply_pairs(difference);
            }
        }
        total += sum.sum() as u32 as f32;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;

    #[test]
    fn differences_and_squares_are_exact() {
        let mut random = Random::new(1);
        let mut samples = || (0..70 * 64).map(|_| random.below(4096) as u16).collect::<Vec<_>>();
        let (a, b) = (samples(), samples());
        for width in [4, 8, 16, 32, 64] {
            for height in [4, 8, 16, 32, 64] {
                let mut expected = Vec::new();
                for y in 0..height {
                    let rows = a[y * 70..].iter().zip(&b[y * 65..]).take(width);
                    expected.extend(rows.map(|(&a, &b)| a as i16 - b as i16));
                }
                with_all_vectors!(check_with([(&a, 70), (&b, 65)], (width, height), &expected));
            }
        }
    }

    fn check_with<S: Simd>(simd: S, [a, b]: [Samples; 2], size: (usize, usize), expected: &[i16]) {
        let mut output = vec![0; expected.len()];
        let sum = subtract_any(simd, a, b, size, &mut output);
        assert_eq!(output, expected);
        let squares = expected
            .chunks(64)
            .map(|part| part.iter().map(|&value| i64::from(value).pow(2)).sum::<i64>() as f32);
        assert_eq!(sum, squares.sum::<f32>());
    }
}
