//! The transforms of a single row or column.
//!
//! `N` is how many numbers it has. In some functions, only the first `N / PART` of them can be other
//! than zero, which saves some steps.

use super::numbers::Numbers;
use super::Kernel;

/// Repeats some steps for each number below `$count`, which is up to 32. In a loop, the compiler would
/// not know all places and factors if there are many steps.
macro_rules! repeat {
    ($i:ident < $count:expr, $steps:block) => {
        repeat!(
            $i < $count, $steps, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25
            26 27 28 29 30 31
        )
    };
    ($i:ident < $count:expr, $steps:block, $($number:literal)*) => {$(
        if $number < $count {
            let $i = $number;
            $steps
        }
    )*};
}

/// 4096 times the cosine of `i` / 128 half turns.
pub(crate) const COSINES: [i16; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101, 0,
];

/// The cosine and sine for an angle from 0 to 128.
#[inline(always)]
fn cos_sin(angle: usize) -> (i32, i32) {
    let sin = i32::from(COSINES[angle.abs_diff(64)]);
    let cos =
        if angle <= 64 { i32::from(COSINES[angle]) } else { -i32::from(COSINES[128 - angle]) };
    (cos, sin)
}

/// Rotates the point (`values[a]`, `values[b]`) by an angle.
#[inline(always)]
fn rotate<V: Numbers>(values: &mut [V], a: usize, b: usize, angle: usize) {
    let (cos, sin) = cos_sin(angle);
    [values[a], values[b]] = values[a].mix(values[b], [[cos, -sin], [sin, cos]]);
}

/// Like `rotate`, but the two results change places.
#[inline(always)]
fn rotate_and_swap<V: Numbers>(values: &mut [V], a: usize, b: usize, angle: usize) {
    rotate(values, a, b, angle);
    values.swap(a, b);
}

/// Like `rotate` for numbers that no other step has changed. `from` has their places in the input,
/// divided by its length. If one of them is zero, this is faster.
#[inline(always)]
fn rotate_input<V: Numbers, const N: usize, const PART: usize>(
    values: &mut [V],
    (a, b): (usize, usize),
    (from_a, from_b): (usize, usize),
    angle: usize,
) {
    let (cos, sin) = cos_sin(angle);
    let (x, y) = (values[a], values[b]);
    match (from_a < N / PART, from_b < N / PART) {
        (true, true) => rotate(values, a, b, angle),
        (true, false) => (values[a], values[b]) = (x.scale(cos), x.scale(sin)),
        (false, true) => (values[a], values[b]) = (y.scale(-sin), y.scale(cos)),
        (false, false) => {}
    }
}

/// Replaces `values[a]` with the sum and `values[b]` with the difference of both.
#[inline(always)]
fn butterfly<V: Numbers>(values: &mut [V], a: usize, b: usize, range: u32) {
    let (x, y) = (values[a], values[b]);
    values[a] = x.add(y, range);
    values[b] = x.subtract(y, range);
}

/// The angles used by the DCT, for 1, 2, 4, 8 and 16 rotations. The ones for `n` rotations start
/// at index `n`.
pub(crate) const ANGLES: [u8; 32] = [
    0, 48, 56, 24, 60, 28, 44, 12, 62, 30, 46, 14, 54, 22, 38, 6, 63, 31, 47, 15, 55, 23, 39, 7,
    59, 27, 43, 11, 51, 19, 35, 3,
];

#[inline(always)]
pub(super) fn dct<V: Numbers, const N: usize, const PART: usize>(values: &mut [V; N], range: u32) {
    // The bits of the indices are in reverse order.
    let input = *values;
    for (value, &from) in values.iter_mut().zip(&const { reversed_bits::<N>() }) {
        *value = input[usize::from(from)];
    }
    // The transform for 4 values
    rotate_input::<V, N, PART>(values, (0, 1), (0, N / 2), 32);
    values.swap(0, 1);
    rotate_input::<V, N, PART>(values, (2, 3), (N / 4, N / 4 * 3), 48);
    butterfly(values, 0, 3, range);
    butterfly(values, 1, 2, range);
    // Each step doubles the size. The sizes are constants, so that the compiler can work out all
    // indices and angles.
    if N >= 8 {
        double_dct::<V, N, PART, 4>(values, range);
    }
    if N >= 16 {
        double_dct::<V, N, PART, 8>(values, range);
    }
    if N >= 32 {
        double_dct::<V, N, PART, 16>(values, range);
    }
    if N == 64 {
        double_dct::<V, N, PART, 32>(values, range);
    }
}

/// The numbers up to `N`, with their bits in reverse order.
pub(crate) const fn reversed_bits<const N: usize>() -> [u8; N] {
    let mut numbers = [0; N];
    let mut i = 0;
    while i < N {
        numbers[i] = (i.reverse_bits() >> (usize::BITS - N.ilog2())) as u8;
        i += 1;
    }
    numbers
}

/// Makes a DCT for twice as many values as `HALF`. The first half is the transform of half the
/// size.
#[inline(always)]
fn double_dct<V: Numbers, const N: usize, const PART: usize, const HALF: usize>(
    values: &mut [V; N],
    range: u32,
) {
    second_half::<V, N, PART, HALF>(&mut values[HALF..2 * HALF], range);
    repeat!(i < HALF, { butterfly(values, i, 2 * HALF - 1 - i, range) });
}

/// What the second half of `2 * HALF` values goes through in a DCT before it meets the first half.
#[inline(always)]
pub(super) fn second_half<
    V: Numbers,
    const N: usize,
    const PART: usize,
    const HALF: usize,
>(
    values: &mut [V],
    range: u32,
) {
    let order = &const { reversed_bits::<N>() };
    repeat!(i < HALF / 2, {
        let other = HALF - 1 - i;
        let from = (usize::from(order[HALF + i]), usize::from(order[HALF + other]));
        let angle = usize::from(ANGLES[HALF / 2 + i]);
        rotate_input::<V, N, PART>(values, (i, other), from, angle);
    });
    mix_groups::<V, HALF, 2>(values, range);
    if HALF >= 8 {
        mix_groups::<V, HALF, 4>(values, range);
    }
    if HALF >= 16 {
        mix_groups::<V, HALF, 8>(values, range);
    }
    if HALF == 32 {
        mix_groups::<V, HALF, 16>(values, range);
    }
}

/// A step for the second half of a DCT, which consists of `SIZE` values in groups of `GROUP`.
#[inline(always)]
fn mix_groups<V: Numbers, const SIZE: usize, const GROUP: usize>(values: &mut [V], range: u32) {
    repeat!(i < SIZE / 2, {
        let (group, i) = (i / (GROUP / 2), i % (GROUP / 2));
        let (first, last) = (group * GROUP, (group + 1) * GROUP - 1);
        if group % 2 == 0 {
            butterfly(values, first + i, last - i, range);
        } else {
            butterfly(values, last - i, first + i, range);
        }
    });
    // In each pair of groups, the values in the middle are rotated. Their partners are at the same
    // distance from the end.
    let pairs = SIZE / (4 * GROUP);
    repeat!(i < SIZE / 2, {
        let position = i % (2 * GROUP);
        if GROUP / 2 <= position && position < GROUP + GROUP / 2 {
            let angle = match pairs {
                0 => 32,
                _ if position < GROUP => usize::from(ANGLES[pairs + i / (2 * GROUP)]),
                _ => usize::from(ANGLES[pairs + i / (2 * GROUP)]) + 64,
            };
            rotate_and_swap(values, SIZE - 1 - i, i, angle);
        }
    });
}

#[inline(always)]
pub(super) fn adst4<V: Numbers, const N: usize>(values: &mut [V; N]) {
    let input = [values[0], values[2], values[1], values[3]];
    let results = V::mix_four(
        input,
        [
            [1321, 3803, 3344, 2482],
            [2482, -1321, 3344, -3803],
            [3344, -3344, 0, 3344],
            [3803, 2482, -3344, -1321],
        ],
    );
    values[..4].copy_from_slice(&results);
}

/// Where the last step of the ADST for 16 values takes its results from.
pub(crate) const ADST_ORDER: [usize; 16] = [0, 8, 12, 4, 6, 14, 10, 2, 3, 11, 15, 7, 5, 13, 9, 1];

/// The ADST for 8 or 16 values. `zero` has only zeros.
#[inline(always)]
pub(super) fn adst<V: Numbers, const N: usize, const PART: usize>(
    values: &mut [V; N],
    zero: V,
    range: u32,
) {
    let input = *values;
    repeat!(i < N, { values[i] = input[if i % 2 == 0 { N - 1 - i } else { i - 1 }] });
    // The order of these steps lets a processor with 16 registers keep most numbers in them.
    repeat!(i < N / 4, {
        for pair in [i, i + N / 4] {
            let (a, b) = (2 * pair, 2 * pair + 1);
            let from = (N - 1 - 2 * pair, 2 * pair);
            rotate_input::<V, N, PART>(values, (a, b), from, 64 - 32 / N - pair * 128 / N);
            values.swap(a, b);
        }
        butterfly(values, 2 * i, N / 2 + 2 * i, range);
        butterfly(values, 2 * i + 1, N / 2 + 2 * i + 1, range);
        if N == 16 {
            let (a, b) = (8 + 2 * i + i / 2, 8 + 2 * i + 1 - i / 2);
            rotate_and_swap(values, a, b, [56, 24, 8, 40][i % 4]);
        }
    });
    repeat!(i < N / 8, {
        let start = 8 * i;
        if N == 16 {
            repeat!(i < 4, { butterfly(values, start + i, start + i + 4, range) });
        }
        rotate_and_swap(values, start + 4, start + 5, 48);
        rotate_and_swap(values, start + 7, start + 6, 16);
        for start in [start, start + 4] {
            butterfly(values, start, start + 2, range);
            butterfly(values, start + 1, start + 3, range);
            rotate_and_swap(values, start + 2, start + 3, 32);
        }
    });
    let input = *values;
    repeat!(i < N, {
        let value = input[ADST_ORDER[i % 16] * N / 16];
        values[i] = if i % 2 == 1 { zero.subtract(value, range) } else { value };
    });
}

/// What the transform without a change of frequencies does with each number.
#[inline(always)]
pub(super) fn scale<V: Numbers, const N: usize>(value: V, range: u32) -> V {
    if N == 4 {
        return value.add(value.scale(1697), range);
    }
    let twice = value.add(value, range);
    match N {
        8 => twice,
        16 => twice.add(value.scale(3394), range),
        _ => twice.add(twice, range),
    }
}

impl Kernel {
    /// Transforms some numbers, of which only the first `N / part` can be other than zero. `zero` is
    /// zero.
    #[inline(always)]
    pub(super) fn apply<V: Numbers, const N: usize>(
        self,
        part: usize,
        values: &mut [V; N],
        zero: V,
        range: u32,
    ) {
        match (self, part) {
            (Kernel::Dct, 4) if N >= 16 => dct::<V, N, 4>(values, range),
            (Kernel::Dct, 2..) if N >= 8 => dct::<V, N, 2>(values, range),
            (Kernel::Dct, _) => dct::<V, N, 1>(values, range),
            (Kernel::Identity, _) => {
                for value in values {
                    *value = scale::<V, N>(*value, range);
                }
            }
            (Kernel::Adst | Kernel::FlipAdst, _) => {
                if N == 4 {
                    adst4(values);
                } else if N <= 16 {
                    adst::<V, N, 1>(values, zero, range);
                }
                if self == Kernel::FlipAdst {
                    values.reverse();
                }
            }
        }
    }
}
