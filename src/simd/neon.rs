//! Vectors for ARM processors with 64 bits, all of which have the instructions for them (NEON).
#![allow(unsafe_code)]

use super::{
    first, first_mut, Bytes, Floats, Ints, Mask, Rows, RowsMut, Short, Shorts, Simd, Twice,
};
use std::arch::{aarch64::*, asm, is_aarch64_feature_detected};
use std::ops::{Add, Mul, Neg, Sub};

/// Vectors with 128 bits. Only newer processors can multiply `MATRICES` of bytes.
#[derive(Clone, Copy)]
pub(crate) struct Neon<const MATRICES: bool = false>(());

impl Neon {
    /// What every processor has.
    pub const COMMON: Twice<Self> = Twice(Neon(()), Neon(()));
}

impl Neon<true> {
    /// What only some processors have.
    #[inline]
    pub fn with_matrices() -> Option<Twice<Self>> {
        is_aarch64_feature_detected!("i8mm").then(|| Twice(Neon(()), Neon(())))
    }
}

// SAFETY for everything below: All processors of this kind have these instructions. Only those for
// matrices are missing in some. They are used with a value of `Neon<true>`, which exists only if the
// processor has them. Whatever reads from memory or writes to it has a reference to an array with the
// right size.
macro_rules! run {
    ($($code:tt)*) => {{
        // SAFETY: see above
        unsafe { $($code)* }
    }};
}

macro_rules! types {
    ($($name:ident($vector:ident);)*) => {$(
        #[derive(Clone, Copy)]
        pub(crate) struct $name($vector);
    )*};
}
types! {
    Floats4(float32x4_t);
    Ints4(int32x4_t);
    Mask4(uint32x4_t);
    Shorts8(int16x8_t);
    Bytes16(int8x16_t);
}

macro_rules! operators {
    ($($trait:ident::$method:ident for $type:ident = $function:ident;)*) => {$(
        impl $trait for $type {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                run!($type($function(self.0, other.0)))
            }
        }
    )*};
}
operators! {
    Add::add for Floats4 = vaddq_f32;
    Sub::sub for Floats4 = vsubq_f32;
    Mul::mul for Floats4 = vmulq_f32;
    Add::add for Ints4 = vaddq_s32;
    Sub::sub for Ints4 = vsubq_s32;
    Mul::mul for Ints4 = vmulq_s32;
    Add::add for Shorts8 = vaddq_s16;
    Sub::sub for Shorts8 = vsubq_s16;
    Add::add for Bytes16 = vaddq_s8;
    Sub::sub for Bytes16 = vsubq_s8;
}

impl Neg for Floats4 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        run!(Floats4(vnegq_f32(self.0)))
    }
}

impl Neg for Ints4 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        run!(Ints4(vnegq_s32(self.0)))
    }
}

impl Mul<f32> for Floats4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, factor: f32) -> Self {
        run!(Floats4(vmulq_n_f32(self.0, factor)))
    }
}

impl Mul<i32> for Ints4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, factor: i32) -> Self {
        run!(Ints4(vmulq_n_s32(self.0, factor)))
    }
}

/// Loads the bytes of an array: 16, 8, 4 or 2. The others are zero.
#[inline(always)]
fn load<T: Copy, const N: usize>(values: &[T; N]) -> uint8x16_t {
    let start = values.as_ptr();
    run!(match size_of::<[T; N]>() {
        16 => vld1q_u8(start.cast()),
        8 => vcombine_u8(vld1_u8(start.cast()), vdup_n_u8(0)),
        4 => {
            let value = start.cast::<u32>().read_unaligned();
            vreinterpretq_u8_u32(vsetq_lane_u32::<0>(value, vdupq_n_u32(0)))
        }
        2 => {
            let value = start.cast::<u16>().read_unaligned();
            vreinterpretq_u8_u16(vsetq_lane_u16::<0>(value, vdupq_n_u16(0)))
        }
        _ => panic!("there is no such vector"),
    })
}

/// Fills an array with the first bytes of a vector. It has 16, 8, 4 or 2 of them.
#[inline(always)]
fn store<T: Copy, const N: usize>(bytes: uint8x16_t, output: &mut [T; N]) {
    let start = output.as_mut_ptr();
    run!(match size_of::<[T; N]>() {
        16 => vst1q_u8(start.cast(), bytes),
        8 => vst1_u8(start.cast(), vget_low_u8(bytes)),
        4 => {
            let value = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(bytes));
            start.cast::<u32>().write_unaligned(value);
        }
        2 => {
            let value = vgetq_lane_u16::<0>(vreinterpretq_u16_u8(bytes));
            start.cast::<u16>().write_unaligned(value);
        }
        _ => panic!("there is no such vector"),
    })
}

/// Loads up to 8 numbers.
#[inline(always)]
fn load_shorts<T: Short, const N: usize>(values: &[T; N]) -> Shorts8 {
    let bytes = load(values);
    run!(Shorts8(if T::IS_BYTE {
        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(bytes)))
    } else {
        vreinterpretq_s16_u8(bytes)
    }))
}

/// Stores up to 8 numbers.
#[inline(always)]
fn store_shorts<T: Short, const N: usize>(values: Shorts8, output: &mut [T; N]) {
    let bytes = run!(if T::IS_BYTE {
        let bytes = vqmovun_s16(values.0);
        vcombine_u8(bytes, bytes)
    } else {
        vreinterpretq_u8_s16(values.0)
    });
    store(bytes, output);
}

/// Puts the first halves of two vectors together.
#[inline(always)]
fn join(first: uint8x16_t, second: uint8x16_t) -> uint8x16_t {
    run!(vcombine_u8(vget_low_u8(first), vget_low_u8(second)))
}

/// The same for the second halves.
#[inline(always)]
fn join_last(first: uint8x16_t, second: uint8x16_t) -> uint8x16_t {
    run!(vcombine_u8(vget_high_u8(first), vget_high_u8(second)))
}

/// Loads 16 bytes, which are the numbers of 1, 2 or 4 rows.
#[inline(always)]
fn load_rows<T: Short, const W: usize, const B: usize>(
    rows: Rows<T, W, B>,
    y: usize,
) -> uint8x16_t {
    match size_of::<[T; W]>() {
        16 => load(rows.row(y)),
        8 => join(load(rows.row(y)), load(rows.row(y + 1))),
        4 => run! {
            let mut numbers = vdupq_n_u32(0);
            let number = |y: usize| rows.row(y).as_ptr().cast::<u32>().read_unaligned();
            numbers = vsetq_lane_u32::<0>(number(y), numbers);
            numbers = vsetq_lane_u32::<1>(number(y + 1), numbers);
            numbers = vsetq_lane_u32::<2>(number(y + 2), numbers);
            numbers = vsetq_lane_u32::<3>(number(y + 3), numbers);
            vreinterpretq_u8_u32(numbers)
        },
        _ => panic!("there is no such vector"),
    }
}

/// Stores 16 bytes in the same way.
#[inline(always)]
fn store_rows<T: Short, const W: usize, const B: usize>(
    bytes: uint8x16_t,
    rows: &mut RowsMut<T, W, B>,
    y: usize,
) {
    match size_of::<[T; W]>() {
        16 => store(bytes, rows.row(y)),
        8 => {
            store(bytes, rows.row(y));
            store(join_last(bytes, bytes), rows.row(y + 1));
        }
        4 => run! {
            let numbers = vreinterpretq_u32_u8(bytes);
            let mut store = |y: usize, number: u32| {
                rows.row(y).as_mut_ptr().cast::<u32>().write_unaligned(number);
            };
            store(y, vgetq_lane_u32::<0>(numbers));
            store(y + 1, vgetq_lane_u32::<1>(numbers));
            store(y + 2, vgetq_lane_u32::<2>(numbers));
            store(y + 3, vgetq_lane_u32::<3>(numbers));
        },
        _ => panic!("there is no such vector"),
    }
}

/// Loads 16 bytes of each row, or two rows with 8 or 4 of them, for sums of differences.
#[inline(always)]
fn load_part<const W: usize>(rows: [Rows<u8, W>; 2], y: usize, x: usize) -> uint8x16_t {
    if W < 16 {
        return join(load(rows[0].row(y)), load(rows[1].row(y)));
    }
    let bytes: &[u8; 16] = first(&rows[y % 2].row(y / 2)[x..]);
    load(bytes)
}

/// Makes numbers from -128 to 127 out of those from 0 to 255, which can be multiplied with factors that
/// have a sign.
#[inline(always)]
fn signed(bytes: uint8x16_t) -> int8x16_t {
    run!(vreinterpretq_s8_u8(veorq_u8(bytes, vdupq_n_u8(0x80))))
}

/// What is missing in the sums of products then. The sum of all factors is 64.
const ADDED_TO_SUMS: i16 = 128 * 64;

/// The factors for [`Simd::sum_bytes`], each in a vector of its own.
#[inline(always)]
fn factors_of_bytes<const N: usize>(pairs: &[Shorts8; 4]) -> [int8x16_t; 8] {
    let mut factors = [run!(vdupq_n_s8(0)); 8];
    for i in 0..N / 2 {
        let pair = run!(vreinterpretq_s8_s16(pairs[i].0));
        factors[2 * i] = hide(run!(vdupq_laneq_s8::<0>(pair)));
        factors[2 * i + 1] = hide(run!(vdupq_laneq_s8::<1>(pair)));
    }
    factors
}

/// Hides from the compiler that all numbers are the same. It would use another register for one half of
/// them then.
#[inline(always)]
fn hide(mut numbers: int8x16_t) -> int8x16_t {
    run!(asm!("/* {0:v} */", inout(vreg) numbers, options(pure, nomem, nostack, preserves_flags)));
    numbers
}

/// Multiplies the upper halves of two vectors, and adds the products to sums. The function for this
/// makes compilers take the upper halves out of the vectors first.
#[inline(always)]
fn add_products_of_upper(mut sums: int16x8_t, a: int8x16_t, b: int8x16_t) -> int16x8_t {
    run! {
        asm!(
            "smlal2 {0:v}.8h, {1:v}.16b, {2:v}.16b",
            inout(vreg) sums,
            in(vreg) a,
            in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        )
    }
    sums
}

/// The places of 4 bytes in two rows with 8, for each factor.
const fn places_in_two_rows() -> [[u8; 8]; 8] {
    let mut places = [[0; 8]; 8];
    let mut i = 0;
    while i < 64 {
        let (factor, x) = (i / 8, i % 8);
        places[factor][x] = (x / 4 * 8 + x % 4 + factor) as u8;
        i += 1;
    }
    places
}

/// The same factors as [`factors_of_bytes`], up to 6 of them, as a matrix with two rows. The second one
/// starts with a zero.
#[inline(always)]
fn matrix_of_factors(pairs: &[Shorts8; 4]) -> int8x16_t {
    run! {
        let (start, end) = (vzip1q_s16(pairs[0].0, pairs[1].0), vzip1q_s16(pairs[2].0, vdupq_n_s16(0)));
        let rows = vzip1q_s32(vreinterpretq_s32_s16(start), vreinterpretq_s32_s16(end));
        let places = vcombine_s64(vdup_n_s64(0), vdup_n_s64(8));
        vreinterpretq_s8_s64(vshlq_s64(vreinterpretq_s64_s32(rows), places))
    }
}

/// Multiplies two rows with 8 samples by such a matrix. The results are the sums for two samples in
/// each row, as numbers with 32 bits. `start` is added to them.
#[inline(always)]
fn multiply_matrices(samples: uint8x16_t, factors: int8x16_t, start: i16) -> int32x4_t {
    let mut sums = run!(vdupq_n_s32(start.into()));
    run! {
        asm!(
            ".arch_extension i8mm",
            "usmmla {0:v}.4s, {1:v}.16b, {2:v}.16b",
            inout(vreg) sums,
            in(vreg) samples,
            in(vreg) factors,
            options(pure, nomem, nostack, preserves_flags),
        )
    }
    sums
}

/// Where the samples for 4 sums are, which start at `first`: 8 for the first two, and 8 for the others.
const fn places_for_matrix(first: u8) -> [u8; 16] {
    let mut places = [0; 16];
    let mut i = 0;
    while i < 16 {
        places[i] = first + (i as u8 / 8 * 2) + i as u8 % 8;
        i += 1;
    }
    places
}

/// Sums for 4 samples and the next 4, or for 4 samples in each of two rows that are `distance` apart.
#[inline(always)]
fn sum_with_matrices<const DISTANCE: u8>(
    samples: uint8x16_t,
    factors: int8x16_t,
    start: i16,
) -> Shorts8 {
    let places = const { &[places_for_matrix(0), places_for_matrix(DISTANCE)] };
    run! {
        let first = multiply_matrices(vqtbl1q_u8(samples, vld1q_u8(places[0].as_ptr())), factors, start);
        let last = multiply_matrices(vqtbl1q_u8(samples, vld1q_u8(places[1].as_ptr())), factors, start);
        // The sums fit into 16 bits.
        Shorts8(vuzp1q_s16(vreinterpretq_s16_s32(first), vreinterpretq_s16_s32(last)))
    }
}

/// Leaves out up to 7 of the first bytes, and adds as many from another vector.
#[inline(always)]
fn skip(bytes: int8x16_t, next: int8x16_t, count: usize) -> int8x16_t {
    run!(match count {
        0 => bytes,
        1 => vextq_s8::<1>(bytes, next),
        2 => vextq_s8::<2>(bytes, next),
        3 => vextq_s8::<3>(bytes, next),
        4 => vextq_s8::<4>(bytes, next),
        5 => vextq_s8::<5>(bytes, next),
        6 => vextq_s8::<6>(bytes, next),
        7 => vextq_s8::<7>(bytes, next),
        _ => panic!("there are not so many factors"),
    })
}

impl<const MATRICES: bool> Simd for Neon<MATRICES> {
    const LANES: usize = 4;
    const LIMITS_BYTES: bool = true;
    const IS_PORTABLE: bool = false;
    const PAIRS_ARE_FREE: bool = true;
    type Floats = Floats4;
    type Ints = Ints4;
    type Shorts = Shorts8;
    type Bytes = Bytes16;
    type Mask = Mask4;
    type Block = [uint8x8_t; 8];
    type Four = Self;
    type Eight = Twice<Self>;

    #[inline(always)]
    fn four(self) -> Self {
        self
    }

    #[inline(always)]
    fn eight(self) -> Twice<Self> {
        Twice(self, self)
    }

    #[inline(always)]
    fn floats(self, value: f32) -> Floats4 {
        run!(Floats4(vdupq_n_f32(value)))
    }

    #[inline(always)]
    fn load_floats(self, values: &[f32]) -> Floats4 {
        let values: &[f32; 4] = first(values);
        run!(Floats4(vld1q_f32(values.as_ptr())))
    }

    #[inline(always)]
    fn repeat_floats<const GROUP: usize>(self, values: &[f32]) -> Floats4 {
        match GROUP {
            2 => {
                let values: &[f32; 2] = first(values);
                run! {
                    let values = vld1_f32(values.as_ptr());
                    Floats4(vcombine_f32(vdup_lane_f32::<0>(values), vdup_lane_f32::<1>(values)))
                }
            }
            4 => self.floats(values[0]),
            _ => unreachable!("the size of a group is 2 or 4"),
        }
    }

    #[inline(always)]
    fn floats_from_ints(self, values: Ints4) -> Floats4 {
        run!(Floats4(vcvtq_f32_s32(values.0)))
    }

    #[inline(always)]
    fn ints(self, value: i32) -> Ints4 {
        run!(Ints4(vdupq_n_s32(value)))
    }

    #[inline(always)]
    fn load_ints(self, values: &[i32]) -> Ints4 {
        let values: &[i32; 4] = first(values);
        run!(Ints4(vld1q_s32(values.as_ptr())))
    }

    #[inline(always)]
    fn floats_from_shorts(self, values: &[i16]) -> Floats4 {
        let values: &[i16; 4] = first(values);
        run!(Floats4(vcvtq_f32_s32(vmovl_s16(vld1_s16(values.as_ptr())))))
    }

    #[inline(always)]
    fn ints_from_samples<T: Short>(self, values: &[T]) -> Ints4 {
        let values: &[T; 4] = first(values);
        let numbers = load_shorts(values).0;
        run!(Ints4(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vreinterpretq_u16_s16(numbers))))))
    }

    #[inline(always)]
    fn short_pairs(self, first: i16, second: i16) -> Shorts8 {
        let both = i32::from(first as u16) | i32::from(second) << 16;
        run!(Shorts8(vreinterpretq_s16_s32(vdupq_n_s32(both))))
    }

    #[inline(always)]
    fn shorts(self, value: i16) -> Shorts8 {
        run!(Shorts8(vdupq_n_s16(value)))
    }

    #[inline(always)]
    fn repeat_bytes(self, bytes: u64) -> Shorts8 {
        // Places without a byte give zeros.
        const PLACES: [u8; 16] = [0, 16, 0, 16, 0, 16, 0, 16, 1, 16, 1, 16, 1, 16, 1, 16];
        run! {
            let bytes = vcombine_u8(vcreate_u8(bytes), vdup_n_u8(0));
            Shorts8(vreinterpretq_s16_u8(vqtbl1q_u8(bytes, load(&PLACES))))
        }
    }

    #[inline(always)]
    fn repeat_in_bytes(self, bytes: u64) -> Bytes16 {
        run! {
            let bytes = vcreate_u8(bytes);
            let pairs = vzip1_u8(bytes, bytes);
            Bytes16::from_unsigned(vzip1q_u8(vcombine_u8(pairs, pairs), vcombine_u8(pairs, pairs)))
        }
    }

    #[inline(always)]
    fn load_shorts<T: Short, const N: usize>(self, values: &[T]) -> Shorts8 {
        let values: &[T; N] = first(values);
        load_shorts(values)
    }

    #[inline(always)]
    fn sum_bytes<T: Short, const W: usize, const C: usize, const N: usize>(
        self,
        rows: Rows<T, C>,
        y: usize,
        factors: &[Shorts8; 4],
        start: i16,
    ) -> Shorts8 {
        assert!(T::IS_BYTE);
        if MATRICES && N < 8 {
            let factors = matrix_of_factors(factors);
            if W == 4 {
                let rows: Rows<T, 8> = rows.columns(0);
                let samples = join(load(rows.row(y)), load(rows.row(y + 1)));
                return sum_with_matrices::<8>(samples, factors, start);
            }
            let samples: &[T; 16] = first(rows.row(y));
            return sum_with_matrices::<4>(load(samples), factors, start);
        }
        let factors = factors_of_bytes::<N>(factors);
        let mut sum = run!(vdupq_n_s16(ADDED_TO_SUMS + start));
        if W == 4 {
            let rows: Rows<T, 8> = rows.columns(0);
            let bytes = signed(join(load(rows.row(y)), load(rows.row(y + 1))));
            for i in 0..N {
                let places = const { &places_in_two_rows() };
                let bytes = run!(vqtbl1_s8(bytes, vld1_u8(places[i].as_ptr())));
                sum = run!(vmlal_s8(sum, bytes, vget_low_s8(factors[i])));
            }
            return Shorts8(sum);
        }
        let bytes: &[T; 16] = first(rows.row(y));
        let bytes = signed(load(bytes));
        for i in 0..N {
            let bytes = skip(bytes, bytes, i);
            sum = run!(vmlal_s8(sum, vget_low_s8(bytes), vget_low_s8(factors[i])));
        }
        Shorts8(sum)
    }

    #[inline(always)]
    fn sum_bytes_twice<T: Short, const N: usize>(
        self,
        bytes: &[T; 24],
        factors: &[Shorts8; 4],
        start: i16,
    ) -> [Shorts8; 2] {
        assert!(T::IS_BYTE);
        let (front, back): (&[T; 16], &[T; 16]) = (first(bytes), first(&bytes[8..]));
        if MATRICES && N < 8 {
            let factors = matrix_of_factors(factors);
            return [front, back]
                .map(|samples| sum_with_matrices::<4>(load(samples), factors, start));
        }
        let (front, back) = (signed(load(front)), signed(load(back)));
        let back = run!(vextq_s8::<8>(back, back));
        let factors = factors_of_bytes::<N>(factors);
        let mut sums = [run!(vdupq_n_s16(ADDED_TO_SUMS + start)); 2];
        for i in 0..N {
            let bytes = skip(front, back, i);
            run! {
                sums[0] = vmlal_s8(sums[0], vget_low_s8(bytes), vget_low_s8(factors[i]));
            }
            sums[1] = add_products_of_upper(sums[1], bytes, factors[i]);
        }
        sums.map(Shorts8)
    }

    #[inline(always)]
    fn mix(
        self,
        pairs: &[[Shorts8; 2]],
        factors: &[Shorts8],
        (offset, shift): (i32, u32),
    ) -> Shorts8 {
        // The shift adds this half by itself.
        let rest = self.ints(offset - (1 << shift >> 1)).0;
        let (mut first, mut second) = (rest, rest);
        for (&[a, b], &Shorts8(factors)) in pairs.iter().zip(factors) {
            run! {
                first = vmlal_laneq_s16::<0>(first, vget_low_s16(a.0), factors);
                first = vmlal_laneq_s16::<1>(first, vget_low_s16(b.0), factors);
                second = vmlal_high_laneq_s16::<0>(second, a.0, factors);
                second = vmlal_high_laneq_s16::<1>(second, b.0, factors);
            }
        }
        round_and_pack([first, second], shift)
    }

    #[inline(always)]
    fn mix_halves(
        self,
        pairs: &[[Shorts8; 2]],
        factors: [&[Shorts8]; 2],
        (offset, shift): (i32, u32),
    ) -> Shorts8 {
        let mut sums = [self.ints(offset - (1 << shift >> 1)).0; 2];
        for (sum, factors) in sums.iter_mut().zip(factors) {
            for (&[a, b], &Shorts8(factors)) in pairs.iter().zip(factors) {
                run! {
                    *sum = vmlal_laneq_s16::<0>(*sum, vget_low_s16(a.0), factors);
                    *sum = vmlal_laneq_s16::<1>(*sum, vget_low_s16(b.0), factors);
                }
            }
        }
        round_and_pack(sums, shift)
    }

    #[inline(always)]
    fn bytes(self, value: u8) -> Bytes16 {
        run!(Bytes16(vdupq_n_s8(value as i8)))
    }

    #[inline(always)]
    fn bytes_of(self, [first, last]: [u64; 2]) -> Bytes16 {
        run!(Bytes16(vcombine_s8(vcreate_s8(first), vcreate_s8(last))))
    }

    #[inline(always)]
    fn load_bytes<T: Short>(self, values: &[T]) -> Bytes16 {
        assert!(T::IS_BYTE);
        let values: &[T; 16] = first(values);
        run!(Bytes16(vreinterpretq_s8_u8(load(values))))
    }

    #[inline(always)]
    fn load_rows_of_bytes<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Bytes16 {
        assert!(T::IS_BYTE);
        run!(Bytes16(vreinterpretq_s8_u8(load_rows(rows, y))))
    }

    #[inline(always)]
    fn load_line<T: Short>(self, values: &[T]) -> Shorts8 {
        self.load_shorts::<T, 8>(values)
    }

    #[inline(always)]
    fn load_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Shorts8 {
        if W == 8 {
            return load_shorts(rows.row(y));
        }
        if !T::IS_BYTE {
            return run!(Shorts8(vreinterpretq_s16_u8(load_rows(rows, y))));
        }
        let rows =
            [load(rows.row(y)), load(rows.row(y + 1))].map(|row| run!(vreinterpretq_u32_u8(row)));
        run! {
            let both = vget_low_u8(vreinterpretq_u8_u32(vzip1q_u32(rows[0], rows[1])));
            Shorts8(vreinterpretq_s16_u16(vmovl_u8(both)))
        }
    }

    #[inline(always)]
    fn shorts_from_ints(self, values: &[i32]) -> Shorts8 {
        self.load_ints(values).pack(self.load_ints(&values[4..]))
    }

    #[inline(always)]
    fn spread(self, values: Shorts8) -> Shorts8 {
        values
    }

    #[inline(always)]
    fn gather(self, values: Shorts8) -> Shorts8 {
        values
    }

    #[inline(always)]
    fn load_parts<T: Short>(self, parts: &[&[T; 8]]) -> Shorts8 {
        load_shorts(parts[0])
    }

    #[inline(always)]
    fn load_block(self, rows: Rows<u8, 8>) -> [uint8x8_t; 8] {
        std::array::from_fn(|y| run!(vld1_u8(rows.row(y).as_ptr())))
    }

    #[inline(always)]
    fn find_closest(
        self,
        block: [uint8x8_t; 8],
        others: Rows<u8, 16>,
        prices: &[u16; 8],
    ) -> (u16, usize) {
        // The sums for each of the other blocks, and for each column
        let mut sums = [run!(vdupq_n_u16(0)); 8];
        for (y, row) in block.into_iter().enumerate() {
            let others = load(others.row(y));
            macro_rules! add_all {
                ($($i:literal)*) => {$(
                    let other = run!(vget_low_u8(vextq_u8::<$i>(others, others)));
                    sums[$i] = run!(vabal_u8(sums[$i], row, other));
                )*};
            }
            add_all!(0 1 2 3 4 5 6 7);
        }
        run! {
            let [a, b, c, d, e, f, g, h] = sums;
            let (a, b) = (vpaddq_u16(a, b), vpaddq_u16(c, d));
            let (c, d) = (vpaddq_u16(e, f), vpaddq_u16(g, h));
            let sums = vpaddq_u16(vpaddq_u16(a, b), vpaddq_u16(c, d));
            let sums = vqaddq_u16(sums, vld1q_u16(prices.as_ptr()));
            let lowest = vminvq_u16(sums);
            let is_lowest = vmovn_u16(vceqq_u16(sums, vdupq_n_u16(lowest)));
            let bytes = vget_lane_u64::<0>(vreinterpret_u64_u8(is_lowest));
            (lowest, bytes.trailing_zeros() as usize / 8)
        }
    }

    #[inline(always)]
    fn add_up_differences<const W: usize>(
        self,
        a: Rows<u8, W>,
        b: Rows<u8, W>,
        height: usize,
    ) -> u32 {
        let [sum, ..] = self.add_up_four_differences(a, [b; 4], height);
        sum
    }

    #[inline(always)]
    fn add_up_four_differences<const W: usize>(
        self,
        block: Rows<u8, W>,
        others: [Rows<u8, W>; 4],
        height: usize,
    ) -> [u32; 4] {
        let mut totals = [run!(vdupq_n_u32(0)); 4];
        let (block, others) = (block.pairs(), others.map(Rows::pairs));
        for y in 0..if W < 16 { height / 2 } else { height } {
            // A sum with 16 bits has room for the differences of a row.
            let mut sums = [run!(vdupq_n_u16(0)); 4];
            for x in (0..W).step_by(16) {
                let samples = load_part(block, y, x);
                for (sum, other) in sums.iter_mut().zip(&others) {
                    *sum = run!(vpadalq_u8(*sum, vabdq_u8(samples, load_part(*other, y, x))));
                }
            }
            for (total, sum) in totals.iter_mut().zip(sums) {
                *total = run!(vpadalq_u16(*total, sum));
            }
        }
        totals.map(|total| run!(vaddvq_u32(total)))
    }
}

/// Divides by a power of two, rounds, and limits the results to 16 bits.
#[inline(always)]
fn round_and_pack([first, second]: [int32x4_t; 2], shift: u32) -> Shorts8 {
    run! {
        let shift = vdupq_n_s32(-(shift as i32));
        let first = vqmovn_s32(vrshlq_s32(first, shift));
        Shorts8(vqmovn_high_s32(first, vrshlq_s32(second, shift)))
    }
}

/// Turns 4 rows into columns.
#[inline(always)]
fn transpose(rows: &mut [int32x4_t; 4]) {
    let [a, b, c, d] = *rows;
    run! {
        let (first, second) = (vtrn1q_s32(a, b), vtrn2q_s32(a, b));
        let (third, fourth) = (vtrn1q_s32(c, d), vtrn2q_s32(c, d));
        let (first, second) = (vreinterpretq_s64_s32(first), vreinterpretq_s64_s32(second));
        let (third, fourth) = (vreinterpretq_s64_s32(third), vreinterpretq_s64_s32(fourth));
        *rows = [
            vreinterpretq_s32_s64(vtrn1q_s64(first, third)),
            vreinterpretq_s32_s64(vtrn1q_s64(second, fourth)),
            vreinterpretq_s32_s64(vtrn2q_s64(first, third)),
            vreinterpretq_s32_s64(vtrn2q_s64(second, fourth)),
        ];
    }
}

impl Floats for Floats4 {
    type Ints = Ints4;

    #[inline(always)]
    fn to_bits(self) -> Ints4 {
        run!(Ints4(vreinterpretq_s32_f32(self.0)))
    }

    #[inline(always)]
    fn round(self) -> Ints4 {
        run!(Ints4(vcvtnq_s32_f32(self.0)))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        run!(Floats4(vabsq_f32(self.0)))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        // The instruction for this has other results if one of them is not a number.
        run!(Floats4(vbslq_f32(vcltq_f32(self.0, other.0), self.0, other.0)))
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Mask4 {
        run!(Mask4(vcgtq_f32(self.0, other.0)))
    }

    #[inline(always)]
    fn only(self, mask: Mask4) -> Self {
        run!(Floats4(vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(self.0), mask.0))))
    }

    #[inline(always)]
    fn store(self, output: &mut [f32]) {
        let output: &mut [f32; 4] = first_mut(output);
        run!(vst1q_f32(output.as_mut_ptr(), self.0))
    }

    #[inline(always)]
    fn transpose(rows: &mut [Self]) {
        let rows: &mut [Self; 4] = first_mut(rows);
        let mut ints = rows.map(|row| row.to_bits().0);
        transpose(&mut ints);
        *rows = ints.map(|row| run!(Floats4(vreinterpretq_f32_s32(row))));
    }
}

impl Ints for Ints4 {
    type Shorts = Shorts8;
    type Mask = Mask4;

    #[inline(always)]
    fn store(self, output: &mut [i32]) {
        let output: &mut [i32; 4] = first_mut(output);
        run!(vst1q_s32(output.as_mut_ptr(), self.0))
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        run!(Ints4(vshlq_s32(self.0, vdupq_n_s32(-(bits as i32)))))
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        run!(Ints4(vmaxq_s32(self.0, other.0)))
    }

    #[inline(always)]
    fn clamp(self, lowest: i32, highest: i32) -> Self {
        run!(Ints4(vminq_s32(vmaxq_s32(self.0, vdupq_n_s32(lowest)), vdupq_n_s32(highest))))
    }

    #[inline(always)]
    fn offset(self, value: i32) -> Self {
        run!(Ints4(vaddq_s32(self.0, vdupq_n_s32(value))))
    }

    #[inline(always)]
    fn transpose(rows: &mut [Self]) {
        let rows: &mut [Self; 4] = first_mut(rows);
        let mut ints = rows.map(|row| row.0);
        transpose(&mut ints);
        *rows = ints.map(Ints4);
    }

    #[inline(always)]
    fn sum(self) -> i32 {
        run!(vaddvq_s32(self.0))
    }

    #[inline(always)]
    fn add_neighbors(self, other: Self) -> Self {
        run!(Ints4(vpaddq_s32(self.0, other.0)))
    }

    #[inline(always)]
    fn store_samples<T: Short>(self, output: &mut [T]) {
        let output: &mut [T; 4] = first_mut(output);
        let numbers = run!(vreinterpretq_s16_s32(self.0));
        store_shorts(Shorts8(run!(vuzp1q_s16(numbers, numbers))), output);
    }

    #[inline(always)]
    fn store_shorts(self, output: &mut [i16]) {
        let output: &mut [i16; 4] = first_mut(output);
        run!(vst1_s16(output.as_mut_ptr(), vqmovn_s32(self.0)))
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Mask4 {
        run!(Mask4(vcgtq_s32(self.0, other.0)))
    }

    #[inline(always)]
    fn replace(self, mask: Mask4, other: Self) -> Self {
        run!(Ints4(vbslq_s32(mask.0, other.0, self.0)))
    }

    #[inline(always)]
    fn pack(self, other: Self) -> Shorts8 {
        run!(Shorts8(vqmovn_high_s32(vqmovn_s32(self.0), other.0)))
    }

    #[inline(always)]
    fn shift_and_alternate(self, other: Self, bits: u32) -> Shorts8 {
        let (first, second) = (self.shift_right(bits).0, other.shift_right(bits).0);
        run!(Shorts8(vtrn1q_s16(vreinterpretq_s16_s32(first), vreinterpretq_s16_s32(second))))
    }
}

impl Mask for Mask4 {
    #[inline(always)]
    fn and(self, other: Self) -> Self {
        run!(Mask4(vandq_u32(self.0, other.0)))
    }

    #[inline(always)]
    fn bits(self) -> u32 {
        const BITS: [u32; 4] = [1, 2, 4, 8];
        run!(vaddvq_u32(vandq_u32(self.0, vld1q_u32(BITS.as_ptr()))))
    }
}

impl Shorts for Shorts8 {
    type Ints = Ints4;

    #[inline(always)]
    fn store<T: Short, const N: usize>(self, output: &mut [T]) {
        let output: &mut [T; N] = first_mut(output);
        store_shorts(self, output);
    }

    #[inline(always)]
    fn store_line<T: Short>(self, output: &mut [T]) {
        self.store::<T, 8>(output);
    }

    #[inline(always)]
    fn store_start<T: Short>(self, output: &mut [T]) {
        assert!(!T::IS_BYTE && output.len() <= 8);
        match output.len() {
            8 => self.store::<T, 8>(output),
            4 => self.store::<T, 4>(output),
            _ => {}
        }
    }

    #[inline(always)]
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    ) {
        if W == 8 {
            return store_shorts(self, rows.row(y));
        }
        let bytes = run!(if T::IS_BYTE {
            let bytes = vqmovun_s16(self.0);
            vcombine_u8(bytes, vext_u8::<4>(bytes, bytes))
        } else {
            vreinterpretq_u8_s16(self.0)
        });
        store(bytes, rows.row(y));
        store(join_last(bytes, bytes), rows.row(y + 1));
    }

    #[inline(always)]
    fn clamp(self, lowest: i16, highest: i16) -> Self {
        run!(Shorts8(vminq_s16(vmaxq_s16(self.0, vdupq_n_s16(lowest)), vdupq_n_s16(highest))))
    }

    #[inline(always)]
    fn add_and_limit(self, other: Self) -> Self {
        run!(Shorts8(vqaddq_s16(self.0, other.0)))
    }

    #[inline(always)]
    fn subtract_and_limit(self, other: Self) -> Self {
        run!(Shorts8(vqsubq_s16(self.0, other.0)))
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        run!(Shorts8(vshlq_s16(self.0, vdupq_n_s16(-(bits as i16)))))
    }

    #[inline(always)]
    fn shift_right_unsigned(self, bits: u32) -> Self {
        run! {
            let shifted = vshlq_u16(vreinterpretq_u16_s16(self.0), vdupq_n_s16(-(bits as i16)));
            Shorts8(vreinterpretq_s16_u16(shifted))
        }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        run!(Shorts8(vabsq_s16(self.0)))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        run!(Shorts8(vminq_s16(self.0, other.0)))
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        run!(Shorts8(vmaxq_s16(self.0, other.0)))
    }

    #[inline(always)]
    fn min_unsigned(self, other: Self) -> Self {
        run! {
            let (a, b) = (vreinterpretq_u16_s16(self.0), vreinterpretq_u16_s16(other.0));
            Shorts8(vreinterpretq_s16_u16(vminq_u16(a, b)))
        }
    }

    #[inline(always)]
    fn reduce(self, other: Self) -> Self {
        run! {
            let (a, b) = (vreinterpretq_u16_s16(self.0), vreinterpretq_u16_s16(other.0));
            Shorts8(vreinterpretq_s16_u16(vqsubq_u16(a, b)))
        }
    }

    #[inline(always)]
    fn negate_with(self, other: Self) -> Self {
        run!(Shorts8(vbslq_s16(vcltzq_s16(other.0), vnegq_s16(self.0), self.0)))
    }

    #[inline(always)]
    fn distance(self, other: Self) -> Self {
        run!(Shorts8(vabdq_s16(self.0, other.0)))
    }

    #[inline(always)]
    fn limit_size(self, _: Self, limit: Self) -> Self {
        run!(Shorts8(vminq_s16(vmaxq_s16(self.0, vnegq_s16(limit.0)), limit.0)))
    }

    #[inline(always)]
    fn multiply(self, other: Self) -> Self {
        run!(Shorts8(vmulq_s16(self.0, other.0)))
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Self {
        run!(Shorts8(vreinterpretq_s16_u16(vcgtq_s16(self.0, other.0))))
    }

    #[inline(always)]
    fn and(self, mask: Self) -> Self {
        run!(Shorts8(vandq_s16(self.0, mask.0)))
    }

    #[inline(always)]
    fn replace(self, mask: Self, other: Self) -> Self {
        run!(Shorts8(vbslq_s16(vreinterpretq_u16_s16(mask.0), other.0, self.0)))
    }

    #[inline(always)]
    fn is_zero(self) -> bool {
        run!(vmaxvq_u32(vreinterpretq_u32_s16(self.0)) == 0)
    }

    #[inline(always)]
    fn slide(self, count: usize, next: Self) -> Self {
        match count {
            0 => self,
            1 => run!(Shorts8(vextq_s16::<4>(self.0, next.0))),
            2 => next,
            _ => panic!("a vector has 2 times 4 numbers"),
        }
    }

    #[inline(always)]
    fn interleave(self, other: Self) -> [Self; 2] {
        run!([Shorts8(vzip1q_s16(self.0, other.0)), Shorts8(vzip2q_s16(self.0, other.0))])
    }

    #[inline(always)]
    fn pair(self, other: Self) -> [Self; 2] {
        [self, other]
    }

    #[inline(always)]
    fn swap_halves(self) -> Self {
        run!(Shorts8(vextq_s16::<4>(self.0, self.0)))
    }

    #[inline(always)]
    fn swap_neighbors(self) -> Self {
        run!(Shorts8(vrev32q_s16(self.0)))
    }

    #[inline(always)]
    fn reverse_bytes(self) -> Self {
        run!(Shorts8(vreinterpretq_s16_s8(vrev64q_s8(vreinterpretq_s8_s16(self.0)))))
    }

    fn join_halves(self, _: Self) -> [Self; 2] {
        panic!("the vector is too small");
    }

    #[inline(always)]
    fn multiply_pairs(self, other: Self) -> Ints4 {
        run! {
            let first = vmull_s16(vget_low_s16(self.0), vget_low_s16(other.0));
            Ints4(vpaddq_s32(first, vmull_high_s16(self.0, other.0)))
        }
    }

    #[inline(always)]
    fn multiply_high(self, other: Self) -> Self {
        run!(Shorts8(vqrdmulhq_s16(self.0, other.0)))
    }

    #[inline(always)]
    fn average(self, other: Self) -> Self {
        run! {
            let average = vrhaddq_u16(vreinterpretq_u16_s16(self.0), vreinterpretq_u16_s16(other.0));
            Shorts8(vreinterpretq_s16_u16(average))
        }
    }
}

impl Bytes16 {
    /// The same bits as numbers from 0 to 255.
    #[inline(always)]
    fn unsigned(self) -> uint8x16_t {
        run!(vreinterpretq_u8_s8(self.0))
    }

    #[inline(always)]
    fn from_unsigned(bytes: uint8x16_t) -> Self {
        run!(Bytes16(vreinterpretq_s8_u8(bytes)))
    }
}

/// Replaces pairs of rows. The second row of each comes some rows after the first one.
#[inline(always)]
fn exchange(
    rows: &mut [Bytes16; 8],
    (first, distance): ([usize; 4], usize),
    replace: impl Fn(int8x16_t, int8x16_t) -> [int8x16_t; 2],
) {
    for i in first {
        let [first, second] = replace(rows[i].0, rows[i + distance].0);
        (rows[i], rows[i + distance]) = (Bytes16(first), Bytes16(second));
    }
}

impl Bytes for Bytes16 {
    type Shorts = Shorts8;

    #[inline(always)]
    fn pack([first, second]: [Shorts8; 2]) -> Self {
        run!(Bytes16(vqmovn_high_s16(vqmovn_s16(first.0), second.0)))
    }

    #[inline(always)]
    fn to_shorts(self) -> Shorts8 {
        run!(Shorts8(vreinterpretq_s16_s8(self.0)))
    }

    #[inline(always)]
    fn from_shorts(values: Shorts8) -> Self {
        run!(Bytes16(vreinterpretq_s8_s16(values.0)))
    }

    #[inline(always)]
    fn store_start<T: Short>(self, output: &mut [T]) {
        assert!(T::IS_BYTE && output.len() <= 16);
        let mut bytes = self.unsigned();
        if output.len() == 16 {
            let output: &mut [T; 16] = first_mut(output);
            return store(bytes, output);
        }
        let (first, last) = output.split_at_mut(output.len() & 8);
        if !first.is_empty() {
            let first: &mut [T; 8] = first_mut(first);
            store(bytes, first);
            bytes = join_last(bytes, bytes);
        }
        if last.len() >= 4 {
            let last: &mut [T; 4] = first_mut(last);
            store(bytes, last);
        }
    }

    #[inline(always)]
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    ) {
        assert!(T::IS_BYTE);
        store_rows(self.unsigned(), rows, y);
    }

    #[inline(always)]
    fn add_and_limit(self, other: Self) -> Self {
        run!(Bytes16(vqaddq_s8(self.0, other.0)))
    }

    #[inline(always)]
    fn add_and_limit_unsigned(self, other: Self) -> Self {
        Self::from_unsigned(run!(vqaddq_u8(self.unsigned(), other.unsigned())))
    }

    #[inline(always)]
    fn subtract_and_limit(self, other: Self) -> Self {
        run!(Bytes16(vqsubq_s8(self.0, other.0)))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        run!(Bytes16(vabsq_s8(self.0)))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        run!(Bytes16(vminq_s8(self.0, other.0)))
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        run!(Bytes16(vmaxq_s8(self.0, other.0)))
    }

    #[inline(always)]
    fn min_unsigned(self, other: Self) -> Self {
        Self::from_unsigned(run!(vminq_u8(self.unsigned(), other.unsigned())))
    }

    #[inline(always)]
    fn max_unsigned(self, other: Self) -> Self {
        Self::from_unsigned(run!(vmaxq_u8(self.unsigned(), other.unsigned())))
    }

    #[inline(always)]
    fn reduce(self, other: Self) -> Self {
        Self::from_unsigned(run!(vqsubq_u8(self.unsigned(), other.unsigned())))
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        run!(Bytes16(vshlq_s8(self.0, vdupq_n_s8(-(bits as i8)))))
    }

    #[inline(always)]
    fn shift_right_unsigned(self, bits: u32) -> Self {
        Self::from_unsigned(run!(vshlq_u8(self.unsigned(), vdupq_n_s8(-(bits as i8)))))
    }

    #[inline(always)]
    fn average(self, other: Self) -> Self {
        Self::from_unsigned(run!(vrhaddq_u8(self.unsigned(), other.unsigned())))
    }

    #[inline(always)]
    fn negate_with(self, other: Self) -> Self {
        run!(Bytes16(vbslq_s8(vcltzq_s8(other.0), vnegq_s8(self.0), self.0)))
    }

    #[inline(always)]
    fn distance(self, other: Self) -> Self {
        Self::from_unsigned(run!(vabdq_u8(self.unsigned(), other.unsigned())))
    }

    #[inline(always)]
    fn limit_size(self, _: Self, limit: Self) -> Self {
        run!(Bytes16(vminq_s8(vmaxq_s8(self.0, vnegq_s8(limit.0)), limit.0)))
    }

    #[inline(always)]
    fn is_equal(self, other: Self) -> Self {
        Self::from_unsigned(run!(vceqq_s8(self.0, other.0)))
    }

    #[inline(always)]
    fn is_at_most(self, limit: Self) -> Self {
        Self::from_unsigned(run!(vcleq_u8(self.unsigned(), limit.unsigned())))
    }

    #[inline(always)]
    fn and(self, mask: Self) -> Self {
        run!(Bytes16(vandq_s8(self.0, mask.0)))
    }

    #[inline(always)]
    fn replace(self, mask: Self, other: Self) -> Self {
        run!(Bytes16(vbslq_s8(mask.unsigned(), other.0, self.0)))
    }

    #[inline(always)]
    fn interleave(self, other: Self) -> [Self; 2] {
        run!([Bytes16(vzip1q_s8(self.0, other.0)), Bytes16(vzip2q_s8(self.0, other.0))])
    }

    #[inline(always)]
    fn transpose(mut rows: [Self; 8]) -> [Self; 8] {
        // Exchanges bytes of neighbors, then pairs of bytes between rows with a distance of two, and
        // then groups of 4.
        exchange(&mut rows, ([0, 2, 4, 6], 1), |a, b| run!([vtrn1q_s8(a, b), vtrn2q_s8(a, b)]));
        exchange(&mut rows, ([0, 1, 4, 5], 2), |a, b| {
            run! {
                let (a, b) = (vreinterpretq_s16_s8(a), vreinterpretq_s16_s8(b));
                [vtrn1q_s16(a, b), vtrn2q_s16(a, b)].map(|row| vreinterpretq_s8_s16(row))
            }
        });
        exchange(&mut rows, ([0, 1, 2, 3], 4), |a, b| {
            run! {
                let (a, b) = (vreinterpretq_s32_s8(a), vreinterpretq_s32_s8(b));
                [vtrn1q_s32(a, b), vtrn2q_s32(a, b)].map(|row| vreinterpretq_s8_s32(row))
            }
        });
        rows
    }

    #[inline(always)]
    fn widen(self) -> [Shorts8; 2] {
        run! {
            let bytes = self.unsigned();
            let (first, last) = (vmovl_u8(vget_low_u8(bytes)), vmovl_high_u8(bytes));
            [Shorts8(vreinterpretq_s16_u16(first)), Shorts8(vreinterpretq_s16_u16(last))]
        }
    }

    #[inline(always)]
    fn narrow([first, last]: [Shorts8; 2]) -> Self {
        run!(Bytes16(vmovn_high_s16(vmovn_s16(first.0), last.0)))
    }

    #[inline(always)]
    fn narrow_and_clamp([first, last]: [Shorts8; 2]) -> Self {
        run! {
            let bytes = vqmovun_high_s16(vqmovun_s16(first.0), last.0);
            Bytes16(vreinterpretq_s8_u8(bytes))
        }
    }

    #[inline(always)]
    fn mix(self, other: Self, factors: [u8; 2]) -> [Shorts8; 2] {
        run! {
            let [a, b] = factors.map(|factor| vdupq_n_s8(factor as i8));
            let first = vmull_s8(vget_low_s8(self.0), vget_low_s8(a));
            let second = vmull_high_s8(self.0, a);
            [
                Shorts8(vmlal_s8(first, vget_low_s8(other.0), vget_low_s8(b))),
                Shorts8(vmlal_high_s8(second, other.0, b)),
            ]
        }
    }

    #[inline(always)]
    fn look_up(self, places: Self) -> Self {
        run!(Bytes16(vqtbl1q_s8(self.0, places.unsigned())))
    }

    #[inline(always)]
    fn multiply_pairs(self, factors: Self) -> Shorts8 {
        let [first, last] = self.widen();
        run! {
            let first = vmulq_s16(first.0, vmovl_s8(vget_low_s8(factors.0)));
            let last = vmulq_s16(last.0, vmovl_high_s8(factors.0));
            Shorts8(vpaddq_s16(first, last))
        }
    }
}
