//! Logarithms and powers of two. They are close enough for everything that is only an estimate, and
//! the same on all systems. The compiler can turn loops with them into vector instructions.

/// The base 2 logarithm of a positive number. It is off by less than 0.0001.
#[inline(always)]
pub(super) fn log2(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = (bits >> 23) as i32 - 127;
    let x = f32::from_bits(bits & 0x7f_ffff | 0x3f80_0000) - 1.0;
    let rest =
        x * (1.441_966 + x * (-0.709_663 + x * (0.417_595 + x * (-0.196_269 + x * 0.046_385))));
    exponent as f32 + rest
}

/// Two to the power of a number from -100 to 100. The result is off by less than one part in
/// 100,000.
#[inline(always)]
pub(super) fn exp2(value: f32) -> f32 {
    /// After adding this to a number, its last bits are the closest whole number.
    const WHOLE: f32 = 12_582_912.0;
    let shifted = value + WHOLE;
    let x = value - (shifted - WHOLE);
    let rest = 0.999_999 + x * (0.693_122 + x * (0.240_247 + x * (0.055_918 + x * 0.009_570)));
    rest * f32::from_bits((shifted.to_bits() << 23).wrapping_add(1.0f32.to_bits()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_to_exact_values() {
        for i in -40_000..=40_000 {
            let power = i as f32 / 400.0;
            let exact = f64::from(power).exp2();
            assert!((f64::from(exp2(power)) / exact - 1.0).abs() < 1e-5, "{power}");
            assert!((log2(exact as f32) - power).abs() < 1e-4, "{power}");
        }
        assert_eq!((log2(1.0), log2(0.25)), (0.0, -2.0));
    }
}
