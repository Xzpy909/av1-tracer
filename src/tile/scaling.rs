//! Turning the levels of a transform into coefficients.

use super::coefficients::STRIDE;
use super::plan::Coefficient;
use crate::block::TxSize;
use crate::tables::qmatrix;

/// What the levels of a transform are multiplied with, and how coefficients are limited.
pub(super) struct Scaling<'a> {
    /// The steps of the first coefficient and of all others, before they get their own factor
    pub steps: [u32; 2],
    /// A factor for each position of a level, in units of 1/32
    pub factors: &'a [u8; 2048],
    /// Large transforms have smaller steps.
    step_shift: u32,
    height_log2: u32,
    /// Coefficients are below this, and not below its negative.
    limit: i32,
}

impl<'a> Scaling<'a> {
    /// The first bit of the level in a number from [`pack`](Self::pack).
    const LEVEL: u32 = 12;

    pub fn new(size: TxSize, bit_depth: u8, steps: [u32; 2], factors: &'a [u8; 2048]) -> Self {
        let step_shift = match size.width_log2() + size.height_log2() {
            0..=8 => 0,
            9 | 10 => 1,
            _ => 2,
        };
        let height_log2 = size.height_log2().min(5) as u32;
        Scaling { steps, factors, step_shift, height_log2, limit: 1 << (7 + bit_depth) }
    }

    /// Puts a level in a single number with its sign and its position, which is the one in
    /// [`Levels`](super::coefficients::Levels).
    #[inline(always)]
    pub fn pack(level: u32, is_negative: bool, place: usize) -> u32 {
        level << Self::LEVEL | u32::from(is_negative) << 11 | place as u32
    }

    /// The level in such a number, without its sign.
    #[inline(always)]
    pub fn level(packed: u32) -> u32 {
        packed >> Self::LEVEL
    }

    /// Makes a coefficient from such a number.
    #[inline(always)]
    pub fn coefficient(&self, packed: u32, step: u32, factor: u8) -> Coefficient {
        let step = (step * u32::from(factor) + 16) >> 5;
        let product = Self::level(packed).wrapping_mul(step) & 0xFFFFFF;
        let size = (product >> self.step_shift) as i32;
        // All bits are set for a negative one.
        let sign = (packed << (31 - 11)) as i32 >> 31;
        let value = ((size ^ sign) - sign).clamp(-self.limit, self.limit - 1);
        let (x, y) = (packed % 2048 / STRIDE as u32, packed % STRIDE as u32);
        Coefficient::new(((x << self.height_log2) + y) as usize, value)
    }
}

/// The factors from [`QuantizerMatrix`] by the positions of levels, for each plane and all sizes of
/// transforms that were used so far.
#[derive(Default)]
pub(super) struct Factors([[Option<Box<[u8; 2048]>>; 16]; 3]);

impl Factors {
    /// The same for all coefficients, where there is no matrix.
    pub const NONE: &[u8; 2048] = &[32; 2048];

    /// The factors for transforms of a size. The level is always the same for a plane.
    pub fn get(&mut self, plane: usize, level: u8, size: TxSize) -> &[u8; 2048] {
        let (width_log2, height_log2) = (size.width_log2().min(5), size.height_log2().min(5));
        self.0[plane][(width_log2 - 2) * 4 + height_log2 - 2].get_or_insert_with(|| {
            let matrix = QuantizerMatrix::new(level, plane.min(1), width_log2, height_log2);
            let mut factors = Box::new([0; 2048]);
            for (x, column) in factors.chunks_exact_mut(STRIDE).take(1 << width_log2).enumerate() {
                for (y, factor) in column.iter_mut().take(1 << height_log2).enumerate() {
                    *factor = matrix.get(x, y) as u8;
                }
            }
            factors
        })
    }
}

/// Factors for the steps of each coefficient, in units of 1/32.
pub(crate) struct QuantizerMatrix {
    level: usize,
    plane: usize,
    /// A position in the block is shifted by the first number, and the second is added. The
    /// result is the position in the stored matrix.
    x: (usize, usize),
    y: (usize, usize),
    shape: std::cmp::Ordering,
}

impl QuantizerMatrix {
    /// The matrix for a block whose sides are at most 32. It has every second, fourth or eighth
    /// value of the stored matrix with the same shape.
    pub fn new(level: u8, plane: usize, width_log2: usize, height_log2: usize) -> Self {
        let shape = width_log2.cmp(&height_log2);
        let (full_width, full_height) = match shape {
            std::cmp::Ordering::Less => (4, 5),
            std::cmp::Ordering::Equal => (5, 5),
            std::cmp::Ordering::Greater => (5, 4),
        };
        let position = |shift: usize| (shift, ((1 << shift) >> 1usize).max(1) - 1);
        QuantizerMatrix {
            level: usize::from(level),
            plane,
            x: position(full_width - width_log2),
            y: position(full_height - height_log2),
            shape,
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u32 {
        let x = (x << self.x.0) + self.x.1;
        let y = (y << self.y.0) + self.y.1;
        let factor = match self.shape {
            std::cmp::Ordering::Less => qmatrix::WIDE[self.level][self.plane][x * 32 + y],
            std::cmp::Ordering::Equal => {
                let (small, large) = (x.min(y), x.max(y));
                qmatrix::SQUARE[self.level][self.plane][large * (large + 1) / 2 + small]
            }
            std::cmp::Ordering::Greater => qmatrix::WIDE[self.level][self.plane][y * 32 + x],
        };
        u32::from(factor)
    }
}
