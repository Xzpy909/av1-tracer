//! Finished pixels, and turning, flipping and cropping them.

use super::boxes::{Crop, Transform};
use crate::error::{DecodeError, Result};
use std::ops::Range;

/// The type of a sample: `u8` or `u16`.
pub(super) trait Sample: Copy + Default + Send + Sync + Into<u16> {
    fn from_u16(value: u16) -> Self;
}

impl Sample for u8 {
    #[inline(always)]
    fn from_u16(value: u16) -> u8 {
        value as u8
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn from_u16(value: u16) -> u16 {
        value
    }
}

/// An image whose pixels are stored row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Raster<T> {
    pub width: usize,
    pub height: usize,
    /// 1, 3 or 4 samples per pixel.
    pub channels: usize,
    pub samples: Vec<T>,
}

impl Crop {
    /// The columns and rows to keep.
    pub fn area(&self, width: usize, height: usize) -> Result<(Range<usize>, Range<usize>)> {
        let find = |size: usize, kept: (u32, u32), offset: (i32, u32)| {
            let (kept, kept_divisor) = (i128::from(kept.0), i128::from(kept.1));
            let (offset, offset_divisor) = (i128::from(offset.0), i128::from(offset.1));
            let divisor = 2 * kept_divisor * offset_divisor;
            if divisor == 0 {
                return None;
            }
            // This is offset + (size - kept) / 2, rounded down.
            let start =
                2 * kept_divisor * offset + offset_divisor * (size as i128 * kept_divisor - kept);
            let start = start.div_euclid(divisor);
            let end = (start + kept / kept_divisor).min(size as i128);
            let start = start.max(0);
            (start < end).then_some(start as usize..end as usize)
        };
        find(width, self.width, self.right)
            .zip(find(height, self.height, self.down))
            .ok_or(DecodeError::Invalid("the cropped image is empty"))
    }
}

impl Transform {
    /// The width and height of an image after this.
    pub fn new_size(&self, width: usize, height: usize) -> Result<(usize, usize)> {
        Ok(match self {
            Transform::Crop(crop) => {
                let (columns, rows) = crop.area(width, height)?;
                (columns.len(), rows.len())
            }
            Transform::Rotate(turns) if turns % 2 == 1 => (height, width),
            _ => (width, height),
        })
    }
}

impl<T: Sample> Raster<T> {
    pub fn apply(self, transform: &Transform) -> Result<Self> {
        let (width, height) = (self.width, self.height);
        let (new_width, new_height) = transform.new_size(width, height)?;
        let (right, bottom) = (width - 1, height - 1);
        Ok(match transform {
            Transform::Crop(crop) => {
                let (columns, rows) = crop.area(width, height)?;
                self.crop(columns, rows)
            }
            Transform::Rotate(0) => self,
            Transform::Rotate(1) => self.take(new_width, new_height, |x, y| (right - y, x)),
            Transform::Rotate(2) => {
                self.take(new_width, new_height, |x, y| (right - x, bottom - y))
            }
            Transform::Rotate(_) => self.take(new_width, new_height, |x, y| (y, bottom - x)),
            Transform::FlipVertically => self.take(new_width, new_height, |x, y| (x, bottom - y)),
            Transform::FlipHorizontally => self.take(new_width, new_height, |x, y| (right - x, y)),
        })
    }

    fn crop(mut self, columns: Range<usize>, rows: Range<usize>) -> Self {
        let (width, height) = (columns.len(), rows.len());
        let mut to = 0;
        for row in rows {
            let start = (row * self.width + columns.start) * self.channels;
            let length = width * self.channels;
            self.samples.copy_within(start..start + length, to);
            to += length;
        }
        self.samples.truncate(to);
        self.samples.shrink_to_fit();
        Raster { width, height, ..self }
    }

    /// Makes an image that has the pixel `from(x, y)` of this one at (x, y).
    fn take(
        self,
        width: usize,
        height: usize,
        from: impl Fn(usize, usize) -> (usize, usize),
    ) -> Self {
        match self.channels {
            1 => self.take_pixels::<1>(width, height, from),
            3 => self.take_pixels::<3>(width, height, from),
            _ => self.take_pixels::<4>(width, height, from),
        }
    }

    fn take_pixels<const N: usize>(
        self,
        width: usize,
        height: usize,
        from: impl Fn(usize, usize) -> (usize, usize),
    ) -> Self {
        /// Neighbors in a column are far apart in memory. Small squares keep them in the cache.
        const SQUARE: usize = 32;
        let mut samples = vec![T::default(); width * height * N];
        for (i, rows) in samples.chunks_mut(SQUARE * width * N).enumerate() {
            for left in (0..width).step_by(SQUARE) {
                let right = (left + SQUARE).min(width);
                for (y, row) in rows.chunks_exact_mut(width * N).enumerate() {
                    let pixels = row[left * N..right * N].chunks_exact_mut(N);
                    for (x, pixel) in (left..right).zip(pixels) {
                        let (from_x, from_y) = from(x, i * SQUARE + y);
                        let start = (from_y * self.width + from_x) * N;
                        pixel.copy_from_slice(&self.samples[start..start + N]);
                    }
                }
            }
        }
        Raster { width, height, channels: N, samples }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two rows of letters, where each pixel is a letter three times.
    fn letters() -> Raster<u8> {
        let samples = b"abcdef".iter().flat_map(|&letter| [letter; 3]).collect();
        Raster { width: 3, height: 2, channels: 3, samples }
    }

    fn rows(transform: Transform) -> Vec<String> {
        let raster = letters().apply(&transform).unwrap();
        let rows = raster.samples.chunks(raster.width * 3);
        rows.map(|row| row.iter().step_by(3).map(|&letter| char::from(letter)).collect()).collect()
    }

    fn crop(width: (u32, u32), height: (u32, u32), right: (i32, u32), down: (i32, u32)) -> Crop {
        Crop { width, height, right, down }
    }

    #[test]
    fn transforms() {
        assert_eq!(rows(Transform::Rotate(0)), ["abc", "def"]);
        assert_eq!(rows(Transform::Rotate(1)), ["cf", "be", "ad"]);
        assert_eq!(rows(Transform::Rotate(2)), ["fed", "cba"]);
        assert_eq!(rows(Transform::Rotate(3)), ["da", "eb", "fc"]);
        assert_eq!(rows(Transform::FlipHorizontally), ["cba", "fed"]);
        assert_eq!(rows(Transform::FlipVertically), ["def", "abc"]);
        let right_part = crop((2, 1), (1, 1), (1, 2), (-1, 2));
        assert_eq!(rows(Transform::Crop(right_part)), ["bc"]);
    }

    #[test]
    fn cropped_areas() {
        let area = |crop: Crop| crop.area(100, 80);
        let center = crop((50, 1), (40, 1), (0, 1), (0, 1));
        assert_eq!(area(center), Ok((25..75, 20..60)));
        let corner = crop((50, 1), (40, 1), (25, 1), (-20, 1));
        assert_eq!(area(corner), Ok((50..100, 0..40)));
        let too_large = crop((200, 1), (200, 1), (0, 1), (0, 1));
        assert_eq!(area(too_large), Ok((0..100, 0..80)));
        assert!(area(crop((0, 1), (40, 1), (0, 1), (0, 1))).is_err());
        assert!(area(crop((50, 1), (40, 1), (1000, 1), (0, 1))).is_err());
        assert!(area(crop((50, 0), (40, 1), (0, 1), (0, 1))).is_err());
        let largest = crop((u32::MAX, 1), (u32::MAX, u32::MAX), (i32::MIN, u32::MAX), (0, 1));
        assert!(area(largest).is_ok());
    }
}
