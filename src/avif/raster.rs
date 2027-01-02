//! Finished pixels, and turning, flipping and cropping them.

use super::boxes::{Crop, Transform};
use crate::error::{DecodeError, Result};
use crate::sample::Sample;
use crate::threads::in_parallel;
use std::ops::Range;

/// It takes some time to start a thread, so each one should have at least so much to do.
const PIXELS_PER_THREAD: usize = 500_000;

/// An image whose pixels are stored row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Raster<T> {
    pub width: usize,
    pub height: usize,
    /// 1 to 4 samples per pixel.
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

/// Which pixels of an image are shown, and in which order. Places have a column and a row.
#[derive(Clone, Copy, Debug)]
pub(super) struct View {
    pub width: usize,
    pub height: usize,
    /// The pixel in the upper left corner.
    first: [usize; 2],
    /// The way to the next pixel on the right, and to the one below.
    right: [isize; 2],
    down: [isize; 2],
}

impl View {
    /// What is left of an image after some changes, in the order of the list.
    pub fn new<'a>(
        (width, height): (usize, usize),
        transforms: impl IntoIterator<Item = &'a Transform>,
    ) -> Result<Self> {
        let mut view = View { width, height, first: [0, 0], right: [1, 0], down: [0, 1] };
        for transform in transforms {
            view.change(transform)?;
        }
        Ok(view)
    }

    /// The pixel at a place.
    fn pixel(&self, x: usize, y: usize) -> [usize; 2] {
        std::array::from_fn(|i| {
            let way = x as isize * self.right[i] + y as isize * self.down[i];
            self.first[i].wrapping_add_signed(way)
        })
    }

    fn change(&mut self, transform: &Transform) -> Result<()> {
        let (last_x, last_y) = (self.width - 1, self.height - 1);
        match transform {
            Transform::Crop(crop) => {
                let (columns, rows) = crop.area(self.width, self.height)?;
                self.first = self.pixel(columns.start, rows.start);
                (self.width, self.height) = (columns.len(), rows.len());
            }
            Transform::Rotate(turns) => {
                for _ in 0..*turns {
                    // The last column becomes the first row.
                    self.first = self.pixel(self.width - 1, 0);
                    (self.right, self.down) = (self.down, self.right.map(|way| -way));
                    (self.width, self.height) = (self.height, self.width);
                }
            }
            Transform::FlipVertically => {
                self.first = self.pixel(0, last_y);
                self.down = self.down.map(|way| -way);
            }
            Transform::FlipHorizontally => {
                self.first = self.pixel(last_x, 0);
                self.right = self.right.map(|way| -way);
            }
        }
        Ok(())
    }

    /// Whether the pixels have the same order as in the image.
    fn is_upright(&self) -> bool {
        (self.right, self.down) == ([1, 0], [0, 1])
    }

    /// Whether the view shows the whole image as it is.
    pub fn is_same(&self, width: usize, height: usize) -> bool {
        self.is_upright() && (self.width, self.height) == (width, height)
    }

    /// Whether the rows of the image become columns.
    pub fn is_turned(&self) -> bool {
        self.right[0] == 0
    }

    /// Whether the last rows of the image come first.
    pub fn is_reversed(&self) -> bool {
        self.right[1] + self.down[1] < 0
    }

    /// Where some rows of the image are shown: in which columns if they are turned, or in which rows.
    pub fn place(&self, rows: Range<usize>) -> Range<usize> {
        let count = if self.is_turned() { self.width } else { self.height };
        let first = self.first[1];
        let (start, end) = match self.is_reversed() {
            true => ((first + 1).saturating_sub(rows.end), (first + 1).saturating_sub(rows.start)),
            false => (rows.start.saturating_sub(first), rows.end.saturating_sub(first)),
        };
        start.min(count)..end.min(count)
    }

    /// Shows pixels from a place to the right, as many as there are in `output`. They have `N` samples
    /// each. `rows` are some rows of the image with their width, and with the number of the first one.
    #[inline]
    pub fn copy<T: Copy, const N: usize>(
        &self,
        (x, y): (usize, usize),
        (rows, width, first): (&[T], usize, usize),
        output: &mut [T],
    ) {
        if output.is_empty() {
            return;
        }
        let pixels = rows.as_chunks::<N>().0;
        let [column, row] = self.pixel(x, y);
        let mut index = (row - first) * width + column;
        let way = self.right[0] + self.right[1] * width as isize;
        for output in output.as_chunks_mut::<N>().0 {
            *output = pixels[index];
            index = index.wrapping_add_signed(way);
        }
    }
}

impl<T: Sample> Raster<T> {
    /// Turns, flips and crops the image, in the order of the list.
    pub fn apply(mut self, transforms: &[&Transform], threads: usize) -> Result<Self> {
        let view = View::new((self.width, self.height), transforms.iter().copied())?;
        if view.is_upright() {
            self.crop(&view);
            return Ok(self);
        }
        let threads = threads.min(1 + view.width * view.height / PIXELS_PER_THREAD);
        let samples = match self.channels {
            1 => self.take::<1>(&view, threads),
            2 => self.take::<2>(&view, threads),
            3 => self.take::<3>(&view, threads),
            _ => self.take::<4>(&view, threads),
        };
        Ok(Raster { width: view.width, height: view.height, samples, ..self })
    }

    /// Keeps only what is in a view that has the same order.
    fn crop(&mut self, view: &View) {
        if view.is_same(self.width, self.height) {
            return;
        }
        let length = view.width * self.channels;
        for y in 0..view.height {
            let [column, row] = view.pixel(0, y);
            let start = (row * self.width + column) * self.channels;
            self.samples.copy_within(start..start + length, y * length);
        }
        self.samples.truncate(view.height * length);
        self.samples.shrink_to_fit();
        (self.width, self.height) = (view.width, view.height);
    }

    /// The samples of a view, for pixels with `N` of them.
    fn take<const N: usize>(&self, view: &View, threads: usize) -> Vec<T> {
        /// Neighbors in a column are far apart in memory. Small squares keep them in the cache.
        const SQUARE: usize = 64;
        let pixels = (&self.samples[..], self.width, 0);
        let mut samples = vec![T::default(); view.width * view.height * N];
        let parts = samples.chunks_mut(SQUARE * view.width * N).enumerate().collect();
        in_parallel(threads, parts, |(i, rows): (usize, &mut [T])| {
            for left in (0..view.width).step_by(SQUARE) {
                let columns = left * N..(left + SQUARE).min(view.width) * N;
                for (y, row) in rows.chunks_exact_mut(view.width * N).enumerate() {
                    let place = (left, i * SQUARE + y);
                    view.copy::<T, N>(place, pixels, &mut row[columns.clone()]);
                }
            }
        });
        samples
    }
}

#[cfg(test)]
pub(in crate::avif) mod tests {
    use super::*;
    use crate::encode::tests::Random;

    /// Two rows of letters, where each pixel is a letter three times.
    fn letters() -> Raster<u8> {
        let samples = b"abcdef".iter().flat_map(|&letter| [letter; 3]).collect();
        Raster { width: 3, height: 2, channels: 3, samples }
    }

    fn rows(transform: Transform) -> Vec<String> {
        let raster = letters().apply(&[&transform], 1).unwrap();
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

    /// Some changes that are possible for an image of this size.
    pub fn random_transforms(
        mut size: (usize, usize),
        count: usize,
        random: &mut Random,
    ) -> Vec<Transform> {
        let mut transforms = Vec::new();
        while transforms.len() < count {
            let transform = match random.below(4) {
                0 => {
                    let [right, down] = [(); 2].map(|_| (random.below(40) as i32 - 20, 3));
                    let mut length = || (1 + random.below(300) as u32, 1);
                    Transform::Crop(crop(length(), length(), right, down))
                }
                1 => Transform::FlipHorizontally,
                2 => Transform::FlipVertically,
                _ => Transform::Rotate(random.below(4) as u8),
            };
            if let Ok(new_size) = transform.new_size(size.0, size.1) {
                size = new_size;
                transforms.push(transform);
            }
        }
        transforms
    }

    /// Several changes at once are the same as one after the other, also on several threads.
    #[test]
    fn transforms_can_be_joined() {
        let mut random = Random::new(1);
        for i in 0..60 {
            let most = if i % 20 == 0 { 1200 } else { 150 };
            let (width, height) = (most / 2 + random.below(most), most / 2 + random.below(most));
            let channels = 1 + i % 4;
            let samples = (0..width * height * channels).map(|_| random.below(256) as u8).collect();
            let raster = Raster { width, height, channels, samples };
            let transforms = random_transforms((width, height), 1 + i % 5, &mut random);
            let mut expected = raster.clone();
            for transform in &transforms {
                expected = expected.apply(&[transform], 1).unwrap();
            }
            let transforms: Vec<_> = transforms.iter().collect();
            assert!(raster.apply(&transforms, 3).unwrap() == expected, "{transforms:?}");
        }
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
