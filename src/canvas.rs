//! The memory of a picture in the works. Several threads fill parts of it, and others already read
//! those that are finished.
#![allow(unsafe_code)]

use crate::grid::{Grid, GridMut};
use crate::sample::Sample;
use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering};

/// Samples that change while other threads can see the memory around them.
pub(crate) type SharedSamples<T> = Vec<UnsafeCell<T>>;

/// Memory for samples.
pub(crate) fn new_samples<T: Sample>(count: usize) -> SharedSamples<T> {
    let mut samples = std::mem::ManuallyDrop::new(vec![T::default(); count]);
    let (length, capacity) = (samples.len(), samples.capacity());
    // SAFETY: The parts are those of an array that nobody uses any longer, and the types have the
    // same layout. Making them one by one is slower, because the memory would have to be cleared.
    unsafe { Vec::from_raw_parts(samples.as_mut_ptr().cast(), length, capacity) }
}

/// All planes of a picture, divided into bands. Each band is filled once, by a single thread, and
/// can be read after that.
pub(crate) struct Canvas<T> {
    planes: Vec<SharedPlane<T>>,
    /// What happened to each band so far. This only goes up.
    states: Vec<AtomicU8>,
}

const EMPTY: u8 = 0;
/// There is a [`Band`], or there was one that was not finished.
const TAKEN: u8 = 1;
const FINISHED: u8 = 2;

/// A plane, whose rows are one after the other and without gaps.
struct SharedPlane<T> {
    samples: SharedSamples<T>,
    width: usize,
    /// The first row of each band, and the end of the last one.
    starts: Vec<usize>,
}

// SAFETY: Threads only get at the samples with `Canvas::fill` and `Canvas::rows`. The state of a
// band makes sure that there is just one mutable reference to its samples, and that there are only
// others after this one is gone.
unsafe impl<T: Sample> Sync for Canvas<T> {}

impl<T: Sample> Canvas<T> {
    /// `planes` are the memory, the width, and the rows of each band. They start where those of the
    /// band before end.
    pub fn new(planes: Vec<(SharedSamples<T>, usize, Vec<Range<usize>>)>) -> Self {
        let count = planes.first().map_or(0, |(_, _, bands)| bands.len());
        let planes = planes.into_iter().map(|(samples, width, bands)| {
            let mut starts = vec![0];
            for rows in &bands {
                assert!(starts.last() == Some(&rows.start) && rows.start <= rows.end);
                starts.push(rows.end);
            }
            assert!(bands.len() == count && bands[count - 1].end * width == samples.len());
            SharedPlane { samples, width, starts }
        });
        let states = (0..count).map(|_| AtomicU8::new(EMPTY)).collect();
        Canvas { planes: planes.collect(), states }
    }

    /// Gives a band to fill. It can still have old samples.
    ///
    /// # Panics
    ///
    /// If someone else has had it before.
    pub fn fill(&self, band: usize) -> Band<'_, T> {
        let state = self.states[band].swap(TAKEN, Ordering::Relaxed);
        assert!(state == EMPTY, "each band is filled once");
        Band { canvas: self, band }
    }

    #[inline]
    pub fn is_finished(&self, band: usize) -> bool {
        self.states[band].load(Ordering::Acquire) == FINISHED
    }

    /// The samples of a plane in some bands next to each other, which have to be finished.
    #[inline]
    pub fn rows(&self, plane: usize, first: usize, last: usize) -> Grid<T, &[T]> {
        assert!((first..=last).all(|band| self.is_finished(band)) && first <= last);
        let SharedPlane { samples, width, starts } = &self.planes[plane];
        let rows = starts[first]..starts[last + 1];
        let samples = &samples[rows.start * width..rows.end * width];
        // SAFETY: The types have the same layout. All bands in here are finished, so the only
        // reference that could change them is gone, and there will be no other.
        let samples = unsafe {
            std::slice::from_raw_parts(UnsafeCell::raw_get(samples.as_ptr()), samples.len())
        };
        Grid::from_data(rows, 0..*width, samples)
    }

    /// Gives back the memory of all planes.
    pub fn into_samples(self) -> impl Iterator<Item = SharedSamples<T>> {
        self.planes.into_iter().map(|plane| plane.samples)
    }
}

/// A band that is being filled.
pub(crate) struct Band<'a, T> {
    canvas: &'a Canvas<T>,
    band: usize,
}

impl<T: Sample> Band<'_, T> {
    /// The samples of all planes.
    pub fn planes(&mut self) -> Vec<GridMut<'_, T>> {
        let planes = self.canvas.planes.iter().map(|SharedPlane { samples, width, starts }| {
            let rows = starts[self.band]..starts[self.band + 1];
            let samples = &samples[rows.start * width..rows.end * width];
            // SAFETY: The types have the same layout. There is only one `Band` for these samples,
            // which stays borrowed. They are in no other plane or band, and nobody reads them
            // before the band is finished.
            let samples = unsafe {
                let start = UnsafeCell::raw_get(samples.as_ptr());
                std::slice::from_raw_parts_mut(start, samples.len())
            };
            Grid::from_data(rows, 0..*width, samples)
        });
        planes.collect()
    }

    /// Lets everyone read the band.
    pub fn finish(self) {
        self.canvas.states[self.band].store(FINISHED, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas() -> Canvas<u16> {
        let plane = |width, bands: [Range<usize>; 3]| {
            (new_samples(width * bands[2].end), width, bands.to_vec())
        };
        Canvas::new(vec![plane(5, [0..3, 3..7, 7..8]), plane(2, [0..1, 1..3, 3..4])])
    }

    #[test]
    fn threads_fill_and_read_bands() {
        let canvas = &canvas();
        std::thread::scope(|scope| {
            for i in 0..3 {
                scope.spawn(move || {
                    let mut band = canvas.fill(i);
                    for (plane, mut samples) in band.planes().into_iter().enumerate() {
                        samples.data_mut().fill((10 * i + plane) as u16);
                    }
                    band.finish();
                });
                scope.spawn(move || {
                    while !canvas.is_finished(i) {
                        std::thread::yield_now();
                    }
                    let rows = canvas.rows(1, i, i);
                    assert!(rows.data().iter().all(|&sample| usize::from(sample) == 10 * i + 1));
                });
            }
        });
        let rows = canvas.rows(0, 1, 2);
        assert_eq!((rows.rows(), rows.columns()), (3..8, 0..5));
        assert_eq!([rows[(3, 0)], rows[(6, 4)], rows[(7, 0)]], [10, 10, 20]);
    }

    #[test]
    #[should_panic]
    fn nobody_reads_too_early() {
        let canvas = canvas();
        canvas.fill(0).finish();
        let _band = canvas.fill(1);
        canvas.rows(0, 0, 1);
    }

    #[test]
    #[should_panic]
    fn bands_are_filled_once() {
        let canvas = canvas();
        canvas.fill(0).finish();
        canvas.fill(0);
    }
}
