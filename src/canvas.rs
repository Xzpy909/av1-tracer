//! The memory of a picture in the works. Several threads fill parts of it, and others already read
//! those that are finished.
#![allow(unsafe_code)]

use crate::grid::{Grid, GridMut};
use crate::sample::Sample;
use crate::simd::load_address_early;
use std::cell::UnsafeCell;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering};

/// Memory for samples that change while other threads can see the memory around them.
pub(crate) struct SharedSamples<T> {
    samples: Vec<UnsafeCell<MaybeUninit<T>>>,
    /// Whether some parts may never have had any samples. This memory is cleared when someone wants
    /// to fill it, because it is still in the cache then. All of it at once would take longer.
    is_new: bool,
}

impl<T: Sample> SharedSamples<T> {
    pub fn new(count: usize) -> Self {
        let mut samples = Vec::with_capacity(count);
        // SAFETY: There is enough room, and these values do not have to be anything.
        unsafe { samples.set_len(count) };
        SharedSamples { samples, is_new: true }
    }

    /// Uses the memory of samples that nobody needs any longer.
    pub fn from_vec(samples: Vec<T>) -> Self {
        let mut samples = ManuallyDrop::new(samples);
        // SAFETY: The types have the same layout, and this function owns the memory.
        let samples = unsafe {
            Vec::from_raw_parts(samples.as_mut_ptr().cast(), samples.len(), samples.capacity())
        };
        SharedSamples { samples, is_new: false }
    }

    /// Whether there is enough room for so many samples, but not far too much.
    pub fn fits(&self, count: usize) -> bool {
        (count..=count.saturating_mul(2)).contains(&self.samples.capacity())
    }

    /// Changes the number of samples. This is new memory if the old one does not fit.
    pub fn resized(mut self, count: usize) -> Self {
        if self.len() == count {
            return self;
        }
        if !self.fits(count) {
            drop(self);
            return Self::new(count);
        }
        // SAFETY: There is enough room, and these values do not have to be anything.
        unsafe { self.samples.set_len(count) };
        SharedSamples { is_new: true, ..self }
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Gives the samples to a single owner.
    ///
    /// # Safety
    ///
    /// All of them have to be there.
    unsafe fn into_vec(self) -> Vec<T> {
        let mut samples = ManuallyDrop::new(self.samples);
        // SAFETY: The types have the same layout, and the caller makes sure that there are samples.
        // Nobody else has a reference to them, because this function owns them.
        unsafe {
            Vec::from_raw_parts(samples.as_mut_ptr().cast(), samples.len(), samples.capacity())
        }
    }
}

/// Clears new memory, so that there are samples.
fn clear<T: Sample>(samples: &mut [MaybeUninit<T>]) -> &mut [T] {
    samples.fill(MaybeUninit::new(T::default()));
    // SAFETY: The types have the same layout, and all values are there now.
    unsafe { &mut *(samples as *mut [MaybeUninit<T>] as *mut [T]) }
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
        for SharedPlane { samples, width, starts } in &self.planes {
            if samples.is_new {
                let samples = &samples.samples[starts[band] * width..starts[band + 1] * width];
                // SAFETY: The types have the same layout. Nobody else can have references to the
                // samples of this band, because its state has just changed.
                clear(unsafe {
                    let start = UnsafeCell::raw_get(samples.as_ptr());
                    std::slice::from_raw_parts_mut(start, samples.len())
                });
            }
        }
        Band { canvas: self, band }
    }

    /// A single plane whose bands have these rows. `memory` gives room for so many samples.
    pub fn with_one_plane(
        width: usize,
        bands: Vec<Range<usize>>,
        memory: impl FnOnce(usize) -> SharedSamples<T>,
    ) -> Self {
        let height = bands.last().map_or(0, |rows| rows.end);
        Canvas::new(vec![(memory(width * height), width, bands)])
    }

    /// Fills and finishes a band of the first plane. What `fill` leaves out is cleared.
    ///
    /// # Panics
    ///
    /// If this is not the first time for this band.
    pub fn make(&self, band: usize, fill: impl FnOnce(&mut NewSamples<T>)) {
        let state = self.states[band].swap(TAKEN, Ordering::Relaxed);
        assert!(state == EMPTY, "each band is filled once");
        let SharedPlane { samples, width, starts } = &self.planes[0];
        let samples = &samples.samples[starts[band] * width..starts[band + 1] * width];
        // SAFETY: Nobody else can have references to the samples of this band, because its state has
        // just changed.
        let samples = unsafe {
            let start = UnsafeCell::raw_get(samples.as_ptr());
            std::slice::from_raw_parts_mut(start, samples.len())
        };
        let mut samples = NewSamples(samples);
        fill(&mut samples);
        clear(samples.0);
        self.states[band].store(FINISHED, Ordering::Release);
    }

    /// The samples of the first plane.
    ///
    /// # Panics
    ///
    /// If some bands are not finished.
    pub fn into_first_plane(self) -> Vec<T> {
        assert!(self.is_complete());
        let first = self.planes.into_iter().next().expect("there is a plane");
        // SAFETY: All bands are finished, so they have samples.
        unsafe { first.samples.into_vec() }
    }

    /// Whether all bands are finished.
    pub fn is_complete(&self) -> bool {
        (0..self.states.len()).all(|band| self.is_finished(band))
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
        let samples = &samples.samples[rows.start * width..rows.end * width];
        // SAFETY: The types have the same layout. All bands in here are finished, so they have
        // samples, the only reference that could change them is gone, and there will be no other.
        let samples = unsafe {
            let start = UnsafeCell::raw_get(samples.as_ptr());
            std::slice::from_raw_parts(start.cast(), samples.len())
        };
        Grid::from_data(rows, 0..*width, samples)
    }

    /// Gives back the memory of all planes.
    pub fn into_samples(self) -> impl Iterator<Item = SharedSamples<T>> {
        let is_full = self.states.iter().all(|state| state.load(Ordering::Relaxed) != EMPTY);
        self.planes.into_iter().map(move |SharedPlane { mut samples, .. }| {
            samples.is_new &= !is_full;
            samples
        })
    }
}

/// New memory. It is cleared only when it is needed, for the same reason as in [`SharedSamples`].
pub(crate) struct NewSamples<'a, T>(&'a mut [MaybeUninit<T>]);

impl<'a, T: Sample> NewSamples<'a, T> {
    /// The next `count` samples, if there are as many.
    pub fn next(&mut self, count: usize) -> Option<&'a mut [T]> {
        let samples = std::mem::take(&mut self.0);
        if samples.len() < count {
            self.0 = samples;
            return None;
        }
        let (next, rest) = samples.split_at_mut(count);
        self.0 = rest;
        Some(clear(next))
    }

    /// Rows with so many samples each, as long as there are enough.
    pub fn rows<'s>(
        &'s mut self,
        length: usize,
    ) -> impl Iterator<Item = &'a mut [T]> + use<'s, 'a, T> {
        std::iter::from_fn(move || self.next(length))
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
            let samples = &samples.samples[rows.start * width..rows.end * width];
            // SAFETY: The types have the same layout, and the memory was cleared if it was new.
            // There is only one `Band` for these samples, which stays borrowed. They are in no
            // other plane or band, and nobody reads them before the band is finished.
            let samples = unsafe {
                let start = UnsafeCell::raw_get(samples.as_ptr());
                std::slice::from_raw_parts_mut(start.cast(), samples.len())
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

/// New memory for a picture that is divided into stripes, which go from top to bottom. Each one is filled
/// once, by a single thread.
pub(crate) struct Stripes<T> {
    samples: SharedSamples<T>,
    width: usize,
    /// The first column of each stripe, and the end of the last one.
    starts: Vec<usize>,
    /// The same as for [`Canvas`].
    states: Vec<AtomicU8>,
}

// SAFETY: Threads only get at the samples with `make`. The state of a stripe makes sure that there is
// just one mutable reference to its samples.
unsafe impl<T: Sample> Sync for Stripes<T> {}

/// How many rows ahead the memory is loaded.
const AHEAD: usize = 8;

impl<T: Sample> Stripes<T> {
    /// `stripes` are the columns of each one. They start where those of the stripe before end.
    /// `memory` gives room for so many samples.
    pub fn new(
        height: usize,
        stripes: Vec<Range<usize>>,
        memory: impl FnOnce(usize) -> SharedSamples<T>,
    ) -> Self {
        let mut starts = vec![0];
        for columns in &stripes {
            assert!(starts.last() == Some(&columns.start) && columns.start <= columns.end);
            starts.push(columns.end);
        }
        let width = starts[stripes.len()];
        assert!(width > 0);
        let states = stripes.iter().map(|_| AtomicU8::new(EMPTY)).collect();
        Stripes { samples: memory(width * height), width, starts, states }
    }

    /// Fills and finishes a stripe. `fill` gets the number of each row, and the part of it in the
    /// stripe.
    ///
    /// # Panics
    ///
    /// If this is not the first time for this stripe.
    pub fn make(&self, stripe: usize, mut fill: impl FnMut(usize, &mut [T])) {
        let state = self.states[stripe].swap(TAKEN, Ordering::Relaxed);
        assert!(state == EMPTY, "each stripe is filled once");
        let columns = self.starts[stripe]..self.starts[stripe + 1];
        let bytes = columns.len() * size_of::<T>();
        for (y, row) in self.samples.samples.chunks_exact(self.width).enumerate() {
            let samples = &row[columns.clone()];
            // The next rows are far away, so the processor does not know where they are.
            let ahead = samples.as_ptr().wrapping_add(AHEAD * self.width).cast::<u8>();
            for offset in (0..bytes).step_by(64).chain([bytes.max(1) - 1]) {
                load_address_early(ahead.wrapping_add(offset));
            }
            // SAFETY: Nobody else can have references to the samples of this stripe, because its state
            // has just changed. Each row is used once.
            let samples = unsafe {
                let start = UnsafeCell::raw_get(samples.as_ptr());
                std::slice::from_raw_parts_mut(start, samples.len())
            };
            fill(y, clear(samples));
        }
        self.states[stripe].store(FINISHED, Ordering::Release);
    }

    /// Whether all stripes are finished.
    pub fn is_complete(&self) -> bool {
        self.states.iter().all(|state| state.load(Ordering::Acquire) == FINISHED)
    }

    /// The samples, row after row.
    ///
    /// # Panics
    ///
    /// If some stripes are not finished.
    pub fn into_samples(self) -> Vec<T> {
        assert!(self.is_complete());
        // SAFETY: All stripes are finished, so they have samples. There are no others.
        unsafe { self.samples.into_vec() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas() -> Canvas<u16> {
        let plane = |width, bands: [Range<usize>; 3]| {
            (SharedSamples::new(width * bands[2].end), width, bands.to_vec())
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

    /// What nobody has filled is zero, and memory with old samples is known.
    #[test]
    fn new_memory_is_cleared() {
        let canvas = Canvas::<u8>::with_one_plane(4, vec![0..2, 2..5, 5..6], SharedSamples::new);
        canvas.make(2, |samples| {
            assert!(samples.next(5).is_none());
            samples.next(4).unwrap().fill(3);
            assert!(samples.next(1).is_none());
        });
        canvas.make(0, |samples| {
            samples.next(4).unwrap().fill(1);
        });
        assert!(!canvas.is_complete());
        canvas.make(1, |samples| {
            samples.next(4).unwrap().fill(2);
            assert_eq!(samples.next(4).unwrap(), [0; 4]);
        });
        assert!(canvas.is_complete());
        let rows = [[1; 4], [0; 4], [2; 4], [0; 4], [0; 4], [3; 4]];
        assert_eq!(canvas.into_first_plane(), rows.concat());

        for count in 1..=3 {
            let canvas = self::canvas();
            for i in 0..count {
                let mut band = canvas.fill(i);
                for mut samples in band.planes() {
                    assert!(samples.data().iter().all(|&sample| sample == 0));
                    samples.data_mut().fill(7);
                }
                band.finish();
            }
            assert!(canvas.into_samples().all(|samples| samples.is_new == (count < 3)));
        }
    }

    #[test]
    fn old_memory_is_used_if_it_fits() {
        for (count, fits) in [(100, true), (60, true), (50, true), (40, false), (110, false)] {
            let old = SharedSamples::from_vec(vec![7u8; 100]);
            assert_eq!(old.fits(count), fits);
            let canvas = Canvas::with_one_plane(10, vec![0..3, 3..count / 10], |new_count| {
                assert_eq!(new_count, count);
                let memory = old.resized(count);
                let capacity = memory.samples.capacity();
                assert_eq!((memory.len(), capacity), (count, if fits { 100 } else { count }));
                memory
            });
            // Nobody sees the old samples.
            canvas.make(1, |_| {});
            canvas.make(0, |samples| samples.rows(10).for_each(|row| row.fill(3)));
            let samples = canvas.into_first_plane();
            assert_eq!(samples, [vec![3; 30], vec![0; count - 30]].concat());
        }
    }

    #[test]
    #[should_panic]
    fn missing_bands_are_noticed() {
        let canvas = Canvas::<u8>::with_one_plane(4, vec![0..2, 2..5], SharedSamples::new);
        canvas.make(1, |_| {});
        canvas.into_first_plane();
    }

    #[test]
    fn stripes_are_next_to_each_other() {
        let stripes = Stripes::<u8>::new(3, vec![0..2, 2..2, 2..5], SharedSamples::new);
        std::thread::scope(|scope| {
            for i in 0..3 {
                let stripes = &stripes;
                scope.spawn(move || {
                    stripes.make(i, |y, row| {
                        assert!(row.iter().all(|&sample| sample == 0));
                        row.fill((10 * i + y) as u8);
                    });
                });
            }
        });
        assert!(stripes.is_complete());
        let rows = [[0, 0, 20, 20, 20], [1, 1, 21, 21, 21], [2, 2, 22, 22, 22]];
        assert_eq!(stripes.into_samples(), rows.concat());
    }

    #[test]
    #[should_panic]
    fn missing_stripes_are_noticed() {
        let stripes = Stripes::<u8>::new(3, vec![0..2, 2..5], SharedSamples::new);
        stripes.make(1, |_, _| {});
        stripes.into_samples();
    }

    #[test]
    #[should_panic]
    fn stripes_are_filled_once() {
        let stripes = Stripes::<u8>::new(3, vec![0..2, 2..5], SharedSamples::new);
        stripes.make(1, |_, _| {});
        stripes.make(1, |_, _| {});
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
