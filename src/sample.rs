//! The two kinds of samples in memory. Those with 8 bits are bytes, and all others have 16 bits.

use crate::canvas::{Canvas, SharedSamples};
use crate::draw::{Memory, Scratch};
use crate::frame::{AnyTaker, Samples, Taker};
use crate::grid::Grid;
use crate::pool::SampleBuffers;
use crate::simd::Short;
use std::collections::VecDeque;
use std::fmt::Debug;
use std::sync::Mutex;

/// Samples of one of the two kinds. Large functions are faster to compile if they only make a
/// difference where they use the samples.
pub(crate) enum AnySamples<'a> {
    Bytes(&'a mut [u8]),
    Shorts(&'a mut [u16]),
}

/// A sample in memory.
pub(crate) trait Sample: Short + Debug + PartialEq {
    /// Takes a number that fits. If it does not, its upper bits are lost.
    fn new(value: i32) -> Self;
    fn to_u16(self) -> u16;

    #[inline(always)]
    fn to_i32(self) -> i32 {
        i32::from(self.to_u16())
    }

    fn any(samples: &mut [Self]) -> AnySamples<'_>;
    /// The planes of a picture that was finished from the start.
    fn finished(samples: &Samples) -> Option<&[Grid<Self>]>;
    /// The planes of a picture that is made in bands.
    fn canvas(samples: &Samples) -> Option<&Canvas<Self>>;
    fn new_planes(canvas: Canvas<Self>) -> Samples;
    /// What takes the bands of a picture that does not keep them.
    fn taker(samples: &Samples) -> Option<&dyn Taker<Self>>;
    /// Memory of pictures that nobody uses any longer.
    fn buffers(all: &SampleBuffers) -> &Mutex<VecDeque<SharedSamples<Self>>>;
    /// The memory of a thread for drawing.
    fn memory(scratch: &mut Scratch) -> &mut Memory<Self>;
}

impl Sample for u8 {
    #[inline(always)]
    fn new(value: i32) -> Self {
        value as u8
    }

    #[inline(always)]
    fn to_u16(self) -> u16 {
        self.into()
    }

    #[inline(always)]
    fn any(samples: &mut [Self]) -> AnySamples<'_> {
        AnySamples::Bytes(samples)
    }

    fn finished(_: &Samples) -> Option<&[Grid<Self>]> {
        None
    }

    #[inline]
    fn canvas(samples: &Samples) -> Option<&Canvas<Self>> {
        match samples {
            Samples::Bytes(canvas, _) => Some(canvas),
            _ => None,
        }
    }

    fn new_planes(canvas: Canvas<Self>) -> Samples {
        Samples::Bytes(canvas, Default::default())
    }

    fn taker(samples: &Samples) -> Option<&dyn Taker<Self>> {
        match samples {
            Samples::Taken(AnyTaker::Bytes(taker)) => Some(&**taker),
            _ => None,
        }
    }

    fn buffers(all: &SampleBuffers) -> &Mutex<VecDeque<SharedSamples<Self>>> {
        &all.bytes
    }

    fn memory(scratch: &mut Scratch) -> &mut Memory<Self> {
        scratch.bytes.get_or_insert_default()
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn new(value: i32) -> Self {
        value as u16
    }

    #[inline(always)]
    fn to_u16(self) -> u16 {
        self
    }

    #[inline(always)]
    fn any(samples: &mut [Self]) -> AnySamples<'_> {
        AnySamples::Shorts(samples)
    }

    #[inline]
    fn finished(samples: &Samples) -> Option<&[Grid<Self>]> {
        match samples {
            Samples::Finished(planes) => Some(planes),
            _ => None,
        }
    }

    #[inline]
    fn canvas(samples: &Samples) -> Option<&Canvas<Self>> {
        match samples {
            Samples::Shorts(canvas) => Some(canvas),
            _ => None,
        }
    }

    fn new_planes(canvas: Canvas<Self>) -> Samples {
        Samples::Shorts(canvas)
    }

    fn taker(samples: &Samples) -> Option<&dyn Taker<Self>> {
        match samples {
            Samples::Taken(AnyTaker::Shorts(taker)) => Some(&**taker),
            _ => None,
        }
    }

    fn buffers(all: &SampleBuffers) -> &Mutex<VecDeque<SharedSamples<Self>>> {
        &all.shorts
    }

    fn memory(scratch: &mut Scratch) -> &mut Memory<Self> {
        scratch.shorts.get_or_insert_default()
    }
}
