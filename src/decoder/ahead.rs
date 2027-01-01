//! Reading several frames at the same time.
//!
//! Most of what a frame needs from earlier ones is in their headers. From their tiles, it needs the
//! probabilities at the end of one of them, and often the motion, where the first rows are enough
//! to start. So the next frames can be read while the last one is not complete yet. Their samples
//! are made in order, as always.

use super::reading::{PacketData, Place, Setup};
use super::rows::Rows;
use crate::pool::{lock, Queue};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Frames that are read before it is known if everything before them is fine. When this is dropped,
/// no more of them are started.
pub(super) struct Ahead {
    frames: Arc<Frames>,
    /// The number of frames until now.
    count: usize,
}

/// What the threads share. The frames have numbers in their order.
struct Frames {
    state: Mutex<State>,
    queue: Arc<Queue>,
    /// All frames before this one were read, and their samples are being made.
    complete: AtomicUsize,
    /// The first frame with an error.
    damaged: AtomicUsize,
}

#[derive(Default)]
struct State {
    /// The frames that no thread reads yet.
    waiting: VecDeque<Job>,
    /// The frames after those that are complete.
    started: VecDeque<Started>,
    /// Whether a thread is in `go_on`.
    is_busy: bool,
    is_cancelled: bool,
}

/// A frame to read.
struct Job {
    number: usize,
    setup: Arc<Setup>,
    data: Arc<[u8]>,
    places: Vec<Place>,
}

/// A frame that is being read, or was read already.
struct Started {
    number: usize,
    rows: Arc<Rows>,
    /// Whether they may be drawn. All frames before have to be complete.
    is_open: bool,
    is_read: bool,
}

impl Ahead {
    /// Nothing is known about the frames yet. Up to `packets` packets are read ahead.
    pub fn new(queue: &Arc<Queue>, packets: usize) -> Self {
        queue.keep_more_frames(packets);
        let frames = Frames {
            state: Mutex::default(),
            queue: queue.clone(),
            complete: AtomicUsize::new(0),
            damaged: AtomicUsize::new(usize::MAX),
        };
        Ahead { frames: Arc::new(frames), count: 0 }
    }

    /// The number of frames until now.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Reads and draws a frame as soon as possible.
    pub fn add(&mut self, setup: Arc<Setup>, data: Arc<[u8]>, places: Vec<Place>) {
        let job = Job { number: self.count, setup, data, places };
        self.count += 1;
        lock(&self.frames.state).waiting.push_back(job);
        self.frames.go_on();
    }

    /// Helps until the first `count` frames are read and their samples are being made. Returns false
    /// if one of them is damaged.
    pub fn wait_for(&self, count: usize) -> bool {
        let Frames { queue, complete, damaged, .. } = &*self.frames;
        let is_damaged = || damaged.load(Ordering::Acquire) < count;
        queue.help_until(|| complete.load(Ordering::Acquire) >= count || is_damaged());
        !is_damaged()
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        let mut state = lock(&self.frames.state);
        state.is_cancelled = true;
        let State { waiting, started, .. } = &mut *state;
        let unused = (std::mem::take(waiting), std::mem::take(started));
        drop(state);
        drop(unused);
    }
}

impl Frames {
    /// Starts everything that is possible by now.
    fn go_on(self: &Arc<Self>) {
        let mut state = lock(&self.state);
        if std::mem::replace(&mut state.is_busy, true) {
            // The other thread looks again.
            return;
        }
        while !state.is_cancelled {
            let first = state.started.front_mut();
            let (is_open, is_read) =
                first.as_ref().map_or((true, false), |f| (f.is_open, f.is_read));
            if let Some(first) = first.filter(|_| !is_open) {
                first.is_open = true;
                let rows = first.rows.clone();
                drop(state);
                rows.open();
            } else if is_read {
                let first = state.started.pop_front();
                drop((state, first));
                self.complete.fetch_add(1, Ordering::Release);
                self.queue.wake();
            } else if state.waiting.front().is_some_and(|job| job.setup.is_ready()) {
                let Some(job) = state.waiting.pop_front() else { break };
                let rows = job.setup.rows(false, &self.queue);
                let started = Started {
                    number: job.number,
                    rows: rows.clone(),
                    is_open: false,
                    is_read: false,
                };
                state.started.push_back(started);
                drop(state);
                let frames = self.clone();
                self.queue.add_reading(Box::new(move |_| frames.read(job, &rows)));
            } else {
                break;
            }
            state = lock(&self.state);
        }
        state.is_busy = false;
    }

    fn read(self: &Arc<Self>, job: Job, rows: &Arc<Rows>) {
        let Job { number, setup, data, places } = job;
        let is_cancelled = lock(&self.state).is_cancelled;
        // After a panic, the frame is read again by the thread that wants it, and panics there.
        let data = PacketData::Shared(data);
        let read = AssertUnwindSafe(|| setup.read(rows, &data, places, &self.queue));
        match (!is_cancelled).then(|| catch_unwind(read)) {
            Some(Ok(Ok(()))) => {
                let mut state = lock(&self.state);
                let mut started = state.started.iter_mut();
                if let Some(frame) = started.find(|frame| frame.number == number) {
                    frame.is_read = true;
                }
            }
            _ => {
                // Others may be waiting for this, but what they get does not matter any more.
                setup.frame.motion.give_up();
                self.damaged.fetch_min(number, Ordering::AcqRel);
                self.queue.wake();
            }
        }
        self.go_on();
    }
}
