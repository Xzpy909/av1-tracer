//! New frames. Threads prepare them while others encode the frames before.

use super::frame::Original;
use super::motion::{guess_near_motion, Guesses};
use super::pyramid::Pyramid;
use super::scenes::is_new_scene;
use crate::frame::{Conversion, Frame};
use crate::threads::{Job, Threads};
use std::sync::{Arc, OnceLock};

/// The small copies of a frame, as soon as they are there.
pub(super) type Copies = Arc<OnceLock<Arc<Pyramid>>>;

/// The work on a new frame.
pub(super) struct NewFrame {
    pub copies: Copies,
    original: Job<Original>,
    /// What is different from the frame before.
    change: Option<Job<Change>>,
}

/// How things seem to have moved, if all of them are nearby, and whether the frame shows something
/// else.
type Change = (Option<Guesses>, bool);

/// Many frames wait for these, so nothing else is more urgent.
const RANK: usize = 0;

impl NewFrame {
    /// Starts to prepare a frame. The copies of the one before it can still be in work.
    pub fn start(
        frame: &Frame,
        conversion: Conversion,
        before: Option<Copies>,
        threads: &Threads,
    ) -> Self {
        let copies = Copies::default();
        let (frame, new) = (frame.clone(), copies.clone());
        let prepare = move |threads: &Threads| {
            let original = Original::converted(&frame, &conversion, threads);
            new.get_or_init(|| original.luma.clone());
            original
        };
        let original = threads.start(RANK, || true, prepare);
        let change = before.map(|before| {
            let both = [before, copies.clone()];
            let needed = both.clone();
            let is_ready = move || needed.iter().all(|copies| copies.get().is_some());
            threads.start(RANK, is_ready, move |_| {
                let [before, new] = both.each_ref().map(|copies| copies.get().expect("this waits"));
                let (motion, is_complete) = guess_near_motion(new, before);
                let is_new = is_new_scene(before, new, &motion);
                (is_complete.then_some(motion), is_new)
            })
        });
        NewFrame { copies, original, change }
    }

    /// Waits until the frame is ready.
    pub fn finish(self) -> Original {
        let mut original = self.original.finish();
        if let Some((motion, starts_scene)) = self.change.map(Job::finish) {
            original.motion = motion;
            original.starts_scene = starts_scene;
        }
        original
    }
}
