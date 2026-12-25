//! The order in which frames are encoded, and which ones they refer to.
//!
//! Frames are encoded in groups. The last frame of a group comes first, then the one in the middle,
//! and so on. This way most frames can be predicted from both sides. Frames that many others depend
//! on have a low level, and get more bits.

use super::pyramid::Pyramid;
use crate::frame::{Frame, Reference};
use crate::header::{
    ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME, LAST2_FRAME, LAST3_FRAME, LAST_FRAME,
};
use std::cmp::Reverse;
use std::sync::Arc;

/// The largest number of frames in a group.
pub(super) const GROUP_SIZE: usize = 16;

/// The level of the last frame of a group. Key frames have the level 0.
pub(super) const BASE_LEVEL: usize = 1;

/// No reference frame is this far away, so that the numbers of the frames in the stream always
/// show which one comes first.
const MAX_DISTANCE: usize = 60;

/// What to do next with a group of frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// Encodes a frame. If it is not shown right away, others can refer to it before.
    Encode { index: usize, level: usize, is_shown: bool, is_reference: bool },
    /// Shows a frame that was encoded before.
    Show { index: usize },
}

/// The steps for a group of frames, whose indices start at zero.
pub(super) fn steps(count: usize) -> Vec<Step> {
    let mut steps = Vec::new();
    if count == 0 {
        return steps;
    }
    let index = count - 1;
    let is_shown = count == 1;
    steps.push(Step::Encode { index, level: BASE_LEVEL, is_shown, is_reference: true });
    // Positions are higher by one than indices, because the frame before the group is zero.
    add_steps_between(&mut steps, 0, count, BASE_LEVEL + 1);
    if !is_shown {
        steps.push(Step::Show { index });
    }
    steps
}

/// Adds the steps for the frames between two others that have been encoded.
fn add_steps_between(steps: &mut Vec<Step>, first: usize, last: usize, level: usize) {
    if last - first < 2 {
        return;
    }
    let middle = (first + last) / 2;
    let index = middle - 1;
    let is_shown = middle - first == 1;
    let is_reference = last - first > 2;
    steps.push(Step::Encode { index, level, is_shown, is_reference });
    add_steps_between(steps, first, middle, level + 1);
    if !is_shown {
        steps.push(Step::Show { index });
    }
    add_steps_between(steps, middle, last, level + 1);
}

/// A frame that later ones can refer to.
pub(super) struct StoredFrame {
    pub reference: Reference,
    /// The place in the video.
    pub number: usize,
    pub level: usize,
    pub luma: Pyramid,
}

impl StoredFrame {
    pub fn new(reference: Reference, number: usize, level: usize) -> Self {
        let picture = &reference.picture;
        let luma = Pyramid::new(&picture.band(0)[0], &picture.size, picture.bit_depth);
        StoredFrame { reference, number, level, luma }
    }
}

/// The places for frames that later ones can refer to. Decoders do the same with their frames.
#[derive(Default)]
pub(super) struct Slots {
    frames: [Option<Arc<StoredFrame>>; 8],
}

/// Reference frames by their names. The first is not used.
pub(super) type References = [Option<Arc<StoredFrame>>; 8];

/// Finds the reference frame whose probabilities are the best start for a new one. This is the last
/// one from a similar level. The result is an index that starts with LAST.
pub(super) fn primary_reference(references: &References, level: usize) -> Option<usize> {
    let similarity = |i: &usize| {
        let frame = references[i + 1].as_ref();
        frame.map(|frame| (Reverse(frame.level.abs_diff(level)), frame.number))
    };
    (0..7).max_by_key(similarity)
}

impl Slots {
    /// The slots of the seven reference frames for a new frame, starting with LAST. The slots must
    /// have been filled by a key frame before.
    pub fn choose(&self, number: usize) -> [u8; 7] {
        // The different frames of the past and of the future, with the closest ones first
        let list = |is_future: bool| {
            let mut slots: Vec<usize> = Vec::new();
            for (slot, frame) in self.frames.iter().enumerate() {
                let Some(frame) = frame else { continue };
                let is_known = slots.iter().any(|&other| self.number(other) == Some(frame.number));
                let is_close = frame.number.abs_diff(number) <= MAX_DISTANCE;
                if (frame.number > number) == is_future && is_close && !is_known {
                    slots.push(slot);
                }
            }
            slots.sort_by_key(|&slot| self.number(slot).map(|other| other.abs_diff(number)));
            slots
        };
        let (mut past, mut future) = (list(false), list(true));
        let level = |&&slot: &&usize| self.frames[slot].as_ref().map(|frame| frame.level.max(1));
        let golden = past.iter().skip(1).min_by_key(level).copied();
        past.retain(|&slot| Some(slot) != golden);

        let mut names = [None; 8];
        names[GOLDEN_FRAME as usize] = golden;
        // The last frame of the group is the furthest one, and the best one.
        if future.len() > 1 {
            names[ALTREF_FRAME as usize] = future.pop();
        }
        for (name, slot) in [BWDREF_FRAME, ALTREF2_FRAME].into_iter().zip(future) {
            names[name as usize] = Some(slot);
        }
        let mut past = past.into_iter();
        let last = past.next();
        for name in
            [LAST_FRAME, LAST2_FRAME, LAST3_FRAME, BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME]
        {
            let slot = &mut names[name as usize];
            if slot.is_none() {
                *slot = if name == LAST_FRAME { last } else { past.next() };
            }
        }
        let default = last.or(golden).or(names[BWDREF_FRAME as usize]).unwrap_or(0);
        std::array::from_fn(|i| names[i + 1].unwrap_or(default) as u8)
    }

    /// The frames in the slots of the seven reference frames.
    pub fn by_name(&self, slots: &[u8; 7]) -> References {
        std::array::from_fn(|name| {
            self.frames[usize::from(*slots.get(name.checked_sub(1)?)?)].clone()
        })
    }

    /// Finds a frame by its number, and gives its slot.
    pub fn find(&self, number: usize) -> (usize, Frame) {
        let is_wanted = |frame: &&Arc<StoredFrame>| frame.number == number;
        let mut frames = self.frames.iter().enumerate();
        let found = frames.find_map(|(i, frame)| Some((i, frame.as_ref().filter(is_wanted)?)));
        let (slot, frame) = found.expect("frames are stored until they are shown");
        (slot, Frame { picture: frame.reference.picture.clone() })
    }

    fn number(&self, slot: usize) -> Option<usize> {
        self.frames[slot].as_ref().map(|frame| frame.number)
    }

    /// The slot for a new frame. It takes the place of the oldest one that is not needed any more,
    /// but the last frames of groups stay longer than the others.
    pub fn next_slot(&self, number: usize) -> usize {
        let value = |&slot: &usize| {
            let frame = self.frames[slot].as_ref()?;
            let is_copy = (0..slot).any(|other| self.number(other) == Some(frame.number));
            Some(match frame.level <= BASE_LEVEL {
                _ if is_copy => 0,
                // It has not been shown yet.
                _ if frame.number > number => usize::MAX,
                true => frame.number + 1 + 2 * GROUP_SIZE,
                false => frame.number + 1,
            })
        };
        (0..self.frames.len()).min_by_key(value).unwrap_or(0)
    }

    /// Stores a frame in some slots, with one bit for each.
    pub fn store(&mut self, frame: StoredFrame, slots: u8) {
        let frame = Arc::new(frame);
        for (i, slot) in self.frames.iter_mut().enumerate() {
            if slots >> i & 1 == 1 {
                *slot = Some(frame.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every frame is encoded once and shown once in the right order, and frames that are not
    /// shown right away are references.
    #[test]
    fn all_frames_are_shown_in_order() {
        for count in 0..40 {
            let mut shown = Vec::new();
            let mut encoded = Vec::new();
            for step in steps(count) {
                match step {
                    Step::Encode { index, is_shown, is_reference, .. } => {
                        assert!(is_shown || is_reference);
                        encoded.push(index);
                        if is_shown {
                            shown.push(index);
                        }
                    }
                    Step::Show { index } => {
                        assert!(encoded.contains(&index));
                        shown.push(index);
                    }
                }
            }
            assert!(shown.into_iter().eq(0..count));
            encoded.sort_unstable();
            assert!(encoded.into_iter().eq(0..count));
        }
    }

    #[test]
    fn small_group() {
        let encode = |index, level, is_shown, is_reference| Step::Encode {
            index,
            level,
            is_shown,
            is_reference,
        };
        let expected = [
            encode(3, 1, false, true),
            encode(1, 2, false, true),
            encode(0, 3, true, false),
            Step::Show { index: 1 },
            encode(2, 3, true, false),
            Step::Show { index: 3 },
        ];
        assert_eq!(steps(4), expected);
    }
}
