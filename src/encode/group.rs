//! The order in which frames are encoded, and which ones they refer to.
//!
//! Frames are encoded in groups. The last frame of a group comes first, then the one in the middle,
//! and so on. This way most frames can be predicted from both sides. Frames that many others depend
//! on have a low level, and get more bits. Those of the same level do not depend on each other, so
//! that several threads can encode them at the same time. A group can also start before the one in
//! front of it is ready, because it only needs frames of the same or lower levels from there.

use super::pyramid::Pyramid;
use crate::frame::Reference;
use crate::header::{
    ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME, LAST2_FRAME, LAST3_FRAME, LAST_FRAME,
};
use crate::threads::Threads;
use std::cmp::Reverse;
use std::sync::{Arc, OnceLock};

/// The usual number of frames in a group. Only a few have more, see `fades`.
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
    /// Shows another frame in place of one that looks the same. Its place in the group is one more
    /// than the index, and 0 stands for the frame before the group.
    Repeat { place: usize },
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

/// Leaves out frames that look the same as the closest reference frame before or after them, as long
/// as that is encoded earlier. Only the last frame of a group always stays. `looks_same` gets the
/// places of a frame and of the other one, see `Step::Repeat`.
pub(super) fn without_repeats(
    steps: Vec<Step>,
    looks_same: impl Fn(usize, usize) -> bool,
) -> Vec<Step> {
    // The places of the reference frames, and those of repeated frames with what they look like.
    let (mut stored, mut repeats) = (vec![0], Vec::new());
    let find_step = |step: Step| match step {
        Step::Encode { index, level, is_shown, is_reference } => {
            let place = index + 1;
            let before = stored.iter().copied().filter(|&other| other < place).max();
            let after = stored.iter().copied().filter(|&other| other > place).min();
            let mut closest = before.into_iter().chain(after).filter(|_| level > BASE_LEVEL);
            if let Some(other) = closest.find(|&other| looks_same(place, other)) {
                repeats.push((place, other));
                return is_shown.then_some(Step::Repeat { place: other });
            }
            if is_reference {
                stored.push(place);
            }
            Some(step)
        }
        Step::Show { index } => {
            let other = repeats.iter().find(|(place, _)| *place == index + 1);
            Some(other.map_or(step, |&(_, place)| Step::Repeat { place }))
        }
        Step::Repeat { .. } => Some(step),
    };
    steps.into_iter().filter_map(find_step).collect()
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

/// The same before it is encoded. Others can already plan to refer to it.
pub(super) struct PlannedFrame {
    number: usize,
    level: usize,
    stored: OnceLock<Arc<StoredFrame>>,
}

impl PlannedFrame {
    pub fn new(number: usize, level: usize) -> Arc<Self> {
        Arc::new(PlannedFrame { number, level, stored: OnceLock::new() })
    }

    /// Lets others use the frame, after it has been encoded.
    pub fn store(&self, reference: Reference, threads: &Threads) {
        let picture = &reference.picture;
        let luma = Pyramid::new(&picture.planes()[0], &picture.size, picture.bit_depth, threads);
        let frame = StoredFrame { reference, number: self.number, level: self.level, luma };
        let is_new = self.stored.set(Arc::new(frame)).is_ok();
        debug_assert!(is_new);
    }

    pub fn is_key(&self) -> bool {
        self.level == 0
    }

    /// The frame, if it has been encoded already.
    pub fn stored(&self) -> Option<&Arc<StoredFrame>> {
        self.stored.get()
    }
}

/// The places for frames that later ones can refer to. Decoders do the same with their frames.
#[derive(Default)]
pub(super) struct Slots {
    frames: [Option<Arc<PlannedFrame>>; 8],
}

/// Reference frames by their names. The first is not used.
pub(super) type References<T = StoredFrame> = [Option<Arc<T>>; 8];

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
    /// have been filled by a key frame before. `first` is the number of the first frame in the
    /// group.
    pub fn choose(&self, number: usize, level: usize, first: usize) -> [u8; 7] {
        let is_allowed = |frame: &PlannedFrame| {
            let is_ready = match level {
                BASE_LEVEL => frame.level <= BASE_LEVEL,
                _ => frame.level < level || frame.level == level && frame.number < first,
            };
            is_ready && frame.number.abs_diff(number) <= MAX_DISTANCE
        };
        // The different frames of the past and of the future, with the closest ones first
        let list = |is_future: bool| {
            let mut slots: Vec<usize> = Vec::new();
            for (slot, frame) in self.frames.iter().enumerate() {
                let Some(frame) = frame else { continue };
                let is_known = slots.iter().any(|&other| self.number(other) == Some(frame.number));
                if (frame.number > number) == is_future && is_allowed(frame) && !is_known {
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
    pub fn by_name(&self, slots: &[u8; 7]) -> References<PlannedFrame> {
        std::array::from_fn(|name| {
            self.frames[usize::from(*slots.get(name.checked_sub(1)?)?)].clone()
        })
    }

    /// Finds a frame by its number, and gives its slot.
    pub fn find(&self, number: usize) -> (Arc<PlannedFrame>, usize) {
        let is_wanted = |frame: &Arc<PlannedFrame>| frame.number == number;
        let mut frames = self.frames.iter().enumerate();
        let found = frames.find_map(|(i, frame)| Some((frame.clone().filter(is_wanted)?, i)));
        found.expect("frames are stored until they are shown")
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

    /// Puts a frame into some slots, with one bit for each.
    pub fn store(&mut self, frame: &Arc<PlannedFrame>, slots: u8) {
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
    use crate::encode::tests::Random;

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
                    Step::Repeat { .. } => unreachable!("nobody has looked for these"),
                }
            }
            assert!(shown.into_iter().eq(0..count));
            encoded.sort_unstable();
            assert!(encoded.into_iter().eq(0..count));
        }
    }

    /// Frames refer to closer ones on both sides, but not to those of higher levels, and to the
    /// same level only in other groups.
    #[test]
    fn frames_of_a_level_do_not_need_each_other() {
        let mut slots = Slots::default();
        slots.store(&PlannedFrame::new(0, 0), 0xff);
        for (first, count) in [(1, 16), (17, 16), (33, 7), (40, 16), (56, 32), (88, 16)] {
            for step in steps(count) {
                let Step::Encode { index, level, is_reference, .. } = step else { continue };
                let number = first + index;
                let references = slots.by_name(&slots.choose(number, level, first));
                let references: Vec<_> = references.into_iter().flatten().collect();
                assert!(references.iter().any(|frame| frame.number < number));
                if level > BASE_LEVEL {
                    assert!(references.iter().any(|frame| frame.number > number));
                }
                for frame in references {
                    let highest = match level {
                        BASE_LEVEL => BASE_LEVEL,
                        _ if frame.number < first => level,
                        _ => level - 1,
                    };
                    assert!(frame.level <= highest, "{number} refers to {}", frame.number);
                }
                if is_reference {
                    slots.store(&PlannedFrame::new(number, level), 1 << slots.next_slot(number));
                }
            }
        }
    }

    /// Frames are shown in place of others only as long as they are stored.
    #[test]
    fn repeated_frames_are_stored() {
        let mut random = Random::new(1);
        for _ in 0..300 {
            let mut slots = Slots::default();
            slots.store(&PlannedFrame::new(0, 0), 0xff);
            let (mut first, share) = (1, random.below(11));
            for _ in 0..6 {
                let count = if random.below(3) == 0 { 1 + random.below(32) } else { 16 };
                let same: Vec<bool> = (0..33 * 33).map(|_| random.below(10) < share).collect();
                let looks_same = |place: usize, other: usize| same[33 * place + other];
                let mut shown = 0;
                for step in without_repeats(steps(count), looks_same) {
                    let place = match step {
                        Step::Encode { index, level, is_shown, is_reference } => {
                            let number = first + index;
                            if is_reference {
                                let frame = PlannedFrame::new(number, level);
                                slots.store(&frame, 1 << slots.next_slot(number));
                            }
                            if !is_shown {
                                continue;
                            }
                            index + 1
                        }
                        Step::Show { index } => {
                            slots.find(first + index);
                            index + 1
                        }
                        Step::Repeat { place } => {
                            slots.find(first + place - 1);
                            place
                        }
                    };
                    shown += 1;
                    assert!(place == shown || looks_same(shown, place));
                }
                assert_eq!(shown, count);
                first += count;
            }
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
