//! Parts of a video that are encoded as a whole: a key frame, or a group of frames.
//!
//! A section knows everything that its frames need, except for the frames that they refer to. So
//! threads can work on several sections at the same time, and wait only for what they really need.

use super::bits::write_obu;
use super::clean::{clean, Cleaning};
use super::color::Eye;
use super::detail::{Dependent, Detailed};
use super::effort::cleaning_reach;
use super::fades::Turn;
use super::frame::{encode_frame, Original, Sources};
use super::grain::Noise;
use super::group::{self, PlannedFrame, References, Slots, Step, BASE_LEVEL};
use super::hdr;
use super::headers;
use super::importance::{self, Comparison, Importance, Later};
use super::lines::{areas_with_lines, find_lines};
use super::logarithm::exp2;
use super::palette::has_sharp_shapes;
use super::quality::{
    geometric_average, nearest_quantizer, segmentation, step_size, FrameQuality, WEIGHT_SIZE,
};
use super::repeats::Repeats;
use super::same::{looks_same, similarity};
use super::visibility;
use super::{key_frame_header, order_hint, EncodedFrame, EncoderSettings, Packet, Progress};
use crate::frame::{Frame, Reference};
use crate::grain::with_grain;
use crate::grid::Grid;
use crate::header::{skip_mode_references, FilmGrain, FrameHeader, FrameType, SequenceHeader};
use crate::obu::ObuKind;
use crate::threads::{Job, Threads};
use std::sync::{Arc, OnceLock};

/// Some frames of a video that are encoded together, and what is known about them.
pub(super) struct Section {
    pub settings: EncoderSettings,
    pub sequence: SequenceHeader,
    /// What people see of the colors, if this is an HDR video.
    pub eye: Option<Eye>,
    /// The place of the first frame in the video.
    pub first_number: usize,
    /// The last frames before the first one.
    pub earlier: Vec<Arc<Original>>,
    /// The frames from the first one on, and some more after the last one.
    pub frames: Vec<Arc<Original>>,
    /// The number of frames until the next key frame. There can be more than are known yet.
    pub scene_length: usize,
    /// The number of frames in the group, or in that after the key frame.
    pub group_length: usize,
    /// What these frames have to do with a fade.
    pub turn: Turn,
    /// How the frames of the group depend on each other, or those of the group after a key frame.
    pub comparison: Arc<OnceLock<Comparison>>,
    /// How much the parts of the frames matter for others.
    pub importance: OnceLock<Vec<Importance>>,
    /// How the scene goes on after the group. This stays empty if it does not.
    pub later: OnceLock<Later>,
    /// The number of sections before this one.
    pub index: usize,
    pub progress: Progress,
    /// The usual size of the steps between levels, in samples with 8 bits.
    pub step: f32,
    /// Whether to leave out frames that no others depend on, because only the size matters.
    pub skips_leaves: bool,
}

/// A frame of a group that should be encoded.
struct InterFrame {
    /// The place in the group.
    index: usize,
    level: usize,
    is_shown: bool,
    /// Where the seven reference frames are, and the same frames by their names.
    ref_slots: [u8; 7],
    references: References<PlannedFrame>,
    /// The slots that this frame goes to, with one bit for each.
    refresh: u8,
    /// The same frame for those that refer to it.
    planned: Arc<PlannedFrame>,
}

/// The data of a frame, what a decoder gets from it, and facts about it.
type Encoded = (Vec<u8>, Frame, EncodedFrame);

/// What a step for a section adds to the video.
enum Part {
    /// A new frame, and whether it is shown right away.
    Encoded(Job<Encoded>, bool),
    /// A frame from before, and its slot.
    ShownAgain(Arc<PlannedFrame>, usize),
    /// A frame of this level that is left out.
    Skipped(usize),
}

/// What the section of a key frame finds out about the group that follows.
pub(super) struct Compared {
    /// The order of its frames. This can change when more frames are known.
    steps: Vec<Step>,
    comparison: Arc<OnceLock<Comparison>>,
}

/// The work on a section.
pub(super) struct Work {
    /// The number of the first frame.
    pub first: usize,
    /// The number of frames.
    pub count: usize,
    pub is_key: bool,
    pub step: f32,
    /// What goes in front of everything else: the sequence header and facts about the whole video.
    start: Vec<u8>,
    /// What goes right before each frame when it is shown.
    metadata: Vec<Vec<u8>>,
    importance: Job<()>,
    parts: Vec<Part>,
}

impl Section {
    /// Starts to encode the first frame as a key frame. The next section may need the second result.
    pub fn start_key_frame(self, slots: &mut Slots, threads: &Threads) -> (Work, Compared) {
        let compared = Compared { steps: self.steps(), comparison: self.comparison.clone() };
        let section = Arc::new(self);
        let importance = section.start_importance(1, false, threads);
        let planned = PlannedFrame::new(section.first_number, 0);
        slots.store(&planned, 0xff);
        let job = section.start_frame(0, Vec::new(), threads, move |section, threads| {
            section.encode_key_frame(&planned, threads)
        });
        let parts = vec![Part::Encoded(job, true)];
        let (first, step) = (section.first_number, section.step);
        let mut start = Vec::new();
        let header = headers::write_sequence(&section.sequence);
        write_obu(ObuKind::SequenceHeader, &header, &mut start);
        hdr::write_static(&section.settings, &mut start);
        let metadata = section.metadata(1);
        let work = Work { first, count: 1, is_key: true, step, start, metadata, importance, parts };
        (work, compared)
    }

    /// Starts to encode the first frames as a group. `known` comes from the last section if that is
    /// a key frame.
    pub fn start_group(
        mut self,
        known: Option<Compared>,
        slots: &mut Slots,
        threads: &Threads,
    ) -> Work {
        let (count, steps) = (self.group_length, self.steps());
        let known = known.filter(|known| known.steps == steps);
        let is_started = known.is_some();
        if let Some(Compared { comparison, .. }) = known {
            self.comparison = comparison;
        }
        let section = Arc::new(self);
        let importance = section.start_importance(0, is_started, threads);
        // Decoders show a key frame only once.
        let follows_key = slots.find(section.first_number - 1).0.is_key();
        let steps = group::without_repeats(steps, |place, other| {
            !(other == 0 && follows_key) && section.looks_same(place, other)
        });
        let mut parts = Vec::new();
        for step in steps {
            parts.push(match step {
                Step::Encode { level, is_reference: false, .. } if section.skips_leaves => {
                    section.progress.add_frame();
                    Part::Skipped(level)
                }
                Step::Encode { index, level, is_shown, is_reference } => {
                    let number = section.first_number + index;
                    let ref_slots = slots.choose(number, level, section.first_number);
                    let references = slots.by_name(&ref_slots);
                    let refresh = if is_reference { 1 << slots.next_slot(number) } else { 0 };
                    let planned = PlannedFrame::new(number, level);
                    slots.store(&planned, refresh);
                    let needed = references.iter().flatten().cloned().collect();
                    let frame = InterFrame {
                        index,
                        level,
                        is_shown,
                        ref_slots,
                        references,
                        refresh,
                        planned,
                    };
                    let job = section.start_frame(level, needed, threads, |section, threads| {
                        section.encode_inter_frame(frame, threads)
                    });
                    Part::Encoded(job, is_shown)
                }
                Step::Show { index } => {
                    let (frame, slot) = slots.find(section.first_number + index);
                    Part::ShownAgain(frame, slot)
                }
                Step::Repeat { place } => {
                    section.progress.add_frame();
                    let (frame, slot) = slots.find(section.first_number + place - 1);
                    Part::ShownAgain(frame, slot)
                }
            });
        }
        let (first, step) = (section.first_number, section.step);
        let (start, metadata) = (Vec::new(), section.metadata(count));
        Work { first, count, is_key: false, step, start, metadata, importance, parts }
    }

    /// The steps for all frames of the group.
    fn steps(&self) -> Vec<Step> {
        group::steps(self.group_length, &self.turn.shares)
    }

    /// The metadata of the first frames.
    fn metadata(&self, count: usize) -> Vec<Vec<u8>> {
        let numbers = self.first_number..self.first_number + count;
        numbers.map(|number| hdr::frame_units(&self.settings, number)).collect()
    }

    /// Starts to encode a frame as soon as those that it needs are there.
    fn start_frame(
        self: &Arc<Self>,
        level: usize,
        needed: Vec<Arc<PlannedFrame>>,
        threads: &Threads,
        encode: impl FnOnce(&Self, &Threads) -> Encoded + Send + 'static,
    ) -> Job<Encoded> {
        let (section, same) = (self.clone(), self.clone());
        let is_ready = move || {
            section.importance.get().is_some() && needed.iter().all(|f| f.stored().is_some())
        };
        threads.start(self.rank(level), is_ready, move |threads| {
            let encoded = encode(&same, threads);
            same.progress.add_frame();
            encoded
        })
    }

    /// The rank of the work on a frame. Those that many others wait for go first, even if they
    /// belong to one of the next sections.
    fn rank(&self, level: usize) -> usize {
        self.index + level
    }

    /// Starts to find out how much the frames of a group matter for others, and also the one before
    /// it. `first` is the index of the first frame of the group. If the section before this one has
    /// already started to compare the frames, this waits for it.
    fn start_importance(
        self: &Arc<Self>,
        first: usize,
        is_started: bool,
        threads: &Threads,
    ) -> Job<()> {
        let (section, same) = (self.clone(), self.clone());
        let is_ready = move || !is_started || same.comparison.get().is_some();
        threads.start(self.rank(0), is_ready, move |threads| {
            let comparison = section.comparison.get_or_init(|| section.compare(first, threads));
            let later = section.look_further(first, threads);
            let importance = comparison.importance(later.as_ref());
            // The frames wait only for the importance.
            let is_new = later.is_none_or(|later| section.later.set(later).is_ok());
            let is_new = is_new && section.importance.set(importance).is_ok();
            debug_assert!(is_new);
        })
    }

    /// The frame before the one with this index.
    fn frame_before(&self, index: usize) -> &Original {
        let before = if index > 0 { self.frames.get(index - 1) } else { self.earlier.last() };
        before.expect("a video starts with a key frame")
    }

    /// Whether a frame can be shown in place of another one. These are places in the group, see
    /// `Step::Repeat`.
    fn looks_same(&self, place: usize, other: usize) -> bool {
        // The differences should not be easier to see than what gets lost anyway. The film grain
        // would stand still.
        let limit = (0.3 * self.step).min(3.0);
        let frames = [place, other].map(|place| self.frame_before(place));
        self.settings.film_grain == 0
            && looks_same(frames[0], frames[1], limit)
            && !self.moves_slowly(place, other)
    }

    /// Whether two frames that look the same are part of a slow movement or a slow fade. These should
    /// not stop for some frames and then jump. Something slow goes on for longer, while noise is
    /// different in other frames.
    fn moves_slowly(&self, place: usize, other: usize) -> bool {
        /// Frames up to so many places away show how it goes on.
        const DISTANCE: usize = 8;
        let (first, last) = (place.min(other), place.max(other));
        let (before, end) = (first.saturating_sub(DISTANCE), self.scene_length);
        let after = (last + DISTANCE).min(end).min(self.frames.len());
        // The two frames themselves would always seem to be similar.
        let others = match (before < first, last < after) {
            (true, true) => [after, before],
            (true, false) => [first - 1, before],
            (false, true) => [after, last + 1],
            (false, false) => return false,
        };
        let [change, others] =
            [[last, first], others].map(|places| places.map(|place| self.frame_before(place)));
        // In small frames there is less noise that cancels out.
        let count = change[0].luma.planes[2].width * change[0].luma.planes[2].height;
        similarity(change, others) > 0.15 + 3.0 / (count as f32).sqrt()
    }

    /// Finds out how the frames of a group depend on each other, and on the one before them.
    fn compare(&self, first: usize, threads: &Threads) -> Comparison {
        let group = self.frames.iter().skip(first).take(self.group_length);
        let frames: Vec<&Original> =
            std::iter::once(self.frame_before(first)).chain(group.map(|frame| &**frame)).collect();
        Comparison::new(&frames, &self.turn.shares, self.step, threads)
    }

    /// Finds out how the scene goes on after a group.
    fn look_further(&self, first: usize, threads: &Threads) -> Option<Later> {
        let end = first + self.group_length;
        let around = [first, end].map(|index| self.frame_before(index));
        let (next, count) = (&self.frames[end..], self.scene_length - end);
        // After a fade, or a part of one, other things happen.
        let is_different = !self.turn.shares.is_empty();
        Later::new(around, next, count, is_different, self.step, threads)
    }

    /// Removes noise from a frame if that helps, and chooses how well its parts should look.
    /// `position` is that in the group, and the frame before the group has the position 0.
    fn prepare(
        &self,
        index: usize,
        position: usize,
        level: usize,
        threads: &Threads,
    ) -> (FrameQuality, Option<Original>) {
        /// The size of the steps for parts that no other frames depend on, compared with those of
        /// the setting.
        const FACTOR: f32 = 1.12;
        /// How much more errors count in weak lines, as a power of 2.
        const LINES: f32 = 0.75;
        /// How much more they count in the first visible frame of a fade. The next ones need its
        /// detail, but the comparison mostly sees that they are brighter.
        const FIRST_VISIBLE: f32 = 4.0;
        let bit_depth = self.sequence.info.bit_depth;
        let step = self.step * FACTOR;
        let original = &self.frames[index];
        let visible = visibility::weights(original, visibility::VIDEO, threads);
        let factor = if self.turn.first_visible == Some(position) { FIRST_VISIBLE } else { 1.0 };
        let weigh = |importance: Grid<f32>| {
            let mut weights = visible.clone();
            for row in weights.rows() {
                let weights = weights.row_mut(row, visible.columns());
                for (column, weight) in weights.iter_mut().enumerate() {
                    let place = [row, column].map(|i| i * WEIGHT_SIZE / importance::SIZE);
                    *weight *= factor * importance[(place[0], place[1])];
                }
            }
            weights
        };
        let importance = &self.importance.get().expect("frames wait for this")[position];
        let mut weights = weigh(if level > BASE_LEVEL {
            let comparison = self.comparison.get().expect("the importance comes from this");
            importance::middle_weights(importance, &comparison.new_parts(position), level)
        } else {
            importance::weights(importance, level)
        });
        let usual_step = step / geometric_average(&weights).sqrt();
        let cleaned = self.clean(index, position, level, usual_step, threads);
        let dependents = self.dependents(index, position, level);
        if !dependents.is_empty() {
            let frame = cleaned.as_ref().unwrap_or(original);
            let step = step * f32::from(1u16 << (bit_depth - 8));
            let count = self.scene_length.saturating_sub(index + 1);
            let detailed = Detailed { frame, weights: &weights, step };
            let counts = detailed.count_dependents(dependents, count, threads);
            weights = weigh(importance::main_weights(importance, &counts, level));
        }
        // The other frames mostly show what these have. It would take more data to do the same there,
        // without much of a difference.
        let with_lines = (level <= BASE_LEVEL + 1).then(|| {
            // Without noise, the weakest lines are easier to find.
            let luma = &cleaned.as_ref().unwrap_or(original).luma.planes[0];
            let lines = find_lines(luma, threads);
            for (weight, line) in weights.data_mut().iter_mut().zip(lines.data()) {
                *weight *= exp2(LINES * line);
            }
            areas_with_lines(&lines)
        });
        let mut quality =
            FrameQuality { with_lines, ..FrameQuality::new(step, weights, bit_depth) };
        quality.color = self.eye.as_ref().map(|eye| {
            let step = step_size(quality.base, bit_depth);
            eye.judge(original, &visible, &quality.weights, step, threads)
        });
        (quality, cleaned)
    }

    /// The frames that need the detail of the first or the last frame of a group, as far as they have
    /// been compared with it. There are none for other frames.
    fn dependents(&self, index: usize, position: usize, level: usize) -> Vec<Dependent<'_>> {
        if level > BASE_LEVEL {
            return Vec::new();
        }
        let comparison = self.comparison.get().expect("frames wait for this");
        let in_group = comparison.dependents(position).into_iter();
        let in_group =
            in_group.map(|(other, offsets)| (other as isize - position as isize, offsets));
        let later = self.later.get().filter(|_| level == BASE_LEVEL);
        let later = later.map(|later| later.dependents()).unwrap_or_default().into_iter();
        let later = later.map(|(distance, offsets)| (distance as isize, offsets));
        let frame = |distance| &*self.frames[index.saturating_add_signed(distance)];
        let all = in_group.chain(later);
        all.map(|(distance, offsets)| Dependent { frame: frame(distance), distance, offsets })
            .collect()
    }

    /// Removes noise from a frame with the help of others from the same scene, if there are some.
    /// `step` is the usual size of the steps between its levels, in samples with 8 bits.
    fn clean(
        &self,
        index: usize,
        position: usize,
        level: usize,
        step: f32,
        threads: &Threads,
    ) -> Option<Original> {
        let reach = cleaning_reach(self.settings.speed, level);
        if reach == 0 {
            return None;
        }
        let original = &self.frames[index];
        let mut before: Vec<&Original> = Vec::new();
        let mut is_first = original.starts_scene;
        for other in self.earlier.iter().chain(&self.frames[..index]).rev().take(reach) {
            if is_first {
                break;
            }
            is_first = other.starts_scene;
            before.push(other);
        }
        let reach_for_new = (level <= BASE_LEVEL).then(|| cleaning_reach(self.settings.speed, 0));
        let after = self.frames[index + 1..].iter().take_while(|other| !other.starts_scene);
        let after = after.take(if reach_for_new.is_some() { usize::MAX } else { reach });
        let others = [before, after.map(|other| &**other).collect()];
        let importance = &self.importance.get().expect("frames wait for this")[position];
        let mut dependents = importance.clone();
        // The frame itself does not count.
        dependents.data_mut().iter_mut().for_each(|count| *count -= 1.0);
        clean(original, Cleaning { others, reach, reach_for_new, dependents, step }, threads)
    }

    /// Whether a frame should use the tools for screen recordings. This looks at the frame as it was
    /// before noise was removed, because that can add new colors.
    fn is_screen(&self, index: usize, threads: &Threads) -> bool {
        let choice = self.settings.screen_content;
        choice.unwrap_or_else(|| has_sharp_shapes(&self.frames[index], threads))
    }

    /// Measures the noise in the scene of the first frame, if decoders should add it again.
    fn find_noise(&self, threads: &Threads) -> Option<Noise> {
        let amount = self.settings.film_grain;
        let count = self.frames.len().min(self.scene_length);
        // The first frame can be darker than those that follow.
        let mut places = vec![0, count / 2, count - 1];
        places.dedup();
        let frames: Vec<&Original> = places.iter().map(|&index| &*self.frames[index]).collect();
        (amount > 0).then(|| Noise::find(&frames, amount, threads))
    }

    /// A number that is different for frames close to each other. It must not be 0, because there
    /// would be no grain at all.
    fn grain_seed(&self, index: usize) -> u16 {
        ((self.first_number + index) as u16).wrapping_mul(7919).wrapping_add(1234).max(1)
    }

    /// Encodes the first frame without any others.
    fn encode_key_frame(&self, planned: &PlannedFrame, threads: &Threads) -> Encoded {
        let sequence = &self.sequence;
        let (mut quality, cleaned) = self.prepare(0, 0, 0, threads);
        quality.noise = self.find_noise(threads);
        let original = cleaned.as_ref().unwrap_or(&self.frames[0]);
        let is_screen = self.is_screen(0, threads);
        let superblock = self.sequence.superblock_size();
        let repeats = is_screen.then(|| Repeats::find(original, superblock, threads)).flatten();
        let header = FrameHeader {
            disable_frame_end_update_cdf: false,
            order_hint: order_hint(sequence, self.first_number),
            segmentation: segmentation(
                nearest_quantizer(self.step, sequence.info.bit_depth),
                quality.base,
                sequence.info.bit_depth,
            ),
            film_grain: FilmGrain { seed: self.grain_seed(0), ..FilmGrain::default() },
            screen_content: is_screen,
            intrabc: repeats.is_some(),
            quantization: quality.quantization(sequence),
            ..key_frame_header(sequence, original.picture.size, quality.base)
        };
        let sources = repeats.map_or(Sources::Nowhere, Sources::SameFrame);
        let (data, reference) = encode_frame(
            original,
            sequence,
            header,
            sources,
            &quality,
            self.settings.speed,
            threads,
        );
        let frame = shown_frame(&reference);
        let facts = facts(&data, &reference, 0);
        planned.store(reference, threads);
        (data, frame, facts)
    }

    /// Encodes a frame that is predicted from others.
    fn encode_inter_frame(&self, frame: InterFrame, threads: &Threads) -> Encoded {
        let references = frame.references.map(|planned| {
            planned.map(|planned| planned.stored().expect("frames wait for others").clone())
        });
        let (quality, cleaned) = self.prepare(frame.index, frame.index + 1, frame.level, threads);
        let sequence = &self.sequence;
        let original = cleaned.as_ref().unwrap_or(&self.frames[frame.index]);
        let order_hint = order_hint(sequence, self.first_number + frame.index);
        let order_hints = references
            .each_ref()
            .map(|frame| frame.as_ref().map_or(0, |frame| frame.reference.header.order_hint));
        // All frames up to the next key frame have the same grain, but each one with another seed.
        let mut known = references.iter().flatten();
        let grain = known.next().map(|frame| frame.reference.header.film_grain).unwrap_or_default();
        let is_later = |hint: u32| sequence.relative_distance(hint, order_hint) > 0;
        let header = FrameHeader {
            frame_type: FrameType::Inter,
            show_frame: frame.is_shown,
            showable_frame: true,
            error_resilient: false,
            disable_frame_end_update_cdf: false,
            integer_mv: false,
            order_hint,
            primary_ref: group::primary_reference(&references, frame.level),
            refresh: frame.refresh,
            ref_slots: frame.ref_slots,
            high_precision_mv: quality.base < 128,
            interpolation: None,
            motion_mode_switchable: true,
            ref_frame_mvs: true,
            order_hints,
            sign_bias: order_hints.map(is_later),
            segmentation: segmentation(
                nearest_quantizer(self.step, sequence.info.bit_depth),
                quality.base,
                sequence.info.bit_depth,
            ),
            reference_select: true,
            skip_mode: skip_mode_references(sequence, order_hint, &order_hints),
            warped_motion: true,
            film_grain: FilmGrain { seed: self.grain_seed(frame.index), ..grain },
            screen_content: self.is_screen(frame.index, threads),
            quantization: quality.quantization(sequence),
            ..key_frame_header(sequence, original.picture.size, quality.base)
        };
        // The first frame in the comparison is the one before the group.
        let motion = self.comparison.get().expect("frames wait for this").motion(frame.index + 1);
        let number = |index: usize| self.first_number + index - 1;
        let motion = motion.into_iter().map(|(index, motion)| (number(index), motion)).collect();
        let sources = Sources::OtherFrames(&references, motion);
        let (data, reference) = encode_frame(
            original,
            sequence,
            header,
            sources,
            &quality,
            self.settings.speed,
            threads,
        );
        let output = shown_frame(&reference);
        let facts = facts(&data, &reference, frame.level);
        if frame.refresh > 0 {
            frame.planned.store(reference, threads);
        }
        (data, output, facts)
    }
}

fn facts(data: &[u8], reference: &Reference, layer: usize) -> EncodedFrame {
    let quantizer = reference.header.quantization.base_index;
    EncodedFrame { layer, quantizer, size: data.len() }
}

/// What decoders show: a frame with its film grain.
fn shown_frame(reference: &Reference) -> Frame {
    let grain = &reference.header.film_grain;
    let picture = &reference.picture;
    let with_grain = grain.apply.then(|| Arc::new(with_grain(picture, grain)));
    Frame { picture: with_grain.unwrap_or_else(|| picture.clone()) }
}

impl Work {
    /// Waits until everything is encoded, and adds the packets. Gives the number of bytes without
    /// metadata, and with a guess for frames that were left out.
    pub fn finish(self, packets: &mut Vec<Packet>) -> usize {
        /// How large a frame that no others depend on is, compared with those of the level below.
        const LEAF_SIZE: f32 = 0.64;
        self.importance.finish();
        let mut size = 0;
        // The number of bytes and of frames on each level
        let mut levels = [(0, 0); 8];
        let (mut data, mut contents) = (Vec::new(), Vec::new());
        let mut metadata = self.metadata.into_iter();
        for part in self.parts {
            if data.is_empty() {
                write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
                data.extend_from_slice(&self.start);
            }
            let is_shown = !matches!(part, Part::Encoded(_, false));
            let metadata = if is_shown { metadata.next() } else { None }.unwrap_or_default();
            let frame = match part {
                Part::Encoded(job, is_shown) => {
                    let (new, frame, facts) = job.finish();
                    let level = &mut levels[facts.layer];
                    *level = (level.0 + new.len(), level.1 + 1);
                    contents.push(facts);
                    data.extend_from_slice(&metadata);
                    data.extend_from_slice(&new);
                    if !is_shown {
                        continue;
                    }
                    frame
                }
                Part::ShownAgain(frame, slot) => {
                    data.extend_from_slice(&metadata);
                    let header = headers::write_shown_again(slot);
                    write_obu(ObuKind::FrameHeader, &header, &mut data);
                    let stored = frame.stored().expect("the frame was encoded before");
                    shown_frame(&stored.reference)
                }
                Part::Skipped(level) => {
                    // Those of the level below have been encoded before.
                    let (bytes, count) = levels[level - 1];
                    size += (LEAF_SIZE * bytes as f32 / count.max(1) as f32) as usize;
                    continue;
                }
            };
            let (data, contents) = (std::mem::take(&mut data), std::mem::take(&mut contents));
            size += data.len() - metadata.len();
            packets.push(Packet { data, frame, contents });
        }
        size
    }
}
