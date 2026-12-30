//! Chooses the quality of a video that should have a certain size.
//!
//! A first pass encodes the video as fast as possible, only to see how much data its parts need. Then
//! the second pass knows which quality the whole video can have. It is the same for all scenes. So
//! hard scenes get much more data than easy ones, and no scene looks much worse than the others.
//!
//! While the second pass works, it compares the real sizes with the expected ones, and corrects the
//! quality a bit if needed.

use super::effort::FIRST_PASS;
use super::hdr;
use super::quality::step_size;
use super::zones::{quality_at, ZoneQuality};
use super::{Encoder, EncoderSettings, Progress};
use crate::error::EncodeError;
use crate::frame::Frame;
use std::fmt::{self, Display, Formatter};
use std::ops::Range;
use std::str::FromStr;

/// If the steps between levels are larger by a factor, sizes go down by this power of it. The first
/// number is for key frames, and the second one for groups of other frames. Both are the average of
/// many videos.
const POWERS: [f64; 2] = [0.57, 1.17];

/// The largest and the smallest steps between levels, in samples with 8 bits.
const STEPS: (f64, f64) = (0.5, 228.0);

/// How much data the parts of a video need. [`FirstPass`] finds this out, and
/// [`Encoder::with_analysis`] uses it to reach a bitrate.
///
/// To store it in a file, turn it into text with `to_string`, and back with `parse`.
#[derive(Clone, Debug, PartialEq)]
pub struct Analysis {
    /// The width and the height of the frames.
    size: (usize, usize),
    bits_per_second: u64,
    frame_rate: (u32, u32),
    sections: Vec<Measured>,
}

/// A key frame or a group of frames, and how much data it needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Measured {
    /// The number of the first frame.
    pub first: usize,
    /// The number of frames.
    pub count: usize,
    pub is_key: bool,
    /// The size of the steps between levels, in samples with 8 bits.
    pub step: f32,
    /// The number of bytes without metadata.
    pub size: f32,
}

impl Analysis {
    /// The number of frames in the video.
    pub fn frames(&self) -> usize {
        self.sections.last().map_or(0, |last| last.first + last.count)
    }

    /// The number of bits for each second of the video.
    pub fn bits_per_second(&self) -> u64 {
        self.bits_per_second
    }

    /// Chooses another bitrate. The result is a bit closer to it if the first pass knew it already.
    pub fn set_bits_per_second(&mut self, bits_per_second: u64) -> Result<(), EncodeError> {
        check_rate(bits_per_second, self.frame_rate)?;
        self.bits_per_second = bits_per_second;
        Ok(())
    }
}

/// The first line of the text for an analysis. The number changes with the format.
const TITLE: &str = "av1-tracer first pass 1";

impl Display for Analysis {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        writeln!(f, "{TITLE}")?;
        writeln!(f, "size {} {}", self.size.0, self.size.1)?;
        writeln!(f, "rate {} {}", self.frame_rate.0, self.frame_rate.1)?;
        writeln!(f, "bits {}", self.bits_per_second)?;
        // The number of frames, the size of the steps, and the number of bytes
        for section in &self.sections {
            let name = if section.is_key { "key" } else { "group" };
            writeln!(f, "{name} {} {} {}", section.count, section.step, section.size)?;
        }
        // Without this line, the end of the file is missing.
        writeln!(f, "end {}", self.frames())
    }
}

impl FromStr for Analysis {
    type Err = EncodeError;

    fn from_str(text: &str) -> Result<Self, EncodeError> {
        read_analysis(text).ok_or(EncodeError::Invalid("the result of the first pass is damaged"))
    }
}

fn read_analysis(text: &str) -> Option<Analysis> {
    fn number<T: FromStr>(text: Option<&str>) -> Option<T> {
        text?.parse().ok()
    }
    let mut lines = text.lines();
    if lines.next()?.trim_end() != TITLE {
        return None;
    }
    let mut fields = |name: &str| {
        let mut fields = lines.next()?.split_whitespace();
        (fields.next()? == name).then_some(fields)
    };
    let mut size = fields("size")?;
    let mut rate = fields("rate")?;
    let mut analysis = Analysis {
        size: (number(size.next())?, number(size.next())?),
        frame_rate: (number(rate.next())?, number(rate.next())?),
        bits_per_second: number(fields("bits")?.next())?,
        sections: Vec::new(),
    };
    check_rate(analysis.bits_per_second, analysis.frame_rate).ok()?;
    for line in lines {
        let mut fields = line.split_whitespace();
        let first = analysis.frames();
        let is_key = match fields.next()? {
            "key" => true,
            "group" => false,
            "end" => return (number(fields.next()) == Some(first)).then_some(analysis),
            _ => return None,
        };
        let count = number(fields.next()).filter(|&count| (1..=1000).contains(&count))?;
        let step = number(fields.next()).filter(|step| (0.1..1000.0).contains(step))?;
        let size = number(fields.next()).filter(|size| (0.0..1e12).contains(size))?;
        analysis.sections.push(Measured { first, count, is_key, step, size });
    }
    None
}

fn check_rate(bits_per_second: u64, frame_rate: (u32, u32)) -> Result<(), EncodeError> {
    if bits_per_second == 0 {
        return Err(EncodeError::Invalid("the bitrate must not be 0"));
    }
    if frame_rate.0 == 0 || frame_rate.1 == 0 {
        return Err(EncodeError::Invalid("a bitrate needs a frame rate"));
    }
    Ok(())
}

/// The number of bytes that each frame has on average.
fn frame_bytes(bits_per_second: u64, (numerator, denominator): (u32, u32)) -> f64 {
    bits_per_second as f64 / 8.0 * f64::from(denominator) / f64::from(numerator)
}

/// Looks at a video to find out how it can reach a bitrate.
///
/// This takes about 0.7 times as long as to encode the video with the highest speed, whatever the
/// speed in the settings is.
///
/// ```
/// use av1_tracer::{ChromaLayout, ColorInfo, Encoder, EncoderSettings, FirstPass, Frame};
///
/// let samples = [128_u8; 64 * 48];
/// let (layout, color) = (ChromaLayout::Monochrome, ColorInfo::default());
/// let frame = Frame::new(64, 48, 8, layout, color, &[&samples])?;
/// let settings = EncoderSettings::default();
///
/// // 500 kb/s, and 24 frames per second
/// let mut first_pass = FirstPass::new(settings.clone(), 500_000, (24, 1))?;
/// for _ in 0..10 {
///     first_pass.add(&frame)?;
/// }
/// let analysis = first_pass.finish()?;
///
/// // The second pass needs the same frames again.
/// let mut encoder = Encoder::with_analysis(settings, &analysis)?;
/// let mut packets = Vec::new();
/// for _ in 0..10 {
///     packets.extend(encoder.encode(&frame)?);
/// }
/// packets.extend(encoder.finish()?);
/// # assert_eq!(packets.len(), 10);
/// # Ok::<(), av1_tracer::EncodeError>(())
/// ```
pub struct FirstPass {
    encoder: Encoder,
    size: (usize, usize),
    bits_per_second: u64,
    frame_rate: (u32, u32),
}

impl FirstPass {
    /// Prepares to look at a video. The settings must be the same as those for the second pass, but
    /// the speed can be different. The quantizer does not matter.
    pub fn new(
        settings: EncoderSettings,
        bits_per_second: u64,
        frame_rate: (u32, u32),
    ) -> Result<Self, EncodeError> {
        check_rate(bits_per_second, frame_rate)?;
        // Mistakes in these should not show up only in the second pass.
        let mut encoder = Encoder::new(settings)?;
        encoder.settings.speed = FIRST_PASS;
        encoder.settings.film_grain = 0;
        // Metadata has the same size at all qualities, so it only leaves less for the frames.
        let bytes = frame_bytes(bits_per_second, frame_rate);
        let bytes = (bytes - hdr::average_size(&encoder.settings)).max(1.0);
        encoder.rate = Rate::Measured(Vec::new(), bytes);
        Ok(FirstPass { encoder, size: (0, 0), bits_per_second, frame_rate })
    }

    /// Looks at the next frame. All frames need the same size and format.
    pub fn add(&mut self, frame: &Frame) -> Result<(), EncodeError> {
        self.size = (frame.width(), frame.height());
        self.encoder.encode(frame).map(|_| ())
    }

    /// Gives the result after the last frame.
    pub fn finish(mut self) -> Result<Analysis, EncodeError> {
        self.encoder.finish()?;
        let Rate::Measured(sections, _) = self.encoder.rate else {
            unreachable!("the first pass measures");
        };
        let FirstPass { size, bits_per_second, frame_rate, .. } = self;
        Ok(Analysis { size, bits_per_second, frame_rate, sections })
    }

    /// Counts the frames. Another thread can look at it.
    pub fn progress(&self) -> Progress {
        self.encoder.progress()
    }
}

/// How to choose the quality of the parts of a video.
pub(super) enum Rate {
    /// The quantizer in the settings says it.
    Constant,
    /// This is the first pass for a number of bytes for each frame on average, and has measured
    /// these sections so far.
    Measured(Vec<Measured>, f64),
    Planned(Box<Budget>),
}

impl Rate {
    pub fn new(settings: &EncoderSettings, analysis: &Analysis) -> Self {
        Rate::Planned(Box::new(Budget::new(settings, analysis)))
    }

    /// Whether to leave out frames that no others depend on.
    pub fn skips_leaves(&self) -> bool {
        matches!(self, Rate::Measured(..))
    }

    pub fn is_constant(&self) -> bool {
        matches!(self, Rate::Constant)
    }

    /// Chooses the size of the steps between levels for the next section, in samples with 8 bits.
    /// `known` is the number of frames whose sizes may be used. This does not depend on how many
    /// threads there are, so that the result does not either.
    pub fn choose_step(
        &mut self,
        settings: &EncoderSettings,
        bit_depth: u8,
        size: (usize, usize),
        next: Next,
        known: usize,
    ) -> Result<f32, EncodeError> {
        if matches!(self, Rate::Planned(budget) if budget.size != size) {
            return Err(OTHER_VIDEO);
        }
        let zone = quality_at(&settings.zones, next.first);
        if let Some(ZoneQuality::Quantizer(quantizer)) = zone {
            if let Rate::Planned(budget) = self {
                budget.expect(next, step_size(quantizer, bit_depth))?;
            }
            return Ok(step_size(quantizer, bit_depth));
        }
        let usual = match self {
            Rate::Constant => step_size(settings.quantizer, bit_depth),
            Rate::Measured(sections, bytes) => {
                guess_step(settings, sections, *bytes, size, known) as f32
            }
            Rate::Planned(budget) => budget.usual_step(known) as f32,
        };
        // Without this, rounding could change the quantizer.
        let step = match zone {
            None => usual,
            Some(_) => (f64::from(usual) / share(zone)).clamp(STEPS.0, STEPS.1) as f32,
        };
        if let Rate::Planned(budget) = self {
            budget.expect(next, step)?;
        }
        Ok(step)
    }

    /// Takes note of the real size of a section.
    pub fn add(&mut self, section: Measured) {
        match self {
            Rate::Constant => {}
            Rate::Measured(sections, _) => sections.push(section),
            Rate::Planned(budget) => budget.done.push(section),
        }
    }

    /// Makes sure that the second pass has seen all frames of the first one.
    pub fn check_end(&self, count: usize) -> Result<(), EncodeError> {
        match self {
            Rate::Planned(budget) if budget.frames != count => Err(OTHER_VIDEO),
            _ => Ok(()),
        }
    }
}

const OTHER_VIDEO: EncodeError =
    EncodeError::Invalid("the first pass had another video or other settings");

/// The frames of the next section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Next {
    pub first: usize,
    pub count: usize,
    pub is_key: bool,
}

/// By how much the usual steps are divided in a zone.
fn share(zone: Option<ZoneQuality>) -> f64 {
    match zone {
        Some(ZoneQuality::Percent(percent)) => f64::from(percent) / 100.0,
        _ => 1.0,
    }
}

/// Finds the largest number for which a falling function is at least `wanted`.
fn solve(wanted: f64, size: impl Fn(f64) -> f64) -> f64 {
    let (mut low, mut high) = (STEPS.0.ln(), STEPS.1.ln());
    for _ in 0..30 {
        let middle = (low + high) / 2.0;
        if size(middle.exp()) > wanted {
            low = middle;
        } else {
            high = middle;
        }
    }
    low.exp()
}

/// Chooses the steps for the first pass, so that they are close to those of the second one. Then it
/// matters less that sizes do not follow the steps in the same way in all videos.
fn guess_step(
    settings: &EncoderSettings,
    sections: &[Measured],
    frame_bytes: f64,
    (width, height): (usize, usize),
    known: usize,
) -> f64 {
    /// So many frames count as much as the guess for the start.
    const START: f64 = 4.0;
    /// So many frames share the data of a key frame, if the scene does not end before that.
    const SCENE: usize = 120;
    // Usual videos need about 0.1 bits per pixel with these steps.
    let bits = frame_bytes * 8.0 / (width * height) as f64;
    let start = (14.0 / (bits / 0.1).powf(0.85)).clamp(2.0, 100.0);
    let mut sums = [0.0, START * frame_bytes * start.powf(POWERS[1])];
    let mut frames = START;
    let end = sections.partition_point(|section| section.first + section.count <= known);
    let sections = &sections[..end];
    let last_key = sections.iter().rposition(|section| section.is_key).unwrap_or(0);
    for (i, section) in sections.iter().enumerate() {
        let zone = quality_at(&settings.zones, section.first);
        if matches!(zone, Some(ZoneQuality::Quantizer(_))) {
            continue;
        }
        let kind = section.kind();
        let mut size = f64::from(section.size);
        if i == last_key && section.is_key {
            size *= ((known - section.first) as f64 / SCENE as f64).min(1.0);
        }
        sums[kind] += size * (f64::from(section.step) * share(zone)).powf(POWERS[kind]);
        frames += section.count as f64;
    }
    solve(frames * frame_bytes, |step| {
        sums[0] * step.powf(-POWERS[0]) + sums[1] * step.powf(-POWERS[1])
    })
}

/// What a part of a video needs. The first number is for key frames, and the second one for groups.
#[derive(Clone, Copy, Default)]
struct Needs {
    /// The number of bytes if the usual steps have the size 1.
    usual: [f64; 2],
    /// The number of bytes in zones with their own quantizer.
    fixed: [f64; 2],
}

impl Needs {
    /// Adds other needs, times one factor for key frames and one for groups.
    fn add(&mut self, other: &Needs, factors: [f64; 2]) {
        for (kind, factor) in factors.into_iter().enumerate() {
            self.usual[kind] += other.usual[kind] * factor;
            self.fixed[kind] += other.fixed[kind] * factor;
        }
    }

    /// The number of bytes if the usual steps have a certain size.
    fn size(&self, step: f64) -> f64 {
        let size = |kind: usize| self.usual[kind] * step.powf(-POWERS[kind]) + self.fixed[kind];
        size(0) + size(1)
    }
}

/// What the second pass knows about the video.
pub(super) struct Budget {
    /// The width and the height of the frames.
    size: (usize, usize),
    /// What the first pass has found out.
    sections: Vec<Measured>,
    /// The first section of each scene, and the number of all sections.
    scenes: Vec<usize>,
    /// The number of frames in the video.
    frames: usize,
    /// The number of bytes that the video should have without metadata.
    wanted: f64,
    /// What all sections from each one on need.
    rest: Vec<Needs>,
    /// The number of bytes that are expected from each section that has started.
    expected: Vec<f64>,
    /// The sections that are ready.
    done: Vec<Measured>,
}

impl Budget {
    fn new(settings: &EncoderSettings, analysis: &Analysis) -> Self {
        // Slower speeds need less data for the same quality.
        let ratios = SPEED_RATIOS[usize::from(settings.speed)];
        let mut sections = analysis.sections.clone();
        sections.iter_mut().for_each(|section| section.size *= ratios[section.kind()]);
        let frames = analysis.frames();
        let starts = 1..sections.len();
        let mut scenes = vec![0];
        scenes.extend(starts.filter(|&i| sections[i].is_key));
        scenes.push(sections.len());
        let mut rest = vec![Needs::default(); sections.len() + 1];
        for (i, section) in sections.iter().enumerate().rev() {
            let mut needs = rest[i + 1];
            let zone = quality_at(&settings.zones, section.first);
            let kind = section.kind();
            match zone {
                // The depth makes hardly any difference.
                Some(ZoneQuality::Quantizer(quantizer)) => {
                    needs.fixed[kind] += section.size_with(step_size(quantizer, 10));
                }
                _ => {
                    let step = f64::from(section.step) * share(zone);
                    needs.usual[kind] += f64::from(section.size) * step.powf(POWERS[kind]);
                }
            }
            rest[i] = needs;
        }
        let wanted = frame_bytes(analysis.bits_per_second, analysis.frame_rate) * frames as f64;
        Budget {
            size: analysis.size,
            sections,
            scenes,
            frames,
            wanted: wanted - hdr::size(settings, frames) as f64,
            rest,
            expected: Vec::new(),
            done: Vec::new(),
        }
    }

    /// Finds the steps for the usual frames from now on.
    fn usual_step(&self, known: usize) -> f64 {
        /// How much the steps may differ from those that are right for the whole video. A size that
        /// is exact is not worth more than that.
        const TOLERANCE: f64 = 1.2;
        let done = self.done.partition_point(|section| section.first + section.count <= known);
        let started = self.expected.len().min(self.sections.len());
        let (scenes, usual) = self.compare(done);
        let ratios = |scene: usize| scenes.get(scene).copied().unwrap_or(usual);
        // What the whole video needs, and what the part from now on needs
        let (mut whole, mut rest) = (Needs::default(), Needs::default());
        for scene in 0..scenes.len() {
            let sections = self.scenes[scene]..self.scenes[scene + 1];
            whole.add(&self.needs(sections.clone()), ratios(scene));
            rest.add(&self.needs(sections.start.max(started)..sections.end), ratios(scene));
        }
        let others = self.scenes[scenes.len()];
        whole.add(&self.needs(others..self.sections.len()), usual);
        rest.add(&self.needs(others.max(started)..self.sections.len()), usual);

        let mut used: f64 = self.done[..done].iter().map(|section| f64::from(section.size)).sum();
        for i in done..started {
            let scene = self.scenes.partition_point(|&start| start <= i) - 1;
            used += self.expected[i] * ratios(scene)[self.sections[i].kind()];
        }
        let right = solve(self.wanted, |step| whole.size(step));
        let exact = solve(self.wanted - used, |step| rest.size(step));
        exact.clamp(right / TOLERANCE, right * TOLERANCE)
    }

    /// Compares the real sizes of the first sections with the expected ones, for key frames and for
    /// groups. The first result is for the scenes where some of them are, and the second one for all
    /// others.
    fn compare(&self, done: usize) -> (Vec<[f64; 2]>, [f64; 2]) {
        /// So many scenes count for the expected sizes.
        const TRUST: f64 = 2.0;
        /// Parts that need much less than this share of the average data say nothing about others.
        const SMALL: f64 = 0.1;
        let small = SMALL * self.wanted / self.frames as f64;
        // The logarithm of the ratio of each scene, and how much is known about it
        let mut scenes = Vec::new();
        let (mut sums, mut weights) = ([0.0; 2], [TRUST; 2]);
        for scene in self.scenes.windows(2).take_while(|scene| scene[0] < done) {
            let (mut real, mut expected, mut counts) = ([1.0; 2], [1.0; 2], [0.0; 2]);
            for i in scene[0]..scene[1].min(done) {
                let kind = self.done[i].kind();
                let small = small * self.done[i].count as f64;
                real[kind] += f64::from(self.done[i].size) + small;
                expected[kind] += self.expected[i] + small;
                counts[kind] += 1.0;
            }
            let found = [0, 1].map(|kind| {
                let ratio = real[kind] / expected[kind];
                // The sections of a scene are often wrong in the same way.
                (ratio.ln(), counts[kind] / (counts[kind] + 1.0))
            });
            for (kind, (ratio, weight)) in found.into_iter().enumerate() {
                sums[kind] += ratio * weight;
                weights[kind] += weight;
            }
            scenes.push(found);
        }
        let usual = [0, 1].map(|kind| sums[kind] / weights[kind]);
        let mix = |found: [(f64, f64); 2]| {
            [0, 1].map(|kind| {
                let (ratio, weight) = found[kind];
                (ratio * weight + usual[kind] * (1.0 - weight)).exp()
            })
        };
        (scenes.into_iter().map(mix).collect(), usual.map(f64::exp))
    }

    /// What some of the sections need.
    fn needs(&self, sections: Range<usize>) -> Needs {
        let mut needs = Needs::default();
        if sections.start < sections.end {
            needs.add(&self.rest[sections.start], [1.0; 2]);
            needs.add(&self.rest[sections.end], [-1.0; 2]);
        }
        needs
    }

    /// Takes note of the steps for the next section.
    fn expect(&mut self, next: Next, step: f32) -> Result<(), EncodeError> {
        let section = self.sections.get(self.expected.len()).ok_or(OTHER_VIDEO)?;
        let known = Next { first: section.first, count: section.count, is_key: section.is_key };
        if known != next {
            return Err(OTHER_VIDEO);
        }
        self.expected.push(section.size_with(step));
        Ok(())
    }
}

impl Measured {
    /// The place of its numbers: 0 for key frames, and 1 for groups.
    fn kind(&self) -> usize {
        usize::from(!self.is_key)
    }

    /// Guesses the size for other steps.
    fn size_with(&self, step: f32) -> f64 {
        let ratio = f64::from(step / self.step);
        f64::from(self.size) * ratio.powf(-POWERS[self.kind()])
    }
}

/// How large key frames and groups of each speed are compared with those of the first pass, if the
/// steps are the same.
const SPEED_RATIOS: [[f32; 2]; 11] = [
    [0.945, 0.735],
    [0.95, 0.745],
    [0.955, 0.755],
    [0.96, 0.765],
    [0.97, 0.775],
    [0.975, 0.78],
    [0.98, 0.795],
    [0.985, 0.815],
    [0.995, 0.825],
    [0.995, 0.86],
    [0.99, 0.94],
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::zones::Zone;

    /// A video with some scenes. Each one starts with a key frame, and its groups have 16 frames.
    fn analysis(bits_per_second: u64) -> Analysis {
        let mut sections = Vec::new();
        let mut first = 0;
        for scene in 0..6 {
            for i in 0..5 + scene {
                let (count, size) = if i == 0 { (1, 9000.0) } else { (16, 3000.5) };
                let size = size * (1 + scene % 3) as f32;
                sections.push(Measured { first, count, is_key: i == 0, step: 14.25, size });
                first += count;
            }
        }
        Analysis { size: (640, 360), bits_per_second, frame_rate: (24000, 1001), sections }
    }

    /// Plays the second pass. `real` says how large each section gets compared with what is
    /// expected. Gives the steps, and the real size compared with the wanted one.
    fn play(
        settings: &EncoderSettings,
        analysis: &Analysis,
        real: impl Fn(usize) -> f64,
    ) -> (Vec<f32>, f64) {
        let mut rate = Rate::new(settings, analysis);
        let (mut steps, mut sum) = (Vec::new(), 0.0);
        for (i, section) in analysis.sections.iter().enumerate() {
            let &Measured { first, count, is_key, .. } = section;
            let next = Next { first, count, is_key };
            let known = first.saturating_sub(32);
            let step = rate.choose_step(settings, 10, analysis.size, next, known).unwrap();
            let Rate::Planned(budget) = &rate else { unreachable!() };
            let size = (budget.expected[i] * real(i)) as f32;
            rate.add(Measured { step, size, ..*section });
            steps.push(step);
            sum += f64::from(size);
        }
        assert_eq!(rate.check_end(analysis.frames()), Ok(()));
        assert!(rate.check_end(analysis.frames() + 1).is_err());
        let wanted = frame_bytes(analysis.bits_per_second, analysis.frame_rate);
        (steps, sum / wanted / analysis.frames() as f64)
    }

    #[test]
    fn text_keeps_everything() {
        let analysis = analysis(500_000);
        let text = analysis.to_string();
        assert_eq!(text.parse(), Ok(analysis.clone()));
        assert_eq!(text.replace('\n', "\r\n").parse(), Ok(analysis));
        // Damaged files give errors. Only the last line break does not matter.
        for end in 0..text.len() - 1 {
            assert!(text[..end].parse::<Analysis>().is_err(), "{end}");
        }
        for (from, to) in [
            ("pass 1", "pass 2"),
            ("rate 24000", "rate 0"),
            ("bits 500000", "bits 0"),
            ("key 1", "key 0"),
            ("14.25", "NaN"),
            ("9000", "-1"),
            ("group", "groups"),
        ] {
            assert!(text.replacen(from, to, 1).parse::<Analysis>().is_err(), "{to}");
        }
    }

    /// If all is as expected, the whole video has the same quality.
    #[test]
    fn quality_stays_the_same() {
        let settings = EncoderSettings::default();
        let mut last = f32::INFINITY;
        for bits in [100_000, 300_000, 2_000_000] {
            let (steps, size) = play(&settings, &analysis(bits), |_| 1.0);
            assert!((size - 1.0).abs() < 1e-3, "{size}");
            assert!(steps.iter().all(|step| (step / steps[0] - 1.0).abs() < 1e-3), "{steps:?}");
            assert!(steps[0] < last);
            last = steps[0];
        }
    }

    #[test]
    fn wrong_guesses_are_corrected() {
        let settings = EncoderSettings::default();
        let analysis = analysis(300_000);
        for real in [0.8, 1.25] {
            let (steps, size) = play(&settings, &analysis, |_| real);
            assert!((size - 1.0).abs() < 0.03, "{size}");
            let range = steps.iter().fold((f32::MAX, 0.0f32), |(a, b), &v| (a.min(v), b.max(v)));
            assert!(range.1 < 1.5 * range.0, "{steps:?}");
        }
        // Errors in both directions make up for each other.
        let (_, size) = play(&settings, &analysis, |i| if i % 2 == 0 { 0.8 } else { 1.2 });
        assert!((size - 1.0).abs() < 0.03, "{size}");
    }

    /// Black frames have the same size at all qualities. This does not mean that others need less
    /// data than expected.
    #[test]
    fn tiny_parts_do_not_matter() {
        let mut analysis = analysis(300_000);
        let tiny = 1..4;
        analysis.sections[tiny.clone()].iter_mut().for_each(|section| section.size = 100.0);
        let real = |i| if tiny.contains(&i) { 0.2 } else { 1.0 };
        let (steps, size) = play(&EncoderSettings::default(), &analysis, real);
        assert!((size - 1.0).abs() < 0.03, "{size}");
        assert!(steps.iter().all(|step| (step / steps[0] - 1.0).abs() < 0.08), "{steps:?}");
    }

    /// The rest of the video makes up for zones.
    #[test]
    fn zones_are_part_of_the_size() {
        let analysis = analysis(300_000);
        let play_with = |quality| {
            let zones = vec![Zone { first: 65, last: 65 + 80, quality }];
            play(&EncoderSettings { zones, ..Default::default() }, &analysis, |_| 1.0)
        };
        let (usual, _) = play(&EncoderSettings::default(), &analysis, |_| 1.0);
        let (steps, size) = play_with(ZoneQuality::Percent(200));
        assert!((size - 1.0).abs() < 1e-3, "{size}");
        assert!(steps[0] > usual[0] && (steps[0] / steps[6] - 2.0).abs() < 1e-3, "{steps:?}");
        let (steps, size) = play_with(ZoneQuality::Quantizer(9));
        assert!((size - 1.0).abs() < 1e-3, "{size}");
        assert_eq!(steps[6], step_size(9, 10));
        assert!(steps[0] > usual[0] && (steps[0] / steps[1] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn other_videos_are_found() {
        let settings = EncoderSettings::default();
        let analysis = analysis(300_000);
        let start = |size, next| {
            Rate::new(&settings, &analysis).choose_step(&settings, 10, size, next, 0).is_ok()
        };
        let key = Next { first: 0, count: 1, is_key: true };
        assert!(start((640, 360), key));
        assert!(!start((640, 480), key));
        assert!(!start((640, 360), Next { count: 2, ..key }));
        assert!(!start((640, 360), Next { is_key: false, ..key }));
    }
}
