//! How much time the encoder takes to make files small.

use crate::block::mode;
use crate::header::{ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME, LAST_FRAME};

/// The highest speed. The lowest one is 0.
pub(super) const FASTEST: u8 = 10;

/// The speed of the first pass, which only finds out how much data a video needs. It is the highest
/// one, but does even less for frames with reference frames.
pub(super) const FIRST_PASS: u8 = FASTEST + 1;

/// The speed without a choice.
pub(crate) const DEFAULT_SPEED: u8 = 2;

/// The kinds of frames, which need different amounts of effort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// An image that is not part of a video.
    Image,
    /// An image where blocks can have a palette, but few of them will. This is a flat drawing, or a
    /// photo of the stars.
    Drawing,
    /// An image or a key frame where blocks can have a palette, and maybe be copied from other
    /// places. This is most often text.
    Screenshot,
    /// A frame of a video that can only be predicted from itself.
    KeyFrame,
    /// A frame that can be predicted from others.
    InterFrame,
    /// The same, but no others are predicted from this one.
    LeafFrame,
}

impl Kind {
    /// Whether the ways to divide squares are guessed like in images.
    pub fn is_image(self) -> bool {
        matches!(self, Kind::Image | Kind::Drawing | Kind::Screenshot)
    }
}

/// Which motion that is already known from the blocks around a block, or from the whole frame, is
/// tried for each reference frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KnownMotion {
    All,
    /// No vectors that are close to others.
    Different,
    /// Only the first two of these vectors, and the motion of the whole frame if it is more than a
    /// vector.
    Few,
}

/// When to try the average of the two closest frames without any further details for a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SkipMode {
    Always,
    /// If its estimate is lower than that of all other ways.
    IfBest,
    Never,
}

/// What the search for the best way to encode a frame looks at. The more this is, the smaller the
/// files are, and the longer it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Effort {
    pub kind: Kind,
    /// How much it has to be worth to try a square as a single block, to split it into quarters, and
    /// to split it into two halves. In videos, the last one is for all ways but quarters. These are
    /// logarithms.
    pub whole: f32,
    pub quarters: f32,
    pub halves: f32,
    /// If the first parts of a square leave less than this of what the others will probably cost,
    /// the search gives up on this way to split the square. With 0, it only does so if nothing is
    /// left at all.
    pub reserve: f32,
    /// Whether to split a square into three or four parts that are not all squares.
    pub uneven_parts: Rule,
    /// The modes for a quick look at each square before the search.
    pub drafted_modes: &'static [u8],
    /// A superblock of 128x128 samples does not need a search if it costs less than this as a single
    /// block with the motion of its neighbors, and without coefficients.
    pub enough: f32,

    /// Whether to encode a block that will probably cost more than the other ways to split a square
    /// have left for it.
    pub blocks: Rule,
    /// The names of the reference frames that are used, if some of them come after the frame.
    pub references: &'static [i8],
    /// Which of the reference frames that are good for a square are also likely for its parts.
    pub likely_references: Rule,
    /// Which reference frames are combined with others.
    pub combined_references: Rule,
    /// Whether these combinations can have a new vector for one frame and a known one for the
    /// other.
    pub mixed_pairs: bool,
    pub known_motion: KnownMotion,
    /// For which reference frames to look for a vector between the samples.
    pub motion: Rule,
    /// How far from the best vector to look for a better one, step by step, in units of 1/8 sample.
    /// The first list is for the best reference frame, and the second one for all others.
    pub motion_rings: [&'static [i16]; 2],
    /// Whether to look for better vectors for the best pair of reference frames.
    pub pair_motion: Rule,
    /// How often this improves both of them, and the same distances.
    pub pair_rounds: usize,
    pub pair_rings: &'static [i16],
    /// For which ways to predict a block to compare all filters, and all motion modes.
    pub filters: Rule,
    pub motion_modes: Rule,
    /// Which ways are measured with a transform, and then used to encode the block.
    pub measured_ways: Rule,
    pub tried_ways: Rule,
    pub skip_mode: SkipMode,
    /// Whether to predict a block from the samples around it in frames with reference frames.
    pub intra: Rule,
    /// This also needs differences after the best prediction from other frames that are at least
    /// so large compared with the contrast in the block, see `Contrasts::deviation`.
    pub intra_differences: f32,

    /// For predictions from the same frame: whether samples can be predicted from others in the same
    /// block.
    pub filter_intra: bool,
    /// Which luma modes are measured after looking at the estimates.
    pub measured_modes: Rule,
    /// Which of these are tried then, and for which of them all sizes of transforms.
    pub tried_modes: Rule,
    pub other_sizes: Rule,
    /// Whether to try transforms that are smaller by one step, and by two.
    pub sizes: [Rule; 2],
    /// For how many directions of luma those that are close to them are compared too. If there are
    /// none, only every second direction is compared at first, and then the two next to the best one.
    pub luma_directions: usize,
    /// The color modes that are compared besides that of luma.
    pub compared_color_modes: &'static [u8],
    /// Which of them are tried after looking at the estimates, besides the prediction from luma.
    pub color_modes: Rule,
    /// How often to improve how strongly color follows luma. If this is not zero, more directions
    /// are looked at too.
    pub color_rounds: usize,
    /// Without any loss: the other angles of directional modes that are compared, and how far from
    /// the likely strength to look for a better one when color follows luma.
    pub lossless_angles: &'static [i8],
    pub lossless_alphas: i8,
    /// Up to which size to split squares into halves, as a logarithm, and whether to split them into
    /// parts that are not all squares.
    pub lossless_halves: usize,
    pub lossless_uneven: bool,
    /// How many places to copy a block from are tried without any loss.
    pub lossless_copies: usize,
    /// The luma and the color modes that are tried if transforms leave the samples as they are.
    pub sample_modes: [&'static [u8]; 2],
    /// How often luma transforms can be split then.
    pub sample_splits: usize,
    /// The number of palettes that are tried.
    pub tried_palettes: usize,

    /// Which types of transforms are tried for the final choice after looking at the estimates.
    pub tried_types: Rule,
    /// The number of types that are tried when ways to predict a block are compared.
    pub measured_types: usize,
    /// Whether there is a choice of types if the block is predicted from other frames.
    pub inter_types: bool,
    /// Whether to split transforms of blocks that are predicted from other frames, for the first
    /// and the second time.
    pub splits: [Rule; 2],
    /// Whether to guess first which of these splits help, and to try only what is not clear then.
    pub guesses_splits: bool,
    /// Whether to find the errors of these blocks by comparing the samples that the decoder will
    /// get. Otherwise only those of the prediction are exact.
    pub exact_errors: bool,
    /// Whether the costs of bits follow the probabilities, which adapt to what has been decided.
    /// Otherwise they stay the same in each row of superblocks.
    pub adapts: bool,

    /// To choose the levels of the deblocking filter, one of so many rows of superblocks is
    /// filtered.
    pub level_rows: usize,
    /// How close the levels are at the end.
    pub level_step: usize,
    /// Whether to look for better levels for each superblock then. This only pays off where other
    /// frames show the same again.
    pub level_changes: bool,
    /// To choose the strengths of the directional filter, one of so many blocks is filtered. This
    /// is 1, 2, 4 or 8.
    pub direction_blocks: usize,
    /// Whether to find the best strengths for color too. Otherwise they depend on those for luma.
    pub color_strengths: bool,
    /// Whether to use the filters that bring the parts of a frame closer to the source.
    pub restoration: bool,
}

/// The names of all reference frames that a frame can have.
pub(super) const ALL_REFERENCES: [i8; 7] = [1, 2, 3, 4, 5, 6, 7];

/// All modes that predict a block from the samples around it, from `mode::DC` to `mode::PAETH`.
const ALL_MODES: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

/// The most important ones of them.
const COMMON_MODES: [u8; 5] = [mode::DC, mode::V, mode::H, mode::SMOOTH, mode::PAETH];

/// Those that do not need the samples behind the corners of a transform.
const SAMPLE_MODES: [u8; 7] =
    [mode::DC, mode::V, mode::H, mode::PAETH, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H];

/// Tells whether something is worth its time.
///
/// The more a block costs for each sample, the more there is to save. So what helps in one place
/// can be a waste of time in others, above all where nothing moves. And a way that already looks
/// worse than others rarely turns out to be the best one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Rule {
    /// What the logarithm of the cost for each sample must be at least, for the best way.
    lowest: f32,
    /// How much this rises for each better way there is.
    rank: f32,
    /// How much it rises for an estimate that is twice as high as that of the best way.
    distance: f32,
    /// The largest number of ways.
    count: usize,
}

/// What it brings to try something in relation to the time that it takes, as a logarithm.
#[derive(Clone, Copy)]
struct Gain {
    /// For blocks that cost one unit for each sample.
    base: f32,
    /// How much it grows if the cost is twice as high.
    growth: f32,
    rank: f32,
    distance: f32,
}

impl Rule {
    fn new(gain: Gain, price: f32, count: usize) -> Self {
        Rule {
            lowest: (price - gain.base) / gain.growth,
            rank: gain.rank / gain.growth,
            distance: gain.distance,
            count,
        }
    }

    /// The highest estimate that a way may have to be worth its time. `rank` is the number of ways
    /// that are better, and `lowest` the estimate of the best one.
    pub fn limit(&self, rank: usize, lowest: f32, samples: usize) -> f32 {
        if rank >= self.count {
            return f32::NEG_INFINITY;
        }
        let worth = logarithm(lowest / samples as f32) - self.lowest - self.rank * rank as f32;
        lowest * (1.0 + worth / self.distance)
    }

    /// Whether it is worth its time to do something for a block with a certain cost.
    pub fn allows(&self, cost: f32, samples: usize) -> bool {
        self.count > 0 && logarithm(cost / samples as f32) > self.lowest
    }
}

/// How the noise of a frame is removed with the help of those around it.
#[derive(Clone, Copy)]
pub(super) struct Cleaning {
    /// So many frames before and after it help.
    pub reach: usize,
    /// How far from the best vector to look for a better one, step by step, in units of 1/8 sample.
    pub rings: &'static [i16],
}

impl Cleaning {
    pub fn new(speed: u8) -> Self {
        match speed {
            0..8 => Cleaning { reach: 3, rings: &[4, 1] },
            8 => Cleaning { reach: 2, rings: &[2] },
            _ => Cleaning { reach: 1, rings: &[2] },
        }
    }
}

/// The base 2 logarithm of a positive number. It is close enough for decisions, and the same on all
/// systems.
pub(super) fn logarithm(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = (bits >> 23) as f32 - 127.0;
    let rest = f32::from_bits(bits & 0x7f_ffff | 0x3f80_0000) - 1.0;
    exponent + rest * (1.342 - 0.342 * rest)
}

/// How much something has to bring for its time at one of the speeds. These are all logarithms.
#[derive(Clone, Copy, Debug)]
struct Prices {
    /// For everything but the ways to divide squares
    usual: f32,
    /// For trying a square as a single block, for splitting it into quarters, and for splitting it
    /// into halves. Images and videos have their own scales for these.
    whole: f32,
    quarters: f32,
    halves: f32,
}

const fn prices(usual: f32, whole: f32, quarters: f32, halves: f32) -> Prices {
    Prices { usual, whole, quarters, halves }
}

/// The prices for each kind of frame. The first ones are for the lowest speed.
const IMAGES: [Prices; 11] = [
    prices(-4.0, -20.0, -7.0, -7.5),
    prices(-2.4, -5.0, -5.2, -6.0),
    prices(-1.8, -4.1, -4.3, -5.0),
    prices(-0.7, -3.7, -4.1, -4.3),
    prices(0.2, -3.3, -3.9, -3.7),
    prices(1.2, -3.0, -3.7, -3.2),
    prices(2.2, -3.1, -3.4, -2.8),
    prices(3.2, -3.2, -3.1, -2.5),
    prices(4.1, -3.2, -2.9, -2.2),
    prices(4.1, -3.3, -2.2, -2.1),
    prices(5.0, -3.3, -1.4, -1.6),
];
const DRAWINGS: [Prices; 11] = [
    prices(-4.0, -20.0, -9.0, -11.0),
    prices(-2.6, -7.5, -6.2, -8.5),
    prices(-2.2, -6.0, -4.6, -7.4),
    prices(-1.8, -5.1, -4.3, -6.2),
    prices(-1.2, -4.3, -4.0, -5.0),
    prices(-0.4, -3.6, -3.8, -4.0),
    prices(0.6, -3.6, -3.5, -3.4),
    prices(1.0, -3.5, -3.2, -2.8),
    prices(1.3, -3.5, -3.0, -2.3),
    prices(1.8, -3.0, -2.6, -1.6),
    prices(2.6, -3.0, -1.8, -1.0),
];
const SCREENSHOTS: [Prices; 11] = [
    prices(-4.0, -20.0, -11.0, -11.0),
    prices(-3.7, -7.0, -7.5, -8.5),
    prices(-3.3, -4.6, -6.0, -6.5),
    prices(-1.4, -4.3, -5.5, -5.9),
    prices(0.3, -4.1, -5.0, -5.2),
    prices(1.8, -3.9, -4.5, -4.6),
    prices(3.3, -3.7, -4.0, -4.2),
    prices(4.7, -3.5, -3.6, -3.8),
    prices(5.9, -3.4, -3.2, -3.4),
    prices(5.9, -3.0, -2.6, -2.6),
    prices(8.4, -3.0, -2.2, -1.8),
];
/// The last prices for videos are for the first pass of the bitrate mode.
const KEY_FRAMES: [Prices; 12] = [
    prices(-4.0, -4.0, -3.0, -3.0),
    prices(-3.5, -4.0, -3.0, -3.0),
    prices(-2.5, -2.5, -2.9, -2.5),
    prices(-2.1, -2.1, -2.5, -2.1),
    prices(-1.4, -1.6, -1.9, -0.7),
    prices(-1.0, -1.3, -1.5, 0.3),
    prices(-0.5, -0.5, -1.0, 0.3),
    prices(0.3, 0.0, -1.0, 0.4),
    prices(0.4, 0.5, -0.8, 0.4),
    prices(1.2, 0.5, 0.1, 1.3),
    prices(1.4, 0.5, 0.2, 1.5),
    prices(2.2, 0.5, 0.7, 2.3),
];
const INTER_FRAMES: [Prices; 12] = [
    prices(-8.0, -5.0, -2.5, -3.0),
    prices(-2.1, -3.5, -1.0, -1.5),
    prices(0.7, -2.8, -0.05, -0.3),
    prices(1.5, -2.8, 0.0, 0.3),
    prices(1.8, -2.6, 0.15, 0.8),
    prices(2.0, -2.4, 0.25, 1.4),
    prices(2.35, -2.0, 0.65, 2.2),
    prices(3.0, -1.1, 1.1, 2.5),
    prices(3.0, -1.4, 1.1, 4.2),
    prices(3.0, -1.0, 1.7, 4.5),
    prices(3.5, -1.5, 2.7, 4.5),
    prices(4.5, -1.0, 2.7, 5.0),
];

/// The logarithm of what a sample of a usual photo costs. This is for a rather low quality. With a
/// very high one, it is about 4 more.
const USUAL_COST: f32 = -3.0;

impl Prices {
    /// The prices for an image whose samples probably cost this much on average, as a logarithm.
    ///
    /// If all blocks cost much, because the quality is high or because there is a lot of texture,
    /// then there seems to be a lot to save everywhere. But what matters is how much this is
    /// compared with the size of the whole file.
    fn for_cost(self, cost: f32, kind: Kind) -> Self {
        let (usual, others) = match kind {
            Kind::Image => (0.65, 0.77),
            Kind::Drawing => (0.5, 0.72),
            // Letters and symbols need small blocks with a high quality too.
            Kind::Screenshot => (0.0, 0.5),
            _ => return self,
        };
        let change = cost - USUAL_COST;
        Prices {
            usual: self.usual + usual * change,
            whole: self.whole + others * change,
            quarters: self.quarters + others * change,
            halves: self.halves + others * change,
        }
    }
}

impl Effort {
    /// The largest number of types of transforms that can be tried.
    pub const MAX_TYPES: usize = 4;

    /// `cost` is what each sample of an image will probably cost on average, as a logarithm.
    pub fn new(speed: u8, kind: Kind, cost: f32) -> Self {
        let levels: &[Prices] = match kind {
            Kind::Image => &IMAGES,
            Kind::Drawing => &DRAWINGS,
            Kind::Screenshot => &SCREENSHOTS,
            Kind::KeyFrame => &KEY_FRAMES,
            Kind::InterFrame | Kind::LeafFrame => &INTER_FRAMES,
        };
        let prices = levels[usize::from(speed).min(levels.len() - 1)].for_cost(cost, kind);
        let speed = usize::from(speed.min(FASTEST));
        let rule = |base, growth, rank, distance, count| {
            Rule::new(Gain { base, growth, rank, distance }, prices.usual, count)
        };
        let is_photo = kind == Kind::Image;
        let is_inter = matches!(kind, Kind::InterFrame | Kind::LeafFrame);
        // What is different for the last speeds in frames with reference frames
        let (is_fast, is_fastest) = (is_inter && speed >= 8, is_inter && speed >= 10);
        let fast = |base: f32, change: f32| if is_fast { base + change } else { base };
        Effort {
            kind,
            whole: prices.whole,
            quarters: prices.quarters,
            halves: prices.halves,
            reserve: if is_inter { 0.9 } else { 0.0 },
            uneven_parts: rule(if is_inter { 8.0 } else { 8.5 }, 1.0, 0.0, 1.0, 1),
            drafted_modes: if speed < 5 { &ALL_MODES } else { &COMMON_MODES },
            enough: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 16.0, 16.0, 16.0, 24.0, 32.0][speed],
            blocks: rule(10.0, 1.0, 0.0, 6.0, 1),
            references: match speed {
                0..2 => &ALL_REFERENCES,
                2..6 if kind != Kind::LeafFrame => {
                    &[LAST_FRAME, GOLDEN_FRAME, BWDREF_FRAME, ALTREF_FRAME]
                }
                // The closest ones before and after the frame
                _ => &[LAST_FRAME, BWDREF_FRAME],
            },
            likely_references: rule(8.5, 1.0, 1.5, 2.0, 7),
            combined_references: rule(fast(11.5, 1.2), 1.0, 1.5, 2.0, 7),
            mixed_pairs: !is_fast,
            known_motion: match is_inter {
                true if speed >= 10 => KnownMotion::Few,
                true if speed >= 8 => KnownMotion::Different,
                _ => KnownMotion::All,
            },
            motion: rule(fast(12.4, 1.6), 1.6, 0.0, 4.0, 7),
            motion_rings: match speed {
                0..3 => [&[2, 1], &[2, 1]],
                3..6 => [&[2, 1], &[]],
                6..10 => [&[2], &[]],
                _ => [&[], &[]],
            },
            pair_motion: rule(fast(14.2, -0.7), 1.8, 0.0, 16.0, if speed < 9 { 4 } else { 0 }),
            pair_rounds: if speed == 0 { 2 } else { 1 },
            pair_rings: if speed < 4 { &[4, 1] } else { &[4] },
            filters: rule(fast(8.2, -0.7), 1.0, 2.2, 12.0, 4),
            motion_modes: rule(fast(11.0, -1.5), 1.5, 1.2, 4.0, if is_fastest { 0 } else { 4 }),
            measured_ways: {
                let count = if is_fast { 1 } else { [8, 4][speed.min(1)] };
                rule(8.0, 1.0, 0.8, 3.0, count)
            },
            tried_ways: rule(fast(4.0, 0.5), 0.6, 1.7, 10.0, 4),
            skip_mode: match speed {
                0..8 => SkipMode::Always,
                8..10 => SkipMode::IfBest,
                _ => SkipMode::Never,
            },
            intra: rule(fast(9.0, -1.5), 1.3, 0.0, 8.0, 1),
            intra_differences: match speed {
                0..8 => 0.0,
                8..10 => 0.55,
                _ => 0.9,
            },
            filter_intra: match kind {
                Kind::KeyFrame => true,
                Kind::Drawing | Kind::Screenshot => speed < 7,
                _ => speed < 8,
            },
            measured_modes: rule(if is_photo { 5.2 } else { 5.0 }, 0.4, 0.5, 20.0, 13),
            tried_modes: rule(3.0, 0.35, 0.6, 50.0, 6),
            other_sizes: rule(0.5, 0.5, 0.8, 16.0, if is_fastest { 0 } else { 6 }),
            sizes: {
                let count = if is_fastest { 0 } else { 1 };
                let first = if is_photo { 10.0 } else { 9.5 };
                [rule(first, 1.2, 0.0, 1.0, count), rule(7.0, 1.0, 0.0, 1.0, count)]
            },
            luma_directions: match kind {
                Kind::Image if speed >= 5 => 1,
                _ if is_fastest => 0,
                _ => 2,
            },
            compared_color_modes: match kind {
                _ if is_fastest => &[mode::DC],
                Kind::Image if speed >= 5 => &[mode::DC, mode::SMOOTH],
                Kind::Image | Kind::Drawing | Kind::Screenshot if speed >= 2 => &COMMON_MODES,
                _ => &ALL_MODES,
            },
            color_modes: rule(3.4, 0.2, 0.9, 20.0, 6),
            color_rounds: [2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0][speed],
            lossless_angles: match speed {
                0 => &[-3, -2, -1, 1, 2, 3],
                1..3 => &[-2, 2],
                _ => &[],
            },
            lossless_alphas: [2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0][speed],
            lossless_halves: [6, 6, 6, 5, 5, 4, 4, 3, 3, 0, 0][speed],
            lossless_uneven: speed < 3,
            lossless_copies: if speed < 2 { 2 } else { 1 },
            sample_modes: match speed {
                0..2 => [&SAMPLE_MODES; 2],
                _ => [&[mode::DC, mode::V, mode::H], &[mode::DC]],
            },
            sample_splits: [2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0][speed],
            tried_palettes: [8, 5, 3, 2, 2, 2, 1, 1, 1, 1, 1][speed],
            tried_types: match is_inter {
                true => rule(7.8, 0.6, 1.0, 16.0, 4),
                false => rule(4.0, 0.35, 1.0, 14.0, 4),
            },
            measured_types: if speed == 0 { 2 } else { 1 },
            inter_types: !is_fast,
            splits: [
                rule(if is_inter { fast(10.0, 0.5) } else { 9.5 }, 1.0, 0.0, 1.0, 1),
                rule(8.5, 1.0, 0.0, 1.0, 1),
            ],
            guesses_splits: speed >= 2,
            exact_errors: !is_fast,
            adapts: !is_fast,
            level_rows: [1, 1, 4, 4, 4, 4, 4, 4, 8, 8, 8][speed],
            level_step: [1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8][speed],
            level_changes: matches!(kind, Kind::KeyFrame | Kind::InterFrame) && speed < 10,
            direction_blocks: match kind {
                Kind::Image | Kind::Drawing | Kind::Screenshot => {
                    [1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8][speed]
                }
                // The more others are predicted from a frame, the more its filters matter.
                Kind::KeyFrame => [1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 4][speed],
                Kind::InterFrame => [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 8][speed],
                Kind::LeafFrame => [1, 1, 1, 1, 1, 2, 4, 4, 4, 4, 8][speed],
            },
            color_strengths: !is_fast,
            restoration: match kind {
                Kind::KeyFrame => true,
                // This hardly ever helps there.
                Kind::LeafFrame => speed < 2,
                _ => speed < 8,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [Kind; 6] = [
        Kind::Image,
        Kind::Drawing,
        Kind::Screenshot,
        Kind::KeyFrame,
        Kind::InterFrame,
        Kind::LeafFrame,
    ];

    #[test]
    fn logarithms_are_close() {
        for exponent in -20..20 {
            assert_eq!(logarithm(2f32.powi(exponent)), exponent as f32);
        }
        for i in 1..1000 {
            let value = i as f32 / 100.0;
            assert!((logarithm(value) - value.log2()).abs() < 0.01, "{value}");
        }
    }

    #[test]
    fn rules_have_limits() {
        // Worth it for costs above 1/4 for each sample
        let gain = Gain { base: 5.0, growth: 1.5, rank: 3.0, distance: 4.0 };
        let rule = Rule::new(gain, 2.0, 3);
        assert!(rule.allows(65.0, 256) && !rule.allows(63.0, 256));
        // The best way is just worth it, and the next one is not, even if it looks the same.
        let limits = [0, 1, 2].map(|rank| rule.limit(rank, 64.0, 256));
        assert_eq!(limits, [64.0, 32.0, 0.0]);
        // If the cost is 16 times as high, the others can be worse than the best one.
        let limits = [0, 1, 2, 3].map(|rank| rule.limit(rank, 1024.0, 256));
        assert_eq!(limits, [2048.0, 1536.0, 1024.0, f32::NEG_INFINITY]);
    }

    /// If all of an image costs much, less is worth its time. Frames of videos are not like this.
    #[test]
    fn prices_rise_with_the_cost() {
        for kind in KINDS {
            let efforts = [-8.0, -3.0, 1.0].map(|cost| Effort::new(2, kind, cost));
            for pair in efforts.windows(2) {
                let [low, high] = [pair[0], pair[1]].map(|effort| {
                    let Effort { whole, quarters, halves, .. } = effort;
                    [whole, quarters, halves]
                });
                if kind.is_image() {
                    assert!(low.iter().zip(high).all(|(&low, high)| low < high), "{pair:?}");
                } else {
                    assert_eq!(low, high);
                }
                // The other limits only rise for photos and drawings.
                let [low, high] = [pair[0], pair[1]].map(|effort| effort.tried_modes.lowest);
                match kind {
                    Kind::Image | Kind::Drawing => assert!(low < high, "{pair:?}"),
                    _ => assert_eq!(low, high),
                }
            }
        }
    }

    /// Each speed tries at most as much as the one before. Large blocks are different: if the first
    /// try is good, it saves time.
    #[test]
    fn higher_speeds_do_less() {
        for (kind, cost) in KINDS.into_iter().flat_map(|kind| [(kind, -4.0), (kind, 1.0)]) {
            let fastest = if kind.is_image() { FASTEST } else { FIRST_PASS };
            let efforts: Vec<Effort> =
                (0..=fastest).map(|speed| Effort::new(speed, kind, cost)).collect();
            for pair in efforts.windows(2) {
                let [slow, fast] = [pair[0], pair[1]].map(|effort| {
                    let rules = [effort.blocks, effort.tried_modes, effort.tried_types];
                    let [a, b, c] = rules.map(|rule| rule.lowest);
                    [effort.quarters, effort.halves, a, b, c]
                });
                assert!(slow.iter().zip(fast).all(|(&slow, fast)| slow <= fast), "{pair:?}");
                assert_ne!(slow, fast);
            }
        }
    }
}
