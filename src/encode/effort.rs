//! How much time the encoder takes to make files small.

/// The highest speed. The lowest one is 0.
pub(super) const FASTEST: u8 = 7;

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

/// What the search for the best way to encode a frame looks at. The more this is, the smaller the
/// files are, and the longer it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Effort {
    /// How much it has to be worth to split a square, as a logarithm: into quarters, and in all
    /// other ways.
    pub quarters: f32,
    pub others: f32,
    /// How much it has to be worth to try a square as a single block if this is not likely to be the
    /// best way.
    pub whole: f32,
    /// Whether to split a square into three or four parts that are not all squares.
    pub uneven_parts: Rule,

    /// Whether to encode a block that will probably cost more than the other ways to split a square
    /// have left for it.
    pub blocks: Rule,
    /// Which of the reference frames that are good for a square are also likely for its parts.
    pub likely_references: Rule,
    /// Which reference frames are combined with others.
    pub combined_references: Rule,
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
    /// Whether to predict a block from the samples around it in frames with reference frames.
    pub intra: Rule,

    /// For predictions from the same frame: which luma modes are measured after looking at the
    /// estimates.
    pub measured_modes: Rule,
    /// Which of these are tried then, and for which of them all sizes of transforms.
    pub tried_modes: Rule,
    pub other_sizes: Rule,
    /// Whether to try transforms that are smaller by one step, and by two.
    pub sizes: [Rule; 2],
    /// Which color modes are tried after looking at the estimates, besides the prediction from
    /// luma.
    pub color_modes: Rule,
    /// How often to improve how strongly color follows luma. If this is not zero, more directions
    /// are looked at too.
    pub color_rounds: usize,
    /// The number of palettes that are tried.
    pub tried_palettes: usize,

    /// Which types of transforms are tried for the final choice after looking at the estimates.
    pub tried_types: Rule,
    /// The number of types that are tried when ways to predict a block are compared.
    pub measured_types: usize,
    /// Whether to split transforms of blocks that are predicted from other frames, for the first
    /// and the second time.
    pub splits: [Rule; 2],

    /// To choose the levels of the deblocking filter, one of so many rows of superblocks is
    /// filtered.
    pub level_rows: usize,
    /// How close the levels are at the end.
    pub level_step: usize,
    /// To choose the strengths of the directional filter, one of so many blocks is filtered. This
    /// is 1, 2 or 4.
    pub direction_blocks: usize,
    /// Whether to use the filters that bring the parts of a frame closer to the source.
    pub restoration: bool,
}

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
        logarithm(cost / samples as f32) > self.lowest
    }
}

/// The base 2 logarithm of a positive number. It is close enough for decisions, and the same on all
/// systems.
fn logarithm(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = (bits >> 23) as f32 - 127.0;
    let rest = f32::from_bits(bits & 0x7f_ffff | 0x3f80_0000) - 1.0;
    exponent + rest * (1.342 - 0.342 * rest)
}

/// How much something has to bring for its time at one of the speeds. These are all logarithms.
#[derive(Clone, Copy, Debug)]
struct Prices {
    /// For everything but the ways to split squares
    usual: f32,
    /// For splitting a square into quarters, for all other ways to split it, and for trying it as a
    /// single block
    quarters: f32,
    others: f32,
    whole: f32,
}

const fn prices(usual: f32, quarters: f32, others: f32, whole: f32) -> Prices {
    Prices { usual, quarters, others, whole }
}

/// The prices for each kind of frame. The first ones are for the lowest speed.
const IMAGES: [Prices; 8] = [
    prices(-4.0, -3.0, -3.0, -4.0),
    prices(-1.3, -2.2, -1.8, -2.0),
    prices(-1.2, -1.9, -0.7, -0.6),
    prices(-0.7, -1.8, 0.2, -0.2),
    prices(-0.5, -1.5, 1.5, 0.0),
    prices(0.8, -0.9, 1.8, 0.2),
    prices(1.9, -0.3, 2.0, 0.2),
    prices(3.1, 0.2, 2.4, 0.2),
];
const DRAWINGS: [Prices; 8] = [
    prices(-4.0, -6.0, -6.0, -13.0),
    prices(-2.6, -3.5, -4.0, -5.0),
    prices(-2.2, -3.0, -2.3, -4.2),
    prices(-2.0, -3.0, -1.3, -3.5),
    prices(-1.6, -3.0, 0.1, -2.8),
    prices(-1.0, -3.0, 2.2, -1.8),
    prices(0.5, -2.8, 2.5, -1.0),
    prices(1.0, -1.1, 2.5, -0.9),
];
const SCREENSHOTS: [Prices; 8] = [
    prices(-4.0, -8.0, -8.0, -13.0),
    prices(-3.0, -6.0, -6.0, -13.0),
    prices(-2.0, -5.0, -5.0, -13.0),
    prices(0.0, -5.0, -5.0, -13.0),
    prices(1.5, -5.0, -2.0, -13.0),
    prices(3.0, -5.0, -1.0, -13.0),
    prices(4.0, -5.0, 0.0, -13.0),
    prices(4.5, -5.0, 1.0, -10.0),
];
const KEY_FRAMES: [Prices; 8] = [
    prices(-4.0, -3.0, -3.0, -4.0),
    prices(-3.5, -3.0, -3.0, -4.0),
    prices(-2.5, -2.9, -2.5, -2.5),
    prices(-2.1, -2.5, -2.1, -2.1),
    prices(-1.4, -1.9, -0.7, -1.6),
    prices(-1.0, -1.5, 0.3, -1.3),
    prices(-0.5, -1.0, 0.3, -0.5),
    prices(0.3, -1.0, 0.4, 0.0),
];
const INTER_FRAMES: [Prices; 8] = [
    prices(-8.0, -2.5, -3.0, -5.0),
    prices(-2.5, -1.0, -1.5, -4.0),
    prices(0.3, 0.2, -0.5, -3.5),
    prices(1.3, 0.4, 0.2, -3.5),
    prices(1.7, 0.5, 0.8, -3.2),
    prices(2.0, 0.6, 1.4, -3.0),
    prices(2.5, 0.8, 2.2, -2.0),
    prices(3.5, 1.1, 2.5, -0.6),
];

/// The logarithm of what a sample of a usual photo costs, see `FrameQuality::usual_cost`. This is for
/// a rather low quality. With a very high one, it is about 4 more.
const USUAL_COST: f32 = -2.0;

impl Prices {
    /// The prices for a photo or a drawing whose samples have a certain cost on average.
    ///
    /// If all blocks cost much, because the quality is high or because there is a lot of texture,
    /// then there seems to be a lot to save everywhere. But what matters is how much this is
    /// compared with the size of the whole file. Other shapes of blocks save the least then, because
    /// most of the bits are for noise, and noise costs about the same in all of them.
    fn for_cost(self, cost: f32) -> Self {
        // Images with only one color cost nothing.
        let change = (logarithm(cost.max(1e-3)) - USUAL_COST).clamp(-4.0, 6.0);
        Prices {
            usual: self.usual + 0.5 * change,
            quarters: self.quarters + 0.4 * change,
            others: self.others + change.max(0.0),
            ..self
        }
    }
}

impl Effort {
    /// The largest number of types of transforms that can be tried.
    pub const MAX_TYPES: usize = 4;

    /// `cost` is what each sample will probably cost on average, see `FrameQuality::usual_cost`.
    pub fn new(speed: u8, kind: Kind, cost: f32) -> Self {
        let speed = usize::from(speed);
        let levels = match kind {
            Kind::Image => IMAGES,
            Kind::Drawing => DRAWINGS,
            Kind::Screenshot => SCREENSHOTS,
            Kind::KeyFrame => KEY_FRAMES,
            Kind::InterFrame | Kind::LeafFrame => INTER_FRAMES,
        };
        let prices = match kind {
            // Letters and symbols need small blocks with a high quality too.
            Kind::Image | Kind::Drawing => levels[speed].for_cost(cost),
            _ => levels[speed],
        };
        let rule = |base, growth, rank, distance, count| {
            Rule::new(Gain { base, growth, rank, distance }, prices.usual, count)
        };
        let is_inter = matches!(kind, Kind::InterFrame | Kind::LeafFrame);
        Effort {
            quarters: prices.quarters,
            others: prices.others,
            whole: prices.whole,
            uneven_parts: rule(if is_inter { 8.0 } else { 8.5 }, 1.0, 0.0, 1.0, 1),
            blocks: rule(9.5, 1.0, 0.0, 6.0, 1),
            likely_references: rule(8.5, 1.0, 1.5, 2.0, 7),
            combined_references: rule(11.0, 1.0, 1.5, 2.0, 7),
            motion: rule(12.0, 1.6, 0.0, 4.0, 7),
            motion_rings: match speed {
                0..3 => [&[2, 1], &[2, 1]],
                3..6 => [&[2, 1], &[]],
                _ => [&[2], &[]],
            },
            pair_motion: rule(13.5, 1.8, 0.0, 16.0, 4),
            pair_rounds: if speed == 0 { 2 } else { 1 },
            pair_rings: if speed < 6 { &[4, 1] } else { &[4] },
            filters: rule(8.2, 1.0, 2.2, 12.0, 4),
            motion_modes: rule(11.0, 1.5, 1.2, 4.0, 4),
            measured_ways: rule(8.5, 1.0, 0.8, 3.0, if speed == 0 { 8 } else { 4 }),
            tried_ways: rule(4.0, 0.6, 1.7, 10.0, 4),
            intra: rule(8.5, 1.3, 0.0, 8.0, 1),
            measured_modes: rule(5.0, 0.4, 0.5, 20.0, 13),
            tried_modes: rule(3.0, 0.35, 0.6, 50.0, 6),
            other_sizes: rule(0.5, 0.5, 0.8, 16.0, 6),
            sizes: [rule(9.5, 1.2, 0.0, 1.0, 1), rule(7.0, 1.0, 0.0, 1.0, 1)],
            color_modes: rule(3.4, 0.2, 0.9, 20.0, 6),
            color_rounds: [2, 1, 0, 0, 0, 0, 0, 0][speed],
            tried_palettes: [8, 5, 3, 2, 2, 2, 1, 1][speed],
            tried_types: match is_inter {
                true => rule(7.3, 0.6, 1.0, 16.0, 4),
                false => rule(4.0, 0.35, 1.0, 14.0, 4),
            },
            measured_types: if speed == 0 { 2 } else { 1 },
            splits: [rule(9.5, 1.0, 0.0, 1.0, 1), rule(8.5, 1.0, 0.0, 1.0, 1)],
            level_rows: if speed < 2 { 1 } else { 4 },
            level_step: [1, 1, 2, 2, 2, 4, 4, 4][speed],
            direction_blocks: match kind {
                Kind::Image | Kind::Drawing | Kind::Screenshot => [1, 1, 2, 2, 2, 4, 4, 4][speed],
                // The more others are predicted from a frame, the more its filters matter.
                Kind::KeyFrame => 1,
                Kind::InterFrame => [1, 1, 1, 1, 1, 1, 2, 2][speed],
                Kind::LeafFrame => [1, 1, 1, 1, 1, 1, 4, 4][speed],
            },
            restoration: speed < 6 || kind != Kind::LeafFrame,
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

    /// If all of a photo or a drawing costs much, less is worth its time. Nothing changes for other
    /// frames.
    #[test]
    fn prices_rise_with_the_cost() {
        for kind in KINDS {
            let [low, usual, high] = [0.0, 0.25, 4.0].map(|cost| Effort::new(2, kind, cost));
            if matches!(kind, Kind::Image | Kind::Drawing) {
                assert!(low.quarters < usual.quarters && usual.quarters < high.quarters);
                assert!(low.others == usual.others && usual.others < high.others);
                assert!(low.tried_modes.lowest < usual.tried_modes.lowest);
                assert!(low.quarters.is_finite());
            } else {
                assert!(low == usual && usual == high);
            }
        }
    }

    /// Each speed tries at most as much as the one before.
    #[test]
    fn higher_speeds_do_less() {
        for (kind, cost) in KINDS.into_iter().flat_map(|kind| [(kind, 0.1), (kind, 4.0)]) {
            let efforts: Vec<Effort> =
                (0..=FASTEST).map(|speed| Effort::new(speed, kind, cost)).collect();
            for pair in efforts.windows(2) {
                let [slow, fast] = [pair[0], pair[1]].map(|effort| {
                    let rules = [effort.blocks, effort.tried_modes, effort.tried_types];
                    let [a, b, c] = rules.map(|rule| rule.lowest);
                    [effort.quarters, effort.others, effort.whole, a, b, c]
                });
                assert!(slow.iter().zip(fast).all(|(&slow, fast)| slow <= fast), "{pair:?}");
                assert_ne!(slow, fast);
            }
        }
    }
}
