//! Deciding how to encode blocks without any loss.
//!
//! The decoder gets exactly the source samples here, and all transforms have 4x4 samples. So before
//! anything is decided, it is known what each of these small areas costs with each mode. The cost of
//! a block is the sum over its areas, and it takes little time to compare all ways to split a
//! square. Only the best way is really encoded.
//!
//! In screenshots and drawings, some blocks are smaller with other transforms, see `samples`.

use super::super::costs::{TransformCosts, BIT, PART_PRICE};
use super::super::palette::{Color, Palette};
use super::super::places::{Places, Spot};
use super::super::plan::{Mark, PlannedBlock, PlannedTransform, Square};
use super::super::transform::walsh_hadamard;
use super::super::writer::has_angles;
use super::{Search, Tries, SUPERBLOCK, WHOLE};
use crate::block::{mode, TxSize};
use crate::predict::cfl::LumaChanges;
use crate::predict::intra::{EdgeFilter, IntraMode, IntraPredictor};
use crate::tile::coefficients::Class;
use crate::tile::Partition;
use crate::transform::TxType;

const SIZE: TxSize = TxSize::T4x4;

/// The samples or the coefficients of a transform.
type Area<T> = [T; 16];

/// How strongly the color planes can follow luma at most, in units of 1/8.
const MAX_ALPHA: i8 = 16;

/// How many different colors a block can have at most if a palette predicts it.
const MAX_DIFFERENT: usize = 64;
/// The width and height of the largest blocks for which this is tried if a palette cannot have all
/// of their colors.
const MAX_FREQUENT: usize = 32;

/// Copies whose differences need more bits for each sample than this are only encoded with the usual
/// transform. The number is a rough estimate for all planes together.
const MAX_COPY_BITS: f32 = 18.0;
/// Differences to the samples around a block are only encoded as they are if at least this share of
/// its samples is the same as the one to the left.
const MIN_EQUAL: f32 = 0.2;
/// They must cost less than this part of the best other way. If blocks change between both kinds all
/// the time, the probabilities of neither adapt well.
const FACTOR: f32 = 0.97;

/// What all small areas of a superblock cost with each mode, in units of 1/1024 bits.
#[derive(Default)]
pub(super) struct AreaCosts {
    /// All modes that are compared: first those for all blocks, then those for blocks whose
    /// angles can be changed, and at last those that only luma has.
    modes: Vec<IntraMode>,
    /// Where the second and the third group start.
    angles: usize,
    filters: usize,
    /// For luma, and for both color planes together.
    luma: Sums,
    chroma: Sums,
    /// The best prediction from luma for each area.
    from_luma: Vec<FromLuma>,
    /// What a transform without levels costs in luma and in both color planes.
    empty: [u32; 2],
}

/// Sums of costs, from which those of any block follow.
#[derive(Default)]
struct Sums {
    /// For each corner of the areas, what everything above and to the left of it costs. There is a
    /// number for each mode, and then the next corner follows.
    all: Vec<u32>,
    /// The same without the symbols that tell whether there are levels.
    levels: Vec<u32>,
    modes: usize,
}

/// How to predict the color planes of an area from luma.
#[derive(Clone, Copy, Default)]
struct FromLuma {
    /// These are zero if it is of no use.
    alphas: [i8; 2],
    cost: Cost,
}

/// What the transforms of a block cost.
#[derive(Clone, Copy, Default)]
struct Cost {
    all: u32,
    /// Without the symbols that tell whether there are levels. This is zero if there are none.
    levels: u32,
}

impl Cost {
    fn add(&mut self, other: Cost) {
        self.all += other.all;
        self.levels += other.levels;
    }
}

/// The number of corners on each side of a superblock.
const CORNERS: usize = SUPERBLOCK + 1;

/// Room for the costs of all modes: 13 of them, 6 other angles for 8 of these, and 5 filters.
type ModeCosts = [u32; 13 + 6 * 8 + 5];

impl Sums {
    fn clear(&mut self, modes: usize) {
        self.modes = modes;
        for sums in [&mut self.all, &mut self.levels] {
            sums.clear();
            sums.resize(CORNERS * CORNERS * modes, 0);
        }
    }

    /// Adds the costs of an area. Those of all areas have to be added before `finish`.
    fn add(&mut self, (row, column): (usize, usize), mode: usize, cost: Cost) {
        let place = ((row + 1) * CORNERS + column + 1) * self.modes + mode;
        self.all[place] += cost.all;
        self.levels[place] += cost.levels;
    }

    fn finish(&mut self) {
        let modes = self.modes;
        for sums in [&mut self.all, &mut self.levels] {
            for corner in CORNERS..CORNERS * CORNERS {
                if corner % CORNERS == 0 {
                    continue;
                }
                let (before, own) = sums.split_at_mut(corner * modes);
                let line = |corner: usize| &before[corner * modes..][..modes];
                let (above, left) = (line(corner - CORNERS), line(corner - 1));
                let both = line(corner - CORNERS - 1);
                for (i, own) in own[..modes].iter_mut().enumerate() {
                    *own = (*own + above[i] + left[i]).wrapping_sub(both[i]);
                }
            }
        }
    }

    /// The costs of a block with each mode. Its place is that in the superblock.
    fn of_block(
        sums: &[u32],
        modes: usize,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) -> ModeCosts {
        let corner = |row: usize, column: usize| &sums[(row * CORNERS + column) * modes..][..modes];
        let (first, above) = (corner(row, column), corner(row, column + width));
        let (left, last) = (corner(row + height, column), corner(row + height, column + width));
        let mut costs = [u32::MAX; 13 + 6 * 8 + 5];
        for (i, cost) in costs[..modes].iter_mut().enumerate() {
            *cost = (last[i] + first[i]).wrapping_sub(above[i] + left[i]);
        }
        costs
    }

    fn levels(&self, (row, column): (usize, usize), size: (usize, usize), mode: usize) -> u32 {
        let corner =
            |row: usize, column: usize| self.levels[(row * CORNERS + column) * self.modes + mode];
        corner(row + size.1, column + size.0) + corner(row, column)
            - corner(row, column + size.0)
            - corner(row + size.1, column)
    }
}

/// The differences between an area and its prediction.
#[inline(always)]
fn subtract(source: (&[u16], usize), predicted: (&[u16], usize)) -> Area<i32> {
    let mut output = [0; 16];
    for (y, output) in output.chunks_exact_mut(4).enumerate() {
        let source = &source.0[y * source.1..][..4];
        let predicted = &predicted.0[y * predicted.1..][..4];
        for x in 0..4 {
            output[x] = i32::from(source[x]) - i32::from(predicted[x]);
        }
    }
    output
}

/// What levels cost, except for the symbol that tells whether there are any. This is zero if there
/// are none.
#[inline(always)]
fn cost_of_levels(levels: &Area<i32>, costs: &TransformCosts) -> u32 {
    /// There are two more places behind each column and each row.
    const LINE: usize = 6;
    let spots: &Area<_> = Places::new(SIZE, Class::Both).spots.try_into().expect("there are 16");
    // Up to 15 in the lower bits, and up to 3 in the upper ones, like in `Room::sums`
    let mut sizes = [0u32; LINE * LINE];
    let mut largest = 0;
    for (sizes, levels) in sizes.chunks_exact_mut(LINE).zip(levels.chunks_exact(4)) {
        for (size, level) in sizes.iter_mut().zip(levels) {
            let level = level.unsigned_abs();
            *size = level.min(15) | level.min(3) << 8;
            largest = largest.max(level);
        }
    }
    let mut digits = 0;
    if largest >= 15 {
        let large = levels.iter().map(|level| level.unsigned_abs()).filter(|&level| level >= 15);
        digits = large.map(|level| 2 * (level - 14).ilog2() + 1).sum();
    }
    let size = |index: u16| sizes[usize::from(index / 4) * LINE + usize::from(index % 4)] & 0xff;
    let Some(last) = spots.iter().rposition(|spot| levels[usize::from(spot.index)] != 0) else {
        return 0;
    };
    let spot = &spots[last];
    let level = size(spot.index) as usize % 16;
    let mut sum = costs.counts[usize::from(spot.count_kind)] as u32
        + u32::from(costs.levels.last[usize::from(spot.last)][level.min(4)])
        + u32::from(costs.levels.ranges[usize::from(spot.range)][level]);
    for spot in &spots[..last] {
        let index = usize::from(spot.index);
        let place = index / 4 * LINE + index % 4;
        let own = (sizes[place] & 0xff) as usize % 16;
        let near = sizes[place + 1] + sizes[place + LINE] + sizes[place + LINE + 1];
        let all = (near + sizes[place + 2] + sizes[place + 2 * LINE]) >> 8;
        let near = (((near & 0xff) + 1) >> 1).min(6) as usize;
        sum += u32::from(costs.levels.base[usize::from(spot.base) + all as usize][own.min(4)])
            + u32::from(costs.levels.ranges[usize::from(spot.range) + near][own]);
    }
    sum + digits * BIT as u32
}

/// How large the levels of a transform are for `zero_context`: 0 if there are none, 1 if they are
/// small, and 2 for others.
fn class(levels: &Area<i32>) -> usize {
    let sum: u32 = levels.iter().map(|level| level.unsigned_abs()).sum();
    usize::from(sum > 0) + usize::from(sum > 3)
}

/// Selects the probability that a transform has no levels if the block has several of them.
fn zero_context(plane: usize, above: usize, left: usize) -> usize {
    match plane {
        0 => [[1, 2, 3], [2, 4, 5], [3, 5, 6]][above][left],
        _ => 10 + above.min(1) + left.min(1),
    }
}

/// The place in a superblock after so many areas, if each square is finished before the next one
/// starts.
fn place_after(count: usize) -> (usize, usize) {
    let bits = |shift: usize| (0..4).map(|i| (count >> (2 * i + shift) & 1) << i).sum();
    (bits(1), bits(0))
}

impl Search<'_> {
    /// The levels of a small area with a certain prediction.
    #[inline(always)]
    fn exact_levels(
        &self,
        plane: usize,
        (row, column): (usize, usize),
        predicted: (&[u16], usize),
    ) -> Area<i32> {
        let source = &self.frame.source[plane];
        let source = (source.tail(row * 4, column * 4), source.stride());
        walsh_hadamard(subtract(source, predicted))
    }

    /// What each small area of a superblock costs with each mode.
    pub(super) fn find_area_costs(&mut self, square: Square) {
        let mut areas = std::mem::take(&mut self.areas);
        self.list_modes(&mut areas);
        let planes = self.planes.len();
        for plane in 0..planes.min(2) {
            self.costs.prepare(&mut self.cdfs, SIZE, plane, None);
        }
        let costs = [0, 1].map(|plane| self.costs.for_transform(SIZE, plane, Class::Both));
        areas.empty = [(1, 1), (10, 2)]
            .map(|(context, count)| count * self.costs.all_zero_parts(SIZE, context, true));
        areas.luma.clear(areas.modes.len());
        areas.chroma.clear(areas.modes.len());
        areas.from_luma.clear();
        areas.from_luma.resize(SUPERBLOCK * SUPERBLOCK, FromLuma::default());

        let mut changes = std::mem::take(&mut self.luma_changes);
        let bit_depth = self.frame.sequence.info.bit_depth;
        let mut predictor = IntraPredictor::new(2, 2, bit_depth);
        // For each plane and mode, how large the levels in the last areas above and to the left are
        let mut above = vec![[1; SUPERBLOCK]; planes * areas.modes.len()];
        let mut left = above.clone();
        let end = (self.frame.header.size.mi_rows, self.frame.header.size.mi_cols);
        for place in (0..SUPERBLOCK * SUPERBLOCK).map(place_after) {
            let (row, column) = (square.row + place.0, square.column + place.1);
            if row >= end.0 || column >= end.1 {
                continue;
            }
            let around = (row > self.tile_rows.start, column > self.columns.start);
            let mut averages = [[0; 16]; 3];
            for plane in 0..planes {
                let (above_count, left_count) =
                    self.known.samples_around(plane, (row, column), SIZE, around);
                let corner = (row * 4, column * 4);
                predictor.load_edges(&self.planes[plane], corner, above_count, left_count);
                let filter = EdgeFilter::new(false, corner, SIZE, self.known.plane_end(plane));
                let count = if plane == 0 { areas.modes.len() } else { areas.filters };
                for (i, &mode) in areas.modes[..count].iter().enumerate() {
                    let mut predicted = [0; 16];
                    predictor.run(mode, || Some(filter), &mut predicted, 4);
                    if mode == IntraMode::default() {
                        averages[plane] = predicted;
                    }
                    let levels = self.exact_levels(plane, (row, column), (&predicted, 4));
                    let bits = cost_of_levels(&levels, &costs[plane.min(1)]);
                    let list = plane * areas.modes.len() + i;
                    let (above, left) = (&mut above[list][place.1], &mut left[list][place.0]);
                    let context = zero_context(plane, *above, *left);
                    let flag = self.costs.all_zero_parts(SIZE, context, bits == 0);
                    (*above, *left) = (class(&levels), class(&levels));
                    let sums = if plane == 0 { &mut areas.luma } else { &mut areas.chroma };
                    sums.add(place, i, Cost { all: bits + flag, levels: bits });
                }
                self.known.mark(plane, (row, column), (1, 1));
            }
            if planes > 1 {
                areas.from_luma[place.0 * SUPERBLOCK + place.1] =
                    self.predict_from_luma((row, column), &averages, &costs[1], &mut changes);
            }
        }
        self.luma_changes = changes;
        areas.luma.finish();
        areas.chroma.finish();
        self.areas = areas;
    }

    /// Fills in the modes to compare.
    fn list_modes(&self, areas: &mut AreaCosts) {
        let modes = &mut areas.modes;
        if !modes.is_empty() {
            return;
        }
        let plain = |&mode: &u8| IntraMode { mode, ..IntraMode::default() };
        modes.extend(self.effort.drafted_modes.iter().map(plain));
        areas.angles = modes.len();
        for mode in mode::V..=mode::D67 {
            for &angle_delta in self.effort.lossless_angles {
                modes.push(IntraMode { mode, angle_delta, filter: None });
            }
        }
        areas.filters = modes.len();
        if self.effort.filter_intra {
            let filters =
                (0..5).map(|filter| IntraMode { filter: Some(filter), ..plain(&mode::DC) });
            modes.extend(filters);
        }
    }

    /// Finds out how strongly the color planes of an area follow luma. This needs the averages that
    /// are the predictions without luma.
    fn predict_from_luma(
        &self,
        place: (usize, usize),
        averages: &[Area<u16>; 3],
        costs: &TransformCosts,
        luma_changes: &mut LumaChanges,
    ) -> FromLuma {
        let bit_depth = self.frame.sequence.info.bit_depth;
        let end = (place.0 * 4 + 4, place.1 * 4 + 4);
        luma_changes.update(&self.planes[0], place, SIZE, (0, 0), end);
        let changes = luma_changes.values();
        let squares: i32 = changes.iter().map(|&change| i32::from(change).pow(2) / 16).sum();
        if squares == 0 {
            return FromLuma::default();
        }
        let mut output = FromLuma::default();
        for plane in [1, 2] {
            let source = &self.frame.source[plane];
            // The changes have an average of zero, so the average of the samples does not matter.
            let mut products = 0;
            for (y, changes) in changes.chunks_exact(4).enumerate() {
                let samples = source.row(place.0 * 4 + y, place.1 * 4..place.1 * 4 + 4);
                let product = |(&a, &b): (&i16, &u16)| i32::from(a) * i32::from(b);
                products += changes.iter().zip(samples).map(product).sum::<i32>();
            }
            let alpha = (4.0 * products as f32 / squares as f32).round();
            let alpha = alpha.clamp(-f32::from(MAX_ALPHA), f32::from(MAX_ALPHA)) as i8;
            let mut best = (u32::MAX, 0, Cost::default());
            let reach = self.effort.lossless_alphas;
            for alpha in alpha - reach..=alpha + reach {
                if alpha.abs() > MAX_ALPHA {
                    continue;
                }
                let mut predicted = averages[plane];
                luma_changes.add(alpha, &mut predicted, 4, bit_depth);
                let levels = self.exact_levels(plane, place, (&predicted, 4));
                let bits = cost_of_levels(&levels, costs);
                let flag = self.costs.all_zero_parts(SIZE, 9, bits == 0);
                let total = bits + flag + self.costs.alphas[usize::from(alpha.unsigned_abs())];
                if total < best.0 {
                    best = (total, alpha, Cost { all: bits + flag, levels: bits });
                }
            }
            output.alphas[plane - 1] = best.1;
            output.cost.add(best.2);
        }
        output
    }

    /// Splits a square in all ways that could be good.
    pub(super) fn split_lossless(&mut self, tries: &mut Tries) {
        use Partition::{Horizontal, None, Split, Vertical};
        let square = tries.square;
        self.try_partition(tries, None);
        self.try_partition(tries, Split);
        if square.log2 > self.effort.lossless_halves {
            return;
        }
        self.try_partition(tries, Horizontal);
        self.try_partition(tries, Vertical);
        if square.log2 > 3 && self.effort.lossless_uneven {
            self.try_uneven_parts(tries);
        }
    }

    /// Finds the best way to encode a block. Returns its cost, or infinity if that is more than the
    /// limit. The transforms are still missing in the plan.
    pub(super) fn search_lossless(&mut self, block: PlannedBlock, limit: f32) -> f32 {
        let has_samples = self.frame.header.segmentation.enabled;
        let block = PlannedBlock { segment: 0, ..block };
        if !self.frame.has_vectors() && !has_samples {
            return self.plan_lossless(block, limit);
        }
        let start = self.plan.mark();
        let copies = match self.frame.has_vectors() {
            true => self.find_exact_copies(&block, self.effort.lossless_copies),
            false => Vec::new(),
        };
        let area = (block.size.width() * block.size.height()) as f32;
        let mut is_repeat = false;
        let mut comparison = self.compare(self.block_area(&block, 0..0), WHOLE, limit);
        for way in copies {
            let block = PlannedBlock { inter: Some(way.mode), ..block };
            self.attempt(&mut comparison, (), |s, _| s.plan_copy(block, way.bits));
            if way.difference == 0.0 {
                is_repeat = true;
            } else if has_samples && way.difference < MAX_COPY_BITS * area {
                self.attempt(&mut comparison, (), |s, limit| {
                    s.plan_copy_samples(block, way.bits, limit)
                });
            }
        }
        self.attempt(&mut comparison, (), |s, limit| s.plan_lossless(block, limit));
        if has_samples && !is_repeat && self.share_of_equal(&block) >= MIN_EQUAL {
            self.attempt(&mut comparison, (), |s, limit| s.plan_samples(block, FACTOR * limit));
        }
        let cost = self.settle(&comparison);
        if cost < f32::INFINITY && self.frame.has_vectors() {
            self.fill_blocks(start);
        }
        cost
    }

    /// The share of luma samples of a block that are the same as those to their left.
    fn share_of_equal(&self, block: &PlannedBlock) -> f32 {
        let (width, height) = (block.size.width(), block.size.height());
        let columns = block.column * 4..block.column * 4 + width;
        let lines =
            (0..height).map(|y| self.frame.source[0].row(block.row * 4 + y, columns.clone()));
        let count = |line: &[u16]| line.windows(2).filter(|pair| pair[0] == pair[1]).count();
        lines.map(count).sum::<usize>() as f32 / ((width - 1) * height) as f32
    }

    /// Predicts a block from the samples around it in the best way.
    fn plan_lossless(&mut self, mut block: PlannedBlock, limit: f32) -> f32 {
        let areas = std::mem::take(&mut self.areas);
        let mut bits = self.count_parts(|writer| writer.is_inter(&block));
        let mut palettes = [None, None];

        let (luma, mut mode_bits, mut cost) = self.best_luma(&areas, &block);
        block.luma = luma;
        let has_samples = self.frame.header.segmentation.enabled;
        let most = if has_samples { MAX_DIFFERENT } else { 0 };
        if let Some(palette) = self.lossless_palette(&block, 0, most) {
            let palette_bits = self.count_palette_bits(&block, 0, &palette);
            if palette_bits < mode_bits + cost.all {
                let rest = self.cost_of_rest(&block, 0, &palette);
                if palette_bits + rest.all < mode_bits + cost.all {
                    (mode_bits, cost) = (palette_bits, rest);
                    block = block.with_palette(0, &palette);
                    palettes[0] = Some(palette);
                }
            }
        }
        bits += mode_bits;

        if block.has_chroma && ((bits + cost.levels) as f32) * PART_PRICE < limit {
            let (chroma, alphas, mut mode_bits, mut color_cost) = self.best_chroma(&areas, &block);
            (block.chroma, block.cfl_alpha) = (chroma, alphas);
            if let Some(palette) = self.lossless_palette(&block, 1, most) {
                let palette_bits = self.count_palette_bits(&block, 1, &palette);
                if palette_bits < mode_bits + color_cost.all {
                    let mut rest = self.cost_of_rest(&block, 1, &palette);
                    rest.add(self.cost_of_rest(&block, 2, &palette));
                    if palette_bits + rest.all < mode_bits + color_cost.all {
                        (mode_bits, color_cost) = (palette_bits, rest);
                        block = block.with_palette(1, &palette);
                        palettes[1] = Some(palette);
                    }
                }
            }
            bits += mode_bits;
            cost.add(color_cost);
        }
        self.areas = areas;

        self.choose_skip(&mut block, cost.levels == 0);
        bits += self.count_parts(|writer| {
            writer.skip(&block);
            writer.segment(&block);
        });
        let total = (bits + if block.skip { 0 } else { cost.all }) as f32 * PART_PRICE;
        if total >= limit {
            return f32::INFINITY;
        }
        self.add_block(&block, palettes);
        total
    }

    /// The best luma mode, what its bits cost, and what the transforms cost.
    fn best_luma(&mut self, areas: &AreaCosts, block: &PlannedBlock) -> (IntraMode, u32, Cost) {
        let place = (block.row % SUPERBLOCK, block.column % SUPERBLOCK);
        let size = (block.size.width4(), block.size.height4());
        let modes = areas.modes.len();
        let mut costs = Sums::of_block(&areas.luma.all, modes, place, size);
        if size == (1, 1) {
            // This has its own probability.
            let levels = Sums::of_block(&areas.luma.levels, modes, place, size);
            for (cost, levels) in costs[..modes].iter_mut().zip(levels) {
                *cost = levels + self.costs.all_zero_parts(SIZE, 0, levels == 0);
            }
        }
        if !has_angles(block.size) {
            costs[areas.angles..areas.filters].fill(u32::MAX);
        }
        if !self.frame.allows_filter_intra(block.size) {
            costs[areas.filters..].fill(u32::MAX);
        }
        let (best, bits) = self.cheapest(&areas.modes, &costs, |s, mode| {
            let block = PlannedBlock { luma: mode, ..*block };
            s.count_parts(|writer| {
                writer.luma_mode(&block, mode);
                writer.luma_palette(&block, None);
                writer.filter_intra(&block, mode);
            })
        });
        let levels = areas.luma.levels(place, size, best);
        (areas.modes[best], bits, Cost { all: costs[best], levels })
    }

    /// The best mode for both color planes, how strongly they follow luma, what this costs, and what
    /// the transforms cost.
    fn best_chroma(
        &mut self,
        areas: &AreaCosts,
        block: &PlannedBlock,
    ) -> (IntraMode, [i8; 2], u32, Cost) {
        let place = (block.row % SUPERBLOCK, block.column % SUPERBLOCK);
        let size = (block.size.width4(), block.size.height4());
        let mut costs = Sums::of_block(&areas.chroma.all, areas.modes.len(), place, size);
        costs[areas.filters..].fill(u32::MAX);
        if !has_angles(block.size) {
            costs[areas.angles..].fill(u32::MAX);
        }
        let (best, bits) = self.cheapest(&areas.modes, &costs, |s, mode| {
            let block = PlannedBlock { chroma: mode, ..*block };
            s.count_parts(|writer| {
                writer.chroma_mode(&block);
                writer.chroma_palette(&block, None);
            })
        });
        let cost = Cost { all: costs[best], levels: areas.chroma.levels(place, size, best) };
        if self.frame.allows_cfl(block) {
            let FromLuma { alphas, cost: other } = areas.from_luma[place.0 * SUPERBLOCK + place.1];
            if alphas != [0; 2] && other.all < bits + cost.all {
                let mode = IntraMode { mode: mode::CFL, ..IntraMode::default() };
                let block = PlannedBlock { chroma: mode, cfl_alpha: alphas, ..*block };
                let other_bits = self.count_parts(|writer| writer.chroma_mode(&block));
                if other_bits + other.all < bits + cost.all {
                    return (mode, alphas, other_bits, other);
                }
            }
        }
        (areas.modes[best], [0; 2], bits, cost)
    }

    /// Finds the mode with the lowest cost, together with that of its own bits. Gives its number and
    /// these bits.
    fn cheapest(
        &mut self,
        modes: &[IntraMode],
        costs: &ModeCosts,
        count: impl Fn(&mut Self, IntraMode) -> u32,
    ) -> (usize, u32) {
        let costs = &costs[..modes.len()];
        let lowest = *costs.iter().min().expect("there are some modes");
        let first = costs.iter().position(|&cost| cost == lowest).unwrap_or(0);
        let mut best = (first, count(self, modes[first]));
        for (i, &cost) in costs.iter().enumerate() {
            if i != first && cost < costs[best.0] + best.1 {
                let bits = count(self, modes[i]);
                if cost + bits < costs[best.0] + best.1 {
                    best = (i, bits);
                }
            }
        }
        best
    }

    /// Copies a block from another place in the image. `mode_bits` is what this costs without the
    /// transforms.
    fn plan_copy(&mut self, mut block: PlannedBlock, mode_bits: f32) -> f32 {
        let mut cost = Cost::default();
        for plane in 0..block.planes(self.planes.len()) {
            self.predict_inter_apart(&block, plane);
            let costs = self.costs.for_transform(SIZE, plane, Class::Both);
            let empty = [false, true].map(|is_empty| {
                self.costs.all_zero_parts(SIZE, if plane == 0 { 1 } else { 10 }, is_empty)
            });
            for (place, _) in block.transforms(plane, (0, 0), &self.frame.header.size) {
                let levels = self.levels_of_copy(&block, plane, place);
                let bits = cost_of_levels(&levels, &costs);
                cost.add(Cost { all: bits + empty[usize::from(bits == 0)], levels: bits });
            }
        }
        self.choose_skip(&mut block, cost.levels == 0);
        let bits = self.count_parts(|writer| {
            writer.skip(&block);
            writer.segment(&block);
        });
        self.plan.blocks.push(block);
        self.edges.finish_block(&block, self.frame.shifts(1));
        mode_bits + (bits + if block.skip { 0 } else { cost.all }) as f32 * PART_PRICE
    }

    /// The levels of a small area of a block whose prediction is in `self.prediction`.
    fn levels_of_copy(
        &self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
    ) -> Area<i32> {
        let width = block.size.width();
        let start = ((place.0 - block.row) * width + place.1 - block.column) * 4;
        self.exact_levels(plane, place, (&self.prediction[start..], width))
    }

    /// Adds a block to the plan for which everything but the transforms has been decided.
    pub(super) fn add_block(&mut self, block: &PlannedBlock, palettes: [Option<Palette>; 2]) {
        self.plan.blocks.push(*block);
        self.edges.finish_block(block, self.frame.shifts(1));
        for (plane, palette) in palettes.into_iter().enumerate() {
            if let Some(palette) = palette {
                self.edges.keep_colors(block, plane, &palette);
                self.plan.palettes.push(palette);
            }
        }
    }

    /// Decides whether to skip a block. Those without levels can only be skipped if their segment
    /// is the one that the decoder expects.
    pub(super) fn choose_skip(&self, block: &mut PlannedBlock, is_empty: bool) {
        let predicted = self.edges.predict_segment((block.row, block.column)).0;
        let has_segments = self.frame.header.segmentation.enabled;
        block.skip = is_empty && (!has_segments || block.segment == predicted);
    }

    /// Encodes the transforms of all blocks from a mark on, for which everything else has been
    /// decided. `self.edges` must be those before them.
    pub(super) fn add_transforms(&mut self, start: Mark) {
        let mut next_palette = self.plan.palettes_before(start);
        for i in self.plan.block_numbers_from(start) {
            let mut block = self.plan.blocks[i];
            let palettes = block.palette_sizes.map(|size| {
                let palette = (size > 0).then(|| self.plan.palettes[next_palette].clone());
                next_palette += usize::from(size > 0);
                palette
            });
            let palettes = [palettes[0].as_ref(), palettes[1].as_ref()];
            let before = self.plan.mark();
            let is_empty = match block.is_lossless {
                true => self.add_exact_transforms(&block, palettes),
                false => self.add_samples(&block, palettes),
            };
            self.choose_skip(&mut block, is_empty);
            if block.skip && block.inter.is_some() {
                self.plan.truncate(before);
            }
            self.plan.blocks[i] = block;
            self.edges.finish_block(&block, self.frame.shifts(1));
        }
    }

    /// Encodes the transforms of a block. Returns whether all are empty.
    fn add_exact_transforms(
        &mut self,
        block: &PlannedBlock,
        palettes: [Option<&Palette>; 2],
    ) -> bool {
        let mut is_empty = true;
        for plane in 0..block.planes(self.planes.len()) {
            if block.inter.is_some() {
                self.predict_inter_apart(block, plane);
            }
            for (place, _) in block.transforms(plane, (0, 0), &self.frame.header.size) {
                let levels = match (block.inter, palettes[plane.min(1)]) {
                    (Some(_), _) => self.levels_of_copy(block, plane, place),
                    (_, Some(palette)) => self.levels_of_palette(block, plane, place, palette),
                    _ => self.levels_of_area(block, plane, place),
                };
                is_empty &= self.add_exact_levels(&levels) == 0;
                self.known.mark(plane, place, (1, 1));
            }
        }
        is_empty
    }

    /// What the differences cost that a palette leaves in a plane.
    fn cost_of_rest(&mut self, block: &PlannedBlock, plane: usize, palette: &Palette) -> Cost {
        let costs = self.costs.for_transform(SIZE, plane, Class::Both);
        let empty = [false, true].map(|is_empty| {
            self.costs.all_zero_parts(SIZE, if plane == 0 { 1 } else { 10 }, is_empty)
        });
        let mut cost = Cost::default();
        for (place, _) in block.transforms(plane, (0, 0), &self.frame.header.size) {
            let levels = self.levels_of_palette(block, plane, place, palette);
            let bits = cost_of_levels(&levels, &costs);
            cost.add(Cost { all: bits + empty[usize::from(bits == 0)], levels: bits });
        }
        cost
    }

    /// The levels of a small area that is predicted from a palette.
    fn levels_of_palette(
        &self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        palette: &Palette,
    ) -> Area<i32> {
        let mut predicted = [0; 16];
        let inside = ((place.0 - block.row) * 4, (place.1 - block.column) * 4);
        palette.draw(plane.saturating_sub(1), inside, (4, 4), &mut predicted, 4);
        self.exact_levels(plane, place, (&predicted, 4))
    }

    /// The levels of a small area that is predicted from the samples around it.
    fn levels_of_area(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
    ) -> Area<i32> {
        let mode = if plane > 0 { block.chroma } else { block.luma };
        let (predictor, filter) = self.predictor(block, plane, place, SIZE);
        let mut predicted = [0; 16];
        predictor.run(mode, || filter, &mut predicted, 4);
        if plane > 0 && mode.mode == mode::CFL {
            self.update_luma_changes(block, place, SIZE);
            let bit_depth = self.frame.sequence.info.bit_depth;
            self.luma_changes.add(block.cfl_alpha[plane - 1], &mut predicted, 4, bit_depth);
        }
        self.exact_levels(plane, place, (&predicted, 4))
    }

    /// Adds the levels of a transform to the plan. Gives their number.
    fn add_exact_levels(&mut self, levels: &Area<i32>) -> usize {
        let spots = Places::new(SIZE, Class::Both).spots;
        let level = |spot: &Spot| levels[usize::from(spot.index)];
        let count = spots.iter().rposition(|spot| level(spot) != 0).map_or(0, |last| last + 1);
        self.plan.levels.extend(spots[..count].iter().map(level));
        self.plan.transforms.push(PlannedTransform { kind: TxType::DctDct, count: count as u16 });
        count
    }

    /// The palette with all colors of a block, or with the most frequent ones if there are more than
    /// possible, but not more than `most`.
    pub(super) fn lossless_palette(
        &self,
        block: &PlannedBlock,
        plane: usize,
        most: usize,
    ) -> Option<Palette> {
        let (width, height) = (block.size.width(), block.size.height());
        if !self.frame.allows_palettes(block.size) || width.min(height) < 8 {
            return None;
        }
        let most = if width.max(height) <= MAX_FREQUENT { most } else { 0 };
        let columns = block.column * 4..block.column * 4 + width;
        let rows = block.row * 4..block.row * 4 + height;
        let line = |plane: usize, y: usize| self.frame.source[plane].row(y, columns.clone());
        let mut palette = if plane == 0 {
            let samples = rows.flat_map(|y| line(0, y)).map(|&sample| [sample, 0]);
            find_palette(samples, width, most)
        } else {
            let samples = rows.flat_map(|y| line(1, y).iter().zip(line(2, y)));
            find_palette(samples.map(|(&u, &v)| [u, v]), width, most)
        }?;
        palette.repeat_edges(block.visible_size(plane, (0, 0), &self.frame.header.size));
        Some(palette)
    }
}

fn find_palette(
    samples: impl Iterator<Item = Color> + Clone,
    width: usize,
    most: usize,
) -> Option<Palette> {
    let palette = Palette::exact(samples.clone(), width);
    palette.or_else(|| Palette::frequent(samples, width, most))
}
