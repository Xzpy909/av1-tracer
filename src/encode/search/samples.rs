//! Encoding blocks without any loss, with transforms that leave the samples as they are.
//!
//! The transform that AV1 has for blocks without any loss always mixes 4x4 samples. This is good for
//! photos, but not for letters and lines, where most differences to the prediction are zero. A
//! segment with the smallest steps allows other transforms too. With 8 bits, its steps are exactly
//! one sample for the identity transform, so nothing gets lost there either. It can be as large as
//! 32x32 samples, and one with only zeros needs hardly any bits.
//!
//! Color planes that are predicted from the samples around them cannot have the identity transform.
//! They get levels of another one that happen to give exactly the right samples. If there are none,
//! this way is not possible.

use super::super::coefficients::{summary, CoefficientWriter, TypeContext};
use super::super::costs::PART_PRICE;
use super::super::edges::Edges;
use super::super::palette::Palette;
use super::super::places::Places;
use super::super::plan::{PlannedBlock, PlannedTransform};
use super::Search;
use crate::block::{mode, TxSize};
use crate::predict::intra::IntraMode;
use crate::tile::coefficients::{type_for_mode, type_set, Class};
use crate::transform::TxType;
use std::ops::Range;

/// The segment for these blocks. Segment 0 is for the usual ones.
pub(super) const SAMPLES: u8 = 1;

/// How many different samples a block can have at most if a palette predicts it. Differences that are
/// zero cost less here than in other blocks without any loss.
const MAX_DIFFERENT: usize = 256;

/// Levels for other transforms than the identity are only looked for if there are not more samples
/// than this, or if all differences are the same. Otherwise they are hardly ever exact.
const MAX_AREA: usize = 64;

/// A difference takes at least so many parts of a bit for each binary digit of it.
const LEAST_PARTS: u32 = 7 * 256;

/// The number of samples in the largest transforms.
const LARGEST: usize = 64 * 64;

/// Room for the steps of a transform.
#[derive(Default)]
pub(super) struct SampleRoom {
    predicted: Vec<u16>,
    differences: Vec<i16>,
    output: Vec<u16>,
    levels: Vec<i32>,
}

/// What the transforms of a block cost, and whether all are empty.
struct Coded {
    cost: u32,
    is_empty: bool,
}

/// Several ways to encode some of the planes of a block.
struct Contest {
    planes: Range<usize>,
    /// The edges before the planes.
    edges: Edges,
    /// The cost of the best way so far, or the limit.
    cost: u32,
    best: Option<Winner>,
}

struct Winner {
    block: PlannedBlock,
    palette: Option<Palette>,
    is_empty: bool,
    /// The edges after the planes.
    edges: Edges,
}

impl Search<'_> {
    /// Predicts a block from the samples around it, and encodes the differences as they are. Returns
    /// the cost, or infinity if it is more than the limit. The transforms are still missing in the
    /// plan.
    pub(super) fn plan_samples(&mut self, block: PlannedBlock, limit: f32) -> f32 {
        let limit = (limit / PART_PRICE) as u32;
        let block = PlannedBlock { segment: SAMPLES, is_lossless: false, ..block };
        let mut bits = self.count_parts(|writer| writer.is_inter(&block));
        let Some(luma) = self.best_sample_luma(&block, limit.saturating_sub(bits)) else {
            return f32::INFINITY;
        };
        let (cost, luma) = luma;
        bits += cost;
        self.edges = luma.edges;
        let (mut block, mut is_empty) = (luma.block, luma.is_empty);
        let mut palettes = [luma.palette, None];
        if block.has_chroma {
            let Some(chroma) = self.best_sample_chroma(&block, limit - bits) else {
                return f32::INFINITY;
            };
            let (cost, chroma) = chroma;
            bits += cost;
            self.edges = chroma.edges;
            block = chroma.block;
            is_empty &= chroma.is_empty;
            palettes[1] = chroma.palette;
        }
        self.choose_skip(&mut block, is_empty);
        // The flags of empty transforms count even if the block is skipped, but they are few.
        bits += self.count_parts(|writer| {
            writer.skip(&block);
            writer.segment(&block);
        });
        if bits >= limit {
            return f32::INFINITY;
        }
        self.add_block(&block, palettes);
        bits as f32 * PART_PRICE
    }

    /// Copies a block, and encodes the differences as they are. `mode_bits` is what this costs
    /// without the transforms.
    pub(super) fn plan_copy_samples(
        &mut self,
        block: PlannedBlock,
        mode_bits: f32,
        limit: f32,
    ) -> f32 {
        let limit = ((limit - mode_bits) / PART_PRICE) as u32;
        let tx_size = block.size.max_tx_size();
        let block = PlannedBlock { segment: SAMPLES, is_lossless: false, tx_size, ..block };
        let mut contest = self.contest(0..block.planes(self.planes.len()), limit);
        // Luma transforms can be split once, but those with 64 samples are too large, so for them it
        // is once or twice.
        let splits: &[u8] = match block.size.width().max(block.size.height()) {
            64.. => &[0b1, 0b11111],
            _ if tx_size == TxSize::T4x4 => &[0],
            _ => &[0, 1],
        };
        for &tx_splits in splits {
            let block = PlannedBlock { tx_splits: u32::from(tx_splits), ..block };
            let bits = self.count_parts(|writer| writer.tx_tree(&block));
            self.try_samples(&mut contest, block, None, bits);
        }
        let Some(Winner { mut block, is_empty, edges, .. }) = contest.best else {
            return f32::INFINITY;
        };
        self.edges = edges;
        self.choose_skip(&mut block, is_empty);
        let mut bits = self.count_parts(|writer| {
            writer.skip(&block);
            writer.segment(&block);
        });
        if block.skip {
            block.tx_splits = 0;
        } else {
            bits += contest.cost;
        }
        if bits >= limit {
            return f32::INFINITY;
        }
        self.add_block(&block, [None, None]);
        mode_bits + bits as f32 * PART_PRICE
    }

    /// Adds the transforms of a block for which everything else has been decided. Returns whether
    /// all are empty.
    pub(super) fn add_samples(
        &mut self,
        block: &PlannedBlock,
        palettes: [Option<&Palette>; 2],
    ) -> bool {
        let planes = 0..block.planes(self.planes.len());
        self.code_samples(block, planes, palettes, None).expect("this was possible before").is_empty
    }

    /// Finds the best way to predict luma, and what it costs.
    fn best_sample_luma(&mut self, block: &PlannedBlock, limit: u32) -> Option<(u32, Winner)> {
        let mut contest = self.contest(0..1, limit);
        let mut sizes = vec![block.size.max_tx_size()];
        for i in 0..block.size.max_tx_depth().min(self.effort.sample_splits) {
            sizes.push(sizes[i].split());
        }
        if let Some(palette) = self.lossless_palette(block, 0, MAX_DIFFERENT) {
            let bits = self.count_palette_bits(block, 0, &palette);
            for &tx_size in &sizes {
                let block = PlannedBlock { tx_size, ..block.with_palette(0, &palette) };
                let bits = bits + self.count_parts(|writer| writer.tx_size(&block));
                self.try_samples(&mut contest, block, Some(&palette), bits);
                if contest.best.as_ref().is_some_and(|best| best.is_empty) {
                    break;
                }
            }
        }
        for &tx_size in &sizes {
            for &mode in self.effort.sample_modes[0] {
                let luma = IntraMode { mode, ..IntraMode::default() };
                let block = PlannedBlock { luma, tx_size, ..*block };
                let bits = self.count_parts(|writer| {
                    writer.luma_mode(&block, luma);
                    writer.luma_palette(&block, None);
                    writer.filter_intra(&block, luma);
                    writer.tx_size(&block);
                });
                self.try_samples(&mut contest, block, None, bits);
            }
        }
        Some((contest.cost, contest.best?))
    }

    /// Finds the best way to predict both color planes, and what it costs.
    fn best_sample_chroma(&mut self, block: &PlannedBlock, limit: u32) -> Option<(u32, Winner)> {
        let mut contest = self.contest(1..3, limit);
        if let Some(palette) = self.lossless_palette(block, 1, 0) {
            let bits = self.count_palette_bits(block, 1, &palette);
            let block = block.with_palette(1, &palette);
            self.try_samples(&mut contest, block, Some(&palette), bits);
        }
        let plain = |mode: u8| IntraMode { mode, ..IntraMode::default() };
        let mut ways = Vec::with_capacity(16);
        if self.frame.allows_cfl(block) {
            if let Some(alphas) = self.find_cfl_alphas(block) {
                ways.push((plain(mode::CFL), alphas));
                // Gray samples have the same changes in all planes.
                if alphas != [8; 2] {
                    ways.push((plain(mode::CFL), [8; 2]));
                }
            }
        }
        ways.extend(self.effort.sample_modes[1].iter().map(|&mode| (plain(mode), [0; 2])));
        for (chroma, cfl_alpha) in ways {
            let block = PlannedBlock { chroma, cfl_alpha, ..*block };
            let bits = self.count_parts(|writer| {
                writer.chroma_mode(&block);
                writer.chroma_palette(&block, None);
            });
            self.try_samples(&mut contest, block, None, bits);
        }
        Some((contest.cost, contest.best?))
    }

    fn contest(&self, planes: Range<usize>, limit: u32) -> Contest {
        Contest { planes, edges: self.edges, cost: limit, best: None }
    }

    /// Tries a way to encode planes of a block. `bits` is what it costs without the transforms.
    fn try_samples(
        &mut self,
        contest: &mut Contest,
        block: PlannedBlock,
        palette: Option<&Palette>,
        bits: u32,
    ) {
        if bits >= contest.cost {
            return;
        }
        let limit = Some(contest.cost - bits);
        let coded = self.code_samples(&block, contest.planes.clone(), [palette; 2], limit);
        if let Some(Coded { cost, is_empty }) = coded {
            contest.cost = bits + cost;
            let palette = palette.cloned();
            contest.best = Some(Winner { block, palette, is_empty, edges: self.edges });
        }
        self.edges = contest.edges;
    }

    /// Finds the levels of some planes of a block. Gives nothing if there are none that are exact, or
    /// if they cost as much as the limit. Without a limit, they become a part of the plan.
    fn code_samples(
        &mut self,
        block: &PlannedBlock,
        planes: Range<usize>,
        palettes: [Option<&Palette>; 2],
        limit: Option<u32>,
    ) -> Option<Coded> {
        let mut room = std::mem::take(&mut self.samples);
        room.predicted.resize(LARGEST, 0);
        let coded = self.code_samples_with(&mut room, block, planes, palettes, limit);
        self.samples = room;
        coded
    }

    fn code_samples_with(
        &mut self,
        room: &mut SampleRoom,
        block: &PlannedBlock,
        planes: Range<usize>,
        palettes: [Option<&Palette>; 2],
        limit: Option<u32>,
    ) -> Option<Coded> {
        let mut coded = Coded { cost: 0, is_empty: true };
        // Copies have the same type in all planes. These are the types of luma for each 4x4 samples.
        let mut luma_kinds = [TxType::DctDct; 16 * 16];
        let inside = |(row, column): (usize, usize)| (row - block.row, column - block.column);
        for plane in planes {
            if block.inter.is_some() {
                self.predict_inter_apart(block, plane);
            }
            for (place, size) in block.transforms(plane, (0, 0), &self.frame.header.size) {
                let (row, column) = inside(place);
                if let Some(palette) = palettes[plane.min(1)] {
                    let area = (size.width(), size.height());
                    let place = (row * 4, column * 4);
                    let plane = plane.saturating_sub(1);
                    palette.draw(plane, place, area, &mut room.predicted, area.0);
                } else {
                    self.predict_samples(block, plane, place, size, &mut room.predicted);
                }
                let kind = match (plane, block.inter) {
                    (0, _) => TxType::Identity,
                    (_, Some(_)) => luma_kinds[row * 16 + column],
                    (_, None) => type_for_mode(block.chroma.mode),
                };
                let is_possible = type_set(size, block.inter.is_some(), false).contains(&kind);
                let kind = if is_possible { kind } else { TxType::DctDct };
                let rest = limit.map_or(u32::MAX, |limit| limit - coded.cost);
                let kind = self.find_sample_levels(room, plane, place, size, kind, rest)?;
                if plane == 0 && block.inter.is_some() {
                    for kinds in luma_kinds.chunks_exact_mut(16).skip(row).take(size.height4()) {
                        kinds[column..column + size.width4()].fill(kind);
                    }
                }
                let levels = &room.levels;
                coded.is_empty &= levels.is_empty();
                if let Some(limit) = limit {
                    let contexts = self.edges.coefficient_contexts(block, plane, place, size);
                    let types = (plane == 0).then(|| TypeContext::new(block));
                    coded.cost += self.count_parts(|writer| {
                        CoefficientWriter {
                            symbols: writer.symbols,
                            cdfs: writer.cdfs,
                            room: writer.level_room,
                        }
                        .write(size, kind, levels, types, contexts);
                    });
                    if coded.cost >= limit {
                        return None;
                    }
                } else {
                    let count = levels.len() as u16;
                    self.plan.levels.extend_from_slice(levels);
                    self.plan.transforms.push(PlannedTransform { kind, count });
                    self.known.mark(plane, place, (size.width4(), size.height4()));
                }
                let end = self.frame.plane_end4(plane);
                self.edges.set_coefficients(plane, place, size, end, summary(levels));
            }
        }
        Some(coded)
    }

    /// Predicts the area of a transform. The prediction for a copy must be in `self.prediction`.
    fn predict_samples(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        output: &mut [u16],
    ) {
        let width = size.width();
        if block.inter.is_some() {
            let stride = block.size.width();
            let start = ((place.0 - block.row) * stride + place.1 - block.column) * 4;
            let lines = self.prediction[start..].chunks(stride);
            for (output, line) in output.chunks_exact_mut(width).zip(lines).take(size.height()) {
                output.copy_from_slice(&line[..width]);
            }
            return;
        }
        let mode = if plane > 0 { block.chroma } else { block.luma };
        let (predictor, filter) = self.predictor(block, plane, place, size);
        predictor.run(mode, || filter, output, width);
        if plane > 0 && mode.mode == mode::CFL {
            self.update_luma_changes(block, place, size);
            let bit_depth = self.frame.sequence.info.bit_depth;
            self.luma_changes.add(block.cfl_alpha[plane - 1], output, width, bit_depth);
        }
    }

    /// Finds levels that turn the prediction exactly into the source, and gives their type. Gives
    /// nothing if it finds none, or if they are sure to cost as much as the limit.
    fn find_sample_levels(
        &mut self,
        room: &mut SampleRoom,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        kind: TxType,
        limit: u32,
    ) -> Option<TxType> {
        let SampleRoom { predicted, differences, output, levels } = room;
        let (width, height) = (size.width(), size.height());
        let predicted = &predicted[..width * height];
        let source = &self.frame.source[plane];
        let lines = source.tail(place.0 * 4, place.1 * 4).chunks(source.stride());
        differences.clear();
        for (line, predicted) in lines.zip(predicted.chunks_exact(width)) {
            let line = line[..width].iter().zip(predicted);
            differences.extend(line.map(|(&sample, &other)| sample as i16 - other as i16));
        }
        levels.clear();
        let first = differences[0];
        let is_constant = differences.iter().all(|&difference| difference == first);
        if is_constant && first == 0 {
            return Some(TxType::DctDct);
        }
        if kind == TxType::Identity {
            let digits = |&difference: &i16| (2 * u32::from(difference.unsigned_abs()) + 1).ilog2();
            if differences.iter().map(digits).sum::<u32>() * LEAST_PARTS >= limit {
                return None;
            }
            let spots = Places::new(size, Class::Both).spots;
            levels.extend(spots.iter().map(|spot| {
                let index = usize::from(spot.index);
                i32::from(differences[index % height * width + index / height])
            }));
            let last = levels.iter().rposition(|&level| level != 0)?;
            levels.truncate(last + 1);
            return Some(kind);
        }

        let is_simple = is_constant && kind == TxType::DctDct;
        if !is_simple && width * height > MAX_AREA {
            return None;
        }
        self.coder.find_exact_levels(kind, size, differences, levels);
        output.clear();
        output.extend_from_slice(predicted);
        self.quality.segment = SAMPLES;
        let quantizer = &self.quality.quantizers()[plane];
        self.coder.rebuild(kind, size, (quantizer, None), levels, output, width);
        let changes = output.iter().zip(predicted).map(|(&a, &b)| a as i16 - b as i16);
        changes.eq(differences.iter().copied()).then_some(kind)
    }
}
