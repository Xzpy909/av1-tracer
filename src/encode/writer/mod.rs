//! Writing blocks, in the order of the specification.

mod inter;
mod palette;

use super::coefficients::{CoefficientWriter, LevelRoom, TypeContext};
use super::edges::{Edges, PartEdges};
use super::frame::FrameContext;
use super::plan::{parts, PlanReader, PlannedBlock, Square};
use super::symbol::{Gap, SymbolSink};
use crate::block::{mode, BlockSize, TxSize};
use crate::cdf::Cdfs;
use crate::header::TxMode;
use crate::predict::intra::IntraMode;
use crate::tile::candidates::Surroundings;
use crate::tile::modes::code_segment;
use crate::tile::Partition;

/// The base 2 logarithm of the size of the parts of superblocks.
const PART_LOG2: usize = 6;

/// Writes what is known about blocks. With another receiver for the symbols, this can also count
/// how many bits something takes, or let the probabilities adapt.
pub(super) struct BlockWriter<'a, S> {
    pub frame: &'a FrameContext<'a>,
    pub symbols: &'a mut S,
    pub cdfs: &'a mut Cdfs,
    pub edges: &'a mut Edges,
    /// The blocks written so far. Only inter frames need them.
    pub surroundings: Surroundings<'a>,
    /// This is for `CoefficientWriter`.
    pub level_room: &'a mut LevelRoom,
    /// Whether the directional filter is still missing for the current part of the superblock with
    /// 64x64 samples. It belongs to the first block with coefficients.
    pub needs_filter: bool,
    /// Whether the changes of the deblocking levels are still missing. They belong to the first block
    /// of the superblock, except if that is all of it and has no coefficients.
    pub needs_level_changes: bool,
}

impl<S: SymbolSink> BlockWriter<'_, S> {
    /// Writes a superblock with all blocks inside of it.
    pub fn superblock(&mut self, square: Square, plan: &mut PlanReader, edges: &mut PartEdges) {
        self.needs_level_changes = true;
        if square.log2 == PART_LOG2 {
            return self.part(square, plan, edges);
        }
        let partition = plan.partition();
        *self.edges = edges.around((square.row, square.column));
        self.partition(square, partition);
        if partition != Partition::Split {
            for _ in square.blocks(partition, &self.frame.header.size) {
                self.large_block(plan, edges);
            }
            return;
        }
        for part in square.quarters() {
            if part.is_inside(&self.frame.header.size) {
                self.part(part, plan, edges);
            }
        }
    }

    /// Writes a part of a superblock with 64x64 samples.
    pub fn part(&mut self, square: Square, plan: &mut PlanReader, edges: &mut PartEdges) {
        let place = (square.row, square.column);
        *self.edges = edges.around(place);
        self.needs_filter = true;
        self.square(square, plan);
        edges.keep(place, self.edges);
    }

    /// Writes a square with all blocks inside of it.
    pub fn square(&mut self, square: Square, plan: &mut PlanReader) {
        let frame_size = &self.frame.header.size;
        if !square.is_inside(frame_size) {
            return;
        }
        let partition = plan.partition();
        self.partition(square, partition);
        if partition == Partition::Split && square.log2 > 3 {
            square.quarters().into_iter().for_each(|quarter| self.square(quarter, plan));
            return;
        }
        square.blocks(partition, frame_size).for_each(|_| self.block(plan));
    }

    /// Writes how a square is split.
    pub fn partition(&mut self, square: Square, partition: Partition) {
        let (has_rows, has_columns) = square.has_halves(&self.frame.header.size);
        if !has_rows && !has_columns {
            return;
        }
        let log2 = square.log2;
        let context = self.edges.partition_context((square.row, square.column), log2);
        let modes = &mut self.cdfs.modes;
        let cdf: &mut [u16] = match log2 {
            3 => &mut modes.partition_8[context],
            7 => &mut modes.partition_128[context],
            _ => &mut modes.partition_16_to_64[log2 - 4][context],
        };
        if has_rows && has_columns {
            self.symbols.symbol(partition as usize, cdf);
        } else {
            self.symbols.split_at_edge(partition == Partition::Split, cdf, has_columns);
        }
    }

    /// Writes a block with more than 64 samples on one side.
    fn large_block(&mut self, plan: &mut PlanReader, edges: &mut PartEdges) {
        let block = plan.block();
        *self.edges = edges.around((block.row, block.column));
        self.needs_filter = true;
        self.start_block(block);
        if !block.skip {
            for part in block.parts() {
                *self.edges = edges.around((part.row, part.column));
                self.tx_tree(&part);
                edges.keep((part.row, part.column), self.edges);
            }
            for part in block.parts() {
                *self.edges = edges.around((part.row, part.column));
                self.transforms(&part, plan);
                edges.keep((part.row, part.column), self.edges);
            }
        }
        edges.finish_large(block, self.frame.shifts(1));
    }

    fn block(&mut self, plan: &mut PlanReader) {
        let block = plan.block();
        self.start_block(block);
        if block.inter.is_some() {
            if !block.skip {
                self.tx_tree(block);
            }
        } else {
            self.luma_mode(block, block.luma);
            if block.has_chroma {
                self.chroma_mode(block);
            }
            let palettes = plan.palettes(block);
            self.luma_palette(block, palettes[0]);
            self.chroma_palette(block, palettes[1]);
            self.filter_intra(block, block.luma);
            for (plane, palette) in palettes.into_iter().enumerate() {
                if let Some(palette) = palette {
                    self.palette_indices(block, plane, palette);
                    self.edges.keep_colors(block, plane, palette);
                }
            }
            self.tx_size(block);
        }
        self.transforms(block, plan);
        self.edges.finish_block(block, self.frame.shifts(1));
    }

    /// Writes what comes first in a block, and everything about its motion if it has any.
    fn start_block(&mut self, block: &PlannedBlock) {
        self.skip(block);
        self.segment(block);
        if !block.skip && std::mem::take(&mut self.needs_filter) {
            let part = self.frame.part(block.row, block.column);
            self.symbols.leave_gap(Gap::DirectionalFilter(part));
        }
        let is_empty = block.skip && block.size == self.frame.superblock_block();
        if std::mem::take(&mut self.needs_level_changes) && !is_empty {
            self.symbols.leave_gap(Gap::LevelChanges);
        }
        if !block.skip_mode {
            self.is_inter(block);
            if let Some(mode) = &block.inter {
                self.inter_mode(block, mode);
            }
        }
    }

    /// Writes whether a block has no coefficients, or even no details at all.
    pub fn skip(&mut self, block: &PlannedBlock) {
        if self.frame.allows_skip_mode(block.size) {
            let context = self.neighbors(block).skip_mode_context();
            self.symbols.flag(block.skip_mode, &mut self.cdfs.modes.skip_mode[context]);
        }
        if !block.skip_mode {
            let context = self.edges.skip_context((block.row, block.column));
            self.symbols.flag(block.skip, &mut self.cdfs.modes.skip[context]);
        }
    }

    /// Writes the segment of a block. One without coefficients has the predicted one.
    pub fn segment(&mut self, block: &PlannedBlock) {
        let segmentation = &self.frame.header.segmentation;
        if !segmentation.enabled || block.skip {
            return;
        }
        let (predicted, context) = self.edges.predict_segment((block.row, block.column));
        let count = segmentation.last_active_segment + 1;
        let coded = code_segment(block.segment, predicted, count);
        self.symbols.symbol(usize::from(coded), &mut self.cdfs.modes.segment_id[context]);
    }

    pub fn luma_mode(&mut self, block: &PlannedBlock, mode: IntraMode) {
        let modes = &mut self.cdfs.modes;
        let cdf = if self.frame.inter.is_some() {
            &mut modes.y_mode[block.size.group()]
        } else {
            let [above, left] = self.edges.mode_contexts((block.row, block.column));
            &mut modes.intra_frame_y_mode[above][left]
        };
        self.symbols.symbol(usize::from(mode.mode), cdf);
        self.angle_delta(block.size, mode);
    }

    fn angle_delta(&mut self, size: BlockSize, mode: IntraMode) {
        if has_angles(size) && mode::is_directional(mode.mode) {
            let cdf = &mut self.cdfs.modes.angle_delta[usize::from(mode.mode - mode::V)];
            self.symbols.symbol((mode.angle_delta + 3) as usize, cdf);
        }
    }

    pub fn chroma_mode(&mut self, block: &PlannedBlock) {
        let (luma, mode) = (usize::from(block.luma.mode), usize::from(block.chroma.mode));
        let modes = &mut self.cdfs.modes;
        if self.frame.allows_cfl(block) {
            self.symbols.symbol(mode, &mut modes.uv_mode_with_cfl[luma]);
        } else {
            self.symbols.symbol(mode, &mut modes.uv_mode_without_cfl[luma]);
        }
        if block.chroma.mode == mode::CFL {
            self.cfl_alphas(block.cfl_alpha);
        }
        self.angle_delta(block.size, block.chroma);
    }

    /// Writes by how much the color planes follow luma. At least one number must not be zero.
    pub fn cfl_alphas(&mut self, alphas: [i8; 2]) {
        let modes = &mut self.cdfs.modes;
        // Zero, minus or plus
        let signs = alphas.map(|alpha| match alpha {
            0 => 0,
            ..0 => 1,
            _ => 2,
        });
        self.symbols.symbol(signs[0] * 3 + signs[1] - 1, &mut modes.cfl_sign);
        for i in 0..2 {
            if signs[i] > 0 {
                let context = (signs[i] - 1) * 3 + signs[1 - i];
                let size = usize::from(alphas[i].unsigned_abs());
                self.symbols.symbol(size - 1, &mut modes.cfl_alpha[context]);
            }
        }
    }

    /// Writes whether a luma block with the mode for averages is predicted in another way.
    pub fn filter_intra(&mut self, block: &PlannedBlock, mode: IntraMode) {
        let is_possible = mode.mode == mode::DC && block.palette_sizes[0] == 0;
        if !is_possible || !self.frame.allows_filter_intra(block.size) {
            return;
        }
        let modes = &mut self.cdfs.modes;
        self.symbols.flag(mode.filter.is_some(), &mut modes.filter_intra[block.size as usize]);
        if let Some(filter) = mode.filter {
            self.symbols.symbol(filter, &mut modes.filter_intra_mode);
        }
    }

    /// Writes how the luma transforms of an inter block are split.
    pub fn tx_tree(&mut self, block: &PlannedBlock) {
        if block.is_lossless {
            return;
        }
        let place = (block.row, block.column);
        let size = block.size.max_tx_size();
        self.tx_split(block, place, size, 0, block.tx_splits & 1 == 1);
        if block.tx_splits & 1 == 1 {
            for (i, (place, part)) in parts(place, size).enumerate() {
                self.tx_split(block, place, part, 1, block.tx_splits >> (i + 1) & 1 == 1);
            }
        }
    }

    /// Writes whether a luma transform of an inter block is split.
    pub fn tx_split(
        &mut self,
        block: &PlannedBlock,
        place: (usize, usize),
        size: TxSize,
        depth: usize,
        is_split: bool,
    ) {
        let frame_size = &self.frame.header.size;
        if self.frame.header.tx_mode != TxMode::Select
            || place.0 >= frame_size.mi_rows
            || place.1 >= frame_size.mi_cols
        {
            return;
        }
        if size != TxSize::T4x4 {
            let context = self.edges.tx_split_context(place, block.size, size);
            self.symbols.flag(is_split, &mut self.cdfs.modes.txfm_split[context]);
        }
        if !is_split {
            self.edges.set_tx_size(place, size);
        } else if depth == 1 {
            for (place, part) in parts(place, size) {
                self.edges.set_tx_size(place, part);
            }
        }
    }

    /// Writes how often the largest luma transform is split.
    pub fn tx_size(&mut self, block: &PlannedBlock) {
        if self.frame.header.tx_mode != TxMode::Select
            || block.size == BlockSize::B4x4
            || block.is_lossless
        {
            return;
        }
        let largest = block.size.max_tx_size();
        let depth = usize::from(block.tx_size != largest)
            + usize::from(block.tx_size != largest && block.tx_size != largest.split());
        let context = self.edges.tx_size_context((block.row, block.column), largest);
        let modes = &mut self.cdfs.modes;
        match block.size.max_tx_depth() {
            0 | 1 => self.symbols.symbol(depth, &mut modes.tx_depth_8[context]),
            n => self.symbols.symbol(depth, &mut modes.tx_depth_16_to_64[n - 2][context]),
        }
    }

    /// Writes the coefficients of a block, if it has some.
    fn transforms(&mut self, block: &PlannedBlock, plan: &mut PlanReader) {
        if block.skip && block.inter.is_some() {
            self.edges.clear_coefficients(block, self.frame.shifts(1));
            return;
        }
        let frame_size = &self.frame.header.size;
        for plane in 0..block.planes(self.frame.sequence.planes()) {
            let shifts = self.frame.shifts(plane);
            for (place, size) in block.transforms(plane, shifts, frame_size) {
                let (kind, levels) = plan.transform();
                let mut value = 0;
                if !block.skip {
                    let mut writer = CoefficientWriter {
                        symbols: self.symbols,
                        cdfs: self.cdfs,
                        room: self.level_room,
                    };
                    let types = (plane == 0).then(|| TypeContext::new(block));
                    let contexts = self.edges.coefficient_contexts(block, plane, place, size);
                    value = writer.write(size, kind, levels, types, contexts);
                }
                let end = self.frame.plane_end4(plane);
                self.edges.set_coefficients(plane, place, size, end, value);
            }
        }
    }
}

/// Whether the angles of directional modes can be changed.
pub(super) fn has_angles(size: BlockSize) -> bool {
    size >= BlockSize::B8x8
}
