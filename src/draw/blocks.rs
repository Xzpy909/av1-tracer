//! Predicting blocks and adding what the transforms give.

use super::inter::{Predictions, Sources};
use super::Drawing;
use crate::block::flag;
use crate::filter::cdef::Region;
use crate::filter::deblock::Edges;
use crate::grid::Grid;
use crate::predict::cfl::LumaChanges;
use crate::predict::direct::Lines;
use crate::predict::inter::Source;
use crate::predict::intra::IntraPredictor;
use crate::predict::known::KnownParts;
use crate::sample::Sample;
use crate::tile::{palette_areas, Coefficient, Plan, PlannedBlock, PlannedTransform};
use crate::transform::{add_lossless, Coefficients};
use std::ops::Range;

/// Makes the samples of a row of superblocks, before the filters.
///
/// Positions called `row` and `column` are in units of 4 luma samples, unless a comment says
/// something else.
pub(super) struct Painter<'a, T> {
    pub drawing: &'a Drawing<T>,
    /// The number of the row.
    pub index: usize,
    pub planes: &'a mut [Grid<T>],
    pub predictions: &'a mut Option<Box<Predictions<T>>>,
    pub sources: Sources<'a, T>,
    pub(super) coefficients: &'a mut Coefficients,
    /// What the filters need to know about the blocks.
    edges: &'a mut Edges,
    region: &'a mut Region,
    /// Where the current tile is.
    rows: Range<usize>,
    columns: Range<usize>,
    pub(super) known: KnownParts,
    /// How much of the line above the row is there.
    pub(super) known_above: usize,
    /// The samples around the last transform.
    pub(super) predictor: IntraPredictor,
    /// Memory for predicting straight from the picture.
    pub(super) lines: Lines,
    /// What a color plane gets from luma, which is the same for both of them.
    pub(super) luma_changes: LumaChanges,
}

/// The palettes of a block: the colors of each plane, and the color of each sample.
pub(super) struct Palettes<'a> {
    pub colors: &'a [[u16; 8]; 3],
    /// For luma and for both color planes.
    pub indices: [&'a [u8]; 2],
}

/// Takes the first items from a list.
pub(super) fn take<'a, T>(list: &mut &'a [T], count: usize) -> &'a [T] {
    let (first, rest) = list.split_at(count);
    *list = rest;
    first
}

impl<'a, T: Sample> Painter<'a, T> {
    pub fn new(
        drawing: &'a Drawing<T>,
        index: usize,
        planes: &'a mut [Grid<T>],
        predictions: &'a mut Option<Box<Predictions<T>>>,
        coefficients: &'a mut Coefficients,
        (edges, region): (&'a mut Edges, &'a mut Region),
    ) -> Self {
        Painter {
            drawing,
            index,
            planes,
            predictions,
            sources: std::array::from_fn(|i| {
                let picture = drawing.references[i].as_deref()?;
                Some([0, 1, 2].map(|plane| Source::new(picture, plane)))
            }),
            coefficients,
            edges,
            region,
            rows: 0..0,
            columns: 0..0,
            known: KnownParts::new(drawing.shifts(1), &drawing.header.size),
            known_above: 0,
            predictor: IntraPredictor::new(2, 2, 8),
            lines: Lines::default(),
            luma_changes: LumaChanges::default(),
        }
    }

    /// Makes the blocks of a tile, which is a part of the frame.
    pub fn draw(&mut self, plan: &Plan) {
        self.rows = plan.rows.clone();
        self.columns = plan.columns.clone();
        let size = self.drawing.sequence.superblock_size() / 4;
        let mut parts = &plan.parts[..];
        let mut overlaps = &plan.overlaps[..];
        let mut transforms = &plan.transforms[..];
        let mut coefficients = &plan.coefficients[..];
        let mut colors = &plan.colors[..];
        let mut color_indices = &plan.color_indices[..];
        let mut warp_samples = plan.warp_samples.iter();
        let mut level_changes = plan.level_changes.iter();
        let mut is_first = true;
        // The first block of the superblock that is not marked as known yet
        let mut unmarked = 0;
        let (deblock, header) = (&self.drawing.filters.deblock, &self.drawing.header);
        let mut changes = [0; 4];
        let has_references = header.frame_type.has_references();
        self.region.add_choices(&plan.cdef);
        for (i, block) in plan.blocks.iter().enumerate() {
            if has_references {
                let next = plan.blocks.get(i + 1).filter(|next| next.info.has(flag::INTER));
                next.into_iter().for_each(|next| self.load_early(next));
            }
            let (row, column) = block.place();
            let superblock = (row & !(size - 1), column & !(size - 1));
            if is_first || superblock != self.known.superblock {
                if !is_first {
                    self.finish_superblock(size);
                }
                is_first = false;
                self.known.start(superblock, size, (&self.rows, &self.columns));
                unmarked = i;
                changes = level_changes.next().copied().unwrap_or_default();
            }
            if deblock.is_used() {
                let rows = row..row + block.info.size.height4();
                let sizes = (&block.info, block.tx_size);
                deblock.add(self.edges, header, sizes, changes, rows, column);
                for part in take(&mut parts, usize::from(block.parts)) {
                    let (row, column) =
                        (row + usize::from(part.row), column + usize::from(part.column));
                    deblock.add_part(self.edges, row..row + part.size.height4(), column, part.size);
                }
            }
            if !block.info.has(flag::SKIP) {
                self.region.blocks.add((row, column), block.info.size);
            }

            let is_inter = block.info.has(flag::INTER);
            if !is_inter || block.inter_intra.is_some() {
                // Only few blocks of inter frames are predicted from others around them.
                plan.blocks[unmarked..i].iter().for_each(|block| self.mark_known(block));
                unmarked = if is_inter { i } else { i + 1 };
            }
            if is_inter && has_references {
                let overlaps = take(&mut overlaps, usize::from(block.overlaps));
                self.predict_inter(&plan.blocks[..=i], overlaps, &mut warp_samples);
            } else if is_inter {
                self.copy_block(block);
            }
            let mut palettes = None;
            if block.info.palette_sizes() != [0; 2] {
                let areas = palette_areas(&block.info, block.uv_size);
                let indices = areas.map(|(width, height)| take(&mut color_indices, width * height));
                palettes = Some(Palettes { colors: &take(&mut colors, 1)[0], indices });
            }
            let transforms = take(&mut transforms, usize::from(block.transforms));
            if !is_inter {
                self.draw_intra(block, transforms, &mut coefficients, palettes.as_ref());
                continue;
            }
            for planned in transforms {
                self.take_coefficients(&mut coefficients, planned);
                self.add_transform(block, planned);
            }
        }
        self.finish_superblock(size);
    }

    /// Allows predicting others from all planes of a block. The color planes have the same size, so one
    /// of them is enough.
    fn mark_known(&mut self, block: &PlannedBlock) {
        let (row, column) = block.place();
        for kind in 0..if block.has_chroma { 2 } else { 1 } {
            let (shift_x, shift_y) = self.drawing.shifts(kind);
            let size = [block.info.size, block.uv_size][kind];
            let place = (row >> shift_y, column >> shift_x);
            self.known.mark(kind, place, (size.width4(), size.height4()));
        }
    }

    /// Lets the row below use the last line of a superblock.
    fn finish_superblock(&self, size: usize) {
        self.drawing.hand_over_line(self.index, self.planes, self.known.superblock.1 + size);
    }

    /// Takes the coefficients of a transform from the plan. The transform reads several of them at once,
    /// which has to wait for writing them. So it is best if something else comes between.
    #[inline(always)]
    pub(super) fn take_coefficients(
        &mut self,
        coefficients: &mut &[Coefficient],
        planned: &PlannedTransform,
    ) {
        let coefficients = take(coefficients, usize::from(planned.count)).iter();
        let places_and_values = coefficients.map(|one| (one.position(), one.value()));
        self.coefficients.set::<T>(places_and_values);
    }

    /// Adds what a transform gives for its coefficients.
    pub(super) fn add_transform(&mut self, block: &PlannedBlock, planned: &PlannedTransform) {
        if planned.count == 0 {
            return;
        }
        let output = &mut self.planes[usize::from(planned.plane)];
        let stride = output.stride();
        let output = output.tail_mut(usize::from(planned.row) * 4, usize::from(planned.column) * 4);
        let bit_depth = self.drawing.sequence.info.bit_depth;
        if block.lossless {
            add_lossless(self.coefficients, output, stride, bit_depth);
        } else {
            planned.transform.add(self.coefficients, output, stride, bit_depth);
        }
    }
}
