//! Predicting blocks and adding what the transforms give.

use super::inter::{Predictions, Sources};
use super::Drawing;
use crate::block::{flag, mode, TxSize};
use crate::filter::cdef::Region;
use crate::filter::deblock::Edges;
use crate::grid::Grid;
use crate::predict::cfl::{luma_end, LumaChanges};
use crate::predict::direct::{self, Way};
use crate::predict::inter::Source;
use crate::predict::intra::{predict_directly, EdgeFilter, IntraMode, IntraPredictor};
use crate::predict::known::KnownParts;
use crate::sample::{AnySamples, Sample};
use crate::simd::has_vectors;
use crate::tile::{palette_areas, Plan, PlannedBlock, PlannedTransform};
use crate::transform::{Coefficients, Transform};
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
    coefficients: &'a mut Coefficients,
    /// What the filters need to know about the blocks.
    edges: &'a mut Edges,
    region: &'a mut Region,
    /// Where the current tile is.
    rows: Range<usize>,
    columns: Range<usize>,
    known: KnownParts,
    /// How much of the line above the row is there.
    known_above: usize,
    /// The samples around the last transform.
    predictor: IntraPredictor,
    /// Memory for predicting straight from the picture.
    lines: direct::Lines,
    /// What a color plane gets from luma, which is the same for both of them.
    luma_changes: LumaChanges,
}

/// The palettes of a block: the colors of each plane, and the color of each sample.
struct Palettes<'a> {
    colors: &'a [[u16; 8]; 3],
    /// For luma and for both color planes.
    indices: [&'a [u8]; 2],
}

/// Takes the first items from a list.
fn take<'a, T>(list: &mut &'a [T], count: usize) -> &'a [T] {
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
            lines: direct::Lines::default(),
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
            for transform in take(&mut transforms, usize::from(block.transforms)) {
                let (plane, size) = (usize::from(transform.plane), transform.size);
                let place = (usize::from(transform.row), usize::from(transform.column));
                // The transform reads several of these at once, which has to wait for writing them. So
                // something else comes between.
                for coefficient in take(&mut coefficients, usize::from(transform.count)) {
                    self.coefficients.set::<T>(coefficient.position(), coefficient.value());
                }
                if !is_inter {
                    self.predict_transform(block, plane, place, size, palettes.as_ref());
                    self.known.mark(plane, place, (size.width4(), size.height4()));
                }
                if transform.count > 0 {
                    self.add_transform(block, transform);
                }
            }
        }
        self.finish_superblock(size);
    }

    /// Allows predicting others from all planes of a block.
    fn mark_known(&mut self, block: &PlannedBlock) {
        let (row, column) = block.place();
        for plane in 0..if block.has_chroma { 3 } else { 1 } {
            let (shift_x, shift_y) = self.drawing.shifts(plane);
            let size = if plane > 0 { block.uv_size } else { block.info.size };
            let place = (row >> shift_y, column >> shift_x);
            self.known.mark(plane, place, (size.width4(), size.height4()));
        }
    }

    /// Lets the row below use the last line of a superblock.
    fn finish_superblock(&self, size: usize) {
        self.drawing.hand_over_line(self.index, self.planes, self.known.superblock.1 + size);
    }

    /// Predicts the area of a transform. The position is in units of 4 samples of the plane.
    fn predict_transform(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        palettes: Option<&Palettes>,
    ) {
        let kind = plane.min(1);
        match palettes {
            Some(palettes) if block.info.palette_sizes()[kind] > 0 => {
                self.predict_from_palette(block, plane, place, size, palettes);
            }
            _ => {
                let mode = IntraMode {
                    mode: [block.info.mode, block.info.uv_mode()][kind],
                    angle_delta: block.angle_delta[kind],
                    filter: block.filter_intra.filter(|_| plane == 0).map(usize::from),
                };
                self.predict_intra(block, plane, place, size, mode);
                if mode.mode == mode::CFL {
                    self.add_luma_changes(block, plane, place, size);
                }
            }
        }
    }

    /// Adds the transformed coefficients.
    fn add_transform(&mut self, block: &PlannedBlock, planned: &PlannedTransform) {
        let transform = Transform {
            size: planned.size,
            kind: planned.kind,
            lossless: block.lossless,
            columns: usize::from(planned.columns),
            rows: usize::from(planned.rows),
            bit_depth: self.drawing.sequence.info.bit_depth,
        };
        let output = &mut self.planes[usize::from(planned.plane)];
        let stride = output.stride();
        let place = (usize::from(planned.row) * 4, usize::from(planned.column) * 4);
        transform.add(self.coefficients, output.tail_mut(place.0, place.1), stride);
    }

    fn predict_from_palette(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        palettes: &Palettes,
    ) {
        let (shift_x, shift_y) = self.drawing.shifts(plane);
        let first = block.place();
        let y = (row - (first.0 >> shift_y)) * 4;
        let x = (column - (first.1 >> shift_x)) * 4;
        let colors = &palettes.colors[plane];
        let block_size = if plane > 0 { block.uv_size } else { block.info.size };
        let width = block_size.width();
        let indices = palettes.indices[plane.min(1)][y * width + x..].chunks(width);
        for (y, indices) in indices.enumerate().take(size.height()) {
            let columns = column * 4..column * 4 + size.width();
            let row = self.planes[plane].row_mut(row * 4 + y, columns);
            for (sample, &index) in row.iter_mut().zip(indices) {
                *sample = T::new(i32::from(colors[usize::from(index % 8)]));
            }
        }
    }

    /// Predicts an area of a block from the samples around it. The position is in units of 4
    /// samples of the plane.
    pub(super) fn predict_intra(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        mode: IntraMode,
    ) {
        if self.predict_from_picture(block, plane, (row, column), size, mode) {
            return;
        }
        let (shift_x, shift_y) = self.drawing.shifts(plane);
        let bit_depth = self.drawing.sequence.info.bit_depth;

        // Samples of other tiles cannot be used.
        let have_above = row > self.rows.start >> shift_y;
        let have_left = column > self.columns.start >> shift_x;
        let (above_count, left_count) =
            self.known.samples_around(plane, (row, column), size, (have_above, have_left));
        let reach = mode.reach(size.width(), size.height());

        let (y, x) = (row * 4, column * 4);
        if self.known.plane(plane).is_first_row(row) && have_above {
            self.take_line(((x + above_count.min(reach.0.max(4))) << shift_x).div_ceil(4));
        }
        let counts = (above_count, left_count);
        if predict_directly(&mut self.planes[plane], (y, x), size, mode, counts, bit_depth) {
            return;
        }
        let predictor = &mut self.predictor;
        predictor.set_size(size.width_log2(), size.height_log2(), bit_depth);
        predictor.load_parts(&self.planes[plane], (y, x), counts, reach);

        let edge_filter = || {
            let is_smooth = block.has_smooth_neighbors[plane.min(1)];
            let filter = EdgeFilter::new(is_smooth, (y, x), size, self.known.plane_end(plane));
            self.drawing.sequence.intra_edge_filter.then_some(filter)
        };
        let output = &mut self.planes[plane];
        let stride = output.stride();
        predictor.run(mode, edge_filter, output.tail_mut(y, x), stride);
    }

    /// Predicts an area straight from the picture, if this is possible: for most areas with 8-bit
    /// samples that are not at the edges of a tile.
    #[inline(always)]
    fn predict_from_picture(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
        mode: IntraMode,
    ) -> bool {
        if !T::IS_BYTE || !has_vectors() {
            return false;
        }
        let known = self.known.plane(plane);
        let Some(way) = Way::new(mode, size).filter(|_| known.surrounds(place, size)) else {
            return false;
        };
        let [needs_above, needs_left] = way.needs_more();
        let goes_on_above = needs_above && known.goes_on_above(place, size);
        let goes_on = goes_on_above || needs_left && known.goes_on_left(place, size);
        let more = if goes_on { size.width4().min(size.height4()) } else { 0 };
        if known.is_first_row(place.0) {
            let end = place.1 + size.width4() + if goes_on_above { more } else { 0 };
            self.take_line(end << self.drawing.shifts(plane).0);
        }

        let edges = match block.has_smooth_neighbors[plane.min(1)] {
            _ if !self.drawing.sequence.intra_edge_filter => direct::Edges::Plain,
            false => direct::Edges::Filtered,
            true => direct::Edges::FilteredMore,
        };
        let plane = &mut self.planes[plane];
        let stride = plane.stride();
        let samples = T::any(plane.tail_mut(place.0 * 4 - 1, place.1 * 4 - 1));
        if let AnySamples::Bytes(samples) = samples {
            way.predict(&mut self.lines, samples, stride, size, edges, more * 4);
        }
        true
    }

    /// Gets the line above the row from the task that makes it, at least up to `end`. This is in
    /// units of 4 luma samples.
    #[inline(always)]
    fn take_line(&mut self, end: usize) {
        if self.known_above < end {
            self.known_above =
                self.drawing.take_line(self.index, self.planes, self.known_above, end);
        }
    }

    /// Adds the differences between luma samples and their average to a color plane.
    fn add_luma_changes(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) {
        let (luma, color) = self.planes.split_at_mut(1);
        // Such a block is small enough to have one area in each plane.
        if plane == 1 {
            let frame_size = &self.drawing.header.size;
            let luma_size = if block.lossless { TxSize::T4x4 } else { block.tx_size };
            let end = luma_end(block.place(), block.info.size, luma_size, frame_size);
            let shifts = self.drawing.shifts(plane);
            self.luma_changes.update(&luma[0], (row, column), size, shifts, end);
        }
        let color = &mut color[plane - 1];
        let stride = color.stride();
        let output = color.tail_mut(row * 4, column * 4);
        let alpha = block.cfl_alpha[plane - 1];
        self.luma_changes.add(alpha, output, stride, self.drawing.sequence.info.bit_depth);
    }
}
