//! Predicting the blocks of intra frames, and adding what their transforms give.

use super::blocks::{take, Painter, Palettes};
use crate::block::{mode, TxSize};
use crate::predict::cfl::luma_end;
use crate::predict::direct::{Edges, Needs, Way};
use crate::predict::intra::{predict_directly, EdgeFilter, IntraMode};
use crate::predict::known::Around;
use crate::sample::{AnySamples, Sample};
use crate::simd::has_vectors;
use crate::tile::{Coefficient, PlannedBlock, PlannedTransform};

impl<T: Sample> Painter<'_, T> {
    /// Makes the samples of an intra block. Takes the coefficients of its transforms.
    pub(super) fn draw_intra(
        &mut self,
        block: &PlannedBlock,
        mut transforms: &[PlannedTransform],
        coefficients: &mut &[Coefficient],
        palettes: Option<&Palettes>,
    ) {
        let size = block.info.size;
        if size.width4() <= 16 && size.height4() <= 16 {
            let count = transforms.iter().take_while(|planned| planned.plane == 0).count();
            let size = (size.width4(), size.height4());
            self.draw_part(block, size, take(&mut transforms, count), coefficients, palettes);
            let size = (block.uv_size.width4(), block.uv_size.height4());
            self.draw_part(block, size, transforms, coefficients, palettes);
            return;
        }
        // The transforms of larger blocks come for 64x64 luma samples at a time.
        while let Some(first) = transforms.first() {
            let (shift_x, shift_y) = self.drawing.shifts(first.plane.into());
            let (width, height) = (16 >> shift_x, 16 >> shift_y);
            let is_in_part = |planned: &&PlannedTransform| {
                (planned.plane > 0) == (first.plane > 0)
                    && (planned.row ^ first.row) < height
                    && (planned.column ^ first.column) < width
            };
            let count = transforms.iter().take_while(is_in_part).count();
            let (size, part) = ((width.into(), height.into()), take(&mut transforms, count));
            self.draw_part(block, size, part, coefficients, palettes);
        }
    }

    /// Makes the samples of luma or of both color planes, for a part of an intra block that has up to
    /// 64x64 luma samples. Its size is in units of 4 samples.
    fn draw_part(
        &mut self,
        block: &PlannedBlock,
        size: (usize, usize),
        transforms: &[PlannedTransform],
        coefficients: &mut &[Coefficient],
        palettes: Option<&Palettes>,
    ) {
        let Some(first) = transforms.first() else { return };
        let kind = usize::from(first.plane > 0);
        let place = (usize::from(first.row), usize::from(first.column));
        let known = self.known.plane(kind);
        let around = known.around(place, size);
        let mode = IntraMode {
            mode: if kind > 0 { block.info.uv_mode() } else { block.info.mode },
            angle_delta: block.angle_delta[kind],
            filter: block.filter_intra.filter(|_| kind == 0).map(usize::from),
        };
        let palettes = palettes.filter(|_| block.info.palette_sizes()[kind] > 0);
        let mut way = None;
        if T::IS_BYTE && has_vectors() && palettes.is_none() && known.surrounds(&around) {
            let edges = match block.has_smooth_neighbors[kind] {
                _ if !self.drawing.sequence.intra_edge_filter => Edges::Plain,
                false => Edges::Filtered,
                true => Edges::FilteredMore,
            };
            way = Way::new(mode, first.transform.size, edges);
        }
        match way {
            Some(way) => self.draw_from_picture(block, &way, &around, transforms, coefficients),
            None => {
                self.draw_with_copies(block, (mode, palettes), &around, transforms, coefficients);
            }
        }
        self.known.mark(kind, place, size);
    }

    /// Predicts the samples of transforms straight from the picture, and adds what they give.
    #[inline(always)]
    fn draw_from_picture(
        &mut self,
        block: &PlannedBlock,
        way: &Way,
        around: &Around,
        transforms: &[PlannedTransform],
        coefficients: &mut &[Coefficient],
    ) {
        let kind = usize::from(transforms[0].plane > 0);
        if self.known.plane(kind).is_first_row(around.rows.start) {
            let size = transforms[0].transform.size;
            let last = (around.rows.start, around.columns.end - size.width4());
            let goes_on = way.needs == Needs::Above && around.goes_on_above(last, size);
            let more = if goes_on { size.width4().min(size.height4()) } else { 0 };
            self.take_line((around.columns.end + more) << self.drawing.shifts(kind).0);
        }
        let is_from_luma = kind > 0 && block.info.uv_mode() == mode::CFL;
        for planned in transforms {
            self.take_coefficients(coefficients, planned);
            let size = planned.transform.size;
            let (row, column) = (usize::from(planned.row), usize::from(planned.column));
            let goes_on = match way.needs {
                Needs::Nothing => false,
                Needs::Above => around.goes_on_above((row, column), size),
                Needs::Left => around.goes_on_left((row, column), size),
            };
            let more = if goes_on { size.width().min(size.height()) } else { 0 };
            let samples = &mut self.planes[usize::from(planned.plane)];
            let stride = samples.stride();
            let samples = samples.tail_mut(row * 4 - 1, column * 4 - 1);
            let AnySamples::Bytes(bytes) = T::any(samples) else { return };
            way.predict(&mut self.lines, bytes, stride, size, more);
            if is_from_luma {
                self.add_luma_changes(block, planned.plane.into(), (row, column), size);
                self.add_transform(block, planned);
            } else if planned.count > 0 && !block.lossless {
                let output = &mut samples[stride + 1..];
                planned.transform.add(self.coefficients, output, stride, 8);
            } else {
                self.add_transform(block, planned);
            }
        }
    }

    /// Predicts the samples of transforms in any way, and adds what they give.
    #[inline(never)]
    fn draw_with_copies(
        &mut self,
        block: &PlannedBlock,
        (mode, palettes): (IntraMode, Option<&Palettes>),
        around: &Around,
        transforms: &[PlannedTransform],
        coefficients: &mut &[Coefficient],
    ) {
        for planned in transforms {
            self.take_coefficients(coefficients, planned);
            let (plane, size) = (usize::from(planned.plane), planned.transform.size);
            let place = (usize::from(planned.row), usize::from(planned.column));
            if let Some(palettes) = palettes {
                self.predict_from_palette(block, plane, place, size, palettes);
            } else {
                self.predict_intra(block, plane, place, size, mode, around.goes_on(place, size));
                if mode.mode == mode::CFL {
                    self.add_luma_changes(block, plane, place, size);
                }
            }
            self.add_transform(block, planned);
        }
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
    /// samples of the plane. `goes_on` tells whether the samples above and to the left of the area go
    /// on behind it.
    pub(super) fn predict_intra(
        &mut self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        mode: IntraMode,
        goes_on: (bool, bool),
    ) {
        let bit_depth = self.drawing.sequence.info.bit_depth;
        let known = self.known.plane(plane.min(1));
        // Samples of other tiles cannot be used.
        let counts = known.count_samples((row, column), size, goes_on);
        let reach = mode.reach(size.width(), size.height());

        let (y, x) = (row * 4, column * 4);
        if known.is_first_row(row) && counts.0 > 0 {
            let end = x + counts.0.min(reach.0.max(4));
            self.take_line((end << self.drawing.shifts(plane).0).div_ceil(4));
        }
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
