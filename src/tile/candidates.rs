//! Finding motion vectors that are likely for a block, from the blocks around it and from earlier
//! frames.

use super::neighbors::Neighbors;
use crate::block::{flag, mode, BlockInfo, Mv};
use crate::grid::Grid;
use crate::header::{
    FrameHeader, GlobalMotion, MotionKind, SequenceHeader, INTRA_FRAME, NONE, WARP_PRECISION,
};
use crate::motion::SavedMotion;
use std::ops::Range;

/// One vector, or two for blocks with two reference frames. The second is zero if unused.
type Vectors = [Mv; 2];

/// The most candidates that are kept.
const MAX_CANDIDATES: usize = 8;

/// Added to the weight of candidates from the closest blocks, so they come first.
const NEAREST_WEIGHT: u32 = 640;

#[derive(Clone, Copy, Default)]
struct Candidate {
    vectors: Vectors,
    weight: u32,
}

/// Candidates for the motion vectors of a block, starting with the most likely ones.
#[derive(Clone, Copy, Default)]
pub(crate) struct Candidates {
    list: [Candidate; MAX_CANDIDATES],
    pub count: usize,
    /// The motion of the whole frame at this block.
    pub global: Vectors,
    /// Contexts for reading the prediction mode.
    pub new_mv_context: usize,
    pub zero_mv_context: usize,
    pub ref_mv_context: usize,
    /// Whether one of the blocks came with a new vector.
    found_new_mv: bool,
}

impl Candidates {
    /// The vectors at a position. There are always at least two for blocks with one reference.
    pub fn vectors(&self, index: usize) -> Vectors {
        self.list[index].vectors
    }

    fn add(&mut self, vectors: Vectors, weight: u32) {
        let is_same = |[first, second]: Vectors| (first == vectors[0]) & (second == vectors[1]);
        let known = self.list[..self.count].iter_mut().find(|c| is_same(c.vectors));
        if let Some(candidate) = known {
            candidate.weight += weight;
        } else if self.count < MAX_CANDIDATES {
            self.list[self.count] = Candidate { vectors, weight };
            self.count += 1;
        }
    }

    /// The context for reading whether to go on after a candidate.
    pub fn drl_context(&self, index: usize) -> usize {
        let is_nearest = |i: usize| self.list[i].weight >= NEAREST_WEIGHT;
        match (is_nearest(index), is_nearest(index + 1)) {
            _ if index + 1 >= self.count => 0,
            (true, true) => 0,
            (true, false) => 1,
            _ => 2,
        }
    }
}

/// What is known when the vectors of a block are needed.
#[derive(Clone, Copy)]
pub(crate) struct Surroundings<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// Motion that is expected from earlier frames, for each 8x8 luma samples.
    pub motion_field: Option<&'a Grid<SavedMotion>>,
    /// Where the tile is.
    pub rows: &'a Range<usize>,
    pub columns: &'a Range<usize>,
    /// The blocks that come before this one.
    pub blocks: &'a Grid<BlockInfo>,
}

/// A block at a position. Its size and its reference frames are known.
#[derive(Clone, Copy)]
pub(crate) struct Located<'a> {
    pub row: usize,
    pub column: usize,
    pub info: &'a BlockInfo,
}

/// The last motion of an earlier frame that was used for a block. Most often, the next one is the
/// same.
struct EarlierMotion {
    /// How far away the reference frames of the block are.
    distances: [i32; 2],
    motion: SavedMotion,
    vectors: Vectors,
}

impl<'a> Surroundings<'a> {
    /// The block at a position, if it is in this tile.
    pub fn block_at(&self, row: Option<usize>, column: Option<usize>) -> Option<&'a BlockInfo> {
        let (row, column) = (row?, column?);
        let inside = self.rows.contains(&row) && self.columns.contains(&column);
        inside.then(|| &self.blocks[(row, column)])
    }

    /// The blocks next to the upper left corner of the one at a position.
    pub fn neighbors(&self, row: usize, column: usize) -> Neighbors {
        Neighbors {
            above: self.block_at(row.checked_sub(1), Some(column)).copied(),
            left: self.block_at(Some(row), column.checked_sub(1)).copied(),
        }
    }

    /// Collects candidates for a block whose reference frames are known.
    pub fn find_candidates(&self, block: Located) -> Candidates {
        let size = block.info.size;
        let (width, height) = (size.width4(), size.height4());
        let (row, column) = (block.row, block.column);
        let references = block.info.references;
        let mut found = Candidates {
            global: [self.global_vector(block, references[0]), Mv::ZERO],
            ..Candidates::default()
        };
        if block.info.is_compound() {
            found.global[1] = self.global_vector(block, references[1]);
        }
        let candidates = &mut found;

        let mut found_above = self.scan_row(block, candidates, 1);
        let mut found_left = self.scan_column(block, candidates, 1);
        let above = row.checked_sub(1);
        if width.max(height) <= 16 {
            found_above |= self.scan_point(block, candidates, above, Some(column + width));
        }
        let close_matches = usize::from(found_above) + usize::from(found_left);
        let found_new_mv = usize::from(candidates.found_new_mv);
        let nearest = candidates.count;
        for candidate in &mut candidates.list[..nearest] {
            candidate.weight += NEAREST_WEIGHT;
        }

        if self.header.ref_frame_mvs {
            self.scan_earlier_motion(block, candidates);
        }
        found_above |= self.scan_point(block, candidates, above, column.checked_sub(1));
        found_above |= self.scan_row(block, candidates, 3);
        found_left |= self.scan_column(block, candidates, 3);
        if height > 1 {
            found_above |= self.scan_row(block, candidates, 5);
        }
        if width > 1 {
            found_left |= self.scan_column(block, candidates, 5);
        }
        let matches = usize::from(found_above) + usize::from(found_left);

        let (near, far) = candidates.list[..candidates.count].split_at_mut(nearest);
        near.sort_by_key(|c| std::cmp::Reverse(c.weight));
        far.sort_by_key(|c| std::cmp::Reverse(c.weight));
        if candidates.count < 2 {
            self.add_other_candidates(block, candidates);
        }

        (candidates.new_mv_context, candidates.ref_mv_context) = match close_matches {
            0 => (matches.min(1), matches),
            1 => (3 - found_new_mv, 2 + matches),
            _ => (5 - found_new_mv, 5),
        };

        // Blocks may lie outside of the frame, but not far.
        let frame_size = &self.header.size;
        let range = |position: usize, length: usize, end: usize| {
            let border = 128 + length as i32 * 32;
            let to_start = -(position as i32 * 32);
            let to_end = (end as i32 - (position + length) as i32) * 32;
            (to_start - border, to_end + border)
        };
        let (min_row, max_row) = range(row, height, frame_size.mi_rows);
        let (min_col, max_col) = range(column, width, frame_size.mi_cols);
        for candidate in &mut candidates.list[..candidates.count] {
            for mv in &mut candidate.vectors[..1 + usize::from(block.info.is_compound())] {
                let row = i32::from(mv.row).clamp(min_row, max_row);
                *mv = Mv::new(row, i32::from(mv.col).clamp(min_col, max_col));
            }
        }
        found
    }

    /// The motion of the whole frame at the center of a block.
    fn global_vector(&self, block: Located, reference: i8) -> Mv {
        if reference <= INTRA_FRAME {
            return Mv::ZERO;
        }
        let header = self.header;
        let GlobalMotion { kind, params } = header.global_motion[reference as usize];
        let mv = match kind {
            MotionKind::Identity => Mv::ZERO,
            MotionKind::Translation => {
                Mv::new(params[0] >> (WARP_PRECISION - 3), params[1] >> (WARP_PRECISION - 3))
            }
            _ => {
                let size = block.info.size;
                let x = (block.column * 4 + size.width() / 2 - 1) as i32;
                let y = (block.row * 4 + size.height() / 2 - 1) as i32;
                let one = 1 << WARP_PRECISION;
                let col = (params[2] - one) * x + params[3] * y + params[0];
                let row = params[4] * x + (params[5] - one) * y + params[1];
                if header.high_precision_mv {
                    let round = |v| round_signed(v, WARP_PRECISION - 3);
                    Mv::new(round(row), round(col))
                } else {
                    let round = |v| round_signed(v, WARP_PRECISION - 2) * 2;
                    Mv::new(round(row), round(col))
                }
            }
        };
        self.lower_precision(mv)
    }

    /// Removes the bits of a vector that are not used in this frame.
    fn lower_precision(&self, mv: Mv) -> Mv {
        let header = self.header;
        if header.high_precision_mv {
            return mv;
        }
        let lower = |value: i16| {
            let value = i32::from(value);
            if header.integer_mv {
                ((value.abs() + 3) >> 3 << 3) * value.signum()
            } else {
                value - value % 2
            }
        };
        Mv::new(lower(mv.row), lower(mv.col))
    }

    /// Looks at the blocks in a row above, 1 to 5 rows away. Returns whether one of them uses the
    /// same reference frames.
    fn scan_row(&self, block: Located, candidates: &mut Candidates, distance: usize) -> bool {
        let width = block.info.size.width4();
        let end = width.min(16).min(self.header.size.mi_cols - block.column);
        let (mut row, mut column) = (block.row, block.column);
        let mut min_length = 1;
        if distance > 1 {
            // Only one of two rows and columns is needed at this distance.
            row += row % 2;
            column += 1 - column % 2;
            min_length = 2;
        }
        if width >= 16 {
            min_length = 4;
        }
        let row = row.checked_sub(distance);
        let mut found = false;
        let mut i = 0;
        while i < end {
            let Some(other) = self.block_at(row, Some(column + i)) else { break };
            let length = width.min(other.size.width4()).max(min_length);
            found |= self.add_candidate(block, candidates, other, length as u32 * 2);
            i += length;
        }
        found
    }

    /// Looks at the blocks in a column to the left, 1 to 5 columns away.
    fn scan_column(&self, block: Located, candidates: &mut Candidates, distance: usize) -> bool {
        let height = block.info.size.height4();
        let end = height.min(16).min(self.header.size.mi_rows - block.row);
        let (mut row, mut column) = (block.row, block.column);
        let mut min_length = 1;
        if distance > 1 {
            row += 1 - row % 2;
            column += column % 2;
            min_length = 2;
        }
        if height >= 16 {
            min_length = 4;
        }
        let column = column.checked_sub(distance);
        let mut found = false;
        let mut i = 0;
        while i < end {
            let Some(other) = self.block_at(Some(row + i), column) else { break };
            let length = height.min(other.size.height4()).max(min_length);
            found |= self.add_candidate(block, candidates, other, length as u32 * 2);
            i += length;
        }
        found
    }

    /// Looks at a single place, which may not have been decoded yet.
    fn scan_point(
        &self,
        block: Located,
        candidates: &mut Candidates,
        row: Option<usize>,
        column: Option<usize>,
    ) -> bool {
        match self.block_at(row, column) {
            Some(other) if other.has(flag::DECODED) => {
                self.add_candidate(block, candidates, other, 4)
            }
            _ => false,
        }
    }

    /// Adds the vectors of another block if it has the same reference frames.
    fn add_candidate(
        &self,
        block: Located,
        candidates: &mut Candidates,
        other: &BlockInfo,
        weight: u32,
    ) -> bool {
        if !other.has(flag::INTER) {
            return false;
        }
        let references = block.info.references;
        let is_large = other.size.width().min(other.size.height()) >= 8;
        let is_global = is_large && matches!(other.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV);
        let global = candidates.global;
        let vector = |list: usize, other_list: usize| {
            let motion = &self.header.global_motion[references[list] as usize];
            if is_global && motion.kind > MotionKind::Translation {
                global[list]
            } else {
                self.lower_precision(other.mv[other_list])
            }
        };
        let mut found = false;
        if block.info.is_compound() {
            if other.references == references {
                let vectors = [vector(0, 0), vector(1, 1)];
                candidates.add(vectors, weight);
                found = true;
            }
        } else {
            for list in 0..2 {
                if other.references[list] == references[0] {
                    let vectors = [vector(0, list), Mv::ZERO];
                    candidates.add(vectors, weight);
                    found = true;
                }
            }
        }
        candidates.found_new_mv |= found && mode::has_new_mv(other.mode);
        found
    }

    /// Uses the motion of earlier frames, at places in the block and just behind it.
    fn scan_earlier_motion(&self, block: Located, candidates: &mut Candidates) {
        let distances = block.info.references.map(|reference| {
            // This makes the vector zero.
            if reference <= INTRA_FRAME {
                return 0;
            }
            let hint = self.header.order_hints[reference as usize];
            self.sequence.relative_distance(self.header.order_hint, hint)
        });
        let mut earlier =
            EarlierMotion { distances, motion: SavedMotion::default(), vectors: [Mv::ZERO; 2] };
        let size = block.info.size;
        let (width, height) = (size.width4(), size.height4());
        let step = |length: usize| if length >= 16 { 4 } else { 2 };
        for y in (0..height.min(16)).step_by(step(height)) {
            for x in (0..width.min(16)).step_by(step(width)) {
                let place = (block.row + y, block.column + x);
                self.add_earlier_motion(block, candidates, &mut earlier, place);
            }
        }
        if (2..16).contains(&width) && (2..16).contains(&height) {
            let (row, column) = (block.row, block.column);
            let places = [
                (row + height, column.wrapping_sub(2)),
                (row + height, column + width),
                (row + height - 2, column + width),
            ];
            for (y, x) in places {
                // Only inside of the same 64x64 samples
                if y / 16 == row / 16 && x / 16 == column / 16 {
                    self.add_earlier_motion(block, candidates, &mut earlier, (y, x));
                }
            }
        }
    }

    fn add_earlier_motion(
        &self,
        block: Located,
        candidates: &mut Candidates,
        earlier: &mut EarlierMotion,
        (row, column): (usize, usize),
    ) {
        let is_first = (row, column) == (block.row, block.column);
        let (row, column) = (row | 1, column | 1);
        if !self.rows.contains(&row) || !self.columns.contains(&column) {
            return;
        }
        if is_first {
            candidates.zero_mv_context = 1;
        }
        let Some(field) = self.motion_field else { return };
        let motion = field[(row / 2, column / 2)];
        if motion.distance == 0 {
            return;
        }
        if motion != earlier.motion {
            earlier.motion = motion;
            earlier.vectors =
                earlier.distances.map(|distance| self.lower_precision(motion.over(distance)));
        }
        let vectors = earlier.vectors;
        if is_first {
            let is_far = vectors.iter().zip(&candidates.global).any(|(mv, global)| {
                mv.row.abs_diff(global.row) >= 16 || mv.col.abs_diff(global.col) >= 16
            });
            candidates.zero_mv_context = usize::from(is_far);
        }
        candidates.add(vectors, 2);
    }

    /// If there are not enough candidates, takes vectors to other reference frames, and then the
    /// motion of the whole frame.
    fn add_other_candidates(&self, block: Located, candidates: &mut Candidates) {
        let size = block.info.size;
        let frame_size = &self.header.size;
        let count = size.width4().min(frame_size.mi_cols - block.column);
        let count = count.min(size.height4()).min(frame_size.mi_rows - block.row).min(16);
        let is_compound = block.info.is_compound();
        // For blocks with two references: vectors to the same frame, and to other frames
        let mut same = [Few::default(); 2];
        let mut different = [Few::default(); 2];
        for is_left in [false, true] {
            let mut i = 0;
            while i < count && candidates.count < 2 {
                let other = if is_left {
                    self.block_at(Some(block.row + i), block.column.checked_sub(1))
                } else {
                    self.block_at(block.row.checked_sub(1), Some(block.column + i))
                };
                let Some(other) = other else { break };
                for (mv, reference) in other.mv.into_iter().zip(other.references) {
                    if reference <= INTRA_FRAME {
                        continue;
                    }
                    if is_compound {
                        for (list, own) in block.info.references.into_iter().enumerate() {
                            if reference == own && same[list].count < 2 {
                                same[list].push(mv);
                            } else {
                                different[list].push(self.turn(mv, reference, own));
                            }
                        }
                    } else {
                        let mv = self.turn(mv, reference, block.info.references[0]);
                        let vectors = [mv, Mv::ZERO];
                        let known = &candidates.list[..candidates.count];
                        if known.iter().all(|c| c.vectors != vectors) {
                            candidates.add(vectors, 2);
                        }
                    }
                }
                i += if is_left { other.size.height4() } else { other.size.width4() };
            }
        }
        if !is_compound {
            // These do not count as candidates.
            for candidate in &mut candidates.list[candidates.count.min(2)..2] {
                candidate.vectors = [candidates.global[0], Mv::ZERO];
            }
            return;
        }
        let mut combined = [candidates.global; 2];
        for list in 0..2 {
            let found = same[list].iter().chain(different[list].iter());
            for (vectors, mv) in combined.iter_mut().zip(found) {
                vectors[list] = mv;
            }
        }
        if candidates.count == 1 {
            let is_known = combined[0] == candidates.list[0].vectors;
            candidates.list[1] = Candidate { vectors: combined[usize::from(is_known)], weight: 2 };
        } else {
            candidates.list[0] = Candidate { vectors: combined[0], weight: 2 };
            candidates.list[1] = Candidate { vectors: combined[1], weight: 2 };
        }
        candidates.count = 2;
    }

    /// Reverses a vector if it goes to the future and another reference frame is in the past, or
    /// the other way around.
    fn turn(&self, mv: Mv, reference: i8, own: i8) -> Mv {
        let bias = &self.header.sign_bias;
        if own > INTRA_FRAME && bias[reference as usize] != bias[own as usize] {
            Mv { row: -mv.row, col: -mv.col }
        } else {
            mv
        }
    }

    /// Whether a block next to this one could lend its motion vector to the edge.
    pub fn has_inter_neighbors(&self, block: Located) -> bool {
        let size = block.info.size;
        let frame_size = &self.header.size;
        let is_inter = |other: Option<&BlockInfo>| other.is_some_and(|b| !b.is_intra());
        let columns = block.column..(block.column + size.width4()).min(frame_size.mi_cols);
        let rows = block.row..(block.row + size.height4()).min(frame_size.mi_rows);
        let (above, left) = (block.row.checked_sub(1), block.column.checked_sub(1));
        columns.step_by(2).any(|column| is_inter(self.block_at(above, Some(column | 1))))
            || rows.step_by(2).any(|row| is_inter(self.block_at(Some(row | 1), left)))
    }

    /// Collects blocks around this one with the same reference frame, which show how the motion
    /// changes from place to place.
    pub fn find_warp_samples(&self, block: Located) -> WarpSamples {
        let mut samples = WarpSamples::default();
        self.visit_closest(block, |row, column, other| {
            if other.references == [block.info.references[0], NONE] {
                samples.add(block, (row, column), other);
            }
        });
        if samples.count == 0 && samples.scanned > 0 {
            samples.count = 1;
        }
        samples
    }

    /// The reference frames for which `find_warp_samples` finds something, with one bit for each
    /// name. The references of the block itself do not matter.
    pub fn names_with_warp_samples(&self, block: Located) -> u8 {
        let mut names = 0;
        self.visit_closest(block, |_, _, other| {
            if other.references[1] == NONE {
                names |= 1 << other.references[0];
            }
        });
        names
    }

    /// Calls a function with the place of each decoded block that touches this one from above or
    /// from the left.
    fn visit_closest(&self, block: Located, mut visit: impl FnMut(usize, usize, &BlockInfo)) {
        let size = block.info.size;
        let (width, height) = (size.width4(), size.height4());
        let (row, column) = (block.row, block.column);
        let frame_size = &self.header.size;
        let mut visit = |row: Option<usize>, column: Option<usize>| {
            let other = self.block_at(row, column)?;
            if other.has(flag::DECODED) {
                visit(row?, column?, other);
            }
            Some(other.size)
        };
        let mut use_top_left = true;
        let mut use_top_right = true;
        let above = row.checked_sub(1);
        let left = column.checked_sub(1);
        if let Some(other) = visit(above, Some(column)) {
            let other_width = other.width4();
            if width <= other_width {
                let offset = column % other_width;
                use_top_left &= offset == 0;
                use_top_right &= other_width - offset <= width;
            } else {
                let mut i = other_width;
                while i < width.min(frame_size.mi_cols - column) {
                    let Some(other) = visit(above, Some(column + i)) else { break };
                    i += width.min(other.width4());
                }
            }
        }
        if let Some(other) = visit(Some(row), left) {
            let other_height = other.height4();
            if height <= other_height {
                use_top_left &= row % other_height == 0;
            } else {
                let mut i = other_height;
                while i < height.min(frame_size.mi_rows - row) {
                    let Some(other) = visit(Some(row + i), left) else { break };
                    i += height.min(other.height4());
                }
            }
        }
        if use_top_left {
            visit(above, left);
        }
        if use_top_right && width.max(height) <= 16 {
            visit(above, Some(column + width));
        }
    }
}

/// Where the centers of other blocks are, and where they come from in the reference frame. Each
/// has a row and a column for both, in units of 1/8 sample.
#[derive(Clone, Copy, Default)]
pub(crate) struct WarpSamples {
    list: [[i32; 4]; 8],
    count: usize,
    /// How many were looked at, including the ones whose motion was too different.
    scanned: usize,
}

impl WarpSamples {
    pub fn as_slice(&self) -> &[[i32; 4]] {
        &self.list[..self.count]
    }

    /// Adds a block at a position if there is still room, and if its motion is not too different.
    fn add(&mut self, block: Located, (row, column): (usize, usize), other: &BlockInfo) {
        if self.scanned >= self.list.len() {
            return;
        }
        // The centers of both blocks, in units of 1/8 sample
        let center = |start: usize, length: usize| ((start * 4 + length * 2) as i32 - 1) * 8;
        let start = |position: usize, length: usize| position & !(length - 1);
        let (width, height) = (other.size.width4(), other.size.height4());
        let y = center(start(row, height), height);
        let x = center(start(column, width), width);

        let own = block.info.mv[0];
        let difference = u32::from(other.mv[0].row.abs_diff(own.row))
            + u32::from(other.mv[0].col.abs_diff(own.col));
        let size = block.info.size;
        let is_close = difference <= size.width().max(size.height()).clamp(16, 112) as u32;
        self.scanned += 1;
        if !is_close && self.scanned > 1 {
            return;
        }
        self.list[self.count] =
            [y, x, y + i32::from(other.mv[0].row), x + i32::from(other.mv[0].col)];
        self.count += usize::from(is_close);
    }
}

/// Up to two motion vectors.
#[derive(Clone, Copy, Default)]
struct Few {
    vectors: [Mv; 2],
    count: usize,
}

impl Few {
    fn push(&mut self, mv: Mv) {
        if self.count < 2 {
            self.vectors[self.count] = mv;
            self.count += 1;
        }
    }

    fn iter(&self) -> impl Iterator<Item = Mv> + '_ {
        self.vectors[..self.count].iter().copied()
    }
}

/// Divides by a power of two. The result is rounded to the nearest number, and away from zero in
/// the middle.
fn round_signed(value: i32, bits: u32) -> i32 {
    ((value.abs() + (1 << bits >> 1)) >> bits) * value.signum()
}
