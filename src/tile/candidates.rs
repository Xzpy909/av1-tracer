//! Finding motion vectors that are likely for a block, from the blocks around it and from earlier
//! frames.

use super::neighbors::Neighbors;
use crate::block::{flag, mode, BlockInfo, BlockSize, Mv};
use crate::grid::Grid;
use crate::header::{
    FrameHeader, GlobalMotion, MotionKind, SequenceHeader, INTRA_FRAME, NONE, WARP_PRECISION,
};
use crate::motion::{MotionField, SavedMotion};
use std::ops::Range;

/// One vector, or two for blocks with two reference frames. The second is zero if unused.
type Vectors = [Mv; 2];

/// Both vectors in a single number, because they are compared very often.
#[inline(always)]
fn pack([first, second]: Vectors) -> u64 {
    let pack = |mv: Mv| u64::from(mv.row as u16) | u64::from(mv.col as u16) << 16;
    pack(first) | pack(second) << 32
}

#[inline(always)]
fn unpack(vectors: u64) -> Vectors {
    [vectors, vectors >> 32].map(|mv| Mv { row: mv as i16, col: (mv >> 16) as i16 })
}

/// The most candidates that are kept.
const MAX_CANDIDATES: usize = 8;

/// Added to the weight of candidates from the closest blocks, so they come first.
const NEAREST_WEIGHT: u32 = 640;

/// Candidates for the motion vectors of a block, starting with the most likely ones.
#[derive(Clone, Copy, Default)]
pub(crate) struct Candidates {
    vectors: [u64; MAX_CANDIDATES],
    weights: [u32; MAX_CANDIDATES],
    pub count: usize,
    /// The motion of the whole frame at this block.
    pub global: Vectors,
    /// The smallest and the largest vector that a candidate can have, for rows and columns.
    limits: [[i32; 2]; 2],
    /// Contexts for reading the prediction mode.
    pub new_mv_context: usize,
    pub zero_mv_context: usize,
    pub ref_mv_context: usize,
    /// The last motion of an earlier frame that was looked at, and where it leads for the
    /// reference frames of the block. Most often, the next one is the same.
    earlier: (SavedMotion, u64),
}

impl Candidates {
    /// The vectors at a position. There are always at least two for blocks with one reference.
    pub fn vectors(&self, index: usize) -> Vectors {
        let vectors = unpack(self.vectors[index]);
        if index >= self.count {
            return vectors;
        }
        let [rows, columns] = self.limits;
        vectors.map(|mv| {
            let row = i32::from(mv.row).clamp(rows[0], rows[1]);
            Mv::new(row, i32::from(mv.col).clamp(columns[0], columns[1]))
        })
    }

    /// Whether the closest blocks have already decided which vectors a mode uses. This is only for
    /// candidates from `find_nearest`.
    pub fn are_enough_for(&self, block_mode: u8) -> bool {
        match block_mode {
            mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV => true,
            // Only the first one is used.
            mode::NEAREST_MV
            | mode::NEAREST_NEAREST_MV
            | mode::NEAREST_NEW_MV
            | mode::NEW_NEAREST_MV => self.count == 1,
            _ => false,
        }
    }

    /// The context for reading whether to go on after a candidate.
    pub fn drl_context(&self, index: usize) -> usize {
        let is_nearest = |i: usize| self.weights[i] >= NEAREST_WEIGHT;
        match (is_nearest(index), is_nearest(index + 1)) {
            _ if index + 1 >= self.count => 0,
            (true, true) => 0,
            (true, false) => 1,
            _ => 2,
        }
    }

    /// Adds a candidate, or only its weight if it is known. Doing this without branches is not
    /// faster.
    #[inline(always)]
    fn add(&mut self, vectors: u64, weight: u32) {
        for i in 0..self.count.min(MAX_CANDIDATES) {
            if self.vectors[i] == vectors {
                self.weights[i] += weight;
                return;
            }
        }
        if self.count < MAX_CANDIDATES {
            self.vectors[self.count] = vectors;
            self.weights[self.count] = weight;
            self.count += 1;
        }
    }

    /// Puts the candidates with the largest weights first.
    #[inline(always)]
    fn sort(&mut self) {
        for i in 1..self.count.min(MAX_CANDIDATES) {
            let (vectors, weight) = (self.vectors[i], self.weights[i]);
            let mut place = i;
            while place > 0 && self.weights[place - 1] < weight {
                self.vectors[place] = self.vectors[place - 1];
                self.weights[place] = self.weights[place - 1];
                place -= 1;
            }
            self.vectors[place] = vectors;
            self.weights[place] = weight;
        }
    }
}

/// What is known when the vectors of a block are needed.
#[derive(Clone, Copy)]
pub(crate) struct Surroundings<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// Motion that is expected from earlier frames.
    pub motion_field: Option<&'a MotionField>,
    /// Where the tile is.
    pub rows: &'a Range<usize>,
    pub columns: &'a Range<usize>,
    /// The blocks that come before this one.
    pub blocks: &'a Grid<BlockInfo>,
    /// How many rows of the current superblocks have been decoded, for each column of the tile.
    /// Without this, `flag::DECODED` tells which places have been decoded.
    pub decoded_rows: Option<&'a [u8]>,
}

/// A block at a position. Its size and its reference frames are known.
#[derive(Clone, Copy)]
pub(crate) struct Located<'a> {
    pub row: usize,
    pub column: usize,
    pub info: &'a BlockInfo,
}

/// Looks for the candidates of a block. `TWO` tells whether it has two reference frames.
struct Search<'a, const TWO: bool> {
    around: &'a Surroundings<'a>,
    found: &'a mut Candidates,
    row: usize,
    column: usize,
    /// The size of the block in units of 4 samples.
    width: usize,
    height: usize,
    /// How many rows and columns lie inside of the frame, but at most 16.
    rows: usize,
    columns: usize,
    references: [i8; 2],
    /// Whether the motion of the whole frame is more than a shift, for each of the references.
    has_warps: [bool; 2],
}

impl<'a> Surroundings<'a> {
    /// The block at a position, if it is in this tile.
    #[inline]
    pub fn block_at(&self, row: Option<usize>, column: Option<usize>) -> Option<&'a BlockInfo> {
        let (row, column) = (row?, column?);
        let inside = self.rows.contains(&row) && self.columns.contains(&column);
        inside.then(|| &self.blocks[(row, column)])
    }

    /// The blocks next to the upper left corner of the one at a position.
    #[inline]
    pub fn neighbors(&self, row: usize, column: usize) -> Neighbors {
        Neighbors {
            above: self.block_at(row.checked_sub(1), Some(column)).copied(),
            left: self.block_at(Some(row), column.checked_sub(1)).copied(),
        }
    }

    /// Collects candidates for a block whose reference frames are known.
    pub fn find_candidates(&self, block: Located) -> Candidates {
        let mut found = Candidates::default();
        self.find_nearest(block, &mut found);
        self.find_others(block, &mut found);
        found
    }

    /// Looks only at the blocks that touch a block. This gives the contexts, but `find_others` has
    /// to follow for most modes: `are_enough_for` tells for which ones.
    pub fn find_nearest(&self, block: Located, found: &mut Candidates) {
        match block.info.is_compound() {
            true => self.search::<true>(block, found).find_nearest(block),
            false => self.search::<false>(block, found).find_nearest(block),
        }
    }

    /// Completes the candidates with those from places further away and from earlier frames.
    pub fn find_others(&self, block: Located, found: &mut Candidates) {
        match block.info.is_compound() {
            true => self.search::<true>(block, found).find_others(),
            false => self.search::<false>(block, found).find_others(),
        }
    }

    #[inline(always)]
    fn search<'b, const TWO: bool>(
        &'b self,
        block: Located,
        found: &'b mut Candidates,
    ) -> Search<'b, TWO> {
        let size = block.info.size;
        let frame_size = &self.header.size;
        let has_warp = |reference: i8| {
            let motion = self.header.global_motion.get(reference as usize);
            motion.is_some_and(|motion| motion.kind > MotionKind::Translation)
        };
        let [first, second] = block.info.references;
        Search {
            around: self,
            found,
            row: block.row,
            column: block.column,
            width: size.width4(),
            height: size.height4(),
            rows: size.height4().min(16).min(frame_size.mi_rows - block.row),
            columns: size.width4().min(16).min(frame_size.mi_cols - block.column),
            references: [first, second],
            has_warps: [has_warp(first), TWO && has_warp(second)],
        }
    }

    /// The motion of the whole frame at the center of a block.
    #[inline]
    fn global_vector(&self, block: Located, reference: i8) -> Mv {
        if reference <= INTRA_FRAME {
            return Mv::ZERO;
        }
        let header = self.header;
        let GlobalMotion { kind, params } = &header.global_motion[reference as usize];
        let mv = match kind {
            MotionKind::Identity => return Mv::ZERO,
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

    /// Removes the bits of a vector that are not used in this frame. Those of the blocks in this
    /// frame never have such bits.
    #[inline]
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
}

impl<const TWO: bool> Search<'_, TWO> {
    fn find_nearest(mut self, block: Located) {
        let around = self.around;
        let global = |list: usize| around.global_vector(block, self.references[list]);
        self.found.global = [global(0), if TWO { global(1) } else { Mv::ZERO }];
        // Blocks may lie outside of the frame, but not far.
        let frame_size = &around.header.size;
        let range = |position: usize, length: usize, end: usize| {
            let border = 128 + length as i32 * 32;
            let to_start = -(position as i32 * 32);
            let to_end = (end as i32 - (position + length) as i32) * 32;
            [to_start - border, to_end + border]
        };
        self.found.limits = [
            range(self.row, self.height, frame_size.mi_rows),
            range(self.column, self.width, frame_size.mi_cols),
        ];

        let mut found_new_mv = false;
        let mut add = |search: &mut Self, other: &BlockInfo, weight: u32| {
            let vectors = search.vectors_of(other);
            if let Some(vectors) = vectors {
                search.found.add(vectors, weight);
                found_new_mv |= mode::has_new_mv(other.mode);
            }
            vectors.is_some()
        };
        let mut found_above = self.scan(true, 1, &mut add);
        let found_left = self.scan(false, 1, &mut add);
        if self.width.max(self.height) <= 16 {
            if let Some(other) = around.top_right(self.row, self.column + self.width) {
                found_above |= add(&mut self, other, 4);
            }
        }
        for weight in &mut self.found.weights {
            *weight += NEAREST_WEIGHT;
        }

        let new = usize::from(found_new_mv);
        (self.found.new_mv_context, self.found.ref_mv_context) = if found_above && found_left {
            (5 - new, 5)
        } else {
            let matches = usize::from(found_above || self.has_match_above())
                + usize::from(found_left || self.has_match_left());
            match found_above || found_left {
                true => (3 - new, 2 + matches),
                false => (matches.min(1), matches),
            }
        };
        if !TWO && around.header.ref_frame_mvs {
            let earlier = self.earlier_motion(self.row, self.column);
            let is_close = earlier.is_some_and(|vectors| {
                let ([mv, _], [global, _]) = (unpack(vectors), self.found.global);
                mv.row.abs_diff(global.row) < 16 && mv.col.abs_diff(global.col) < 16
            });
            self.found.zero_mv_context = usize::from(!is_close);
        }
    }

    fn find_others(mut self) {
        if self.around.header.ref_frame_mvs {
            self.add_earlier_motion();
        }
        let mut add = |search: &mut Self, other: &BlockInfo, weight: u32| {
            if let Some(vectors) = search.vectors_of(other) {
                search.found.add(vectors, weight);
            }
            false
        };
        let corner = self.around.block_at(self.row.checked_sub(1), self.column.checked_sub(1));
        if let Some(other) = corner {
            add(&mut self, other, 4);
        }
        for (is_row, distance) in [(true, 3), (false, 3), (true, 5), (false, 5)] {
            self.scan(is_row, distance, &mut add);
        }
        self.found.sort();
        if self.found.count < 2 {
            self.add_more();
        }
    }

    /// Whether one of the blocks further above has the same reference frames.
    fn has_match_above(&mut self) -> bool {
        let is_same = |search: &mut Self, other: &BlockInfo, _| search.vectors_of(other).is_some();
        let corner = self.around.block_at(self.row.checked_sub(1), self.column.checked_sub(1));
        corner.is_some_and(|other| self.vectors_of(other).is_some())
            || self.scan(true, 3, is_same)
            || self.scan(true, 5, is_same)
    }

    /// The same for the blocks further to the left.
    fn has_match_left(&mut self) -> bool {
        let is_same = |search: &mut Self, other: &BlockInfo, _| search.vectors_of(other).is_some();
        self.scan(false, 3, is_same) || self.scan(false, 5, is_same)
    }

    /// Calls a function for the blocks in a row above or in a column to the left, 1 to 5 rows or
    /// columns away, together with their weight. Returns whether it returned true for any of them.
    #[inline(always)]
    fn scan(
        &mut self,
        is_row: bool,
        distance: usize,
        mut visit: impl FnMut(&mut Self, &BlockInfo, u32) -> bool,
    ) -> bool {
        let around = self.around;
        let (blocks, stride) = (around.blocks.data(), around.blocks.stride());
        let start = around.blocks.index(self.row, self.column);
        // Whether the block lies at an odd position
        let (odd_row, odd_column) = (self.row % 2, self.column % 2);
        // Only one of two rows and columns is needed further away.
        let is_far = distance > 1;
        let (length, count, to_edge, back, step, shift);
        if is_row {
            (length, count, to_edge) = (self.width, self.columns, self.row - around.rows.start);
            (back, step) = (stride, 1);
            shift = odd_row * stride + 1 - odd_column;
        } else {
            (length, count, to_edge) = (self.height, self.rows, self.column - around.columns.start);
            (back, step) = (1, stride);
            shift = odd_column + (1 - odd_row) * stride;
        }
        let other_length = if is_row { self.height } else { self.width };
        let odd = if is_row { odd_row } else { odd_column };
        if to_edge + if is_far { odd } else { 0 } < distance || distance > 3 && other_length == 1 {
            return false;
        }
        let first = start + if is_far { shift } else { 0 } - distance * back;
        let min_length = if length >= 16 {
            4
        } else if is_far {
            2
        } else {
            1
        };
        let lengths = if is_row { &BlockSize::WIDTHS4 } else { &BlockSize::HEIGHTS4 };
        let mut found = false;
        let mut i = 0;
        while i < count {
            let other = &blocks[first + i * step];
            let length = length.min(usize::from(lengths[other.size as usize])).max(min_length);
            found |= visit(self, other, 2 * length as u32);
            i += length;
        }
        found
    }

    /// The vectors of another block, if it has the same reference frames.
    #[inline(always)]
    fn vectors_of(&self, other: &BlockInfo) -> Option<u64> {
        let mut vectors = other.mv;
        let is_same = if TWO {
            other.references == self.references
        } else {
            let [first, second] = other.references.map(|other| other == self.references[0]);
            vectors = [if first { vectors[0] } else { vectors[1] }, Mv::ZERO];
            first | second
        };
        if !(is_same & other.has(flag::INTER)) {
            return None;
        }
        if self.has_warps[0] | self.has_warps[1] {
            // Large blocks that follow the whole frame have no vectors of their own.
            let is_large = other.size.width().min(other.size.height()) >= 8;
            if is_large && matches!(other.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV) {
                for (list, vector) in vectors.iter_mut().enumerate() {
                    if self.has_warps[list] {
                        *vector = self.found.global[list];
                    }
                }
            }
        }
        Some(pack(vectors))
    }

    /// Uses the motion of earlier frames, at places in the block and just behind it.
    fn add_earlier_motion(&mut self) {
        let (row, column, width, height) = (self.row, self.column, self.width, self.height);
        let step = |length: usize| if length >= 16 { 4 } else { 2 };
        for y in (0..self.rows).step_by(step(height)) {
            for x in (0..self.columns).step_by(step(width)) {
                if let Some(vectors) = self.earlier_motion(row + y, column + x) {
                    self.found.add(vectors, 2);
                }
            }
        }
        if (2..16).contains(&width) && (2..16).contains(&height) {
            let places = [
                (row + height, column.wrapping_sub(2)),
                (row + height, column + width),
                (row + height - 2, column + width),
            ];
            for (y, x) in places {
                // Only inside of the same 64x64 samples
                let is_near = y / 16 == row / 16 && x / 16 == column / 16;
                if is_near && y < self.around.rows.end && self.around.columns.contains(&x) {
                    if let Some(vectors) = self.earlier_motion(y, x) {
                        self.found.add(vectors, 2);
                    }
                }
            }
        }
    }

    /// Where the motion of an earlier frame leads that passes through a place, if there is any.
    #[inline(always)]
    fn earlier_motion(&mut self, row: usize, column: usize) -> Option<u64> {
        let around = self.around;
        let motion = around.motion_field?[(row / 2, column / 2)];
        if motion.is_none() {
            return None;
        }
        if motion != self.found.earlier.0 {
            let vector = |list: usize| {
                let reference = self.references[list];
                if reference <= INTRA_FRAME {
                    return Mv::ZERO;
                }
                let hint = around.header.order_hints[reference as usize];
                let distance = around.sequence.relative_distance(around.header.order_hint, hint);
                around.lower_precision(motion.over(distance))
            };
            let vectors = [vector(0), if TWO { vector(1) } else { Mv::ZERO }];
            self.found.earlier = (motion, pack(vectors));
        }
        Some(self.found.earlier.1)
    }

    /// If there are not enough candidates, takes vectors to other reference frames, and then the
    /// motion of the whole frame.
    fn add_more(&mut self) {
        let around = self.around;
        let global = self.found.global;
        // For blocks with two references: vectors to the same frame, and to other frames
        let mut same = [Few::default(); 2];
        let mut different = [Few::default(); 2];
        let count = self.rows.min(self.columns);
        for is_left in [false, true] {
            let mut i = 0;
            while i < count && self.found.count < 2 {
                let other = if is_left {
                    around.block_at(Some(self.row + i), self.column.checked_sub(1))
                } else {
                    around.block_at(self.row.checked_sub(1), Some(self.column + i))
                };
                let Some(other) = other else { break };
                for (mv, reference) in other.mv.into_iter().zip(other.references) {
                    if reference <= INTRA_FRAME {
                        continue;
                    }
                    if TWO {
                        for (list, own) in self.references.into_iter().enumerate() {
                            if reference == own && same[list].count < 2 {
                                same[list].push(mv);
                            } else {
                                different[list].push(around.turn(mv, reference, own));
                            }
                        }
                    } else {
                        let mv = around.turn(mv, reference, self.references[0]);
                        let vectors = pack([mv, Mv::ZERO]);
                        if !self.found.vectors[..self.found.count].contains(&vectors) {
                            self.found.add(vectors, 2);
                        }
                    }
                }
                i += if is_left { other.size.height4() } else { other.size.width4() };
            }
        }
        if !TWO {
            // These do not count as candidates.
            for vectors in &mut self.found.vectors[self.found.count.min(2)..2] {
                *vectors = pack(global);
            }
            return;
        }
        let mut combined = [global; 2];
        for list in 0..2 {
            let found = same[list].iter().chain(different[list].iter());
            for (vectors, mv) in combined.iter_mut().zip(found) {
                vectors[list] = mv;
            }
        }
        let combined = combined.map(pack);
        if self.found.count == 1 {
            let is_known = combined[0] == self.found.vectors[0];
            self.found.vectors[1] = combined[usize::from(is_known)];
            self.found.weights[1] = 2;
        } else {
            self.found.vectors[..2].copy_from_slice(&combined);
            self.found.weights[..2].fill(2);
        }
        self.found.count = 2;
    }
}

impl Surroundings<'_> {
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
        self.visit_closest(block, |place, other| {
            if other.references == [block.info.references[0], NONE] {
                samples.add(block, place, other);
            }
            false
        });
        if samples.count == 0 && samples.scanned > 0 {
            samples.count = 1;
        }
        samples
    }

    /// Whether `find_warp_samples` finds something.
    pub fn has_warp_samples(&self, block: Located) -> bool {
        let references = [block.info.references[0], NONE];
        self.visit_closest(block, |_, other| other.references == references)
    }

    /// The reference frames for which `find_warp_samples` finds something, with one bit for each
    /// name. The references of the block itself do not matter.
    pub fn names_with_warp_samples(&self, block: Located) -> u8 {
        let mut names = 0;
        self.visit_closest(block, |_, other| {
            if other.references[1] == NONE {
                names |= 1 << other.references[0];
            }
            false
        });
        names
    }

    /// Calls a function with each block that touches this one from above or from the left, and with
    /// its row and column, until the function returns true. Returns whether it did.
    #[inline(always)]
    fn visit_closest(
        &self,
        block: Located,
        mut visit: impl FnMut((usize, usize), &BlockInfo) -> bool,
    ) -> bool {
        let size = block.info.size;
        let (width, height) = (size.width4(), size.height4());
        let (row, column) = (block.row, block.column);
        let frame_size = &self.header.size;
        let (has_above, has_left) = (row > self.rows.start, column > self.columns.start);
        let mut use_top_left = has_above && has_left;
        let mut use_top_right = has_above && width.max(height) <= 16;
        if has_above {
            let mut i = 0;
            while i < width.min(frame_size.mi_cols - column) {
                let place = (row - 1, column + i);
                let other = &self.blocks[place];
                if visit(place, other) {
                    return true;
                }
                let other_width = other.size.width4();
                if width <= other_width {
                    let offset = column % other_width;
                    use_top_left &= offset == 0;
                    use_top_right &= other_width - offset <= width;
                }
                i += width.min(other_width);
            }
        }
        if has_left {
            let mut i = 0;
            while i < height.min(frame_size.mi_rows - row) {
                let place = (row + i, column - 1);
                let other = &self.blocks[place];
                if visit(place, other) {
                    return true;
                }
                let other_height = other.size.height4();
                if height <= other_height {
                    use_top_left &= row % other_height == 0;
                }
                i += height.min(other_height);
            }
        }
        if use_top_left && visit((row - 1, column - 1), &self.blocks[(row - 1, column - 1)]) {
            return true;
        }
        if use_top_right {
            if let Some(other) = self.top_right(row, column + width) {
                return visit((row - 1, column + width), other);
            }
        }
        false
    }

    /// The block above a row and behind the end of a block, if it is in this tile and has been
    /// decoded.
    #[inline]
    fn top_right(&self, row: usize, column: usize) -> Option<&'_ BlockInfo> {
        let other = self.block_at(row.checked_sub(1), Some(column))?;
        let is_decoded = match self.decoded_rows {
            Some(rows) => {
                let superblock = self.sequence.superblock_size() / 4;
                usize::from(rows[column - self.columns.start]) >= row % superblock
            }
            None => other.has(flag::DECODED),
        };
        is_decoded.then_some(other)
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
