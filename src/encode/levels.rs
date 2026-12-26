//! Chooses levels: whole numbers that stand for coefficients, so that errors and size are small.

use super::coefficients::{Order, Place};
use super::costs::{TransformCosts, BIT, PART_PRICE};
use super::quantizer::{Quantizer, SCALE};
use crate::simd::{dispatch, Aligned, Floats, Ints, Mask, Simd};
use crate::tile::coefficients::Class;
use std::cmp::Ordering;
use std::ops::Range;

/// Chooses levels, and has room for them.
pub(super) struct LevelChooser {
    diagonals: Box<Diagonals>,
    lines: Box<Lines>,
    /// The last result, and the best one so far. If both rows and columns are transformed, these
    /// are levels without signs, with 32 places for each diagonal. Otherwise they have signs, and
    /// are in the order of the scan.
    results: [Box<Results>; 2],
}

type Results = Aligned<[i32; 64 * 32]>;

impl Default for LevelChooser {
    fn default() -> Self {
        LevelChooser {
            diagonals: Box::default(),
            lines: Box::default(),
            results: [(); 2].map(|_| Box::new(Aligned([0; 64 * 32]))),
        }
    }
}

/// What `LevelChooser::choose` has found. Costs contain the price of a bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Choice {
    /// How many levels there are, up to the last one that is not zero.
    pub count: usize,
    /// What they cost.
    pub bits: f32,
    /// By how much they make the cost of the error smaller.
    pub gain: f32,
}

/// Properties of the first coefficient, or of all others.
#[derive(Clone, Copy)]
struct Kind {
    /// The coefficient becomes a multiple of the step size after it is multiplied with this.
    inverse: f32,
    /// What the square of an error costs if it is a multiple of the step size. All costs are in
    /// units of `PART_PRICE`.
    price: f32,
}

/// Errors cost at most this much, so that the sum of all fits into 32 bits. A level that saves so
/// much is never zero.
const MOST: f32 = (1 << 19) as f32;

/// Much more than all levels of a transform can cost.
const TOO_MUCH: i32 = i32::MAX / 8;

/// Numbers of this size have no digits behind the point, so adding it rounds a number. The result
/// is then in the lowest bits. This is much faster than a conversion.
const LARGE: f32 = (3 << 22) as f32;

/// The nearest whole number.
#[inline(always)]
fn round(value: f32) -> i32 {
    (value + LARGE).to_bits() as i32 - LARGE.to_bits() as i32
}

/// What is known about a coefficient.
#[derive(Clone, Copy)]
struct Candidate {
    /// The nearest level.
    nearest: i32,
    /// What it costs to have the level 0 instead, or the one below if this is worth a try.
    error: i32,
    lower_error: i32,
}

/// The costs of the levels so far, from the last one on.
struct Total {
    /// The costs of the bits and errors, minus the errors that there would be if all these levels
    /// were zero. Whatever comes behind a level can also be left out, which then makes it the last
    /// one.
    net: i32,
    bits: i32,
    /// The errors if all levels were zero.
    errors: i32,
    /// The number of levels up to the last one.
    count: usize,
}

impl Total {
    fn new() -> Self {
        Total { net: TOO_MUCH / 2, bits: 0, errors: 0, count: 0 }
    }

    /// Adds a coefficient that is next to zero.
    #[inline(always)]
    fn add_zero(&mut self, cost: i32) {
        self.net += cost;
        self.bits += cost;
    }

    /// Adds another coefficient, whose place in the scan is `i`. The contexts are for the parts of
    /// its level up to 3 and above. Returns the level, and whether it is now the last one.
    #[inline(always)]
    fn add(
        &mut self,
        candidate: Candidate,
        i: usize,
        contexts: (usize, usize),
        last_contexts: (usize, usize),
        sign: i32,
        costs: &TransformCosts,
    ) -> (i32, bool) {
        let Candidate { nearest, error, lower_error } = candidate;
        let zero = costs.base[contexts.0][0];
        let mut best = (self.net + zero + error, self.bits + zero, 0);
        let range = |context: usize, level: i32| match level >= 3 {
            true => costs.range(context, level),
            false => 0,
        };
        let has_lower = lower_error < TOO_MUCH;
        if has_lower {
            let level = nearest - 1;
            let base = costs.base[contexts.0][level.min(3) as usize];
            let own = base + range(contexts.1, level) + sign;
            if self.net + own + lower_error < best.0 {
                best = (self.net + own + lower_error, self.bits + own, level);
            }
        }
        let base = costs.base[contexts.0][nearest.min(3) as usize];
        let own = base + range(contexts.1, nearest) + sign;
        if self.net + own < best.0 {
            best = (self.net + own, self.bits + own, nearest);
        }
        let mut is_last = false;
        let base = &costs.base_last[last_contexts.0];
        let sign = sign + costs.count(i + 1);
        if has_lower {
            let level = nearest - 1;
            let own = base[level.min(3) as usize - 1] + range(last_contexts.1, level) + sign;
            if own + lower_error < best.0 {
                best = (own + lower_error, own, level);
                is_last = true;
            }
        }
        let own = base[nearest.min(3) as usize - 1] + range(last_contexts.1, nearest) + sign;
        if own < best.0 {
            best = (own, own, nearest);
            is_last = true;
        }
        if is_last {
            self.count = i + 1;
        }
        let level;
        (self.net, self.bits, level) = best;
        self.net -= error;
        self.errors += error;
        (level, is_last)
    }

    /// The result. `sum` is the exact cost of the errors if all levels were zero.
    fn choice(&self, sum: f32) -> Choice {
        // The errors that are left
        let left = self.net + self.errors - self.bits;
        Choice {
            count: self.count,
            bits: self.bits as f32 * PART_PRICE,
            gain: (sum - left as f32) * PART_PRICE,
        }
    }
}

impl LevelChooser {
    /// Remembers the levels that were chosen last.
    pub fn keep(&mut self) {
        self.results.swap(0, 1);
    }

    /// Gives the first levels in the order of the scan. They are for these coefficients, and were
    /// the last ones that the chooser had to remember.
    pub fn read(&self, order: Order, coefficients: &[f32], output: &mut [i32]) {
        let levels = &self.results[1];
        match order.class {
            Class::Both => {
                let levels = order.read_diagonals(&levels[..], coefficients, output.len());
                for (output, level) in output.iter_mut().zip(levels) {
                    *output = level;
                }
            }
            Class::Rows | Class::Columns => output.copy_from_slice(&levels[..output.len()]),
        }
    }

    /// Finds levels that make the sum of the squared error and the cost of their bits small.
    /// `weight` says how much the error counts. Returns nothing if all coefficients are close to
    /// zero.
    pub fn choose(
        &mut self,
        coefficients: &[f32],
        order: Order,
        quantizer: &Quantizer,
        weight: f32,
        costs: &TransformCosts,
        sign_context: usize,
    ) -> Option<Choice> {
        let kinds = quantizer.steps.map(|step| {
            let step = step as f32;
            Kind { inverse: 1.0 / step, price: step * step * weight / (SCALE * PART_PRICE) }
        });
        let first_signs = costs.signs[sign_context];
        let input = Input { coefficients, order, kinds, costs, first_signs };
        let levels = &mut self.results[0];
        match order.class {
            Class::Both => choose_by_diagonals(&mut self.diagonals, levels, &input),
            Class::Rows | Class::Columns => choose_by_lines(&mut self.lines, levels, &input),
        }
    }
}

impl Kind {
    /// Finds the nearest level of a coefficient, whose size is given as a multiple of the step
    /// size. Also returns the square of the size minus the square of the error with this level.
    #[inline(always)]
    fn examine(self, size: f32) -> (Candidate, f32) {
        let nearest = round(size);
        let rest = size - nearest as f32;
        let square = size * size - rest * rest;
        let error = round((square * self.price).min(MOST));
        // The level below is only of interest if the nearest one is too high.
        let lower_error = if nearest > 1 && rest < 0.0 {
            round((self.price + 2.0 * self.price * rest).min(MOST))
        } else {
            TOO_MUCH
        };
        (Candidate { nearest, error, lower_error }, square)
    }
}

/// The number of vectors for which each part has room, and how many of these are before the first
/// one with coefficients.
const ROWS: usize = 96;
const BEFORE: usize = 32;

/// Chooses all levels of a diagonal at once, which do not depend on each other. This is for
/// transforms of both rows and columns.
///
/// The lanes of the vectors are for the places in the shorter direction, and the diagonals are
/// numbered by the sum of a place's row and column. So a lane has the same row or column in all
/// diagonals.
struct Diagonals {
    /// The sizes of the coefficients as multiples of the step size: in up to 4 parts for vectors
    /// next to each other, and in these by the place in the longer direction.
    sizes: Aligned<[f32; 4 * ROWS * 8]>,
    /// Room for `find_last`.
    lists: Aligned<[[i32; 32]; 4]>,
}

impl Default for Diagonals {
    fn default() -> Self {
        Diagonals { sizes: Aligned([0.0; 4 * ROWS * 8]), lists: Aligned([[0; 32]; 4]) }
    }
}

/// What the levels depend on.
#[derive(Clone, Copy)]
struct Input<'a> {
    coefficients: &'a [f32],
    order: Order,
    kinds: [Kind; 2],
    costs: &'a TransformCosts<'a>,
    /// What the sign of the first level costs.
    first_signs: [i32; 2],
}

dispatch! {
    fn choose_by_diagonals(
        room: &mut Diagonals,
        levels: &mut Results,
        input: &Input,
    ) -> Option<Choice> = diagonals_of_any_size;

    fn choose_by_lines(
        room: &mut Lines,
        levels: &mut Results,
        input: &Input,
    ) -> Option<Choice> = lines_of_any_length;
}

#[inline(always)]
fn diagonals_of_any_size<S: Simd>(
    simd: S,
    room: &mut Diagonals,
    levels: &mut Results,
    input: &Input,
) -> Option<Choice> {
    let (width, height) = input.order.size();
    match width.min(height) {
        4 => diagonals::<_, 4, 1>(simd.eight(), room, levels, input),
        8 => diagonals::<_, 8, 1>(simd.eight(), room, levels, input),
        16 if S::LANES == 16 => diagonals::<_, 16, 1>(simd, room, levels, input),
        16 => diagonals::<_, 16, 2>(simd.eight(), room, levels, input),
        _ if S::LANES == 16 => diagonals::<_, 32, 2>(simd, room, levels, input),
        _ => diagonals::<_, 32, 4>(simd.eight(), room, levels, input),
    }
}

/// Lanes behind the end or before the start of a diagonal have the number 7 in a part of these,
/// which is the index of an entry for costs that is always zero.
static LANES_BEHIND: [i32; 96] = {
    let mut lanes = [0; 96];
    let mut i = 48;
    while i < 96 {
        lanes[i] = 7;
        i += 1;
    }
    lanes
};
static LANES_BEFORE: [i32; 96] = {
    let mut lanes = [0; 96];
    let mut i = 0;
    while i < 48 {
        lanes[i] = 7;
        i += 1;
    }
    lanes
};
/// The number of each lane.
static LANES: Aligned<[i32; 32]> = {
    let mut lanes = [0; 32];
    let mut i = 0;
    while i < 32 {
        lanes[i] = i as i32;
        i += 1;
    }
    Aligned(lanes)
};

/// The places of a diagonal for which there is something to do.
#[derive(Clone)]
struct Line {
    diagonal: usize,
    lanes: Range<usize>,
    /// The number of places up to the last one in the order of the scan.
    end: usize,
    /// Whether the last place in the order of the scan is in the last lane.
    is_reverse: bool,
}

impl Line {
    #[inline(always)]
    fn new(diagonal: usize, order: Order, side: usize, long: usize, end: usize) -> Self {
        let lanes = (diagonal + 1).saturating_sub(long)..(diagonal + 1).min(side);
        let is_reverse = side == long && (diagonal % 2 == 1) != order.shape.is_lt();
        Line { diagonal, lanes, end, is_reverse }
    }

    /// Leaves out everything from the last place to one of the lanes.
    #[inline(always)]
    fn pass(&mut self, lane: usize) {
        if self.is_reverse {
            self.end -= self.lanes.end - lane;
            self.lanes.end = lane;
        } else {
            self.end -= lane + 1 - self.lanes.start;
            self.lanes.start = lane + 1;
        }
    }

    /// Has the number 7 for all lanes of a part that have nothing to do, and 0 for others.
    #[inline(always)]
    fn unused<S: Simd>(&self, simd: S, part: usize) -> S::Ints {
        let lane = part * S::LANES;
        let before = simd.load_ints(&LANES_BEFORE[48 - self.lanes.start + lane..]);
        before.max(simd.load_ints(&LANES_BEHIND[48 - self.lanes.end + lane..]))
    }
}

/// Does the work for transforms whose shorter side has `SIDE` coefficients, with that many `PARTS`
/// of a diagonal in vectors.
#[inline(always)]
fn diagonals<S: Simd, const SIDE: usize, const PARTS: usize>(
    simd: S,
    room: &mut Diagonals,
    levels: &mut Results,
    input: &Input,
) -> Option<Choice> {
    let Input { coefficients, order, kinds, costs, first_signs } = *input;
    let (width, height) = order.size();
    let long = width.max(height);
    let set = measure::<S, SIDE, PARTS>(simd, room, coefficients, order, kinds[1]);
    let (first, first_square) = kinds[0].examine(coefficients[0].abs() * kinds[0].inverse);
    if set == 0 && first.nearest == 0 {
        return None;
    }

    let none = simd.ints(0);
    let price = kinds[1].price;
    let mut total = Total::new();
    // Parts of the costs that are not yet in the total
    let (mut bits, mut errors) = (none, none);
    // The levels of the two diagonals before, up to 3 in the upper bits and up to 15 in the lower
    // ones, and the squares of the coefficients
    let mut before = [[none; PARTS]; 2];
    let mut squares = [simd.floats(0.0); PARTS];
    let mut last_square = 0.0;

    let last = 63 - (set | 1).leading_zeros() as usize;
    let mut line = Line::new(last, order, SIDE, long, places_before(last + 1, SIDE, long));
    // The last level of all if it is in this diagonal, with its lane
    let mut alone = None;
    if last > 0 {
        // First, this is the first level that is not zero.
        let mut candidates = 0;
        for part in 0..PARTS {
            let sizes = room.diagonal::<S>(simd, part, last).only(line.unused(simd, part).is(none));
            candidates |= sizes.is_above(simd.floats(0.5)).bits() << (part * S::LANES);
        }
        let lane = match line.is_reverse {
            true => candidates.ilog2(),
            false => candidates.trailing_zeros(),
        } as usize;
        let (candidate, square) = kinds[1].examine(room.size::<S>(lane, last - lane));
        last_square = square;
        line.pass(lane);
        let (cost, own_bits, level) = alone_at(candidate, line.end, lane, last, order, costs);
        total.net = cost - candidate.error;
        total.bits = own_bits;
        total.errors = candidate.error;
        total.count = line.end + 1;
        alone = Some((lane, level));
    }
    for diagonal in (1..=last).rev() {
        if diagonal < last {
            line = Line::new(diagonal, order, SIDE, long, line.end);
        }
        // Which contexts are used for most places, and for the last two in the long direction
        let others = if diagonal < 4 { 1 } else { 4 };
        let (table, edge_table) = match order.shape {
            Ordering::Equal if diagonal == 1 => (0, 0),
            Ordering::Equal => (others, others),
            Ordering::Less => (others, 2),
            Ordering::Greater => (others, 3),
        };
        let tables = [&costs.diagonals[table], &costs.diagonals[edge_table]];
        let has_edge = order.shape.is_ne() && diagonal <= SIDE;
        if set >> diagonal & 1 == 0 {
            // All levels are zero.
            let mut cost = none;
            for part in 0..PARTS {
                let lane = part * S::LANES;
                let (_, context) = contexts(simd, &before, part, line.unused(simd, part));
                let mut bits = context.look_up(&tables[0][0]);
                if has_edge {
                    let edge = simd.load_ints(&LANES_BEHIND[49 - diagonal + lane..]);
                    bits = bits.replace(edge.is_above(none), context.look_up(&tables[1][0]));
                }
                cost = cost + bits;
                none.store(&mut levels[diagonal * 32 + lane..]);
            }
            total.add_zero(cost.sum());
            before = [[none; PARTS], before[0]];
            line.end -= line.lanes.len();
            continue;
        }
        let mut is_first = true;
        loop {
            let mut found = [Found::new(simd); PARTS];
            let (mut change, mut growth) = (none, none);
            for part in 0..PARTS {
                let lane = part * S::LANES;
                let unused = line.unused(simd, part);
                let (around, context) = contexts(simd, &before, part, unused);
                let mut bits = [none; 4];
                for (bits, table) in bits.iter_mut().zip(tables[0]) {
                    *bits = context.look_up(table);
                }
                if has_edge {
                    let edge = simd.load_ints(&LANES_BEHIND[49 - diagonal + lane..]);
                    let is_edge = edge.is_above(none);
                    for (bits, table) in bits.iter_mut().zip(tables[1]) {
                        *bits = bits.replace(is_edge, context.look_up(table));
                    }
                }
                let sizes = room.diagonal::<S>(simd, part, diagonal).only(unused.is(none));
                let around = (around, diagonal, lane);
                let (result, square) = examine(simd, sizes, price, bits, around, costs);
                if is_first {
                    squares[part] = squares[part] + square;
                    errors = errors + result.error;
                }
                change = change + (result.total - result.error);
                growth = growth + (result.total - result.error).max(none);
                found[part] = result;
            }

            // Which of the levels could be better if everything behind them is left out?
            let start = line.end - line.lanes.len();
            let mut better = 0;
            if line.end > start {
                let contexts = order.last_context(start) + order.last_context(line.end - 1);
                let least_last = &costs.least_last[(contexts - 2) % 5];
                let least_count = simd.ints(costs.least_count(start + 1, line.end));
                let most = simd.ints(total.net + growth.sum());
                for (part, found) in found.iter().enumerate() {
                    let nearest = found.nearest;
                    let one = nearest.min(simd.ints(3)).look_up(least_last);
                    let other = nearest.offset(-1).min(simd.ints(3)).look_up(least_last);
                    let least = least_count + one.min(other + found.lower_error);
                    let is_better = most.is_above(least - found.total.min(found.error));
                    better |= is_better.bits() << (part * S::LANES);
                }
            }
            if better != 0 {
                let lists = &mut room.lists;
                if let Some(result) =
                    find_last(&found, better, total.net, order, &line, costs, lists)
                {
                    let (lane, level) = (result.lane, result.level);
                    total = Total { errors: total.errors, ..result.total };
                    bits = none;
                    before = [[none; PARTS]; 2];
                    line.pass(lane);
                    alone = Some((lane, level));
                    is_first = false;
                    continue;
                }
            }

            total.net += change.sum();
            before[1] = before[0];
            for (part, found) in found.iter().enumerate() {
                bits = bits + found.bits;
                let lane = part * S::LANES;
                let mut level = found.level;
                if let Some((last_lane, last_level)) = alone {
                    let is_last = simd.load_ints(&LANES[lane..]).is(simd.ints(last_lane as i32));
                    level = level.replace(is_last, simd.ints(last_level));
                }
                level.store(&mut levels[diagonal * 32 + lane..]);
                before[0][part] = pack(simd, level);
            }
            line.end = start;
            alone = None;
            break;
        }
    }
    total.bits += bits.sum();
    total.errors += errors.sum();

    // The first coefficient has its own step size.
    let mut near = [[0; 32]; 2];
    for part in 0..PARTS {
        before[0][part].store(&mut near[0][part * S::LANES..]);
        before[1][part].store(&mut near[1][part * S::LANES..]);
    }
    let around = near[0][0] + near[0][1] + near[1][1];
    if first.nearest > 0 {
        let range_context = (((around & 0xFFFF) + 1) >> 1).min(6) as usize;
        let sign = first_signs[usize::from(coefficients[0] < 0.0)];
        let (level, _) = total.add(first, 0, (0, range_context), (0, 0), sign, costs);
        levels[0] = level;
    } else {
        total.add_zero(costs.base[0][0]);
        levels[0] = 0;
    }

    let mut sums = [0.0; 32];
    for part in 0..PARTS {
        squares[part].store(&mut sums[part * S::LANES..]);
    }
    let first_sum = if first.nearest > 0 { first_square } else { 0.0 };
    let mut sum = last_square;
    for part in sums[..SIDE].chunks_exact(4) {
        sum += (part[0] + part[1]) + (part[2] + part[3]);
    }
    Some(total.choice(first_sum * kinds[0].price + sum * price))
}

impl Diagonals {
    /// The sizes in a part of a diagonal. Those for unused lanes can be anything.
    #[inline(always)]
    fn diagonal<S: Simd>(&self, simd: S, part: usize, diagonal: usize) -> S::Floats {
        // Each lane comes from another vector.
        let first = (part * ROWS + BEFORE + diagonal + 1 - (part + 1) * S::LANES) * S::LANES;
        let rows = &self.sizes[first..][..S::LANES * S::LANES];
        let mut values = [simd.floats(0.0); 16];
        for i in 0..S::LANES {
            values[i] = simd.load_floats(&rows[(S::LANES - 1 - i) * S::LANES..]);
        }
        for i in 0..S::LANES / 2 {
            values[i] = values[2 * i].take_turns::<1>(values[2 * i + 1]);
        }
        for i in 0..S::LANES / 4 {
            values[i] = values[2 * i].take_turns::<2>(values[2 * i + 1]);
        }
        for i in 0..S::LANES / 8 {
            values[i] = values[2 * i].take_turns::<4>(values[2 * i + 1]);
        }
        if S::LANES == 16 {
            values[0] = values[0].take_turns::<8>(values[1]);
        }
        values[0]
    }

    /// The size for a place in the shorter and in the longer direction.
    #[inline(always)]
    fn size<S: Simd>(&self, lane: usize, place: usize) -> f32 {
        self.sizes[(lane / S::LANES * ROWS + BEFORE + place) * S::LANES + lane % S::LANES]
    }
}

/// The last level in a diagonal that is not zero.
struct Last {
    lane: usize,
    level: i32,
    /// The costs from this level on, without the errors.
    total: Total,
}

/// What a coefficient costs if it is the last one: all together, and its bits. Also returns the
/// level. `i` is its place in the order of the scan.
#[inline(always)]
fn alone_at(
    candidate: Candidate,
    i: usize,
    lane: usize,
    diagonal: usize,
    order: Order,
    costs: &TransformCosts,
) -> (i32, i32, i32) {
    let Candidate { nearest, lower_error, .. } = candidate;
    let place = match order.shape.is_lt() {
        true => Place::new(lane, diagonal - lane),
        false => Place::new(diagonal - lane, lane),
    };
    let (context, range_context) = order.last_contexts(i, place);
    let base = &costs.base_last[context % 4];
    let sign = BIT + costs.count(i + 1);
    let own_bits = |level: i32| {
        let range = if level >= 3 { costs.range(range_context, level) } else { 0 };
        base[(level - 1).clamp(0, 2) as usize] + range + sign
    };
    let own = own_bits(nearest);
    let mut best = (own, own, nearest);
    if lower_error < TOO_MUCH {
        let own = own_bits(nearest - 1);
        if own + lower_error <= best.0 {
            best = (own + lower_error, own, nearest - 1);
        }
    }
    best
}

/// Goes through the places of a diagonal in the order of the scan, to see whether one of the levels
/// is better if everything behind it is left out. `candidates` has bits for the lanes where this is
/// possible. `net` is what everything behind the diagonal costs, see `Total`.
#[inline(always)]
fn find_last<S: Simd, const PARTS: usize>(
    found: &[Found<S>; PARTS],
    candidates: u32,
    mut net: i32,
    order: Order,
    line: &Line,
    costs: &TransformCosts,
    lists: &mut [[i32; 32]; 4],
) -> Option<Last> {
    for (part, found) in found.iter().enumerate() {
        let lane = part * S::LANES;
        found.total.store(&mut lists[0][lane..]);
        found.error.store(&mut lists[1][lane..]);
        found.nearest.store(&mut lists[2][lane..]);
        found.lower_error.store(&mut lists[3][lane..]);
    }
    let [totals, errors, all_nearest, lower_errors] = lists;
    for done in 0..line.lanes.len() {
        let lane = match line.is_reverse {
            true => line.lanes.end - 1 - done,
            false => line.lanes.start + done,
        } % 32;
        if candidates >> lane & 1 == 1 {
            let i = line.end - 1 - done;
            let (nearest, lower_error) = (all_nearest[lane], lower_errors[lane]);
            let candidate = Candidate { nearest, error: errors[lane], lower_error };
            let (cost, bits, level) = alone_at(candidate, i, lane, line.diagonal, order, costs);
            if cost < net + totals[lane] {
                let total = Total { net: cost - errors[lane], bits, errors: 0, count: i + 1 };
                return Some(Last { lane, level, total });
            }
        }
        net += totals[lane] - errors[lane];
    }
    None
}

/// The best levels for places of a diagonal if none of them is the last one.
#[derive(Clone, Copy)]
struct Found<S: Simd> {
    level: S::Ints,
    /// What the level costs, and its errors.
    bits: S::Ints,
    total: S::Ints,
    /// See `Candidate`.
    nearest: S::Ints,
    error: S::Ints,
    lower_error: S::Ints,
}

impl<S: Simd> Found<S> {
    #[inline(always)]
    fn new(simd: S) -> Self {
        let zero = simd.ints(0);
        Found {
            level: zero,
            bits: zero,
            total: zero,
            nearest: zero,
            error: zero,
            lower_error: zero,
        }
    }
}

/// The sums of the levels next to each place in a part of a diagonal, see `pack`, and what these add
/// to the context for the level up to 3. `before` has the levels of the two diagonals before.
#[inline(always)]
fn contexts<S: Simd, const PARTS: usize>(
    simd: S,
    before: &[[S::Ints; PARTS]; 2],
    part: usize,
    unused: S::Ints,
) -> (S::Ints, S::Ints) {
    let [near, far] = [before[0][part], before[1][part]];
    let mut next = [simd.ints(0); 2];
    if part + 1 < PARTS {
        next = [before[0][part + 1], before[1][part + 1]];
    }
    let around = near + (near + far).move_on::<1>(next[0] + next[1]);
    let all = around + far + far.move_on::<2>(next[1]);
    // Half of their sum is the context.
    let context = all.offset(1 << 16).shift_right(17).min(simd.ints(4)).max(unused);
    (around, context)
}

/// The levels up to 3 in the upper bits, and those up to 15 in the lower ones.
#[inline(always)]
fn pack<S: Simd>(simd: S, levels: S::Ints) -> S::Ints {
    levels.min(simd.ints(15)) + levels.min(simd.ints(3)).shift_left(16)
}

/// Finds the best levels for coefficients whose sizes are given as multiples of the step size.
/// `bits` is what the levels 0 to 3 cost, with the sign. `around` has the sum of the levels up to
/// 15 that are next to each place in the lower bits, the number of the diagonal, and the first
/// lane. Also returns the squares of the sizes minus the squares of the errors.
#[inline(always)]
fn examine<S: Simd>(
    simd: S,
    sizes: S::Floats,
    price: f32,
    bits: [S::Ints; 4],
    (around, diagonal, lane): (S::Ints, usize, usize),
    costs: &TransformCosts,
) -> (Found<S>, S::Floats) {
    let ([nearest, error, lower_error], squares) = examine_nearest(simd, sizes, price);
    let [zero, one, two, three] = bits;
    let (is_one, is_two) = (nearest.is(simd.ints(1)), nearest.is(simd.ints(2)));
    let mut own = three.replace(is_two, two).replace(is_one, one);
    let mut lower = three.replace(nearest.is(simd.ints(3)), two).replace(is_two, one);
    let has_range = nearest.is_above(simd.ints(2)).bits();
    if has_range != 0 {
        let (mut sums, mut levels) = ([0; 16], [0; 16]);
        around.store(&mut sums);
        nearest.store(&mut levels);
        let mut ranges = [[0; 16]; 2];
        for i in 0..S::LANES {
            if has_range >> i & 1 == 0 {
                continue;
            }
            let is_near = diagonal == 1 || diagonal == 2 && lane + i == 1;
            let context = (((sums[i] & 0xFFFF) + 1) >> 1).min(6) as usize;
            let context = context + if is_near { 7 } else { 14 };
            ranges[0][i] = costs.range(context, levels[i]);
            if levels[i] > 3 {
                ranges[1][i] = costs.range(context, levels[i] - 1);
            }
        }
        own = own + simd.load_ints(&ranges[0]);
        lower = lower + simd.load_ints(&ranges[1]);
    }

    let (mut total, mut bits, mut level) = (zero + error, zero, simd.ints(0));
    let lower_total = lower + lower_error;
    let is_better = total.is_above(lower_total);
    total = total.replace(is_better, lower_total);
    bits = bits.replace(is_better, lower);
    level = level.replace(is_better, nearest.offset(-1));
    let is_better = total.is_above(own).and(nearest.is_above(simd.ints(0)));
    total = total.replace(is_better, own);
    bits = bits.replace(is_better, own);
    level = level.replace(is_better, nearest);
    (Found { level, bits, total, nearest, error, lower_error }, squares)
}

/// Finds what `Candidate` has for several coefficients, see `Kind::examine`.
#[inline(always)]
fn examine_nearest<S: Simd>(simd: S, sizes: S::Floats, price: f32) -> ([S::Ints; 3], S::Floats) {
    let large = simd.floats(LARGE);
    let rounded = sizes + large;
    let nearest = rounded.to_bits().offset(-(LARGE.to_bits() as i32));
    let rests = sizes - (rounded - large);
    let squares = sizes * sizes - rests * rests;
    let most = simd.floats(MOST);
    let error = (squares * price).min(most).round();
    let lower_error = (simd.floats(price) + rests * (2.0 * price)).min(most).round();
    let is_too_high = simd.floats(0.0).is_above(rests).and(nearest.is_above(simd.ints(1)));
    ([nearest, error, simd.ints(TOO_MUCH).replace(is_too_high, lower_error)], squares)
}

/// How many places there are before a diagonal.
#[inline(always)]
fn places_before(diagonal: usize, side: usize, long: usize) -> usize {
    let short = diagonal.min(side);
    let behind = diagonal.saturating_sub(long);
    let full = short * (short + 1) / 2 + side * (diagonal.min(long) - diagonal.min(side));
    full + behind * (2 * side - 1 - behind) / 2
}

/// Writes the sizes of the coefficients. Returns a number with a bit for each diagonal that has a
/// size of more than 1 / 2. The first diagonal is not part of this.
#[inline(always)]
fn measure<S: Simd, const SIDE: usize, const PARTS: usize>(
    simd: S,
    room: &mut Diagonals,
    coefficients: &[f32],
    order: Order,
    kind: Kind,
) -> u64 {
    let (width, height) = order.size();
    let long = width.max(height);
    let half = simd.floats(0.5);
    let mut set = 0;
    for part in 0..PARTS {
        let first_lane = part * S::LANES;
        let rows = &mut room.sizes[(part * ROWS + BEFORE) * S::LANES..][..64 * S::LANES];
        if order.shape.is_lt() {
            for start in (0..long).step_by(S::LANES) {
                let mut lines = [simd.floats(0.0); 16];
                let lines = &mut lines[..S::LANES];
                for x in 0..SIDE.min(S::LANES) {
                    let column = &coefficients[(first_lane + x) * height + start..];
                    lines[x] = simd.load_floats(column).abs() * kind.inverse;
                }
                Floats::transpose(lines);
                for i in 0..S::LANES {
                    lines[i].store(&mut rows[(start + i) * S::LANES..]);
                    let lanes = u64::from(lines[i].is_above(half).bits());
                    set |= lanes << (first_lane + start + i);
                }
            }
        } else {
            for x in 0..long {
                let column = &coefficients[x * height + first_lane..];
                let values = match SIDE {
                    4 => simd.load_four_floats(column),
                    _ => simd.load_floats(column),
                };
                let values = values.abs() * kind.inverse;
                values.store(&mut rows[x * S::LANES..]);
                set |= u64::from(values.is_above(half).bits()) << (first_lane + x);
            }
        }
    }
    set & !1
}

/// Room for transforms of only rows or only columns.
///
/// Their scan goes along lines of places with the same frequency. A level depends on the one behind
/// it in the line, and on the same place in the four lines behind. So the levels are chosen one
/// after the other, and vectors do everything that comes before.
///
/// All of this is in the order of the scan.
struct Lines {
    coefficients: Aligned<[f32; 256]>,
    /// The numbers of a `Candidate`: the nearest level, and the two errors.
    candidates: Aligned<[[i32; 256]; 3]>,
    /// The squares of the sizes minus the squares of the errors, see `Kind::examine`.
    squares: Aligned<[f32; 256]>,
}

impl Default for Lines {
    fn default() -> Self {
        Lines {
            coefficients: Aligned([0.0; 256]),
            candidates: Aligned([[0; 256]; 3]),
            squares: Aligned([0.0; 256]),
        }
    }
}

#[inline(always)]
fn lines_of_any_length<S: Simd>(
    simd: S,
    room: &mut Lines,
    levels: &mut Results,
    input: &Input,
) -> Option<Choice> {
    let (width, height) = input.order.size();
    match if input.order.class == Class::Rows { height } else { width } {
        4 => lines::<_, 4>(simd, room, levels, input),
        8 => lines::<_, 8>(simd, room, levels, input),
        _ => lines::<_, 16>(simd, room, levels, input),
    }
}

/// Does the work for lines with `LENGTH` places.
#[inline(always)]
fn lines<S: Simd, const LENGTH: usize>(
    simd: S,
    room: &mut Lines,
    levels: &mut Results,
    input: &Input,
) -> Option<Choice> {
    let Input { coefficients, order, kinds, costs, first_signs } = *input;
    let count = coefficients.len();
    if order.class == Class::Rows {
        room.coefficients[..count].copy_from_slice(coefficients);
    } else {
        let height = count / LENGTH;
        for (y, line) in room.coefficients[..count].chunks_exact_mut(LENGTH).enumerate() {
            for (x, value) in line.iter_mut().enumerate() {
                *value = coefficients[x * height + y];
            }
        }
    }
    // Has a bit for each place whose nearest level is not zero, in groups of 16 places.
    let mut set = [0u32; 16];
    for start in (0..count).step_by(S::LANES) {
        let sizes = simd.load_floats(&room.coefficients[start..]).abs() * kinds[1].inverse;
        let (found, squares) = examine_nearest(simd, sizes, kinds[1].price);
        set[start / 16] |= found[0].is_above(simd.ints(0)).bits() << (start % 16);
        for (numbers, found) in room.candidates.iter_mut().zip(found) {
            found.store(&mut numbers[start..]);
        }
        squares.store(&mut room.squares[start..]);
    }
    // The first coefficient has its own step size.
    let (first, first_square) = kinds[0].examine(coefficients[0].abs() * kinds[0].inverse);
    set[0] = set[0] & !1 | u32::from(first.nearest > 0);
    for (numbers, first) in
        room.candidates.iter_mut().zip([first.nearest, first.error, first.lower_error])
    {
        numbers[0] = first;
    }
    let group = set.iter().rposition(|&set| set != 0)?;
    let last = group * 16 + set[group].ilog2() as usize;

    let mut total = Total::new();
    // The costs of the errors if all levels were zero
    let mut sum = 0.0;
    // The levels of the four lines behind: up to 15 in the lower bits, and up to 3 in the upper ones
    let mut behind = [[0u16; LENGTH]; 4];
    for line in (0..=last / LENGTH).rev() {
        // The sums for the two parts of a level, without the place behind in the same line
        let (mut near, mut all) = ([0; LENGTH], [0; LENGTH]);
        for i in 0..LENGTH {
            near[i] = behind[0][i] + behind[1][i];
            all[i] = near[i] + behind[2][i] + behind[3][i];
        }
        let start = line * LENGTH;
        let first_context = 26 + 5 * line.min(2);
        let base = &costs.base[first_context..first_context + 5];
        let context = |all: u16| usize::from((all >> 8).div_ceil(2)).min(4);
        let mut own = [0; LENGTH];
        if set[start / 16] >> (start % 16) & ((1 << LENGTH) - 1) == 0 {
            // All levels are zero.
            let mut cost = 0;
            for all in all {
                cost += base[context(all)][0];
            }
            total.add_zero(cost);
            levels[start..start + LENGTH].fill(0);
        } else {
            let mut next = 0;
            for place in (0..LENGTH.min(last + 1 - start)).rev() {
                let i = start + place;
                let around = [near, all].map(|sums| sums[place] + next);
                let base_context = context(around[1]);
                let [nearest, error, lower_error] = [0, 1, 2].map(|k| room.candidates[k][i]);
                levels[i] = 0;
                next = 0;
                if nearest == 0 {
                    total.add_zero(base[base_context][0]);
                    continue;
                }
                let is_negative = room.coefficients[i] < 0.0;
                let (sign, range, last_context, square) = match i {
                    0 => {
                        let sign = first_signs[usize::from(is_negative)];
                        (sign, 0, 0, first_square * kinds[0].price)
                    }
                    _ => {
                        let range = if line == 0 { 7 } else { 14 };
                        (BIT, range, order.last_context(i), room.squares[i] * kinds[1].price)
                    }
                };
                sum += square;
                let range_context = usize::from((around[0] & 255).div_ceil(2)).min(6) + range;
                let (level, is_last) = total.add(
                    Candidate { nearest, error, lower_error },
                    i,
                    (first_context + base_context, range_context),
                    (last_context, range),
                    sign,
                    costs,
                );
                if is_last {
                    // Everything behind is left out.
                    behind = [[0; LENGTH]; 4];
                    [near, all, own] = [[0; LENGTH]; 3];
                }
                if level > 0 {
                    levels[i] = if is_negative { -level } else { level };
                    next = (level.min(15) | level.min(3) << 8) as u16;
                    own[place] = next;
                }
            }
        }
        behind = [own, behind[0], behind[1], behind[2]];
    }
    Some(total.choice(sum))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::TxSize;
    use crate::cdf::Cdfs;
    use crate::encode::costs::LevelCosts;
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;
    use crate::tile::coefficients::Levels;
    use crate::transform::TxType;

    const SIZES: [TxSize; 19] = [
        TxSize::T4x4,
        TxSize::T8x8,
        TxSize::T16x16,
        TxSize::T32x32,
        TxSize::T64x64,
        TxSize::T4x8,
        TxSize::T8x4,
        TxSize::T8x16,
        TxSize::T16x8,
        TxSize::T16x32,
        TxSize::T32x16,
        TxSize::T32x64,
        TxSize::T64x32,
        TxSize::T4x16,
        TxSize::T16x4,
        TxSize::T8x32,
        TxSize::T32x8,
        TxSize::T16x64,
        TxSize::T64x16,
    ];

    /// Goes from the last coefficient to the first, like the decoder. Also returns the levels in
    /// the order of the scan.
    fn one_by_one(input: &Input) -> Option<(Choice, Vec<i32>)> {
        let Input { coefficients, order, kinds, costs, first_signs } = *input;
        let kind = |i: usize| kinds[usize::from(i > 0)];
        let size = |i: usize| coefficients[order.index_of(i)].abs() * kind(i).inverse;
        let last = (0..coefficients.len()).rev().find(|&i| round(size(i)) > 0)?;
        let mut around = Levels::default();
        let mut levels = vec![0i32; last + 1];
        let mut total = Total::new();
        // The costs of the errors if all levels were zero
        let mut sum = 0.0;
        for i in (0..=last).rev() {
            let place = order.place(i);
            let contexts = order.contexts(i, place, &around);
            let (candidate, square) = kind(i).examine(size(i));
            if candidate.nearest == 0 {
                total.add_zero(costs.base[contexts.0][0]);
                continue;
            }
            let is_negative = coefficients[order.index_of(i)] < 0.0;
            let sign = if i == 0 { first_signs[usize::from(is_negative)] } else { BIT };
            sum += square * kind(i).price;
            let last_contexts = order.last_contexts(i, place);
            let (level, is_last) = total.add(candidate, i, contexts, last_contexts, sign, costs);
            if is_last {
                around = Levels::default();
            }
            levels[i] = if is_negative { -level } else { level };
            around.set(order.level_index(place), level.min(15) as usize);
        }
        levels.truncate(total.count);
        Some((total.choice(sum), levels))
    }

    /// Vectors give the same levels as one coefficient after the other.
    #[test]
    fn vectors_match_simple_way() {
        let mut random = Random::new(1);
        let mut costs = LevelCosts::default();
        costs.update(&mut Cdfs::new(100));
        let mut found = [0; 3];
        for i in 0..8000 {
            let size = SIZES[i % SIZES.len()];
            let (width, height) = (size.width().min(32), size.height().min(32));
            let kind = match width.max(height) {
                0..=16 => [TxType::DctDct, TxType::HDct, TxType::VDct][random.below(3)],
                _ => TxType::DctDct,
            };
            let order = Order::new(size, kind);
            // Coefficients get smaller with their distance from the first one.
            let (strength, range) = (random.below(3000) as f32, 1 + random.below(20));
            let coefficients: Vec<f32> = (0..width * height)
                .map(|i| {
                    let distance = match order.class {
                        Class::Both => i / height + i % height,
                        Class::Rows => i / height,
                        Class::Columns => i % height,
                    };
                    let limit = strength * (-(distance as f32) / range as f32).exp();
                    limit * (random.below(2001) as f32 / 1000.0 - 1.0)
                })
                .collect();
            let kinds = [90.0, 100.0]
                .map(|step| Kind { inverse: 1.0 / step, price: (1 + random.below(30_000)) as f32 });
            let class = usize::from(order.class != Class::Both);
            let costs = costs.for_transform(size, random.below(2), class);
            let first_signs = costs.signs[random.below(3)];
            let input =
                Input { coefficients: &coefficients, order, kinds, costs: &costs, first_signs };
            let expected = one_by_one(&input);
            let count = expected.as_ref().map_or(0, |(choice, _)| choice.count);
            found[order.class as usize] += usize::from(count > 1);
            with_all_vectors!(check_with(&input, expected.as_ref()));
        }
        assert!(found.iter().all(|&count| count > 500), "{found:?}");
    }

    fn check_with<S: Simd>(simd: S, input: &Input, expected: Option<&(Choice, Vec<i32>)>) {
        match input.order.class {
            Class::Both => check_diagonals(simd, input, expected),
            Class::Rows | Class::Columns => check_lines(simd, input, expected),
        }
    }

    fn check_lines<S: Simd>(simd: S, input: &Input, expected: Option<&(Choice, Vec<i32>)>) {
        let mut levels = Aligned([5; 64 * 32]);
        let choice = lines_of_any_length(simd, &mut Lines::default(), &mut levels, input);
        let result = choice.map(|choice| (choice, levels[..choice.count].to_vec()));
        assert_eq!(result.as_ref(), expected, "{:?}", (S::LANES, input.order.size()));
    }

    fn check_diagonals<S: Simd>(simd: S, input: &Input, expected: Option<&(Choice, Vec<i32>)>) {
        let mut room = Diagonals::default();
        // The last results are still there.
        room.sizes.fill(5.0);
        let mut result = Aligned([5; 64 * 32]);
        let size = (S::LANES, input.order.size());
        let choice = diagonals_of_any_size(simd, &mut room, &mut result, input);
        assert_eq!(choice.is_some(), expected.is_some(), "{size:?}");
        let (Some(choice), Some((expected, levels))) = (choice, expected) else {
            return;
        };
        assert_eq!((choice.count, choice.bits), (expected.count, expected.bits), "{size:?}");
        // The squares are added up in another order.
        let difference = (choice.gain - expected.gain).abs();
        let limit = 1e-4 * (expected.gain.abs() + expected.bits);
        assert!(difference <= limit, "{size:?} {choice:?} {expected:?}");
        let chosen = input.order.read_diagonals(&result[..], input.coefficients, choice.count);
        assert_eq!(&chosen.collect::<Vec<_>>(), levels, "{size:?}");
    }
}
