//! Chooses levels: whole numbers that stand for coefficients, so that errors and size are small.
//!
//! What a level costs depends on those that come behind it. So they are chosen one after the other,
//! from the last one to the first. Before that, vectors find out everything for which the other
//! levels do not matter.

use super::costs::{TransformCosts, BIT, PART_PRICE};
use super::places::{Places, Spot};
use super::quantizer::{Quantizer, SCALE};
use crate::block::TxSize;
use crate::simd::{dispatch, Aligned, Floats, Ints, Mask, Simd};
use crate::tile::coefficients::Class;

/// The largest number of levels.
const AREA: usize = 1024;

/// Chooses levels, and has room for them.
pub(super) struct LevelChooser {
    room: Box<Room>,
    /// The last result, and the best one so far: levels without signs, in the order of the scan.
    results: [Box<Results>; 2],
}

type Results = [i32; AREA];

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

/// What the levels of a transform depend on.
struct Task<'a> {
    coefficients: &'a [f32],
    size: TxSize,
    class: Class,
    places: Places,
    costs: &'a TransformCosts<'a>,
    /// By how much the sign of the first level costs more than a bit.
    first_sign: i32,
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
/// is then in the lowest bits.
const LARGE: f32 = (3 << 22) as f32;

/// What is known about each coefficient, and what has been chosen so far.
struct Room {
    /// The nearest levels. All above 14 count as 15.
    nearest: List,
    /// What the error costs with the level 0, and with the one below the nearest. This is
    /// `TOO_MUCH` if the latter is not worth a try. The error with the nearest level counts as 0.
    errors: List,
    lower_errors: List,
    /// The coefficients whose levels count as 15, with these levels.
    high: Vec<(usize, i32)>,
    /// For each place, the sum of the levels around it that have been chosen, see `Spot::sum`. The
    /// lower eight bits have 1 more, so that half of them is rounded up.
    sums: Aligned<[u16; 18 * PART]>,
    /// What each level adds to these: up to 15 in the lower bits, and up to 3 in the upper ones.
    added: [u16; 16],
}

/// A number for each coefficient. There is some more room, because processors are slower if they
/// use addresses at the same time that only differ in bits above the lowest 12.
type List = Aligned<[i32; AREA + 80]>;

/// So many sums are cleared at once.
const PART: usize = 64;

/// What is known about all coefficients together.
struct Summary {
    /// How many levels there are up to the last one that is not zero.
    count: usize,
    /// What the error costs if all levels are zero, with and without rounding.
    errors: i32,
    exact_errors: f32,
}

/// A level for a coefficient that is not close to zero.
#[derive(Clone, Copy)]
struct Candidate {
    level: usize,
    /// What its bits and its error cost.
    cost: i32,
    /// The error alone.
    error: i32,
}

/// The costs of the levels so far, from the last one on.
struct Total {
    /// The costs of the bits and errors, minus those of the errors that there would be if all these
    /// levels were zero.
    net: i32,
    /// By how much the levels make the costs of the errors smaller.
    saved: i32,
    /// The number of levels up to the last one.
    count: usize,
}

impl Default for LevelChooser {
    fn default() -> Self {
        LevelChooser { room: Box::default(), results: [(); 2].map(|_| Box::new([0; AREA])) }
    }
}

impl Default for Room {
    fn default() -> Self {
        let list = Aligned([0; AREA + 80]);
        Room {
            nearest: list,
            errors: list,
            lower_errors: list,
            high: Vec::new(),
            sums: Aligned([0; 18 * PART]),
            added: std::array::from_fn(|level| (level | level.min(3) << 8) as u16),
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
    pub fn read(&self, coefficients: &[f32], (size, class): (TxSize, Class), output: &mut [i32]) {
        let spots = Places::new(size, class).spots;
        for (output, (level, spot)) in output.iter_mut().zip(self.results[1].iter().zip(spots)) {
            // Processors cannot predict signs, so this has to work without a branch.
            let sign = coefficients[usize::from(spot.index)].to_bits() as i32 >> 31;
            *output = (level ^ sign) - sign;
        }
    }

    /// Finds levels that make the sum of the squared error and the cost of their bits small.
    /// `weights` say how much the error counts, for the first coefficient and for all others. Returns
    /// nothing if all coefficients are close to zero.
    #[inline(always)]
    pub fn choose(
        &mut self,
        coefficients: &[f32],
        (size, class): (TxSize, Class),
        quantizer: &Quantizer,
        weights: [f32; 2],
        costs: &TransformCosts,
        sign_context: usize,
    ) -> Option<Choice> {
        let kind = |i: usize| {
            let step = quantizer.steps[i] as f32;
            Kind { inverse: 1.0 / step, price: step * step * weights[i] / (SCALE * PART_PRICE) }
        };
        let kinds = [kind(0), kind(1)];
        let first_sign = costs.signs[sign_context][usize::from(coefficients[0] < 0.0)] - BIT;
        let places = Places::new(size, class);
        let task = Task { coefficients, size, class, places, costs, first_sign };
        let summary = examine(&mut self.room, &task, kinds[0], kinds[1]);
        self.room.choose(&task, &summary, &mut self.results[0])
    }
}

dispatch! {
    /// Finds the nearest levels, and what the errors cost. The first coefficient has its own
    /// properties. They have just been worked out, and it would take longer to get them from memory.
    fn examine(room: &mut Room, task: &Task, first: Kind, others: Kind) -> Summary = examine_with;
}

#[inline(always)]
fn examine_with<S: Simd>(
    simd: S,
    room: &mut Room,
    task: &Task,
    first: Kind,
    others: Kind,
) -> Summary {
    // All processors have to add up the costs in the same order.
    examine_eight(simd.eight(), room, task, [first, others])
}

#[inline(always)]
fn examine_eight<S: Simd>(simd: S, room: &mut Room, task: &Task, kinds: [Kind; 2]) -> Summary {
    let zero = simd.ints(0);
    let is_first = simd.load_ints(&[1, 0, 0, 0, 0, 0, 0, 0]).is_above(zero);
    let is_other = simd.load_ints(&[0, 1, 1, 1, 1, 1, 1, 1]).is_above(zero);
    let first = [kinds[0].inverse, kinds[0].price].map(|value| simd.floats(value));
    let [mut inverse, mut price] =
        [kinds[1].inverse, kinds[1].price].map(|value| simd.floats(value));
    let (large, most) = (simd.floats(LARGE), simd.floats(MOST));
    let (mut last, mut errors, mut exact_errors) = (zero, zero, simd.floats(0.0));
    room.high.clear();
    let area = task.places.counts.len().min(AREA);
    let (coefficients, counts) = (&task.coefficients[..area], &task.places.counts[..area]);
    // The first coefficients are usually the largest ones. If they are last, then rounding does less
    // harm to the exact sum.
    for i in (0..area / S::LANES).rev() {
        let start = i * S::LANES;
        if start == 0 {
            inverse = first[0].only(is_first) + inverse.only(is_other);
            price = first[1].only(is_first) + price.only(is_other);
        }
        let sizes = simd.load_floats(&coefficients[start..]).abs() * inverse;
        let rounded = sizes + large;
        let nearest = rounded.to_bits().offset(-(LARGE.to_bits() as i32));
        nearest.store(&mut room.nearest[start..]);
        let is_set = nearest.is_above(zero);
        // In large transforms, most vectors have only zeros.
        if area >= 256 && start > 0 && is_set.bits() == 0 {
            continue;
        }
        let rests = sizes - (rounded - large);
        let exact = (sizes * sizes - rests * rests) * price;
        let error = exact.min(most).round();
        error.store(&mut room.errors[start..]);
        // The level below is only of interest if the nearest one is too high.
        let lower_error = (price + rests * (price + price)).min(most).round();
        let is_too_high = simd.floats(0.0).is_above(rests).and(nearest.is_above(simd.ints(1)));
        let lower_error = simd.ints(TOO_MUCH).replace(is_too_high, lower_error);
        lower_error.store(&mut room.lower_errors[start..]);
        errors = errors + error;
        exact_errors = exact_errors + exact;
        last = last.max(zero.replace(is_set, simd.ints_from_samples(&counts[start..])));
        let mut high = nearest.is_above(simd.ints(14)).bits();
        while high != 0 {
            room.move_digits(start + high.trailing_zeros() as usize);
            high &= high - 1;
        }
    }
    let (mut counts, mut parts) = ([0; 8], [0.0; 8]);
    last.store(&mut counts);
    exact_errors.store(&mut parts);
    let (mut count, mut exact_errors) = (0, 0.0);
    for i in (0..S::LANES).rev() {
        count = count.max(counts[i]);
        exact_errors += parts[i];
    }
    Summary { count: count as usize, errors: errors.sum(), exact_errors }
}

/// What the digits of a level above 14 cost.
fn cost_of_digits(level: i32) -> i32 {
    match level {
        ..15 => 0,
        _ => (2 * (level - 14).ilog2() as i32 + 1) * BIT,
    }
}

impl Room {
    /// Makes a level above 14 count as 15. The digits have the same cost whatever comes behind the
    /// level. So this is not added to its costs, but taken off those of all others.
    #[cold]
    #[inline(never)]
    fn move_digits(&mut self, index: usize) {
        let index = index % AREA;
        let level = self.nearest[index];
        let (own, lower) = (cost_of_digits(level), cost_of_digits(level - 1));
        let lower_error = self.lower_errors[index];
        if level == 15 {
            self.errors[index] -= own;
            self.lower_errors[index] -= own;
            self.high.push((index, level));
            return;
        }
        // Both levels count as 15, so all other costs are the same.
        self.nearest[index] = 15;
        self.lower_errors[index] = TOO_MUCH;
        if lower + lower_error <= own {
            self.errors[index] -= lower + lower_error;
            self.high.push((index, level - 1));
        } else {
            self.errors[index] -= own;
            self.high.push((index, level));
        }
    }

    /// Chooses the levels of the coefficients that have been examined.
    #[inline(always)]
    fn choose(&mut self, task: &Task, summary: &Summary, levels: &mut Results) -> Option<Choice> {
        let spots = task.places.spots[..summary.count].split_last()?;
        // This also has the same cost whatever comes behind the level.
        self.errors[0] -= task.first_sign;
        let (width, height) = (task.size.width().min(32), task.size.height().min(32));
        let length = if task.class == Class::Columns { width } else { height };
        let (area, costs) = (width * height, task.costs);
        let total = match (task.class, length) {
            (Class::Both, 4) => walk::<4, false>(self, levels, spots, area, costs),
            (Class::Both, 8) => walk::<8, false>(self, levels, spots, area, costs),
            (Class::Both, 16) => walk::<16, false>(self, levels, spots, area, costs),
            (Class::Both, _) => walk::<32, false>(self, levels, spots, area, costs),
            (_, 4) => walk::<5, true>(self, levels, spots, area, costs),
            (_, 8) => walk::<9, true>(self, levels, spots, area, costs),
            _ => walk::<17, true>(self, levels, spots, area, costs),
        };
        let Total { net, mut saved, count } = total;
        // What was taken off the errors belongs to the bits.
        if levels[0] > 0 {
            saved += task.first_sign;
        }
        for &(index, high) in &self.high {
            let place = usize::from(task.places.counts[index]) - 1;
            if place < count && levels[place] == 15 {
                levels[place] = high;
                saved += cost_of_digits(high);
            }
        }
        let left = (summary.errors - saved) as f32;
        Some(Choice {
            count,
            bits: (net + saved) as f32 * PART_PRICE,
            gain: (summary.exact_errors - left) * PART_PRICE,
        })
    }

    /// Finds the best level for a place if everything behind it is zero.
    #[inline(always)]
    fn best_last(&self, spot: &Spot, costs: &TransformCosts) -> Candidate {
        let index = usize::from(spot.index) % AREA;
        let nearest = self.nearest[index] as usize % 16;
        let base = &costs.levels.last[usize::from(spot.last)];
        let range = &costs.levels.ranges[usize::from(spot.range)];
        let count = costs.counts[usize::from(spot.count_kind)];
        Candidate::best(nearest, self.lower_errors[index], base, range, count)
    }

    /// Adds a level to the sums of the places that come later and have it next to them.
    #[inline(always)]
    fn add<const LINE: usize, const HAS_LINES: bool>(&mut self, spot: &Spot, level: usize) {
        let place = usize::from(spot.sum) % AREA;
        let added = self.added[level % 16];
        let small = added & 0x300;
        // What goes over the edge does no harm: a place there is done, or does not exist. Nothing
        // clears the sums of the latter, so they can get too large.
        let mut add = |distance: usize, added: u16| {
            let sum = &mut self.sums[place + distance];
            *sum = sum.wrapping_add(added);
        };
        add(1, added);
        add(LINE, added);
        if HAS_LINES {
            add(2 * LINE, added);
            add(3 * LINE, small);
            add(4 * LINE, small);
        } else {
            add(LINE + 1, added);
            add(2, small);
            add(2 * LINE, small);
        }
    }
}

impl Candidate {
    /// Finds out whether the nearest level or the one below is better. This needs the costs of the
    /// two parts of all levels, and what else has to be added.
    #[inline(always)]
    fn best(
        nearest: usize,
        lower_error: i32,
        base: &[u16; 8],
        range: &[u16; 16],
        others: i32,
    ) -> Self {
        // From 3 on, all levels have the same base.
        let place = nearest.min(4);
        let below = nearest.saturating_sub(1);
        let own = i32::from(base[place]) + i32::from(range[nearest % 16]) + others;
        let lower = i32::from(base[place.saturating_sub(1)]) + i32::from(range[below % 16]);
        let lower = lower + others + lower_error;
        match lower <= own {
            true => Candidate { level: below, cost: lower, error: lower_error },
            false => Candidate { level: nearest, cost: own, error: 0 },
        }
    }
}

/// Chooses one level after the other. `LINE` is how far lines or columns are apart for `Spot::sum`,
/// and `HAS_LINES` says that this is for a transform of only rows or columns. `spots` has the last
/// place, whose nearest level is not zero, and all before it. `area` is the number of coefficients.
#[inline(never)]
fn walk<const LINE: usize, const HAS_LINES: bool>(
    room: &mut Room,
    levels: &mut Results,
    (last, spots): (&Spot, &[Spot]),
    area: usize,
    costs: &TransformCosts,
) -> Total {
    // Lines have at least four places, and need one more.
    let parts = if HAS_LINES { area + area / 4 } else { area }.div_ceil(PART);
    let clear = |room: &mut Room| {
        for part in room.sums.chunks_exact_mut(PART).take(parts) {
            part.fill(1);
        }
    };
    clear(room);
    let best = room.best_last(last, costs);
    let error = room.errors[usize::from(last.index) % AREA];
    let mut total =
        Total { net: best.cost - error, saved: error - best.error, count: spots.len() + 1 };
    levels[spots.len() % AREA] = best.level as i32;
    room.add::<LINE, HAS_LINES>(last, best.level);

    for (i, (spot, output)) in spots.iter().zip(&mut levels[..]).enumerate().rev() {
        let sum = room.sums[usize::from(spot.sum) % AREA];
        let base = &costs.levels.base[usize::from(spot.base) + usize::from(sum >> 8)];
        let index = usize::from(spot.index) % AREA;
        let nearest = room.nearest[index] as usize % 16;
        let zero = i32::from(base[0]);
        if nearest == 0 {
            total.net += zero;
            *output = 0;
            continue;
        }
        let context = usize::from(sum >> 1 & 127).min(6);
        let range = &costs.levels.ranges[usize::from(spot.range) + context];
        let mut best = Candidate::best(nearest, room.lower_errors[index], base, range, 0);
        let error = room.errors[index];
        if zero + error <= best.cost {
            best = Candidate { level: 0, cost: zero + error, error };
        }
        best.cost += total.net;
        // It could be better to leave out everything behind this level. The number of levels alone
        // is often too expensive for that.
        if best.cost > costs.counts[usize::from(spot.count_kind)] {
            let last = room.best_last(spot, costs);
            if last.cost < best.cost {
                best = last;
                total.saved = 0;
                total.count = i + 1;
                clear(room);
            }
        }
        total.net = best.cost - error;
        total.saved += error - best.error;
        *output = best.level as i32;
        room.add::<LINE, HAS_LINES>(spot, best.level);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::Cdfs;
    use crate::encode::coefficients::{CoefficientWriter, LevelRoom};
    use crate::encode::costs::{count_kind, size, size_context, BitCounter, LevelCosts};
    use crate::encode::tests::{Levels, Random};
    use crate::simd::with_all_vectors;
    use crate::tile::coefficients::scan;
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

    /// The order of the coefficients of a transform.
    struct Order {
        class: Class,
        scan: Vec<u16>,
        width_log2: usize,
        height_log2: usize,
    }

    /// Where a coefficient is.
    #[derive(Clone, Copy)]
    struct Place {
        x: usize,
        y: usize,
        /// What the place adds to the context for the level up to 3.
        base: usize,
        /// The same for the part above it.
        range: usize,
    }

    impl Order {
        fn new(size: TxSize, kind: TxType) -> Self {
            let (width_log2, height_log2) = (size.width_log2().min(5), size.height_log2().min(5));
            let (width, height) = (1 << width_log2, 1 << height_log2);
            let shape = size.width() as i32 - size.height() as i32;
            let scan = match width * height {
                16 => scan::<16>(width, height, shape).to_vec(),
                32 => scan::<32>(width, height, shape).to_vec(),
                64 => scan::<64>(width, height, shape).to_vec(),
                128 => scan::<128>(width, height, shape).to_vec(),
                256 => scan::<256>(width, height, shape).to_vec(),
                512 => scan::<512>(width, height, shape).to_vec(),
                _ => scan::<1024>(width, height, shape).to_vec(),
            };
            Order { class: Class::new(kind), scan, width_log2, height_log2 }
        }

        /// The number of coefficients that can be written.
        fn area_log2(&self) -> usize {
            self.width_log2 + self.height_log2
        }

        fn place(&self, i: usize) -> Place {
            let range = |is_near: bool| if is_near { 7 } else { 14 };
            match self.class {
                Class::Both => {
                    let entry = usize::from(self.scan[i]);
                    Place {
                        x: (entry & 1023) >> self.height_log2,
                        y: entry & ((1 << self.height_log2) - 1),
                        base: entry >> 10 & 31,
                        range: range(entry >> 15 == 0),
                    }
                }
                Class::Rows => {
                    let x = i >> self.height_log2;
                    let y = i & ((1 << self.height_log2) - 1);
                    Place { x, y, base: 26 + 5 * x.min(2), range: range(x == 0) }
                }
                Class::Columns => {
                    let x = i & ((1 << self.width_log2) - 1);
                    let y = i >> self.width_log2;
                    Place { x, y, base: 26 + 5 * y.min(2), range: range(y == 0) }
                }
            }
        }

        /// Selects probabilities for a level that is not the last one: for the part up to 3, and for
        /// the part above it.
        fn contexts(&self, i: usize, place: Place, levels: &Levels) -> (usize, usize) {
            let (near, all) = levels.around((place.x, place.y), self.class);
            let base = match self.class {
                Class::Both if i == 0 => 0,
                _ => ((all + 1) >> 1).min(4) + place.base,
            };
            (base, ((near + 1) >> 1).min(6) + if i == 0 { 0 } else { place.range })
        }

        /// The same for the last level. All others count as zero.
        fn last_contexts(&self, i: usize, place: Place) -> (usize, usize) {
            match i {
                0 => (0, 0),
                _ => (self.last_context(i), place.range),
            }
        }

        /// The context for the part of the last level up to 3. `i` is not 0.
        fn last_context(&self, i: usize) -> usize {
            let area = 1 << self.area_log2();
            1 + usize::from(i > area / 8) + usize::from(i > area / 4)
        }
    }

    /// A transform, and what its levels are written with.
    struct Example<'a> {
        task: Task<'a>,
        kinds: [Kind; 2],
        kind: TxType,
        cdfs: &'a Cdfs,
        /// This is 1 for all color planes.
        plane: usize,
        sign_context: usize,
    }

    impl Example<'_> {
        /// Goes from the last coefficient to the first, like the writer. Also returns the levels in
        /// the order of the scan.
        fn choose(&self) -> Option<(Choice, Vec<i32>)> {
            let Task { coefficients, size, costs, .. } = self.task;
            let kinds = self.kinds;
            let coeffs = &self.cdfs.coeffs;
            let order = Order::new(size, self.kind);
            let coefficient = |i: usize| {
                let Place { x, y, .. } = order.place(i);
                coefficients[x * size.height().min(32) + y]
            };
            let size_of = |i: usize| {
                let size = coefficient(i).abs() * kinds[usize::from(i > 0)].inverse;
                (size, size.round_ties_even() as i32)
            };
            let last = (0..coefficients.len()).rev().find(|&i| size_of(i).1 > 0)?;
            let mut around = Levels::default();
            let mut levels = vec![0; last + 1];
            // What the bits and errors cost so far, and the errors if all levels were zero
            let (mut bits, mut errors, mut zero_errors) = (TOO_MUCH, 0, 0);
            let (mut count, mut exact_errors) = (0, 0.0);
            for i in (0..=last).rev() {
                let place = order.place(i);
                let ((size, nearest), price) = (size_of(i), kinds[usize::from(i > 0)].price);
                let rest = size - nearest as f32;
                let round = |cost: f32| cost.min(MOST).round_ties_even() as i32;
                let exact = (size * size - rest * rest) * price;
                let lower_error = round((1.0 + 2.0 * rest) * price);
                let is_negative = coefficient(i) < 0.0;

                let context = order.contexts(i, place, &around);
                let base = &coeffs.coeff_base[size_context(self.task.size)][self.plane][context.0];
                let bits_of = |level| self.bits(i, is_negative, level, (base, 0), context.1);
                let mut choices = vec![(bits + bits_of(0), errors + round(exact), 0, false)];
                if nearest > 1 && rest < 0.0 {
                    let level = nearest - 1;
                    choices.push((bits + bits_of(level), errors + lower_error, level, false));
                }
                if nearest > 0 {
                    choices.push((bits + bits_of(nearest), errors, nearest, false));
                }
                // All behind this level could also be zero.
                let context = order.last_contexts(i, place);
                let base =
                    &coeffs.coeff_base_eob[size_context(self.task.size)][self.plane][context.0];
                let bits_of = |level| {
                    let count = costs.counts[count_kind(i + 1)];
                    self.bits(i, is_negative, level, (base, 1), context.1) + count
                };
                if nearest > 1 && rest < 0.0 {
                    let level = nearest - 1;
                    choices.push((bits_of(level), zero_errors + lower_error, level, true));
                }
                if nearest > 0 {
                    choices.push((bits_of(nearest), zero_errors, nearest, true));
                }

                // The first one is taken if there are several with the same costs.
                let best = choices.into_iter().min_by_key(|choice| choice.0 + choice.1)?;
                (bits, errors, levels[i]) = (best.0, best.1, best.2);
                if best.3 {
                    count = i + 1;
                    around = Levels::default();
                }
                around.set((place.x, place.y), levels[i].min(15) as usize);
                if is_negative {
                    levels[i] = -levels[i];
                }
                zero_errors += round(exact);
                exact_errors += exact;
            }
            levels.truncate(count);
            let gain = (exact_errors - errors as f32) * PART_PRICE;
            Some((Choice { count, bits: bits as f32 * PART_PRICE, gain }, levels))
        }

        /// What a level costs. This needs the probabilities for the part up to 3 with the lowest
        /// level that they are for, and the context for the part above.
        fn bits(
            &self,
            i: usize,
            is_negative: bool,
            level: i32,
            (base, lowest): (&[u16], i32),
            range_context: usize,
        ) -> i32 {
            let mut bits = size((level.min(3) - lowest) as usize, base) as i32;
            let context = size_context(self.task.size).min(3);
            let ranges = &self.cdfs.coeffs.coeff_br[context][self.plane][range_context];
            // Up to four steps of up to 3
            let mut rest = level.min(15) - 3;
            for _ in 0..4 {
                if rest >= 0 {
                    bits += size(rest.min(3) as usize, ranges) as i32;
                    rest -= 3;
                }
            }
            if level >= 15 {
                bits += (2 * (level - 14).ilog2() as i32 + 1) * BIT;
            }
            bits + match i {
                _ if level == 0 => 0,
                0 => {
                    let cdf = &self.cdfs.coeffs.dc_sign[self.plane][self.sign_context];
                    size(usize::from(is_negative), cdf) as i32
                }
                _ => BIT,
            }
        }

        fn check_with<S: Simd>(
            &self,
            simd: S,
            chooser: &mut LevelChooser,
            expected: Option<&(Choice, Vec<i32>)>,
            first: &mut Option<Choice>,
        ) {
            let task = &self.task;
            let name = (task.size, self.kind, S::LANES);
            let [first_kind, others] = self.kinds;
            let summary = examine_with(simd, &mut chooser.room, task, first_kind, others);
            let choice = chooser.room.choose(task, &summary, &mut chooser.results[0]);
            chooser.keep();
            assert_eq!(choice.is_some(), expected.is_some(), "{name:?}");
            let (Some(choice), Some((expected, levels))) = (choice, expected) else {
                return;
            };
            assert_eq!((choice.count, choice.bits), (expected.count, expected.bits), "{name:?}");
            // The errors are added up in another order, but it is the same for all vectors.
            let limit = 1e-4 * (expected.gain.abs() + expected.bits);
            assert!(
                (choice.gain - expected.gain).abs() <= limit,
                "{name:?} {choice:?} {expected:?}"
            );
            assert_eq!(first.get_or_insert(choice).gain, choice.gain, "{name:?}");
            let mut result = vec![0; choice.count];
            chooser.read(task.coefficients, (task.size, task.class), &mut result);
            assert_eq!(&result, levels, "{name:?}");
        }

        /// The writer needs as many bits as expected.
        fn check_writer(&self, choice: &Choice, levels: &[i32]) {
            let mut cdfs = self.cdfs.clone();
            let mut counter = BitCounter::default();
            let mut writer = CoefficientWriter {
                symbols: &mut counter,
                cdfs: &mut cdfs,
                room: &mut LevelRoom::default(),
            };
            writer.write(self.task.size, self.kind, levels, None, (0, self.sign_context));
            let all_zero = &self.cdfs.coeffs.all_zero[size_context(self.task.size)][0];
            let bits = (counter.parts() - size(0, all_zero)) as f32 * PART_PRICE;
            assert_eq!(choice.bits, bits, "{:?}", (self.task.size, self.kind));
        }
    }

    /// The levels are the same as those that a simple way finds, with all kinds of vectors.
    #[test]
    fn levels_match_simple_way() {
        let mut random = Random::new(1);
        let mut tables = [10, 50, 100, 200].map(|index| (Cdfs::new(index), LevelCosts::default()));
        for (cdfs, costs) in &mut tables {
            costs.restart(cdfs);
            for (size, plane) in SIZES.into_iter().flat_map(|size| [(size, 0), (size, 1)]) {
                costs.prepare(cdfs, size, plane, None);
            }
        }
        let mut chooser = LevelChooser::default();
        let mut found = [0; 3];
        for i in 0..8000 {
            let size = SIZES[i % SIZES.len()];
            let (width, height) = (size.width().min(32), size.height().min(32));
            let kind = match width.max(height) {
                0..=16 => [TxType::DctDct, TxType::HDct, TxType::VDct][random.below(3)],
                _ => TxType::DctDct,
            };
            let class = Class::new(kind);
            // Coefficients get smaller with their distance from the first one.
            let (strength, range) = (random.below(3000) as f32, 1 + random.below(20));
            let coefficients: Vec<f32> = (0..width * height)
                .map(|i| {
                    let distance = match class {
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
            let (cdfs, costs) = &tables[random.below(tables.len())];
            let (plane, sign_context) = (random.below(2), random.below(3));
            let costs = costs.for_transform(size, plane, class);
            let first_sign = costs.signs[sign_context][usize::from(coefficients[0] < 0.0)] - BIT;
            let (coefficients, places) = (&coefficients[..], Places::new(size, class));
            let task = Task { coefficients, size, class, places, costs: &costs, first_sign };
            let example = Example { task, kinds, kind, cdfs, plane, sign_context };
            let expected = example.choose();
            if let Some((choice, levels)) = expected.as_ref().filter(|_| plane == 1) {
                example.check_writer(choice, levels);
            }
            let count = expected.as_ref().map_or(0, |(choice, _)| choice.count);
            found[class as usize] += usize::from(count > 1);
            let mut first = None;
            with_all_vectors!(check_with(&example, &mut chooser, expected.as_ref(), &mut first));
        }
        assert!(found.iter().all(|&count| count > 500), "{found:?}");
    }

    fn check_with<S: Simd>(
        simd: S,
        example: &Example,
        chooser: &mut LevelChooser,
        expected: Option<&(Choice, Vec<i32>)>,
        first: &mut Option<Choice>,
    ) {
        example.check_with(simd, chooser, expected, first);
    }
}
