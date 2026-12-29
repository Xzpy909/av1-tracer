//! Palettes: blocks with a few colors, and an index for each sample.

use super::frame::Original;
use crate::grid::Grid;
use crate::simd::{dispatch, Rows, Simd};
use crate::threads::Threads;
use std::cmp::Reverse;

/// The largest number of colors in a palette.
pub(super) const MAX_COLORS: usize = 8;

/// How many contexts `NearColors` has, and some that are not used.
const CONTEXTS: usize = 8;

/// The largest number of different colors that palettes are chosen from.
const MAX_DIFFERENT: usize = 64;

/// A luma sample and nothing else, or a sample of each color plane.
pub(super) type Color = [u16; 2];

/// The palette of a block for luma, or for both color planes.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Palette {
    /// The colors, in the order of the first number.
    pub colors: Vec<Color>,
    /// The color of each sample, in rows.
    pub indices: Vec<u8>,
    /// The length of a row.
    pub width: usize,
}

/// Colors with the number of their samples.
type ColorCounts = Vec<(Color, u32)>;

/// The different colors of a block, and where they are.
pub(super) struct Colors {
    /// These are sorted along the line that fits them best.
    list: ColorCounts,
    /// Both values of each color.
    values: [[i32; MAX_DIFFERENT]; 2],
    /// The place in the list for each sample.
    places: Vec<u8>,
}

/// Sums over a part of a list of colors: the number of samples, both of their values, and the
/// squares of these.
type Sums = [f64; 4];

/// Vectors have up to so many of these numbers.
const LANES: usize = 8;

/// A number for each color of a list.
type Row = [[f64; LANES]; MAX_DIFFERENT / LANES];

/// The squared errors when the parts of a list of colors are replaced by their averages.
pub(super) struct PartErrors {
    /// For a part up to each color, by the place where it starts.
    parts: [Row; MAX_DIFFERENT],
    /// The lowest error of all colors before each place, by the number of their parts.
    lowest: [Row; MAX_COLORS],
}

impl Default for PartErrors {
    fn default() -> Self {
        PartErrors { parts: [Row::default(); MAX_DIFFERENT], lowest: Default::default() }
    }
}

impl Colors {
    /// Finds the colors of a block with `count` samples. If there are too many, similar ones count
    /// as the same. Returns nothing if there is only one.
    pub fn new(samples: impl Iterator<Item = Color> + Clone, count: usize) -> Option<Self> {
        let (list, mut places) = (0..).find_map(|bits| collect(samples.clone(), count, bits))?;
        if list.len() < 2 {
            return None;
        }

        let (x, y) = main_direction(&list);
        let position = |color: Color| f64::from(color[0]) * x + f64::from(color[1]) * y;
        let mut order: Vec<usize> = (0..list.len()).collect();
        order.sort_by(|&a, &b| position(list[a].0).total_cmp(&position(list[b].0)));
        let mut new_places = [0; MAX_DIFFERENT];
        let mut values = [[0; MAX_DIFFERENT]; 2];
        for (new, &old) in order.iter().enumerate() {
            new_places[old] = new as u8;
            values[0][new] = list[old].0[0].into();
            values[1][new] = list[old].0[1].into();
        }
        places.iter_mut().for_each(|place| *place = new_places[usize::from(*place)]);
        Some(Colors { list: order.into_iter().map(|i| list[i]).collect(), values, places })
    }

    /// Finds good palettes with 2 to 8 colors. Each part of the list becomes a color, and the
    /// parts are chosen so that the squared error is as low as possible.
    pub fn palettes(&self, errors: &mut PartErrors) -> impl Iterator<Item = Vec<Color>> + '_ {
        let ends = divide(&self.list, errors);
        (2..=self.list.len().min(MAX_COLORS)).map(move |parts| {
            let mut start = 0;
            let mut colors = Vec::with_capacity(parts);
            for end in ends[parts - 1][..parts].iter().copied().map(usize::from) {
                colors.push(typical_color(&self.list[start..end]));
                start = end;
            }
            colors.sort_unstable();
            colors.dedup();
            colors
        })
    }

    /// Gives each sample the closest color. Also returns the squared error in each plane.
    pub fn apply(&self, colors: Vec<Color>, width: usize) -> (Palette, [f32; 2]) {
        let nearest = find_nearest(&self.values, self.list.len(), &colors);
        let mut errors = [0.0; 2];
        for (&(color, count), &nearest) in self.list.iter().zip(&nearest) {
            let other = colors[usize::from(nearest)];
            for (i, error) in errors.iter_mut().enumerate() {
                let square = (i32::from(color[i]) - i32::from(other[i])).pow(2);
                *error += square as f32 * count as f32;
            }
        }
        let indices = self.places.iter().map(|&place| nearest[usize::from(place)]).collect();
        (Palette { colors, indices, width }, errors)
    }
}

/// Finds the different colors of a block with `count` samples. Gives each of them with the number of
/// its samples, and the place in this list for each sample. Colors that are the same without their
/// last bits become one, which is their average. Returns nothing if there are too many.
fn collect(
    samples: impl Iterator<Item = Color> + Clone,
    count: usize,
    last_bits: u32,
) -> Option<(ColorCounts, Vec<u8>)> {
    // The index of a color in the list, at a place that depends on its value. If two colors have the
    // same place, the second one takes the next.
    const EMPTY: u8 = u8::MAX;
    let mut table = [EMPTY; 256];
    let mut list: ColorCounts = Vec::with_capacity(MAX_DIFFERENT);
    let mut places = Vec::with_capacity(count);
    let mut last = [0; 2];
    for sample in samples.clone() {
        // Most often, a color comes several times in a row.
        if let Some(&place) = places.last().filter(|_| sample == last) {
            places.push(place);
            continue;
        }
        last = sample;
        let color = sample.map(|value| value >> last_bits);
        let mut at = (usize::from(color[0]) * 7 + usize::from(color[1]) * 67) % 256;
        while table[at] != EMPTY && list[usize::from(table[at])].0 != color {
            at = (at + 1) % 256;
        }
        if table[at] == EMPTY {
            if list.len() == MAX_DIFFERENT {
                return None;
            }
            table[at] = list.len() as u8;
            list.push((color, 0));
        }
        places.push(table[at]);
    }
    places.iter().for_each(|&place| list[usize::from(place)].1 += 1);

    if last_bits > 0 {
        let mut sums = [[0; 2]; MAX_DIFFERENT];
        for (&place, sample) in places.iter().zip(samples) {
            let sums = &mut sums[usize::from(place)];
            sums.iter_mut().zip(sample).for_each(|(sum, value)| *sum += u32::from(value));
        }
        for ((color, count), sums) in list.iter_mut().zip(sums) {
            *color = sums.map(|sum| ((sum + *count / 2) / *count) as u16);
        }
    }
    Some((list, places))
}

dispatch! {
    /// Divides a list of colors into up to 8 parts, so that the squared error is as low as possible
    /// if each part is replaced by its average. Gives the ends of the parts for each number of
    /// them, starting with 1.
    fn divide(list: &[(Color, u32)], errors: &mut PartErrors) -> [[u8; MAX_COLORS]; MAX_COLORS] =
        divide_with_vectors;

    /// Finds the closest of a few other colors for each one in a list. `values` has both values of
    /// each color.
    fn find_nearest(
        values: &[[i32; MAX_DIFFERENT]; 2],
        count: usize,
        others: &[Color],
    ) -> [u8; MAX_DIFFERENT] = compare_with_vectors;

    /// Counts the samples with each context and place in the list of `NearColors`. The first one
    /// is not counted, because it has no list.
    fn count_places(
        indices: &[u8],
        stride: usize,
        size: (usize, usize),
    ) -> [[u32; MAX_COLORS]; CONTEXTS] = count_with_vectors;
}

/// The compiler turns the inner loops into vector instructions, and those below too.
#[inline(always)]
fn divide_with_vectors<S: Simd>(
    _: S,
    list: &[(Color, u32)],
    PartErrors { parts: part_errors, lowest }: &mut PartErrors,
) -> [[u8; MAX_COLORS]; MAX_COLORS] {
    let count = list.len();
    // The sums of all colors before each place
    let mut before = [Row::default(); 4];
    let mut after = [Sums::default(); MAX_DIFFERENT];
    let mut sums = Sums::default();
    for (i, (&entry, after)) in list.iter().zip(&mut after).enumerate() {
        for (before, sum) in before.iter_mut().zip(sums) {
            before[i / LANES][i % LANES] = sum;
        }
        sums = add(sums, entry);
        *after = sums;
    }
    for (last, (sums, errors)) in after[..count].iter().zip(&mut *part_errors).enumerate() {
        for (chunk, errors) in errors.iter_mut().enumerate().take(last / LANES + 1) {
            let [counts, a, b, squares] = before.each_ref().map(|before| &before[chunk]);
            for i in 0..LANES {
                let (a, b) = (sums[1] - a[i], sums[2] - b[i]);
                errors[i] = sums[3] - squares[i] - (a * a + b * b) / (sums[0] - counts[i]);
            }
        }
        // Parts do not start after their end.
        errors[last / LANES][last % LANES + 1..].fill(f64::INFINITY);
    }

    let most = count.min(MAX_COLORS);
    lowest.fill([[f64::INFINITY; LANES]; MAX_DIFFERENT / LANES]);
    lowest[0][0][0] = 0.0;
    for parts in 1..most {
        for end in parts..count {
            lowest[parts][end / LANES][end % LANES] =
                lowest_sum(&lowest[parts - 1], &part_errors[end - 1], end);
        }
    }

    let mut ends = [[0; MAX_COLORS]; MAX_COLORS];
    for (parts, ends) in (1..=most).zip(&mut ends) {
        let mut end = count;
        for (part, place) in ends[..parts].iter_mut().enumerate().rev() {
            *place = end as u8;
            // The part starts where the error is the lowest.
            let (before, errors) = (&lowest[part], &part_errors[end - 1]);
            let sum = lowest_sum(before, errors, end);
            let sums = before.as_flattened().iter().zip(errors.as_flattened());
            end = sums.take(end).position(|(a, b)| a + b == sum).unwrap_or(0);
        }
    }
    ends
}

/// The lowest of the first sums of two numbers.
#[inline(always)]
fn lowest_sum(a: &Row, b: &Row, count: usize) -> f64 {
    let mut lowest = [f64::INFINITY; LANES];
    for (a, b) in a.iter().zip(b).take(count.div_ceil(LANES)) {
        for i in 0..LANES {
            let sum = a[i] + b[i];
            lowest[i] = if sum < lowest[i] { sum } else { lowest[i] };
        }
    }
    let mut count = LANES;
    while count > 1 {
        count /= 2;
        for i in 0..count {
            let other = lowest[count + i];
            lowest[i] = if other < lowest[i] { other } else { lowest[i] };
        }
    }
    lowest[0]
}

#[inline(always)]
fn compare_with_vectors<S: Simd>(
    _: S,
    values: &[[i32; MAX_DIFFERENT]; 2],
    count: usize,
    others: &[Color],
) -> [u8; MAX_DIFFERENT] {
    const LANES: usize = 16;
    let mut nearest = [[0; LANES]; MAX_DIFFERENT / LANES];
    let [a, b] = values.each_ref().map(|values| values.as_chunks::<LANES>().0);
    for ((nearest, a), b) in nearest.iter_mut().zip(a).zip(b).take(count.div_ceil(LANES)) {
        let mut lowest = [i32::MAX; LANES];
        let mut best = [0; LANES];
        for (index, other) in others.iter().enumerate() {
            let other = other.map(i32::from);
            for i in 0..LANES {
                let (a, b) = (a[i] - other[0], b[i] - other[1]);
                let square = a * a + b * b;
                best[i] = if square < lowest[i] { index as i32 } else { best[i] };
                lowest[i] = square.min(lowest[i]);
            }
        }
        *nearest = best.map(|index| index as u8);
    }
    let mut output = [0; MAX_DIFFERENT];
    output.copy_from_slice(nearest.as_flattened());
    output
}

#[inline(always)]
fn count_with_vectors<S: Simd>(
    _: S,
    indices: &[u8],
    stride: usize,
    (width, height): (usize, usize),
) -> [[u32; MAX_COLORS]; CONTEXTS] {
    const LANES: usize = 16;
    const MAX_WIDTH: usize = 64;
    // It takes a while until the same number can change again, so there are several lists.
    let mut counts = [[0; CONTEXTS * MAX_COLORS]; 4];
    let mut add = |list: usize, place: u8| {
        counts[list][usize::from(place) % (CONTEXTS * MAX_COLORS)] += 1;
    };
    let pairs = indices[1..width].iter().zip(indices);
    pairs.for_each(|(&own, &near)| add(0, place_after(own, near)));
    let pairs = indices[stride..].iter().zip(indices).step_by(stride).take(height - 1);
    pairs.for_each(|(&own, &near)| add(0, place_after(own, near)));

    // With a sample before the first one, there is always one to the left.
    let mut lines = [[0; 1 + MAX_WIDTH]; 2];
    let mut places = [[0; LANES]; MAX_WIDTH / LANES];
    lines[0][1..=width].copy_from_slice(&indices[..width]);
    for row in indices.chunks(stride).take(height).skip(1) {
        lines[1][1..=width].copy_from_slice(&row[..width]);
        let [corner, left] = lines.each_ref().map(|line| line[..MAX_WIDTH].as_chunks::<LANES>().0);
        let [above, own] = lines.each_ref().map(|line| line[1..].as_chunks::<LANES>().0);
        for (chunk, places) in places.iter_mut().enumerate().take(width.div_ceil(LANES)) {
            let (own, left) = (&own[chunk], &left[chunk]);
            let (above, corner) = (&above[chunk], &corner[chunk]);
            for i in 0..LANES {
                places[i] = place_between(own[i], left[i], above[i], corner[i]);
            }
        }
        for places in places.as_flattened()[1..width].chunks(4) {
            places.iter().enumerate().for_each(|(list, &place)| add(list, place));
        }
        lines.swap(0, 1);
    }
    let mut output = [[0; MAX_COLORS]; CONTEXTS];
    for counts in counts {
        output.as_flattened_mut().iter_mut().zip(counts).for_each(|(sum, count)| *sum += count);
    }
    output
}

/// The place of a color in the list if there is only one sample next to it. The context is 0.
#[inline(always)]
fn place_after(own: u8, near: u8) -> u8 {
    if own == near {
        0
    } else {
        own + u8::from(near > own)
    }
}

/// The place of a color in the list, plus `MAX_COLORS` times the context. This does the same as
/// `NearColors` for three samples, but without any jumps.
#[inline(always)]
fn place_between(own: u8, left: u8, above: u8, corner: u8) -> u8 {
    let (low, high) = (left.min(above), left.max(above));
    let is_pair = low == high;
    let is_known = corner == low || corner == high;
    let context = 1 + u8::from(is_known) + 2 * u8::from(is_pair);

    // The one that comes twice is the first one.
    let first = if is_known { corner } else { low };
    let other = if corner == high { low } else { high };
    let second = if is_pair { corner } else { other };
    let is_third = !is_pair && !is_known;
    // If the color is not one of these, every larger one before it moves it back.
    let moves = u8::from(first > own)
        + u8::from(second > own && second != first)
        + u8::from(corner > own && is_third);
    let place = own + moves;
    let place = if own == corner { 2 } else { place };
    let place = if own == second { 1 } else { place };
    let place = if own == first { 0 } else { place };
    place + context * MAX_COLORS as u8
}

/// Adds a color to the sums.
#[inline(always)]
fn add(sums: Sums, (color, count): (Color, u32)) -> Sums {
    let (count, a, b) = (f64::from(count), f64::from(color[0]), f64::from(color[1]));
    [sums[0] + count, sums[1] + count * a, sums[2] + count * b, sums[3] + count * (a * a + b * b)]
}

/// The direction of the line that fits a list of colors best.
fn main_direction(list: &[(Color, u32)]) -> (f64, f64) {
    let sums = list.iter().fold(Sums::default(), |sums, &entry| add(sums, entry));
    let center = [sums[1], sums[2]].map(|value| value / sums[0]);
    let (mut squares, mut product) = ([0.0; 2], 0.0);
    for &(color, count) in list {
        let offsets = [0, 1].map(|i| f64::from(color[i]) - center[i]);
        let count = f64::from(count);
        squares = [0, 1].map(|i| squares[i] + count * offsets[i] * offsets[i]);
        product += count * offsets[0] * offsets[1];
    }
    let angle = 0.5 * (2.0 * product).atan2(squares[0] - squares[1]);
    (angle.cos(), angle.sin())
}

/// The color that stands for a part of a list: the most frequent one if it is clearly more
/// frequent than the others, or the average. Sharp edges often have some samples with colors in
/// between, which should not change the color of the areas around.
fn typical_color(list: &[(Color, u32)]) -> Color {
    let most = list.iter().max_by_key(|entry| entry.1).expect("the part is not empty");
    let sums = list.iter().fold(Sums::default(), |sums, &entry| add(sums, entry));
    if f64::from(most.1) > 0.5 * sums[0] {
        return most.0;
    }
    [sums[1], sums[2]].map(|value| (value / sums[0]).round() as u16)
}

impl Palette {
    /// Counts the samples in the part inside of the frame except for the first one: how many of
    /// them have each place in the list of `NearColors`, for each context. There are more contexts
    /// than needed.
    pub fn count_places(&self, visible: (usize, usize)) -> [[u32; MAX_COLORS]; CONTEXTS] {
        count_places(&self.indices, self.width, visible)
    }

    /// Makes a palette with exactly the colors of a block. Gives nothing if there are too many, or only
    /// one.
    pub fn exact(samples: impl Iterator<Item = Color> + Clone, width: usize) -> Option<Self> {
        let mut colors: Vec<Color> = Vec::with_capacity(MAX_COLORS);
        for sample in samples.clone() {
            // Most often, a color comes several times in a row.
            if colors.last() == Some(&sample) || colors.contains(&sample) {
                continue;
            }
            if colors.len() == MAX_COLORS {
                return None;
            }
            colors.push(sample);
        }
        if colors.len() < 2 {
            return None;
        }
        colors.sort_unstable();
        let place = |sample| colors.iter().position(|&color| color == sample).unwrap_or(0) as u8;
        let indices = samples.map(place).collect();
        Some(Palette { colors, indices, width })
    }

    /// Makes a palette with the most frequent colors of a block that has more than possible, but not
    /// more than `most`. The other samples get the closest one.
    pub fn frequent(
        samples: impl Iterator<Item = Color> + Clone,
        width: usize,
        most: usize,
    ) -> Option<Self> {
        let mut list: Vec<(Color, u32)> = Vec::new();
        for sample in samples.clone() {
            match list.iter().position(|&(color, _)| color == sample) {
                Some(i) => list[i].1 += 1,
                None if list.len() == most => return None,
                None => list.push((sample, 1)),
            }
        }
        if list.len() <= MAX_COLORS {
            return None;
        }
        list.sort_by_key(|&(_, count)| Reverse(count));
        let mut colors: Vec<Color> = list[..MAX_COLORS].iter().map(|&(color, _)| color).collect();
        colors.sort_unstable();
        let place = |sample: Color| {
            let distance = |&i: &usize| {
                let distances = [0, 1].map(|plane| colors[i][plane].abs_diff(sample[plane]));
                u32::from(distances[0]) + u32::from(distances[1])
            };
            (0..MAX_COLORS).min_by_key(distance).unwrap_or(0) as u8
        };
        let indices = samples.map(place).collect();
        Some(Palette { colors, indices, width })
    }

    /// Lets the samples outside of the frame repeat the last ones inside, as the decoder does it.
    /// `visible` is the size of the part inside.
    pub fn repeat_edges(&mut self, visible: (usize, usize)) {
        let width = self.width;
        for row in self.indices.chunks_exact_mut(width).take(visible.1) {
            let last = row[visible.0 - 1];
            row[visible.0..].fill(last);
        }
        let last = (visible.1 - 1) * width;
        for start in (visible.1 * width..self.indices.len()).step_by(width) {
            self.indices.copy_within(last..last + width, start);
        }
    }

    /// Fills an area with the colors for one of the planes. `place` is the position in the block
    /// in samples.
    pub fn draw(
        &self,
        plane: usize,
        place: (usize, usize),
        size: (usize, usize),
        output: &mut [u16],
        stride: usize,
    ) {
        let mut colors = [0; MAX_COLORS];
        for (value, color) in colors.iter_mut().zip(&self.colors) {
            *value = color[plane];
        }
        let rows = self.indices.chunks_exact(self.width).skip(place.0).take(size.1);
        for (output, row) in output.chunks_mut(stride).zip(rows) {
            for (sample, &index) in output.iter_mut().zip(&row[place.1..place.1 + size.0]) {
                *sample = colors[usize::from(index) % MAX_COLORS];
            }
        }
    }
}

/// The share of an image with text or other sharp shapes that have few colors, where palettes could
/// be of use.
pub(super) fn few_colors(original: &Original, threads: &Threads) -> f32 {
    /// The size of the parts to look at.
    const SIZE: usize = 16;
    /// So many colors can be in such a part.
    const COLORS: u32 = 12;
    let samples = &original.planes()[0];
    // Colors count as the same if they would be with 8 bits.
    let last_bits = original.picture.bit_depth - 8;
    let size = &original.picture.size;
    let (rows, columns) = (size.height / SIZE, size.width / SIZE);
    let found = threads.in_parallel((0..rows).collect(), |row| {
        let is_simple = |&column: &usize| {
            is_simple(samples, (row * SIZE, column * SIZE), SIZE, COLORS, last_bits)
        };
        (0..columns).filter(is_simple).count()
    });
    // Very small images have no such part.
    found.into_iter().sum::<usize>() as f32 / (rows * columns).max(1) as f32
}

/// Whether a frame of a video has text or other sharp shapes in front of plain backgrounds, like
/// most screen recordings. This is stricter than `few_colors`, because the edges of black bars
/// and smooth drawings have few colors, too, but do not gain from palettes.
pub(super) fn has_sharp_shapes(original: &Original, threads: &Threads) -> bool {
    /// The smallest share of parts with shapes, in percent of those that have more than one color.
    const MIN_SHARE: f32 = 1.2;
    let samples = &original.planes()[0];
    let min_contrast = 32 << (original.picture.bit_depth - 8);
    let size = &original.picture.size;
    let (rows, columns) = (size.height / SHAPE_SIZE, size.width / SHAPE_SIZE);
    let found = threads.in_parallel((0..rows).collect(), |row| {
        let samples = (samples.tail(row * SHAPE_SIZE, 0), samples.stride());
        count_shapes(samples, columns, min_contrast)
    });
    let (shapes, all) = found.into_iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    shapes as f32 * 100.0 > all as f32 * MIN_SHARE
}

/// The size of the squares where `has_sharp_shapes` looks for shapes.
const SHAPE_SIZE: usize = 16;

dispatch! {
    /// Counts how many squares next to each other have a shape in them, and how many have more than
    /// one color.
    fn count_shapes(
        samples: (&[u16], usize),
        squares: usize,
        min_contrast: u16,
    ) -> (usize, usize) = count_shapes_with;
}

/// The compiler turns this into vector instructions.
#[inline(always)]
fn count_shapes_with(
    _: impl Simd,
    (samples, stride): (&[u16], usize),
    squares: usize,
    min_contrast: u16,
) -> (usize, usize) {
    /// So many samples are the same as the one above them in all squares with shapes. Most others
    /// have less, and this is faster than looking for a background.
    const MIN_REPEATS: u16 = 32;
    let (mut shapes, mut all) = (0, 0);
    for i in 0..squares {
        let square = Rows::new((&samples[i * SHAPE_SIZE..], stride), SHAPE_SIZE);
        let (mut min, mut max) = (*square.row(0), *square.row(0));
        let mut repeats = [0; SHAPE_SIZE];
        for y in 1..SHAPE_SIZE {
            let (above, row) = (square.row(y - 1), square.row(y));
            for x in 0..SHAPE_SIZE {
                (min[x], max[x]) = (min[x].min(row[x]), max[x].max(row[x]));
                repeats[x] += u16::from(row[x] == above[x]);
            }
        }
        let (min, max) =
            (min.into_iter().fold(u16::MAX, u16::min), max.into_iter().fold(0, u16::max));
        all += usize::from(min < max);
        // Other samples have to be much brighter or darker than the background.
        let is_likely = max - min >= min_contrast && repeats.iter().sum::<u16>() >= MIN_REPEATS;
        shapes += usize::from(is_likely && has_background(square));
    }
    (shapes, all)
}

/// Whether at least half of a square has exactly the same color, and there is some of it in each row
/// and column.
#[inline(always)]
fn has_background(square: Rows<u16, SHAPE_SIZE>) -> bool {
    /// This number of samples is one half.
    const HALF: u16 = (SHAPE_SIZE * SHAPE_SIZE / 2) as u16;
    // In each column, samples vote for their color, and two with different colors cancel each other
    // out. If more than half of all samples have the same color, then this is also what is left when
    // the columns cancel each other out. For exactly one half, this needs one of the others less. So
    // the first sample does not vote.
    let (mut colors, mut votes) = (*square.row(0), [1; SHAPE_SIZE]);
    votes[0] = 0u16;
    for y in 1..SHAPE_SIZE {
        let row = square.row(y);
        for x in 0..SHAPE_SIZE {
            let color = if votes[x] == 0 { row[x] } else { colors[x] };
            votes[x] = if color == row[x] { votes[x] + 1 } else { votes[x].wrapping_sub(1) };
            colors[x] = color;
        }
    }
    let winner = colors.into_iter().zip(votes).fold((0, 0), |(color, votes), (other, more)| {
        match color == other {
            true => (color, votes + more),
            false if votes < more => (other, more - votes),
            false => (color, votes - more),
        }
    });
    for color in [square.row(0)[0], winner.0] {
        let (mut darker, mut same, mut is_in_rows) = ([0; SHAPE_SIZE], [0; SHAPE_SIZE], true);
        for y in 0..SHAPE_SIZE {
            let (row, mut count) = (square.row(y), 0);
            for x in 0..SHAPE_SIZE {
                let is_same = u16::from(row[x] == color);
                darker[x] += u16::from(row[x] < color);
                same[x] += is_same;
                count += is_same;
            }
            is_in_rows &= count > 0;
        }
        let (darker, count) = (darker.iter().sum::<u16>(), same.iter().sum::<u16>());
        // The background also has to be the color in the middle if all samples are sorted.
        if count >= HALF && darker <= HALF && darker + count > HALF {
            return is_in_rows && same.iter().all(|&count| count > 0);
        }
    }
    false
}

/// Whether a square has few colors, and a high contrast between them. The last bits of the samples
/// do not count, so that there are 256 colors at most.
fn is_simple(
    samples: &Grid<u16>,
    (y, x): (usize, usize),
    size: usize,
    max_colors: u32,
    last_bits: u8,
) -> bool {
    const MIN_CONTRAST: usize = 32;
    // This is 1 for each color in the square.
    let mut colors = [0; 256];
    for (i, y) in (y..y + size).enumerate() {
        for sample in samples.row(y, x..x + size) {
            colors[usize::from((sample >> last_bits) as u8)] = 1;
        }
        // Most squares in photos have too many colors after a few rows.
        if (i + 1).is_power_of_two() && count_colors(&colors) > max_colors {
            return false;
        }
    }
    let first = colors.iter().position(|&color| color > 0);
    let last = colors.iter().rposition(|&color| color > 0);
    first.zip(last).is_some_and(|(first, last)| last - first >= MIN_CONTRAST)
}

/// Adds up numbers that are 0 or 1.
fn count_colors(colors: &[u8; 256]) -> u32 {
    let mut sums = [0; 16];
    for colors in colors.as_chunks::<16>().0 {
        sums.iter_mut().zip(colors).for_each(|(sum, color)| *sum += color);
    }
    sums.into_iter().map(u32::from).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, Random};
    use crate::frame::Frame;
    use crate::header::{ChromaLayout, ColorInfo};
    use crate::simd::with_all_vectors;
    use crate::tile::palette::NearColors;

    #[test]
    fn letters_are_shapes_but_edges_are_not() {
        let is_shape = |sample: fn(usize, usize) -> u16| {
            let samples: Vec<u16> = (0..256).map(|i| sample(i % 16, i / 16)).collect();
            count_shapes((&samples, 16), 1, 32) == (1, 1)
        };
        assert!(is_shape(|x, y| if x % 5 == 1 && y % 8 < 6 { 20 } else { 230 }));
        // A low contrast, the edge of a black bar, and a smooth drawing
        assert!(!is_shape(|x, y| if x % 5 == 1 && y % 8 < 6 { 210 } else { 230 }));
        assert!(!is_shape(|x, y| if y < 9 { 16 } else { 90 + x as u16 }));
        assert!(!is_shape(|x, y| 60 + 9 * (x + y) as u16));
    }

    #[inline(always)]
    fn check_shapes<S: Simd>(simd: S) {
        let mut random = Random::new(5);
        let mut found = [0; 2];
        for i in 0..2000 {
            // Often, just about half of the samples have the same color.
            let (color, others) = (random.below(4) as u16 * 100, 1 + random.below(3));
            let mut samples = [0; 256].map(|_: u16| random.below(others) as u16 * 100 + 100);
            let count = 124 + random.below(9);
            for sample in &mut samples[..count] {
                *sample = color;
            }
            for i in (1..256).rev() {
                samples.swap(i, random.below(i + 1));
            }
            if i % 4 == 0 {
                samples[random.below(16) * 16..][..16].fill(color + 100);
            }
            let mut sorted = samples;
            sorted.sort_unstable();
            let background = sorted[128];
            let is_shape = sorted[255] - sorted[0] >= 150
                && samples.iter().filter(|&&sample| sample == background).count() >= 128
                && samples.chunks(16).all(|row| row.contains(&background))
                && (0..16).all(|x| samples.chunks(16).any(|row| row[x] == background));
            let (shapes, all) = count_shapes_with(simd, (&samples, 16), 1, 150);
            assert_eq!((shapes == 1, all == 1), (is_shape, sorted[0] < sorted[255]));
            found[shapes] += 1;
        }
        assert!(found.iter().all(|&count| count > 200), "{found:?}");
    }

    #[test]
    fn shapes_have_a_background() {
        with_all_vectors!(check_shapes());
    }

    #[test]
    fn parts_with_few_colors_are_counted() {
        let mut random = Random::new(7);
        let mut share = |parts: usize, bit_depth: u8| {
            // One step after the other from dark to bright, with a black shape in some places. The
            // last bits of samples with more than 8 are noise.
            let sample = |i: usize| {
                let (x, y) = (i % 160, i / 160);
                let is_shape = x / 16 + y / 16 * 10 < parts;
                let sample = match is_shape {
                    true => 200 - 180 * u16::from(x % 16 > y % 16),
                    false => 40 + (x + y / 2) as u16 / 2,
                };
                let count = 1 << (bit_depth - 8);
                sample * count + random.below(count.into()) as u16
            };
            let samples: Vec<u16> = (0..160 * 160).map(sample).collect();
            let (layout, color) = (ChromaLayout::Monochrome, ColorInfo::default());
            let frame = Frame::new(160, 160, bit_depth, layout, color, &[&samples]).unwrap();
            few_colors(&Original::new(&frame, &Threads::new(1)), &Threads::new(1))
        };
        for bit_depth in [8, 10, 12] {
            assert_eq!([0, 3, 100].map(|parts| share(parts, bit_depth)), [0.0, 0.03, 1.0]);
        }
        // Too small to have any parts
        let picture = Grid::new(0..64, 0..64, 100);
        assert_eq!(few_colors(&part(&picture, 0, 0, 9), &Threads::new(1)), 0.0);
    }

    /// Blocks with up to eight colors stay as they are.
    #[test]
    fn frequent_colors_stay() {
        // The color with number i comes i + 1 times.
        let samples: Vec<Color> = (0..10u16)
            .flat_map(|i| vec![[100 * i, 7]; usize::from(i) + 1])
            .chain([[0, 7]; 9])
            .collect();
        let find = |most: usize| Palette::frequent(samples.iter().copied(), 8, most);
        let palette = find(10).unwrap();
        let expected = [0, 300, 400, 500, 600, 700, 800, 900].map(|color| [color, 7]);
        assert_eq!(palette.colors, expected);
        for (&index, &[color, _]) in palette.indices.iter().zip(&samples) {
            let error = expected[usize::from(index)][0].abs_diff(color);
            assert_eq!(error, if [100, 200].contains(&color) { 100 } else { 0 });
        }
        assert!(find(9).is_none());
        let few = samples.iter().copied().filter(|color| color[0] < 800);
        assert!(Palette::frequent(few, 8, 10).is_none());
    }

    #[test]
    fn few_colors_are_exact() {
        let mut random = Random::new(1);
        for count in 2..=MAX_COLORS {
            for is_luma in [true, false] {
                let mut color = || random.below(1024) as u16;
                let colors: Vec<Color> =
                    (0..count).map(|_| [color(), if is_luma { 0 } else { color() }]).collect();
                let samples: Vec<Color> =
                    (0..16 * 32).map(|i| colors[random.below(i + 1).min(count - 1)]).collect();
                let found = Colors::new(samples.iter().copied(), samples.len()).unwrap();
                let colors = found.palettes(&mut PartErrors::default()).last().unwrap();
                let (palette, errors) = found.apply(colors, 16);
                assert_eq!(errors, [0.0; 2]);
                for plane in 0..2 {
                    let mut output = vec![0; 8 * 20];
                    palette.draw(plane, (4, 8), (8, 16), &mut output, 10);
                    for (y, row) in output.chunks_exact(10).take(16).enumerate() {
                        let expected = &samples[(4 + y) * 16 + 8..][..8];
                        assert!(expected.iter().map(|c| c[plane]).eq(row[..8].iter().copied()));
                        assert_eq!(row[8..], [0; 2]);
                    }
                }
            }
        }
    }

    /// More colors make the error smaller, and the palettes separate groups of similar colors.
    #[test]
    fn many_colors() {
        let mut random = Random::new(2);
        let groups = [[100, 200], [180, 90], [30, 40]];
        let samples: Vec<Color> = (0..32 * 32)
            .map(|_| groups[random.below(3)].map(|value| value + random.below(4) as u16))
            .collect();
        let found = Colors::new(samples.iter().copied(), samples.len()).unwrap();
        let mut last = f32::INFINITY;
        for (i, colors) in found.palettes(&mut PartErrors::default()).enumerate() {
            assert!(colors.len() <= i + 2);
            assert!(colors.windows(2).all(|pair| pair[0][0] <= pair[1][0]));
            let (_, errors) = found.apply(colors, 32);
            let error = errors[0] + errors[1];
            assert!(error <= last * 1.05, "{} colors: {error} after {last}", i + 2);
            last = error;
            if i == 1 {
                assert!(error < 4.0 * 1024.0, "{error}");
            }
        }
        assert!(Colors::new([[5, 5]; 64].into_iter(), 64).is_none());
    }

    #[test]
    fn similar_colors_become_their_average() {
        let mut random = Random::new(6);
        let groups = [[100, 800], [900, 200]];
        let samples: Vec<Color> = (0..32 * 32)
            .map(|_| groups[random.below(2)].map(|value| value + random.below(41) as u16))
            .collect();
        let found = Colors::new(samples.iter().copied(), samples.len()).unwrap();
        assert!((3..=MAX_DIFFERENT).contains(&found.list.len()));
        let colors = found.palettes(&mut PartErrors::default()).next().unwrap();
        for (color, group) in colors.iter().zip(groups) {
            assert!((0..2).all(|i| color[i].abs_diff(group[i] + 20) <= 3), "{color:?}");
        }
        let (palette, _) = found.apply(colors, 32);
        let is_second = palette.indices.iter().map(|&index| index == 1);
        assert!(is_second.eq(samples.iter().map(|sample| sample[0] >= 900)));
    }

    /// The squared error if each part of a list becomes a single color.
    fn error_of(parts: &[&[(Color, u32)]]) -> f64 {
        let error = |part: &&[(Color, u32)]| {
            let samples = || part.iter().flat_map(|&(c, count)| (0..count).map(move |_| c));
            let count = samples().count() as f64;
            let square = |plane: usize| {
                let average = samples().map(|c| f64::from(c[plane])).sum::<f64>() / count;
                samples().map(|c| (f64::from(c[plane]) - average).powi(2)).sum::<f64>()
            };
            square(0) + square(1)
        };
        parts.iter().map(error).sum()
    }

    /// The lowest error of all ways to divide a list into parts.
    fn lowest_error(list: &[(Color, u32)], parts: usize) -> f64 {
        if parts == 1 {
            return error_of(&[list]);
        }
        let ways = (parts - 1..list.len()).map(|start| {
            let (before, last) = list.split_at(start);
            lowest_error(before, parts - 1) + error_of(&[last])
        });
        ways.fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn parts_have_the_lowest_error() {
        fn check<S: Simd>(simd: S, list: &[(Color, u32)], errors: &mut PartErrors) {
            let ends = divide_with_vectors(simd, list, errors);
            for parts in 1..=list.len().min(MAX_COLORS) {
                let ends = &ends[parts - 1][..parts];
                assert_eq!(usize::from(ends[parts - 1]), list.len());
                let starts = std::iter::once(&0).chain(ends);
                let found: Vec<&[(Color, u32)]> =
                    starts.zip(ends).map(|(&a, &b)| &list[a.into()..b.into()]).collect();
                assert!(found.iter().all(|part| !part.is_empty()));
                // It takes too long to try everything for long lists.
                if list.len() > 11 && parts > 2 {
                    continue;
                }
                let (error, expected) = (error_of(&found), lowest_error(list, parts));
                assert!((error - expected).abs() < 1e-3, "{parts}: {error}, not {expected}");
            }
        }
        let mut random = Random::new(3);
        // What is left from the last list makes no difference.
        let mut errors = PartErrors::default();
        for count in [64, 2, 3, 9, 7, 8, 11, 33, 17, 63] {
            let mut color = || [random.below(1024) as u16, random.below(1024) as u16];
            let list: Vec<(Color, u32)> = (0..count).map(|_| (color(), 1)).collect();
            let list: Vec<_> = list.iter().map(|c| (c.0, 1 + random.below(20) as u32)).collect();
            with_all_vectors!(check(&list, &mut errors));
        }
    }

    #[test]
    fn colors_become_the_nearest_ones() {
        fn check<S: Simd>(
            simd: S,
            values: &[[i32; MAX_DIFFERENT]; 2],
            count: usize,
            others: &[Color],
        ) {
            let nearest = compare_with_vectors(simd, values, count, others);
            for i in 0..count {
                let distance = |other: &Color| {
                    let difference = |plane: usize| values[plane][i] - i32::from(other[plane]);
                    difference(0).pow(2) + difference(1).pow(2)
                };
                let expected = (0..others.len()).min_by_key(|&other| distance(&others[other]));
                assert_eq!(Some(nearest[i].into()), expected);
            }
        }
        let mut random = Random::new(4);
        for count in [2, 15, 16, 17, 64] {
            for colors in 1..=MAX_COLORS {
                // With few different values, several colors are often equally close.
                let values =
                    [0; 2].map(|_| [0; MAX_DIFFERENT].map(|_| 90 * random.below(9) as i32));
                let others: Vec<Color> =
                    (0..colors).map(|_| [0; 2].map(|_| 45 * random.below(20) as u16)).collect();
                with_all_vectors!(check(&values, count, &others));
            }
        }
    }

    #[test]
    fn places_are_counted() {
        fn check<S: Simd>(simd: S, indices: &[u8], stride: usize, (width, height): (usize, usize)) {
            let mut expected = [[0; MAX_COLORS]; CONTEXTS];
            for i in 1..width * height {
                let (x, y) = (i % width, i / width);
                let near = NearColors::new(indices, stride, x, y);
                expected[near.context][near.place_of(indices[y * stride + x])] += 1;
            }
            assert_eq!(count_with_vectors(simd, indices, stride, (width, height)), expected);
        }
        let mut random = Random::new(5);
        for stride in [4, 8, 16, 32, 64] {
            for colors in 2..=MAX_COLORS {
                for height in [1, 5, 32] {
                    let indices: Vec<u8> =
                        (0..stride * 32).map(|_| random.below(colors) as u8).collect();
                    for width in [1, 3, stride - 1, stride] {
                        with_all_vectors!(check(&indices, stride, (width, height)));
                    }
                }
            }
        }
    }

    #[test]
    fn samples_outside_of_the_frame() {
        let indices = vec![0, 1, 2, 3, 4, 5, 6, 7, 1, 1, 1, 1];
        let mut palette = Palette { colors: vec![[0; 2]; 8], indices, width: 4 };
        palette.repeat_edges((2, 2));
        assert_eq!(palette.indices, [0, 1, 1, 1, 4, 5, 5, 5, 4, 5, 5, 5]);
    }
}
