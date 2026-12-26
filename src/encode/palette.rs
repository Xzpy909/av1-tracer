//! Palettes: blocks with a few colors, and an index for each sample.

use super::frame::Original;
use crate::grid::Grid;
use crate::threads::Threads;

/// The largest number of colors in a palette.
pub(super) const MAX_COLORS: usize = 8;

/// Blocks with more different colors than this are not a good fit for a palette.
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

/// The different colors of a block, and where they are.
pub(super) struct Colors {
    /// Each color with the number of its samples, sorted along the line that fits them best.
    list: Vec<(Color, u32)>,
    /// The place in the list for each sample.
    places: Vec<u8>,
}

/// Sums over a part of a list of colors.
#[derive(Clone, Copy, Default)]
struct Sums {
    count: f64,
    values: [f64; 2],
    squares: f64,
}

impl Sums {
    fn with(self, (color, count): (Color, u32)) -> Self {
        let (count, values) = (f64::from(count), color.map(f64::from));
        Sums {
            count: self.count + count,
            values: [0, 1].map(|i| self.values[i] + count * values[i]),
            squares: self.squares + count * (values[0] * values[0] + values[1] * values[1]),
        }
    }

    /// The squared error if all colors after `start` are replaced by their average.
    fn error_since(self, start: Self) -> f64 {
        let values = [0, 1].map(|i| self.values[i] - start.values[i]);
        let square = values[0] * values[0] + values[1] * values[1];
        self.squares - start.squares - square / (self.count - start.count)
    }
}

impl Colors {
    /// Finds the colors of a block. Returns nothing if there are too many, or only one.
    pub fn new(samples: impl Iterator<Item = Color>) -> Option<Self> {
        // The index of a color in the list, at a place that depends on its value. If two colors
        // have the same place, the second one takes the next.
        const EMPTY: u8 = u8::MAX;
        let mut table = [EMPTY; 256];
        let mut list: Vec<(Color, u32)> = Vec::new();
        let mut places = Vec::new();
        for color in samples {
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
            list[usize::from(table[at])].1 += 1;
            places.push(table[at]);
        }
        if list.len() < 2 {
            return None;
        }

        let (x, y) = main_direction(&list);
        let position = |color: Color| f64::from(color[0]) * x + f64::from(color[1]) * y;
        let mut order: Vec<usize> = (0..list.len()).collect();
        order.sort_by(|&a, &b| position(list[a].0).total_cmp(&position(list[b].0)));
        let mut new_places = [0; MAX_DIFFERENT];
        for (new, &old) in order.iter().enumerate() {
            new_places[old] = new as u8;
        }
        places.iter_mut().for_each(|place| *place = new_places[usize::from(*place)]);
        Some(Colors { list: order.into_iter().map(|i| list[i]).collect(), places })
    }

    /// Finds good palettes with 2 to 8 colors. Each part of the list becomes a color, and the
    /// parts are chosen so that the squared error is as low as possible.
    pub fn palettes(&self) -> Vec<Vec<Color>> {
        let count = self.list.len();
        let mut sums = vec![Sums::default()];
        for &entry in &self.list {
            sums.push(sums[sums.len() - 1].with(entry));
        }
        // The lowest error for the start of the list up to each place, and where the last part of
        // it starts, for each number of parts
        let mut errors: Vec<f64> = (0..=count).map(|_| f64::INFINITY).collect();
        errors[0] = 0.0;
        let mut starts: Vec<Vec<usize>> = Vec::new();
        let mut palettes = Vec::new();
        for parts in 1..=count.min(MAX_COLORS) {
            let best = |end: usize| {
                let ways = (parts - 1..end)
                    .map(|start| (errors[start] + sums[end].error_since(sums[start]), start));
                ways.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((f64::INFINITY, 0))
            };
            let row: Vec<(f64, usize)> = (0..=count).map(best).collect();
            errors = row.iter().map(|way| way.0).collect();
            starts.push(row.iter().map(|way| way.1).collect());
            if parts > 1 {
                let mut colors = Vec::new();
                let mut end = count;
                for starts in starts.iter().rev() {
                    colors.push(typical_color(&self.list[starts[end]..end]));
                    end = starts[end];
                }
                colors.sort_unstable();
                colors.dedup();
                palettes.push(colors);
            }
        }
        palettes
    }

    /// Gives each sample the closest color. Also returns the squared error in each plane.
    pub fn apply(&self, colors: Vec<Color>, width: usize) -> (Palette, [f32; 2]) {
        let mut nearest = [0; MAX_DIFFERENT];
        let mut errors = [0.0; 2];
        for (nearest, &(color, count)) in nearest.iter_mut().zip(&self.list) {
            let squares = |other: Color| {
                [0, 1].map(|i| (i32::from(color[i]) - i32::from(other[i])).pow(2) as f32)
            };
            let sum = |other: Color| squares(other).iter().sum::<f32>();
            let index = (0..colors.len())
                .min_by(|&a, &b| sum(colors[a]).total_cmp(&sum(colors[b])))
                .expect("a palette has colors");
            *nearest = index as u8;
            let squares = squares(colors[index]);
            errors = [0, 1].map(|i| errors[i] + squares[i] * count as f32);
        }
        let indices = self.places.iter().map(|&place| nearest[usize::from(place)]).collect();
        (Palette { colors, indices, width }, errors)
    }
}

/// The direction of the line that fits a list of colors best.
fn main_direction(list: &[(Color, u32)]) -> (f64, f64) {
    let sums = list.iter().fold(Sums::default(), |sums, &entry| sums.with(entry));
    let center = sums.values.map(|value| value / sums.count);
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
    let sums = list.iter().fold(Sums::default(), |sums, &entry| sums.with(entry));
    if f64::from(most.1) > 0.5 * sums.count {
        return most.0;
    }
    sums.values.map(|value| (value / sums.count).round() as u16)
}

impl Palette {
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

/// Whether an image has text or other sharp shapes with few colors, so that palettes could be of
/// use.
pub(super) fn has_few_colors(original: &Original, threads: &Threads) -> bool {
    /// The size of the parts to look at.
    const SIZE: usize = 16;
    /// So many colors can be in such a part.
    const COLORS: usize = 12;
    let samples = &original.planes()[0];
    let min_contrast = 32 << (original.picture.bit_depth - 8);
    let size = &original.picture.size;
    let (rows, columns) = (size.height / SIZE, size.width / SIZE);
    let found = threads.in_parallel((0..rows).collect(), |row| {
        let is_simple = |&column: &usize| {
            is_simple(samples, (row * SIZE, column * SIZE), SIZE, COLORS, min_contrast)
        };
        (0..columns).filter(is_simple).count()
    });
    found.into_iter().sum::<usize>() * 100 > rows * columns
}

/// Whether a square has few colors, and a high contrast between them.
fn is_simple(
    samples: &Grid<u16>,
    (y, x): (usize, usize),
    size: usize,
    max_colors: usize,
    min_contrast: u16,
) -> bool {
    let mut colors: Vec<u16> = Vec::with_capacity(max_colors);
    for y in y..y + size {
        for sample in samples.row(y, x..x + size) {
            if !colors.contains(sample) {
                if colors.len() == max_colors {
                    return false;
                }
                colors.push(*sample);
            }
        }
    }
    let (min, max) = (colors.iter().min(), colors.iter().max());
    max.zip(min).is_some_and(|(max, min)| max - min >= min_contrast)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    /// Blocks with up to eight colors stay as they are.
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
                let found = Colors::new(samples.iter().copied()).unwrap();
                let (palette, errors) = found.apply(found.palettes().pop().unwrap(), 16);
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
        let found = Colors::new(samples.iter().copied()).unwrap();
        let mut last = f32::INFINITY;
        for (i, colors) in found.palettes().into_iter().enumerate() {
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
        let noise = (0..1024).map(|_| [random.below(256) as u16, 0]);
        assert!(Colors::new(noise).is_none());
        assert!(Colors::new((0..64).map(|_| [5, 5])).is_none());
    }

    #[test]
    fn samples_outside_of_the_frame() {
        let indices = vec![0, 1, 2, 3, 4, 5, 6, 7, 1, 1, 1, 1];
        let mut palette = Palette { colors: vec![[0; 2]; 8], indices, width: 4 };
        palette.repeat_edges((2, 2));
        assert_eq!(palette.indices, [0, 1, 1, 1, 4, 5, 5, 5, 4, 5, 5, 5]);
    }
}
