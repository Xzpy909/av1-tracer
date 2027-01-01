//! Finds out exactly where the parts of a frame are in another one, so that both can be mixed.
//!
//! With noise, some places nearby always look a bit more similar by chance, most of all to small
//! blocks. A mix with these would blur the frame. So the blocks are large at first, and they are
//! only split where their parts clearly move in other ways.

use super::frame::Original;
use super::motion::{find_place, guess_motion, refine, Guesses, MovedBlock, Offset};
use super::quality::squared_error;
use crate::block::Mv;
use crate::grid::Grid;
use crate::predict::inter::{predict, Area, Buffers, Motion, Scale, Source, ToSamples, SHARP};
use crate::tables::interpolation::SUBPEL_FILTERS;

/// The smallest blocks have so many luma samples on each side.
pub(super) const SIZE: usize = 16;

/// The largest blocks have so many of the smallest ones on each side.
const LARGEST: usize = 4;

/// If the mean squared difference between samples with 8 bits is not above this, a block is not
/// split. There would not be much to gain, but something to lose.
const ENOUGH: f32 = 2.0;

/// The parts of a block get their own motion if this makes the error so many times as large.
const SPLIT: f32 = 0.8;

/// A search for the parts of a frame in another one.
struct Search<'a> {
    original: &'a Original,
    other: &'a Original,
    /// Roughly how the parts have moved.
    guesses: Guesses,
    /// See `Cleaning`.
    rings: &'static [i16],
    buffers: Buffers<u16>,
    predicted: Vec<u16>,
    found: Grid<Mv>,
}

/// Finds the motion of all blocks of a frame to another one.
pub(super) fn follow(original: &Original, other: &Original, rings: &'static [i16]) -> Grid<Mv> {
    let samples = &original.planes()[0];
    let [rows, columns] = [samples.rows(), samples.columns()].map(|range| range.end / SIZE);
    let mut search = Search {
        original,
        other,
        guesses: guess_motion(&original.luma, &other.luma),
        rings,
        buffers: Buffers::for_size(LARGEST * SIZE),
        predicted: vec![0; (LARGEST * SIZE).pow(2)],
        found: Grid::new(0..rows, 0..columns, Mv::ZERO),
    };
    for row in (0..rows).step_by(LARGEST) {
        for column in (0..columns).step_by(LARGEST) {
            search.find((row, column), LARGEST, None);
        }
    }
    search.found
}

impl Search<'_> {
    /// Finds the motion of a block, which has `count` of the smallest ones on each side. It can be
    /// part of a larger one with a known motion. Gives the squared error.
    fn find(&mut self, place: (usize, usize), count: usize, whole: Option<Mv>) -> f32 {
        let start = self.find_start(place, count, whole);
        let (rings, mut error) = (self.rings, f32::INFINITY);
        let best = refine([start, whole.unwrap_or(start)], rings, 1, |mv| {
            let new = self.error(place, count, mv);
            error = error.min(new);
            new
        });
        let (row, column) = place;
        let unit = (1u32 << (2 * (self.original.picture.bit_depth - 8))) as f32;
        if count > 1 && error > ENOUGH * unit * ((count * SIZE).pow(2)) as f32 {
            let half = count / 2;
            let parts: f32 = [(0, 0), (0, half), (half, 0), (half, half)]
                .map(|(y, x)| self.find((row + y, column + x), half, Some(best)))
                .iter()
                .sum();
            if parts < SPLIT * error {
                return parts;
            }
        }
        self.found.fill(row..row + count, column..column + count, best);
        error
    }

    /// Finds the best place of a block by whole samples.
    fn find_start(&self, (row, column): (usize, usize), count: usize, whole: Option<Mv>) -> Mv {
        let block = MovedBlock {
            place: ((row * SIZE) as isize, (column * SIZE) as isize),
            size: (count * SIZE, count * SIZE),
            current: &self.original.luma.planes[0],
            reference: &self.other.luma.planes[0],
            predicted: Mv::ZERO,
            prices: (1.0, 8.0),
        };
        let nearest = |mv: Mv| [mv.row, mv.col].map(|distance| i32::from((distance + 4) >> 3));
        let mut starts: Vec<Offset> = whole.map(|mv| nearest(mv).into()).into_iter().collect();
        let [last_row, last_column] =
            [self.guesses.rows(), self.guesses.columns()].map(|range| range.end - 1);
        // The guess for a single small block is often wrong, so it also gets those next to it.
        let more = usize::from(count == 1);
        for row in row.saturating_sub(more)..row + count + more {
            for column in column.saturating_sub(more)..column + count + more {
                starts.push(self.guesses[(row.min(last_row), column.min(last_column))]);
            }
        }
        let (y, x) = find_place(&block, &starts).offset;
        Mv::new(8 * y, 8 * x)
    }

    /// The squared error of a block that moves like this.
    fn error(&mut self, (row, column): (usize, usize), count: usize, mv: Mv) -> f32 {
        let size = count * SIZE;
        let (row, column, width, height) = (row * SIZE, column * SIZE, size, size);
        let area = Area { plane: 0, row, column, width, height, shift_x: 0, shift_y: 0 };
        let (area, rows) = (&area, height);
        let motion = Motion { area, rows, mv, scale: Scale::NONE, filters: [SHARP; 2] };
        let picture = &self.other.picture;
        let (mut source, rounding) = (Source::new(picture, 0), ToSamples::new(picture.bit_depth));
        let predicted = &mut self.predicted[..size * size];
        predict(
            &mut source,
            &motion,
            picture.bit_depth,
            &mut self.buffers,
            rounding,
            predicted,
            size,
        );
        let samples = &self.original.planes()[0];
        let rows = samples.tail(row * SIZE, column * SIZE).chunks(samples.stride());
        let rows = rows.zip(predicted.chunks_exact(size));
        let error: f32 = rows.map(|(a, b)| squared_error(&a[..size], b) as f32).sum();
        // The filters between samples also remove some noise, so the error is smaller there even if
        // nothing fits better.
        error * 2.0 / (1.0 + noise_left(mv))
    }
}

/// How much of the variance of noise is left after filters have moved samples like this.
pub(super) fn noise_left(mv: Mv) -> f32 {
    let [y, x] = [mv.row, mv.col].map(|distance| {
        let filter = SUBPEL_FILTERS[SHARP as usize][2 * usize::from(distance as u16 & 7)];
        filter.iter().map(|&tap| (f32::from(tap) / 128.0).powi(2)).sum::<f32>()
    });
    y * x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    const SIDE: usize = 192;

    /// Adds noise to a picture, which is different each time.
    fn with_noise(picture: &Grid<u16>, random: &mut Random) -> Original {
        let mut picture = picture.clone();
        for sample in picture.data_mut() {
            *sample = 20 + *sample / 2 + random.below(9) as u16;
        }
        part(&picture, 0, 0, SIDE)
    }

    /// Nothing moves, but each frame has its own noise.
    #[test]
    fn noise_does_not_move_things() {
        let mut random = Random::new(1);
        let picture = rectangles(SIDE, &mut random);
        let [frame, other] = [0; 2].map(|_| with_noise(&picture, &mut random));
        let found = follow(&frame, &other, &[4, 1]);
        assert_eq!(found.data().len(), (SIDE / SIZE).pow(2));
        let moving = found.data().iter().filter(|&&mv| mv != Mv::ZERO).count();
        assert!(moving < found.data().len() / 20, "{moving} blocks move");
    }

    /// A part of the picture moves, and everything else stays in its place.
    #[test]
    fn parts_can_move_on_their_own() {
        let mut random = Random::new(2);
        let [picture, thing] = [0; 2].map(|_| rectangles(SIDE, &mut random));
        // This covers only parts of the largest blocks.
        let (rows, columns) = (48..112, 80..144);
        let [frame, other] = [(0, 0), (5, 11)].map(|(y, x)| {
            let mut picture = picture.clone();
            for row in rows.clone() {
                let columns = columns.start + x..columns.end + x;
                let samples = thing.row(row, 0..columns.len());
                picture.row_mut(row + y, columns).copy_from_slice(samples);
            }
            with_noise(&picture, &mut random)
        });
        let found = follow(&frame, &other, &[4, 1]);
        let is_part = |row: usize, column: usize| {
            rows.contains(&(row * SIZE)) && columns.contains(&(column * SIZE))
        };
        // Noise can move the best place by a fraction of a sample.
        let count = |(y, x): (i16, i16), part: bool| {
            let blocks = found.rows().flat_map(|row| found.columns().map(move |i| (row, i)));
            let blocks = blocks.filter(|&(row, column)| is_part(row, column) == part);
            let is_close = |mv: Mv| (mv.row - 8 * y).abs().max((mv.col - 8 * x).abs()) < 4;
            blocks.filter(|&place| is_close(found[place])).count()
        };
        let moved = count((5, 11), true);
        assert!(moved > 13, "only {moved} of 16 blocks move");
        // In the other frame, some of the blocks around it are hidden.
        let still = count((0, 0), false);
        assert!(still > 105, "only {still} of 128 blocks stay in their place");
    }
}
