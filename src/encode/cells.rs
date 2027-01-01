//! Finds small parts of an image that are exactly the same as others above, in all planes.

use super::copies::end_of_known;
use super::motion::Offset;
use super::repeats::{MAX_OFFSET, SUPERBLOCK};
use crate::grid::Grid;
use crate::header::FrameSize;
use crate::threads::Threads;

/// The width and height of the parts.
const SIZE: usize = 4;

/// The base 2 logarithm of how many lists of places there are.
const LISTS_LOG2: u32 = 18;

/// So many places from a list are compared.
const MAX_PLACES: usize = 1000;

/// So many samples around a part are compared on each side.
const MARGIN: usize = 4;

/// The best and the second best place to copy a part from.
type Found = [Option<Offset>; 2];

/// Where each 4x4 samples can be copied from, if they are the same somewhere.
#[derive(Default)]
pub(super) struct Cells(Grid<Found>);

impl Cells {
    /// Looks at all parts of an image whose planes have the same size.
    pub fn new(planes: &[Grid<u16>], size: &FrameSize, threads: &Threads) -> Self {
        let (width, height) = (size.width, size.height);
        if width < SIZE || height < SIZE {
            return Cells::default();
        }
        let hashes = find_hashes(planes, (width, height), threads);
        let lists = Lists::new(&hashes);
        let search = CellSearch { planes, size: (width, height), hashes, lists };
        let rows = (0..height / SIZE).collect();
        let columns = width / SIZE;
        let find = |row: usize| (0..columns).map(|column| search.find(row, column)).collect();
        let found: Vec<Vec<Found>> = threads.in_parallel(rows, find);
        Cells(Grid::from_data(0..height / SIZE, 0..columns, found.concat()))
    }

    /// Places that a block could be copied from. Its position and size are in luma samples.
    pub fn offsets(
        &self,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) -> impl Iterator<Item = Offset> + '_ {
        let range = |start: usize, length: usize, end: usize| {
            start / SIZE..((start + length) / SIZE).min(end)
        };
        let rows = range(row, height, self.0.rows().end);
        let columns = range(column, width, self.0.columns().end);
        let found = rows.flat_map(move |row| columns.clone().map(move |c| self.0[(row, c)]));
        found.flatten().flatten()
    }
}

/// A number for the 4x4 samples that start at each place, in all planes together.
fn find_hashes(
    planes: &[Grid<u16>],
    (width, height): (usize, usize),
    threads: &Threads,
) -> Grid<u32> {
    const LINE_FACTOR: u32 = 0x9e37_79b1;
    const SAMPLE_FACTOR: u32 = 0x85eb_ca77;
    let columns = width - (SIZE - 1);
    let mut hashes = Grid::new(0..height - (SIZE - 1), 0..columns, 0);
    threads.fill_rows(hashes.data_mut(), columns, SUPERBLOCK, |y, output| {
        let mut sums = vec![0u32; width];
        for line in planes.iter().flat_map(|plane| (y..y + SIZE).map(|y| plane.row(y, 0..width))) {
            for (sum, &sample) in sums.iter_mut().zip(line) {
                *sum = sum.wrapping_mul(LINE_FACTOR).wrapping_add(u32::from(sample) + 1);
            }
        }
        for (hash, sums) in output.iter_mut().zip(sums.windows(SIZE)) {
            let mix = |hash: u32, &sum: &u32| (hash ^ sum ^ sum >> 15).wrapping_mul(SAMPLE_FACTOR);
            let sum = sums.iter().fold(0, mix);
            *hash = sum ^ sum >> 13;
        }
    });
    hashes
}

/// Whether the samples at a place are easy to predict from those next to them, because moving by one
/// sample changes nothing.
fn is_line(hashes: &Grid<u32>, (y, x): (usize, usize)) -> bool {
    let hash = hashes[(y, x)];
    x > 0 && hashes[(y, x - 1)] == hash || y > 0 && hashes[(y - 1, x)] == hash
}

fn list_of(hash: u32) -> usize {
    (hash % (1 << LISTS_LOG2)) as usize
}

/// Lists of places whose samples could be the same.
struct Lists {
    /// For each part of the image, the last place in its list that ends in the same row of
    /// superblocks or above. These are the numbers of places plus one, and zero is for none.
    last: Grid<u32>,
    /// For each place, the one before it in its list.
    before: Vec<u32>,
}

impl Lists {
    fn new(hashes: &Grid<u32>) -> Self {
        let (rows, columns) = (hashes.rows().end, hashes.columns().end);
        let (height, width) = (rows + SIZE - 1, columns + SIZE - 1);
        let mut lists = vec![0; 1 << LISTS_LOG2];
        let mut last = Grid::new(0..height / SIZE, 0..width / SIZE, 0);
        let mut before = vec![0; rows * columns];
        for start in (0..height).step_by(SUPERBLOCK) {
            let end = (start + SUPERBLOCK).min(height);
            for y in start.saturating_sub(SIZE - 1)..end.saturating_sub(SIZE - 1) {
                for x in (0..columns).filter(|&x| !is_line(hashes, (y, x))) {
                    let number = y * columns + x;
                    let list = &mut lists[list_of(hashes[(y, x)])];
                    before[number] = std::mem::replace(list, number as u32 + 1);
                }
            }
            for row in start / SIZE..end / SIZE {
                for (column, last) in last.row_mut(row, 0..width / SIZE).iter_mut().enumerate() {
                    let place = (row * SIZE, column * SIZE);
                    if !is_line(hashes, place) {
                        *last = lists[list_of(hashes[place])];
                    }
                }
            }
        }
        Lists { last, before }
    }

    /// The numbers of the places that could be the same as a part, beginning with the last one.
    fn places(&self, part: (usize, usize)) -> impl Iterator<Item = usize> + '_ {
        let index = |number: u32| number.checked_sub(1).map(|index| index as usize);
        std::iter::successors(index(self.last[part]), move |&i| index(self.before[i]))
    }
}

struct CellSearch<'a> {
    planes: &'a [Grid<u16>],
    size: (usize, usize),
    hashes: Grid<u32>,
    lists: Lists,
}

impl CellSearch<'_> {
    /// Finds the places whose surroundings are the most similar. If there are several, it takes those
    /// that are the closest.
    fn find(&self, row: usize, column: usize) -> Found {
        let (y, x) = (row * SIZE, column * SIZE);
        let hash = self.hashes[(y, x)];
        let columns = self.hashes.columns().end;
        let per_row = self.size.0.div_ceil(SUPERBLOCK);
        let mut best = [((usize::MAX, 0), None); 2];
        for number in self.lists.places((row, column)).take(MAX_PLACES) {
            let other = (number / columns, number % columns);
            let place = (y / SUPERBLOCK, x / SUPERBLOCK);
            let end =
                end_of_known(place, (other.0 + SIZE - 1) / SUPERBLOCK, per_row, 1) * SUPERBLOCK;
            let distances = [y.abs_diff(other.0), x.abs_diff(other.1)];
            if self.hashes[other] != hash
                || other.1 + SIZE > end
                || distances.iter().any(|&distance| distance >= MAX_OFFSET)
            {
                continue;
            }
            // Different samples can have the same number.
            let Some(different) = self.compare((y, x), other) else { continue };
            let rank = (different, distances[0] + distances[1]);
            let offset = (other.0 as i32 - y as i32, other.1 as i32 - x as i32);
            if rank < best[0].0 {
                best = [(rank, Some(offset)), best[0]];
            } else if rank < best[1].0 {
                best[1] = (rank, Some(offset));
            }
            if different == 0 {
                break;
            }
        }
        best.map(|(_, offset)| offset)
    }

    /// Counts how many samples are different around two places. Gives nothing if the parts themselves
    /// are not the same.
    fn compare(&self, a: (usize, usize), b: (usize, usize)) -> Option<usize> {
        let (width, height) = self.size;
        let is_equal = |plane: &Grid<u16>| {
            (0..SIZE)
                .all(|y| plane.row(a.0 + y, a.1..a.1 + SIZE) == plane.row(b.0 + y, b.1..b.1 + SIZE))
        };
        if !self.planes.iter().all(is_equal) {
            return None;
        }
        // The rows and columns around both places that are inside the image
        let range = |a: usize, b: usize, end: usize| {
            MARGIN - MARGIN.min(a).min(b)..(2 * MARGIN + SIZE).min(end + MARGIN - a.max(b))
        };
        let (rows, columns) = (range(a.0, b.0, height), range(a.1, b.1, width));
        let line = |plane: usize, place: (usize, usize), y: usize| {
            let columns = place.1 + columns.start - MARGIN..place.1 + columns.end - MARGIN;
            self.planes[plane].row(place.0 + y - MARGIN, columns)
        };
        let mut same = 0;
        for y in rows {
            let mut differences = [0; 2 * MARGIN + SIZE];
            for plane in 0..self.planes.len() {
                let lines = line(plane, a, y).iter().zip(line(plane, b, y));
                differences.iter_mut().zip(lines).for_each(|(sum, (a, b))| *sum |= a ^ b);
            }
            let length = columns.len();
            same += differences[..length].iter().filter(|&&difference| difference == 0).count();
        }
        Some((2 * MARGIN + SIZE).pow(2) - same)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    #[test]
    fn finds_small_parts() {
        let size = FrameSize::new(200, 130);
        let mut random = Random::new(7);
        let mut plane = || {
            let samples = (0..200 * 130).map(|_| random.below(256) as u16).collect();
            Grid::from_data(0..130, 0..200, samples)
        };
        let mut planes = [plane(), plane()];
        for plane in &mut planes {
            for y in 0..4 {
                let line = plane.row(33 + y, 21..25).to_vec();
                plane.row_mut(100 + y, 176..180).copy_from_slice(&line);
                // Only the first plane is the same here.
                let line = plane.row(10 + y, 50..54).to_vec();
                plane.row_mut(120 + y, 80..84).copy_from_slice(&line);
            }
        }
        planes[1][(121, 82)] ^= 1;
        let cells = Cells::new(&planes, &size, &Threads::new(2));
        let find = |place, size| cells.offsets(place, size).collect::<Vec<_>>();
        assert_eq!(find((100, 176), (4, 4)), [(33 - 100, 21 - 176)]);
        assert_eq!(find((96, 176), (8, 8)), [(33 - 100, 21 - 176)]);
        assert_eq!(find((120, 80), (4, 4)), []);
        assert_eq!(find((0, 0), (200, 64)), []);
    }

    #[test]
    fn small_images_have_no_parts() {
        for (width, height) in [(1, 1), (3, 20), (4, 4), (65, 5)] {
            let planes = [Grid::new(0..height, 0..width, 9)];
            let cells = Cells::new(&planes, &FrameSize::new(width, height), &Threads::new(1));
            assert_eq!(cells.offsets((0, 0), (width, height)).count(), 0);
        }
    }
}
