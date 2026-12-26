//! Remembering the best types and levels of transforms.
//!
//! The same differences between samples and their prediction come again and again: when a block is
//! encoded in the best of the ways that have been measured, or when some samples are predicted in
//! the same way as a part of several blocks. Most often this happens soon.

use super::keys::mix_differences;
use super::transform::{Coded, Ranking};

/// The results for the last transforms of a row of superblocks.
pub(super) struct Results {
    /// One after the other. When this is full, it starts again.
    entries: Vec<Entry>,
    /// Where the next one goes.
    next: usize,
    /// For each place, which depends on the key, the last entry that belongs there.
    places: Box<[u16; PLACES]>,
    /// The levels of one transform after the other. When this is full, it starts again.
    levels: Vec<i32>,
    /// Where the next ones go. This is never set back, so it shows which ones are still there.
    next_level: usize,
}

/// The number of transforms that are remembered. Going further back does not find many more.
const ENTRIES: usize = 512;
const PLACES: usize = 2048;
/// The number of levels that there is room for.
const LEVELS: usize = 1 << 15;

/// What is known about a transform.
#[derive(Clone, Copy, Default)]
pub(super) struct Entry {
    key: Key,
    /// Where the levels start.
    start: usize,
    /// The types with the lowest estimates.
    pub ranking: Ranking,
    /// The number of types that have been tried.
    pub tried: usize,
    /// The best one of these.
    pub best: Coded,
    /// The lowest cost of the types that are tried when ways to predict a block are compared.
    pub measured: f32,
    /// What the errors cost without any levels and with them, if this is known.
    pub errors: Option<[f32; 2]>,
}

/// A number for the differences, and one for everything else that the best levels depend on.
#[derive(Clone, Copy, Default, PartialEq)]
struct Key(u64, u64);

impl Key {
    fn place(self) -> usize {
        (self.0 ^ self.1.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % PLACES
    }
}

impl Default for Results {
    fn default() -> Self {
        Results {
            entries: vec![Entry::default(); ENTRIES],
            next: 0,
            places: Box::new([0; PLACES]),
            levels: vec![0; LEVELS],
            next_level: 0,
        }
    }
}

impl Results {
    /// Finds what is known about a transform with certain differences. If there is nothing, this
    /// makes room for it. Returns the number of the entry, which stays the same until there are
    /// many new ones.
    ///
    /// `task` is the number of the task. This contains the place, so that nothing has to be
    /// forgotten when the probabilities change after a superblock.
    pub fn find(&mut self, task: u64, differences: &[i16]) -> usize {
        let key = Key(mix_differences(differences), task);
        let place = &mut self.places[key.place()];
        let number = usize::from(*place);
        let entry = &self.entries[number];
        // Later levels may have replaced those of the entry.
        if entry.key == key && entry.start + LEVELS >= self.next_level {
            return number;
        }
        let number = self.next;
        self.next = (number + 1) % ENTRIES;
        *place = number as u16;
        self.entries[number] = Entry { key, start: self.next_level, ..Entry::default() };
        number
    }

    pub fn entry(&mut self, number: usize) -> &mut Entry {
        &mut self.entries[number]
    }

    /// The levels of the best type.
    pub fn levels(&self, number: usize) -> &[i32] {
        let Entry { start, best, .. } = &self.entries[number];
        &self.levels[start % LEVELS..][..best.count]
    }

    /// Makes room for the levels of the best type after this has changed.
    pub fn new_levels(&mut self, number: usize) -> &mut [i32] {
        let Entry { start, best, .. } = &mut self.entries[number];
        *start = self.next_level;
        if *start % LEVELS + best.count > LEVELS {
            *start = start.next_multiple_of(LEVELS);
        }
        self.next_level = *start + best.count;
        &mut self.levels[*start % LEVELS..][..best.count]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adds a new result.
    fn add(results: &mut Results, task: u64, differences: &[i16], levels: &[i32]) -> usize {
        let number = results.find(task, differences);
        let entry = results.entry(number);
        assert_eq!((entry.tried, entry.errors), (0, None));
        entry.tried = 1;
        entry.best.count = levels.len();
        results.new_levels(number).copy_from_slice(levels);
        number
    }

    #[test]
    fn results_are_found_again() {
        let mut results = Results::default();
        let differences = [[1; 16], [2; 16]];
        let first = add(&mut results, 1, &differences[0], &[3, 0, -5]);
        let second = add(&mut results, 1, &differences[1], &[7]);
        let third = add(&mut results, 2, &differences[0], &[]);
        for _ in 0..2 {
            assert_eq!(results.find(1, &differences[0]), first);
            assert_eq!(results.find(1, &differences[1]), second);
            assert_eq!(results.find(2, &differences[0]), third);
            assert_eq!(results.levels(first), [3, 0, -5]);
            assert_eq!(results.levels(second), [7]);
            assert_eq!(results.levels(third), []);
        }
    }

    /// Many transforms with few levels, or some with many of them
    #[test]
    fn old_results_make_room() {
        for (length, most) in [(0, ENTRIES), (3, ENTRIES), (1000, LEVELS / 1000), (1024, 32)] {
            let mut results = Results::default();
            let levels = |task: u64| vec![task as i32; length];
            for task in 1..=2000 {
                add(&mut results, task, &[5; 64], &levels(task));
            }
            let mut found = 0;
            for task in (1..=2000).rev() {
                let number = results.find(task, &[5; 64]);
                if results.entry(number).tried > 0 {
                    assert_eq!(results.levels(number), levels(task));
                    found += 1;
                }
            }
            // Some of them share a place with others.
            assert!((most * 3 / 4..=most).contains(&found), "{found} with {length} levels each");
        }
    }
}
