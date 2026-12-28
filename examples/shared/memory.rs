//! Keeps large blocks of memory for later instead of giving them back to the system.
//!
//! An encoder needs the same large arrays again for every frame. Windows takes back the memory of a
//! large block as soon as nobody uses it, so all of its pages have to be cleared and mapped anew
//! the next time, and only one thread can do this at once. Here, such a block waits until someone
//! needs another one of about the same size.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::ptr::null_mut;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Asks the system only for small blocks, and for large ones if none is free.
pub struct Keeper;

/// Smaller blocks are up to the system, which is good at them.
const SMALLEST: usize = 1 << 14;

/// All large blocks start at the beginning of a cache line.
const ALIGNMENT: usize = 64;

/// There are so many sizes from one power of 2 to the next.
const STEPS: usize = 4;

/// The number of sizes, up to more than any memory has.
const COUNT: usize = 48 * STEPS;

/// The first free block of each size.
static FREE: [Mutex<Block>; COUNT] = [const { Mutex::new(Block(null_mut())) }; COUNT];

/// The start of a free block, which holds that of the next one. It is null behind the last one.
#[derive(Clone, Copy)]
struct Block(*mut Block);

// SAFETY: nobody else uses a free block, so it does not matter which thread takes it.
unsafe impl Send for Block {}

/// The number of the smallest size that has room for so many bytes, and the size.
fn find_size(bytes: usize) -> (usize, usize) {
    let power = (bytes - 1).ilog2();
    let step = (1 << power) / STEPS;
    let steps = (bytes - (1 << power)).div_ceil(step);
    (power as usize * STEPS + steps, (1 << power) + steps * step)
}

fn is_large(layout: Layout) -> bool {
    layout.size() >= SMALLEST && layout.align() <= ALIGNMENT
}

fn free_blocks(number: usize) -> MutexGuard<'static, Block> {
    FREE[number].lock().unwrap_or_else(PoisonError::into_inner)
}

/// Takes a free block, if there is one.
fn take(number: usize) -> Option<*mut u8> {
    let mut first = free_blocks(number);
    let block = first.0;
    if block.is_null() {
        return None;
    }
    // SAFETY: `dealloc` has written the start of the next block there.
    *first = unsafe { block.read() };
    Some(block.cast())
}

// SAFETY: large blocks come from the system, with at least the size and the alignment of the layout.
// Both depend only on the layout, so a block goes back to where it came from. A free block is in a
// single list, and leaves it when it gets a new owner.
unsafe impl GlobalAlloc for Keeper {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !is_large(layout) {
            return System.alloc(layout);
        }
        let (number, size) = find_size(layout.size());
        take(number)
            .unwrap_or_else(|| System.alloc(Layout::from_size_align_unchecked(size, ALIGNMENT)))
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !is_large(layout) {
            return System.alloc_zeroed(layout);
        }
        let (number, size) = find_size(layout.size());
        if let Some(block) = take(number) {
            block.write_bytes(0, layout.size());
            return block;
        }
        System.alloc_zeroed(Layout::from_size_align_unchecked(size, ALIGNMENT))
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if !is_large(layout) {
            return System.dealloc(block, layout);
        }
        let mut first = free_blocks(find_size(layout.size()).0);
        let block: *mut Block = block.cast();
        block.write(*first);
        *first = Block(block);
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = Layout::from_size_align_unchecked(new_size, layout.align());
        match [layout, new].map(is_large) {
            [false, false] => return System.realloc(block, layout, new_size),
            [true, true] if find_size(layout.size()) == find_size(new_size) => return block,
            _ => {}
        }
        let moved = self.alloc(new);
        if !moved.is_null() {
            moved.copy_from_nonoverlapping(block, layout.size().min(new_size));
            self.dealloc(block, layout);
        }
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_have_enough_room() {
        let mut last = 0;
        for bytes in (SMALLEST..5 * SMALLEST).chain((1 << 30) - 9..(1 << 30) + 9) {
            let (number, size) = find_size(bytes);
            assert!(size >= bytes && size <= bytes + bytes / STEPS && size % ALIGNMENT == 0);
            assert!(number >= last && number < COUNT);
            assert_eq!(find_size(size), (number, size));
            last = number;
        }
    }

    /// The programs with this module use it for all of their memory.
    #[test]
    fn large_blocks_are_used_again() {
        let mut first = vec![7u8; 3_000_000];
        let place = first.as_ptr();
        assert_eq!(place as usize % ALIGNMENT, 0);
        first.truncate(2_900_000);
        first.shrink_to_fit();
        assert_eq!(first.as_ptr(), place);
        drop(first);
        let second = vec![0u8; 2_950_000];
        assert_eq!(second.as_ptr(), place);
        assert!(second.iter().all(|&value| value == 0));
    }

    #[test]
    fn blocks_keep_their_values_when_they_grow() {
        let mut values: Vec<u32> = Vec::new();
        for i in 0..200_000 {
            values.push(i);
        }
        assert!(values.iter().enumerate().all(|(i, &value)| value == i as u32));
        values.truncate(1000);
        values.shrink_to_fit();
        assert!(values.iter().enumerate().all(|(i, &value)| value == i as u32));
    }
}
