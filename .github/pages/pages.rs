//! pages ROUNDS THREADS FILE...: times decoding AVIF files. Shows the lowest and the median time in ms.
//! With REUSE=1, large pieces of memory are kept for the next image. COUNT=1 shows how much is asked for.
#![allow(unsafe_code, clippy::all)]
use av1_tracer::avif::{self, Options};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::Mutex;
use std::time::Instant;

struct Keeper;
static REUSE: AtomicBool = AtomicBool::new(false);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static PIECES: AtomicUsize = AtomicUsize::new(0);
static KEPT: Mutex<[(usize, usize); 256]> = Mutex::new([(0, 0); 256]);
const LARGE: usize = 1 << 16;

unsafe impl GlobalAlloc for Keeper {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= LARGE {
            BYTES.fetch_add(layout.size(), Relaxed);
            PIECES.fetch_add(1, Relaxed);
            if REUSE.load(Relaxed) {
                let mut kept = KEPT.lock().unwrap();
                if let Some(slot) = kept.iter_mut().find(|slot| slot.1 == layout.size()) {
                    let pointer = slot.0;
                    *slot = (0, 0);
                    return pointer as *mut u8;
                }
            }
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= LARGE && REUSE.load(Relaxed) {
            let pointer = unsafe { self.alloc(layout) };
            unsafe { pointer.write_bytes(0, layout.size()) };
            return pointer;
        }
        if layout.size() >= LARGE {
            BYTES.fetch_add(layout.size(), Relaxed);
            PIECES.fetch_add(1, Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        if layout.size() >= LARGE && REUSE.load(Relaxed) {
            let mut kept = KEPT.lock().unwrap();
            if let Some(slot) = kept.iter_mut().find(|slot| slot.1 == 0) {
                *slot = (pointer as usize, layout.size());
                return;
            }
        }
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Keeper = Keeper;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (rounds, threads): (usize, usize) = (args[0].parse().unwrap(), args[1].parse().unwrap());
    for reuse in [false, true, false, true] {
        REUSE.store(reuse, Relaxed);
        for file in &args[2..] {
            let data = std::fs::read(file).unwrap();
            let mut options = Options::default();
            options.threads = threads;
            BYTES.store(0, Relaxed);
            PIECES.store(0, Relaxed);
            let mut whole = vec![];
            let mut times: Vec<f64> = (0..rounds)
                .map(|_| {
                    let start = Instant::now();
                    let image = std::hint::black_box(avif::decode_with(&data, &options).unwrap());
                    let time = start.elapsed().as_secs_f64() * 1000.0;
                    drop(image);
                    whole.push(start.elapsed().as_secs_f64() * 1000.0);
                    time
                })
                .collect();
            times.sort_by(f64::total_cmp);
            whole.sort_by(f64::total_cmp);
            println!(
                "{file} {threads} threads, {}: {:7.2} {:7.2}, with freeing {:7.2}; {:.1} MB in {} pieces",
                if reuse { "memory reused" } else { "new memory   " },
                times[0],
                times[rounds / 2],
                whole[rounds / 2],
                BYTES.load(Relaxed) as f64 / rounds as f64 / 1e6,
                PIECES.load(Relaxed) / rounds
            );
        }
    }
}
