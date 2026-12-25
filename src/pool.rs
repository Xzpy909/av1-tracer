//! Threads that share the work on the samples.

use crate::block::{BlockInfo, TxSize};
use crate::draw::Scratch;
use crate::grid::Grid;
use crate::tile::Plan;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// A part of the work. It may wait for the results of tasks that were added before it, but never
/// for later ones. As tasks are started in the same order, at least one of them can always go on.
pub(crate) type Task = Box<dyn FnOnce(&mut Scratch) + Send>;

/// Runs tasks on several threads. When it is dropped, the threads finish what is left, and end.
pub(crate) struct Pool {
    queue: Arc<Queue>,
}

/// The tasks that no thread has started yet.
pub(crate) struct Queue {
    state: Mutex<State>,
    /// There is a new task, or there will be no more.
    changed: Condvar,
    /// Memory for threads that help out.
    spare: Mutex<Vec<Scratch>>,
    /// Memory of pictures that nobody uses any longer.
    buffers: Mutex<VecDeque<Vec<u16>>>,
    /// The same for what is known about the blocks of frames.
    frames: Mutex<Vec<BlockGrids>>,
    plans: Mutex<Vec<Plan>>,
    /// The number of threads, together with the one that adds the tasks.
    threads: usize,
}

struct State {
    tasks: VecDeque<Task>,
    workers: usize,
    /// How many of them have nothing to do.
    idle: usize,
    is_closed: bool,
}

/// The blocks and transforms at each place of a frame.
pub(crate) type BlockGrids = (Grid<BlockInfo>, Grid<TxSize>);

/// The memory of so many frames is kept.
const MAX_FRAMES: usize = 4;

/// Locks a mutex. The data is still fine after a panic somewhere else.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn wait<'a, T>(condition: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    condition.wait(guard).unwrap_or_else(PoisonError::into_inner)
}

/// Something that one thread makes while others wait for parts of it.
#[derive(Default)]
pub(crate) struct Shared<T> {
    state: Mutex<SharedState<T>>,
    changed: Condvar,
}

#[derive(Default)]
struct SharedState<T> {
    value: T,
    has_failed: bool,
}

impl<T> Shared<T> {
    /// Changes the value, and lets the others know.
    pub fn change(&self, change: impl FnOnce(&mut T)) {
        change(&mut lock(&self.state).value);
        self.changed.notify_all();
    }

    /// Waits until something can be found in the value.
    pub fn wait_for<R>(&self, mut find: impl FnMut(&mut T) -> Option<R>) -> R {
        let mut state = lock(&self.state);
        loop {
            if let Some(found) = find(&mut state.value) {
                return found;
            }
            assert!(!state.has_failed, "another thread has panicked");
            state = wait(&self.changed, state);
        }
    }

    /// Lets the others know that the value will never be complete.
    pub fn fail(&self) {
        lock(&self.state).has_failed = true;
        self.changed.notify_all();
    }
}

impl Pool {
    pub fn new(threads: usize) -> Self {
        let state = State { tasks: VecDeque::new(), workers: 0, idle: 0, is_closed: false };
        Pool {
            queue: Arc::new(Queue {
                state: Mutex::new(state),
                changed: Condvar::new(),
                spare: Mutex::default(),
                buffers: Mutex::default(),
                frames: Mutex::default(),
                plans: Mutex::default(),
                threads: threads.max(1),
            }),
        }
    }

    pub fn queue(&self) -> &Arc<Queue> {
        &self.queue
    }

    /// Runs a task, now or later.
    pub fn add(&self, task: Task) {
        let queue = &self.queue;
        let mut state = lock(&queue.state);
        if state.idle <= state.tasks.len() && state.workers + 1 < queue.threads {
            let copy = queue.clone();
            let thread = std::thread::Builder::new().name("av1-tracer".into());
            // Without another thread, the ones that are there do all the work.
            if thread.spawn(move || copy.work()).is_ok() {
                state.workers += 1;
            }
        }
        if state.workers == 0 {
            drop(state);
            queue.run(task);
            return;
        }
        state.tasks.push_back(task);
        drop(state);
        queue.changed.notify_one();
    }

    /// Helps with the tasks if there are too many. This limits how much memory they take.
    pub fn catch_up(&self) {
        while lock(&self.queue.state).tasks.len() > 2 * self.queue.threads && self.queue.help() {}
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        lock(&self.queue.state).is_closed = true;
        self.queue.changed.notify_all();
    }
}

impl Queue {
    /// Runs a task that no other thread has started, if there is one. Tasks must not call this,
    /// because the new task could wait for the one that is running.
    pub fn help(&self) -> bool {
        let task = lock(&self.state).tasks.pop_front();
        task.map(|task| self.run(task)).is_some()
    }

    /// Gives memory for samples, which can still have old ones. New memory from the system is
    /// slower, because it has to be cleared.
    pub fn buffer(&self, length: usize) -> Vec<u16> {
        let mut buffers = lock(&self.buffers);
        let found = buffers.iter().position(|buffer| buffer.len() == length);
        let buffer = found.and_then(|index| buffers.swap_remove_back(index));
        drop(buffers);
        buffer.unwrap_or_else(|| vec![0; length])
    }

    /// Keeps memory for later, but not more than `limit` buffers.
    pub fn keep(&self, unused: impl Iterator<Item = Vec<u16>>, limit: usize) {
        let mut buffers = lock(&self.buffers);
        buffers.extend(unused);
        let excess = buffers.len().saturating_sub(limit);
        buffers.drain(..excess);
    }

    /// Gives arrays for the blocks of a frame, which can still have old values.
    pub fn block_grids(&self, rows: usize, columns: usize) -> BlockGrids {
        let mut frames = lock(&self.frames);
        while let Some(grids) = frames.pop() {
            if grids.0.rows().end == rows && grids.0.columns().end == columns {
                return grids;
            }
        }
        drop(frames);
        (
            Grid::new(0..rows, 0..columns, BlockInfo::default()),
            Grid::new(0..rows, 0..columns, TxSize::T4x4),
        )
    }

    pub fn keep_block_grids(&self, grids: BlockGrids) {
        let mut frames = lock(&self.frames);
        if frames.len() < MAX_FRAMES {
            frames.push(grids);
        }
    }

    /// Gives an empty plan.
    pub fn plan(&self) -> Plan {
        lock(&self.plans).pop().unwrap_or_default()
    }

    /// Keeps the memory of plans, for no more than some frames.
    pub fn keep_plans(&self, plans: Vec<Plan>, rows: usize) {
        let mut kept = lock(&self.plans);
        let limit = MAX_FRAMES * rows * plans.len();
        for mut plan in plans {
            if kept.len() < limit {
                plan.clear();
                kept.push(plan);
            }
        }
    }

    fn run(&self, task: Task) {
        let scratch = lock(&self.spare).pop();
        let mut scratch = scratch.unwrap_or_default();
        task(&mut scratch);
        lock(&self.spare).push(scratch);
    }

    /// What each thread does.
    fn work(&self) {
        let mut scratch = Scratch::default();
        let mut state = lock(&self.state);
        loop {
            if let Some(task) = state.tasks.pop_front() {
                drop(state);
                // Whoever waits for the results learns about a panic from the frame.
                if catch_unwind(AssertUnwindSafe(|| task(&mut scratch))).is_err() {
                    scratch = Scratch::default();
                }
                state = lock(&self.state);
            } else if state.is_closed {
                state.workers -= 1;
                return;
            } else {
                state.idle += 1;
                state = wait(&self.changed, state);
                state.idle -= 1;
            }
        }
    }
}

/// Does independent pieces of work on several threads, and gives the results in the same order.
/// This is for work that borrows something, and it returns when everything is done.
pub(crate) fn in_parallel<I: Send, R: Send>(
    threads: usize,
    items: Vec<I>,
    work: impl Fn(I) -> R + Sync,
) -> Vec<R> {
    let helpers = threads.min(items.len()).saturating_sub(1);
    if helpers == 0 {
        return items.into_iter().map(work).collect();
    }
    let items = Mutex::new(items.into_iter().enumerate());
    let run = || {
        let mut results = Vec::new();
        loop {
            // The lock must not last while the work is done.
            let next = lock(&items).next();
            let Some((index, item)) = next else { return results };
            results.push((index, work(item)));
        }
    };
    let mut results = std::thread::scope(|scope| {
        let builder = || std::thread::Builder::new().name("av1-tracer".into());
        // Without another thread, the ones that are there do all the work.
        let threads: Vec<_> =
            (0..helpers).map_while(|_| builder().spawn_scoped(scope, run).ok()).collect();
        let mut results = run();
        for thread in threads {
            match thread.join() {
                Ok(others) => results.extend(others),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        results
    });
    results.sort_unstable_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn results_are_in_order() {
        for threads in [0, 1, 3, 100] {
            let results = in_parallel(threads, (0..50).collect(), |i: usize| i * i);
            assert!(results.into_iter().eq((0..50).map(|i| i * i)));
        }
    }

    #[test]
    fn all_tasks_run() {
        for threads in [1, 2, 5] {
            let count = Arc::new(AtomicUsize::new(0));
            let pool = Pool::new(threads);
            for _ in 0..100 {
                let count = count.clone();
                pool.add(Box::new(move |_| {
                    count.fetch_add(1, Ordering::Relaxed);
                }));
            }
            drop(pool);
            // The threads hold the counter until they are done.
            while Arc::strong_count(&count) > 1 {
                std::thread::yield_now();
            }
            assert_eq!(count.load(Ordering::Relaxed), 100);
        }
    }
}
