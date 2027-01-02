//! Threads that share the work on the samples.

use crate::canvas::SharedSamples;
use crate::draw::Scratch;
use crate::sample::Sample;
use crate::tile::Plan;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// A part of the work. It may wait for the results of tasks of the same kind that were added before
/// it, but never for later ones. As these are started in the same order, at least one of them can
/// always go on.
pub(crate) type Task = Box<dyn FnOnce(&mut Scratch) + Send>;

/// Tells whether a task can run now without waiting for another one.
pub(crate) type IsReady = Box<dyn Fn() -> bool + Send>;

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
    buffers: SampleBuffers,
    /// The same for what is known about the blocks of a row.
    plans: Mutex<Vec<Plan>>,
    /// The number of threads, together with the one that adds the tasks.
    threads: usize,
    /// For how many more frames than usual memory is kept.
    more_frames: AtomicUsize,
}

/// Memory for both kinds of samples.
#[derive(Default)]
pub(crate) struct SampleBuffers {
    pub bytes: Mutex<VecDeque<SharedSamples<u8>>>,
    pub shorts: Mutex<VecDeque<SharedSamples<u16>>>,
}

impl SampleBuffers {
    /// Gives room for so many samples. This is the memory that came last, if it has the right size.
    pub fn take<T: Sample>(&self, count: usize) -> SharedSamples<T> {
        let last = lock(T::buffers(self)).pop_back();
        last.map_or_else(|| SharedSamples::new(count), |last| last.resized(count))
    }
}

struct State {
    /// Those that read data. They start before the others.
    reading: VecDeque<Task>,
    /// Those that make samples. Some of them can tell whether they are ready. These start before all
    /// others then, because what was read for them is still in the caches.
    drawing: VecDeque<(Task, Option<IsReady>)>,
    workers: usize,
    /// How many of them have nothing to do.
    idle: usize,
    is_closed: bool,
}

/// The memory of so many frames is kept, or more if several are read at the same time.
const MAX_FRAMES: usize = 4;

/// So many tasks can wait before the thread that reads the video helps with them. Each one is a row
/// of superblocks, so this is about one frame with 8K or four with 1080p. Reading limits the speed
/// of many videos, so it should not stop too early.
const MAX_WAITING: usize = 64;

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
    /// How many threads wait for a change.
    waiting: usize,
}

impl<T> Shared<T> {
    pub fn new(value: T) -> Self {
        let state = SharedState { value, has_failed: false, waiting: 0 };
        Shared { state: Mutex::new(state), changed: Condvar::new() }
    }

    pub fn into_inner(self) -> T {
        self.state.into_inner().unwrap_or_else(PoisonError::into_inner).value
    }

    /// Changes the value, and lets the others know.
    pub fn change(&self, change: impl FnOnce(&mut T)) {
        self.change_some(|value| {
            change(value);
            true
        });
    }

    /// The same for changes that may not be enough for those who wait. This is so if `change`
    /// returns false.
    pub fn change_some(&self, change: impl FnOnce(&mut T) -> bool) {
        let mut state = lock(&self.state);
        let has_waiting = change(&mut state.value) && state.waiting > 0;
        drop(state);
        // This asks the system, which takes a while even if nobody waits.
        if has_waiting {
            self.changed.notify_all();
        }
    }

    /// Looks at the value as it is now.
    pub fn look<R>(&self, look: impl FnOnce(&T) -> R) -> R {
        look(&lock(&self.state).value)
    }

    /// Waits until something can be found in the value.
    pub fn wait_for<R>(&self, mut find: impl FnMut(&mut T) -> Option<R>) -> R {
        let mut state = lock(&self.state);
        loop {
            if let Some(found) = find(&mut state.value) {
                return found;
            }
            assert!(!state.has_failed, "another thread has panicked");
            state.waiting += 1;
            state = wait(&self.changed, state);
            state.waiting -= 1;
        }
    }

    /// Lets the others know that the value will never be complete.
    pub fn fail(&self) {
        lock(&self.state).has_failed = true;
        self.changed.notify_all();
    }
}

impl State {
    fn next_task(&mut self) -> Option<Task> {
        let ready = self.ready_task();
        ready.or_else(|| self.reading.pop_front()).or_else(|| self.next_drawing())
    }

    /// The first task that makes samples, whether it is ready or not.
    fn next_drawing(&mut self) -> Option<Task> {
        self.drawing.pop_front().map(|(task, _)| task)
    }

    /// The first one of those that make samples and are ready.
    fn ready_task(&mut self) -> Option<Task> {
        /// The next ones of each row of tiles are among so many.
        const MAX_TASKS: usize = 16;
        let mut tasks = self.drawing.iter().take(MAX_TASKS);
        let index = tasks.position(|(_, is_ready)| is_ready.as_ref().is_some_and(|f| f()))?;
        self.drawing.remove(index).map(|(task, _)| task)
    }
}

impl Pool {
    pub fn new(threads: usize) -> Self {
        let (reading, drawing) = (VecDeque::new(), VecDeque::new());
        let state = State { reading, drawing, workers: 0, idle: 0, is_closed: false };
        Pool {
            queue: Arc::new(Queue {
                state: Mutex::new(state),
                changed: Condvar::new(),
                spare: Mutex::default(),
                buffers: SampleBuffers::default(),
                plans: Mutex::default(),
                threads: threads.max(1),
                more_frames: AtomicUsize::new(0),
            }),
        }
    }

    pub fn queue(&self) -> &Arc<Queue> {
        &self.queue
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        lock(&self.queue.state).is_closed = true;
        self.queue.changed.notify_all();
    }
}

impl Queue {
    /// Runs a task that makes samples, now or later.
    pub fn add(self: &Arc<Self>, task: Task) {
        self.start(|state| state.drawing.push_back((task, None)));
    }

    /// The same, but without waiting for other tasks: either another thread has nothing to do, or this
    /// one runs it at once.
    pub fn add_or_run(self: &Arc<Self>, task: Task) {
        let state = lock(&self.state);
        let has_help = state.idle > 0 || state.workers + 1 < self.threads;
        drop(state);
        if has_help {
            self.add(task);
        } else {
            self.run(task);
        }
    }

    /// The same for one that should start early, as soon as it is ready. It must not need anything
    /// from tasks that no thread has started yet then.
    pub fn add_early(self: &Arc<Self>, task: Task, is_ready: IsReady) {
        self.start(|state| state.drawing.push_back((task, Some(is_ready))));
    }

    /// The same for one that reads data.
    pub fn add_reading(self: &Arc<Self>, task: Task) {
        self.start(|state| state.reading.push_back(task));
    }

    /// The same for one that should start before all others. It must not wait for tasks that no
    /// thread has started yet.
    pub fn add_urgent(self: &Arc<Self>, task: Task) {
        self.start(|state| state.reading.push_front(task));
    }

    fn start(self: &Arc<Self>, add: impl FnOnce(&mut State)) {
        let mut state = lock(&self.state);
        add(&mut state);
        let count = state.reading.len() + state.drawing.len();
        if state.idle < count && state.workers + 1 < self.threads {
            let copy = self.clone();
            let thread = std::thread::Builder::new().name("av1-tracer".into());
            // Without another thread, the ones that are there do all the work.
            if thread.spawn(move || copy.work()).is_ok() {
                state.workers += 1;
            }
        }
        if state.workers == 0 {
            drop(state);
            self.help();
            return;
        }
        drop(state);
        self.changed.notify_one();
    }

    /// Runs a task that no other thread has started, if there is one. Tasks must not call this,
    /// because the new task could wait for the one that is running.
    pub fn help(&self) -> bool {
        let task = lock(&self.state).next_task();
        task.map(|task| self.run(task)).is_some()
    }

    /// The same, but only for tasks that make samples. Those that read data may call this while they
    /// wait, because these never need anything from them.
    pub fn help_with_drawing(&self) -> bool {
        let task = lock(&self.state).next_drawing();
        task.map(|task| self.run(task)).is_some()
    }

    /// Runs tasks that make samples as long as some are ready, but only if all other threads have
    /// something to do. Threads that read data can call this at any time.
    pub fn help_if_busy(&self) {
        loop {
            let mut state = lock(&self.state);
            let task = if state.idle == 0 { state.ready_task() } else { None };
            drop(state);
            let Some(task) = task else { return };
            self.run(task);
        }
    }

    /// Helps with the tasks if there are too many. This limits how much memory they take.
    pub fn catch_up(&self) {
        let limit = MAX_WAITING.max(2 * self.threads);
        while lock(&self.state).drawing.len() > limit && self.help() {}
    }

    /// Runs tasks until something has happened, and waits if no more of them can be started. Whoever
    /// makes it happen has to call [`wake`](Self::wake) then.
    pub fn help_until(&self, has_happened: impl Fn() -> bool) {
        let mut state = lock(&self.state);
        while !has_happened() {
            if let Some(task) = state.next_task() {
                drop(state);
                self.run(task);
                state = lock(&self.state);
            } else {
                state = wait(&self.changed, state);
            }
        }
        drop(state);
        // This thread may have been woken up for a new task.
        self.changed.notify_one();
    }

    /// The same, but only with tasks that make samples, and only as long as all other threads have
    /// something to do. Threads that read data can call this.
    pub fn draw_until(&self, has_happened: impl Fn() -> bool) {
        let mut state = lock(&self.state);
        while !has_happened() {
            let task = match state.idle {
                0 => state.ready_task().or_else(|| state.next_drawing()),
                _ => None,
            };
            if let Some(task) = task {
                drop(state);
                self.run(task);
                state = lock(&self.state);
            } else {
                // Another thread should have been woken up for the new task.
                self.changed.notify_one();
                state = wait(&self.changed, state);
            }
        }
    }

    /// Lets the threads that wait for something look again.
    pub fn wake(&self) {
        // With the lock, nobody can miss this between looking and waiting.
        drop(lock(&self.state));
        self.changed.notify_all();
    }

    /// Gives memory for samples, which can still have old ones. New memory from the system is
    /// slower, because it has to be cleared.
    pub fn samples<T: Sample>(&self, length: usize) -> SharedSamples<T> {
        let mut buffers = lock(T::buffers(&self.buffers));
        let same = buffers.iter().position(|buffer| buffer.len() == length);
        let found = same.or_else(|| buffers.iter().position(|buffer| buffer.fits(length)));
        let buffer = found.and_then(|index| buffers.swap_remove_back(index));
        drop(buffers);
        buffer.map_or_else(|| SharedSamples::new(length), |buffer| buffer.resized(length))
    }

    /// Keeps memory for later, but not more than `limit` buffers.
    pub fn keep<T: Sample>(&self, unused: impl Iterator<Item = SharedSamples<T>>, limit: usize) {
        let mut buffers = lock(T::buffers(&self.buffers));
        buffers.extend(unused);
        let excess = buffers.len().saturating_sub(limit);
        buffers.drain(..excess);
    }

    /// The number of threads, together with the one that adds the tasks.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// For how many more frames than usual memory should be kept.
    pub fn more_frames(&self) -> usize {
        self.more_frames.load(Ordering::Relaxed)
    }

    /// Keeps memory for more frames, because several are read at the same time.
    pub fn keep_more_frames(&self, count: usize) {
        self.more_frames.store(count, Ordering::Relaxed);
    }

    /// Gives an empty plan, whose memory was used not long ago.
    pub fn plan(&self) -> Plan {
        lock(&self.plans).pop().unwrap_or_default()
    }

    /// Keeps the memory of plans, for no more than some frames.
    pub fn keep_plans(&self, plans: Vec<Plan>, rows: usize) {
        let mut kept = lock(&self.plans);
        let limit = (MAX_FRAMES + self.more_frames()) * rows * plans.len();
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
            if let Some(task) = state.next_task() {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_tasks_run() {
        for threads in [1, 2, 5] {
            let count = Arc::new(AtomicUsize::new(0));
            let pool = Pool::new(threads);
            for _ in 0..100 {
                let count = count.clone();
                pool.queue().add(Box::new(move |_| {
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

    /// What is ready comes first, then the tasks that read, and then all others in their order.
    #[test]
    fn ready_tasks_start_early() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let is_open = Arc::new(AtomicUsize::new(0));
        let task = |name: &'static str| -> Task {
            let order = order.clone();
            Box::new(move |_| lock(&order).push(name))
        };
        let when_open = || -> Option<IsReady> {
            let is_open = is_open.clone();
            Some(Box::new(move || is_open.load(Ordering::Relaxed) > 0))
        };
        let reading = [task("read"), task("read more")].into();
        let drawing = [
            (task("first"), None),
            (task("later ready"), when_open()),
            (task("ready"), Some(Box::new(|| true) as IsReady)),
            (task("last"), None),
        ];
        let drawing = drawing.into();
        let mut state = State { reading, drawing, workers: 0, idle: 0, is_closed: false };
        for i in 0..6 {
            is_open.store(i / 2, Ordering::Relaxed);
            state.next_task().expect("there are six")(&mut Scratch::default());
        }
        assert!(state.next_task().is_none());
        let expected = ["ready", "read", "later ready", "read more", "first", "last"];
        assert_eq!(*lock(&order), expected);
    }
}
