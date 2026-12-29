//! Threads that share the work of an encoder.
//!
//! There are two kinds of work. Jobs are large and stand alone, such as encoding a frame. They
//! start when everything that they need is there. Inside of a job, there can be rows of steps that
//! several threads take care of. A thread that waits for the rows of its own job helps with others
//! in the meantime. So a thread sleeps only if there is nothing to do at all. This matters because
//! it takes some time until a thread wakes up.

use crate::pool::{lock, Shared};
use std::any::Any;
use std::collections::BTreeMap;
use std::ops::Range;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, Result, Thread};

/// Does independent pieces of work on several threads, and gives the results in the same order.
pub(crate) fn in_parallel<I: Send, R: Send>(
    threads: usize,
    items: Vec<I>,
    work: impl Fn(I) -> R + Sync,
) -> Vec<R> {
    Threads::new(threads).in_parallel(items, work)
}

/// A limited number of threads that work together.
pub(crate) struct Threads {
    crew: Arc<Crew>,
    /// What has a lower rank is done first.
    rank: usize,
    /// Whether the threads end with this. Jobs have others for the same threads.
    is_first: bool,
}

struct Crew {
    /// The largest number of threads, without the one that this was made for.
    limit: usize,
    state: Mutex<State>,
}

/// The work to do, and who does it.
#[derive(Default)]
struct State {
    teams: BTreeMap<Place, Team>,
    /// The jobs that can start.
    jobs: BTreeMap<Place, Work>,
    /// The jobs that have to wait for others.
    later: BTreeMap<Place, (IsReady, Work)>,
    /// The last number of a place.
    number: usize,
    /// How many threads there are.
    count: usize,
    /// The threads that have nothing to do.
    sleeping: Vec<Arc<Sleeper>>,
    /// How many threads have been called, but have not looked for work yet.
    called: usize,
    /// There will be no more jobs.
    is_closed: bool,
}

/// The rank, and a number that grows with time.
type Place = (usize, usize);

/// Something that a thread can do. It tells whether this went well.
type Work = Box<dyn FnOnce(&Threads) -> bool + Send>;

/// Tells whether a job can start.
type IsReady = Box<dyn Fn() -> bool + Send>;

/// Does the next step in a row.
type Step<'a> = &'a (dyn Fn(usize) + Sync);

type Panic = Box<dyn Any + Send>;

/// The threads that work on some rows of steps.
struct Team {
    step: Step<'static>,
    rows: Vec<Row>,
    /// How many steps there are in each row.
    length: usize,
    /// Each row has to be so many steps ahead of the next one.
    lead: usize,
    /// The first row that is not finished.
    first: usize,
    /// The number of rows whose next step can be done now.
    ready: usize,
    /// The number of steps that are in work.
    busy: usize,
    /// The thread that waits for the rows.
    owner: Thread,
    /// What went wrong in a step.
    panic: Option<Panic>,
}

#[derive(Clone, Copy, Default)]
struct Row {
    done: usize,
    is_busy: bool,
}

/// What a thread does next.
enum Task {
    Step(Place, usize, Step<'static>),
    Job(usize, Work),
}

struct Sleeper {
    thread: Thread,
    /// Whether there is something to do.
    is_called: AtomicBool,
}

/// The result of a job, which may still be in work.
pub(crate) struct Job<R>(Arc<Shared<Option<Result<R>>>>);

/// The other end of this.
struct Promise<R>(Arc<Shared<Option<Result<R>>>>);

impl Threads {
    /// The thread that calls this also works, but only on what it adds.
    pub fn new(count: usize) -> Self {
        Self::with_limit(count.saturating_sub(1))
    }

    /// For jobs. The thread that calls this does nothing but wait for them, except if there should
    /// be only one.
    pub fn for_jobs(count: usize) -> Self {
        Self::with_limit(if count > 1 { count } else { 0 })
    }

    fn with_limit(limit: usize) -> Self {
        let crew = Arc::new(Crew { limit, state: Mutex::default() });
        Threads { crew, rank: 0, is_first: true }
    }

    /// Does independent pieces of work, and gives the results in the same order.
    pub fn in_parallel<I: Send, R: Send>(
        &self,
        items: Vec<I>,
        work: impl Fn(I) -> R + Sync,
    ) -> Vec<R> {
        let rows = items.into_iter().map(|item| (Some(item), None)).collect();
        let results = self.in_rows(rows, 1, 0, |_, (item, result)| {
            *result = item.take().map(&work);
        });
        results.into_iter().map(|(_, result)| result.expect("each item is used once")).collect()
    }

    /// Splits a range into parts with at most `count` numbers, and gives the results for all of them.
    pub fn in_parts<R: Send>(
        &self,
        range: Range<usize>,
        count: usize,
        work: impl Fn(Range<usize>) -> R + Sync,
    ) -> Vec<R> {
        let starts = range.clone().step_by(count);
        let parts = starts.map(|start| start..(start + count).min(range.end));
        self.in_parallel(parts.collect(), work)
    }

    /// Fills an array, whose rows have `width` values each. `work` gets the number of a row, and the
    /// row itself. Each thread does `count` rows at once.
    pub fn fill_rows<T: Send>(
        &self,
        values: &mut [T],
        width: usize,
        count: usize,
        work: impl Fn(usize, &mut [T]) + Sync,
    ) {
        let parts = values.chunks_mut(count * width).enumerate().collect();
        self.in_parallel(parts, |(part, rows): (usize, &mut [T])| {
            for (i, row) in rows.chunks_exact_mut(width).enumerate() {
                work(part * count + i, row);
            }
        });
    }

    /// Does the steps of several rows, which all have the same length. `work` gets the number of the
    /// row, and what belongs to it. A step begins only after the row above is `lead` steps ahead, or
    /// at its end. Gives the rows back.
    pub fn in_rows<T: Send>(
        &self,
        mut rows: Vec<T>,
        length: usize,
        lead: usize,
        work: impl Fn(usize, &mut T) + Sync,
    ) -> Vec<T> {
        if self.crew.limit == 0 || rows.len() < 2 {
            for (i, row) in rows.iter_mut().enumerate() {
                (0..length).for_each(|_| work(i, row));
            }
            return rows;
        }
        // Only one thread at a time uses each row.
        let rows: Vec<Mutex<T>> = rows.into_iter().map(Mutex::new).collect();
        self.run_team(&|row| work(row, &mut lock(&rows[row])), rows.len(), length, lead);
        let inside = |row: Mutex<T>| row.into_inner().unwrap_or_else(PoisonError::into_inner);
        rows.into_iter().map(inside).collect()
    }

    /// Lets the threads work on some rows, and helps them until all steps are done.
    #[allow(unsafe_code)]
    fn run_team(&self, step: Step<'_>, rows: usize, length: usize, lead: usize) {
        /// Ends the program if this function ends too early.
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                std::process::abort();
            }
        }
        let guard = Guard;
        // SAFETY: This changes nothing but the lifetime. The step is only used while it counts as
        // busy, and this function does not end before the team is gone and nothing is busy. The
        // guard makes sure of this even if there is a panic, which does not happen.
        let step = unsafe { std::mem::transmute::<Step<'_>, Step<'static>>(step) };
        let mut state = lock(&self.crew.state);
        let place = state.next_place(self.rank);
        state.teams.insert(place, Team::new(step, rows, length, lead));
        let team = self.crew.work(state, Some(self.rank), |state| {
            let is_over = state.teams.get(&place).is_some_and(Team::is_over);
            is_over.then(|| state.teams.remove(&place)).flatten()
        });
        std::mem::forget(guard);
        if let Some(panic) = team.panic {
            resume_unwind(panic);
        }
    }

    /// Adds a job, which starts as soon as it is ready. This may change whenever another job ends.
    /// If there are no other threads, it has to be ready now.
    pub fn start<R: Send + 'static>(
        &self,
        rank: usize,
        is_ready: impl Fn() -> bool + Send + 'static,
        work: impl FnOnce(&Threads) -> R + Send + 'static,
    ) -> Job<R> {
        let promise = Promise(Arc::default());
        let job = Job(promise.0.clone());
        let work: Work = Box::new(move |threads| {
            let result = catch_unwind(AssertUnwindSafe(|| work(threads)));
            let is_fine = result.is_ok();
            promise.0.change(|value| *value = Some(result));
            is_fine
        });
        let mut state = lock(&self.crew.state);
        if state.is_closed {
            return job;
        }
        let place = state.next_place(rank);
        if is_ready() {
            state.jobs.insert(place, work);
        } else {
            state.later.insert(place, (Box::new(is_ready), work));
        }
        self.crew.call_others(&mut state);
        if state.count == 0 {
            // This thread has to do everything.
            self.crew.work(state, None, |state| state.jobs.is_empty().then_some(()));
        }
        job
    }
}

impl Drop for Threads {
    fn drop(&mut self) {
        if self.is_first {
            let mut state = lock(&self.crew.state);
            let jobs = state.close();
            drop(state);
            drop(jobs);
        }
    }
}

impl Crew {
    /// What each thread does.
    fn run(self: Arc<Self>) {
        let mut state = lock(&self.state);
        state.called -= 1;
        self.work(state, None, |state| {
            let is_over = state.is_closed;
            state.count -= usize::from(is_over);
            is_over.then_some(())
        });
    }

    /// Does what is most urgent, until `find` gives something. A thread that has a job can also
    /// start others, but only with a lower rank.
    fn work<'a, R>(
        self: &'a Arc<Self>,
        mut state: MutexGuard<'a, State>,
        rank: Option<usize>,
        mut find: impl FnMut(&mut State) -> Option<R>,
    ) -> R {
        loop {
            let result = find(&mut state);
            let task = if result.is_none() { state.next_task(rank) } else { None };
            self.call_others(&mut state);
            if let Some(result) = result {
                return result;
            }
            state = match task {
                Some(Task::Step(place, row, step)) => {
                    drop(state);
                    let result = catch_unwind(AssertUnwindSafe(|| step(row)));
                    let mut state = lock(&self.state);
                    state.finish_step(place, row, result.err());
                    state
                }
                Some(Task::Job(rank, work)) => {
                    drop(state);
                    let is_fine = work(&Threads { crew: self.clone(), rank, is_first: false });
                    let mut state = lock(&self.state);
                    if is_fine {
                        state.find_ready_jobs();
                        state
                    } else {
                        // The others may wait for this one.
                        let jobs = state.close();
                        drop(state);
                        drop(jobs);
                        lock(&self.state)
                    }
                }
                None => self.sleep(state),
            };
        }
    }

    /// Waits until there may be something to do.
    fn sleep<'a>(&'a self, mut state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        let sleeper =
            Arc::new(Sleeper { thread: std::thread::current(), is_called: AtomicBool::new(false) });
        state.sleeping.push(sleeper.clone());
        drop(state);
        std::thread::park();
        let mut state = lock(&self.state);
        if sleeper.is_called.load(Ordering::Relaxed) {
            state.called -= 1;
        } else {
            state.sleeping.retain(|other| !Arc::ptr_eq(other, &sleeper));
        }
        state
    }

    /// Wakes up other threads or starts new ones, if there is something to do for them.
    fn call_others(self: &Arc<Self>, state: &mut State) {
        if state.sleeping.is_empty() && state.count == self.limit {
            return;
        }
        let steps: usize = state.teams.values().map(|team| team.ready).sum();
        for _ in state.called..steps + state.jobs.len() {
            if let Some(sleeper) = state.sleeping.pop() {
                sleeper.is_called.store(true, Ordering::Relaxed);
                sleeper.thread.unpark();
            } else if state.count < self.limit {
                let crew = self.clone();
                // Jobs can start others, which needs more memory for local variables than usual.
                let thread = Builder::new().name("av1-tracer".into()).stack_size(8 << 20);
                if thread.spawn(move || crew.run()).is_err() {
                    // The threads that are there do all the work.
                    return;
                }
                state.count += 1;
            } else {
                return;
            }
            state.called += 1;
        }
    }
}

impl State {
    fn next_place(&mut self, rank: usize) -> Place {
        self.number += 1;
        (rank, self.number)
    }

    /// Takes the most urgent work. If the thread has a job, others need a lower rank.
    fn next_task(&mut self, rank: Option<usize>) -> Option<Task> {
        let team = self.teams.iter_mut().find(|(_, team)| team.ready > 0);
        let limit = team.as_ref().map(|(place, _)| place.0).into_iter().chain(rank).min();
        if let Some(job) = self.jobs.first_entry() {
            let rank = job.key().0;
            if limit.is_none_or(|limit| rank < limit) {
                return Some(Task::Job(rank, job.remove()));
            }
        }
        let (&place, team) = team?;
        Some(Task::Step(place, team.take_row(), team.step))
    }

    fn finish_step(&mut self, place: Place, row: usize, panic: Option<Panic>) {
        let team = self.teams.get_mut(&place).expect("a team stays until all steps are done");
        team.finish_step(row, panic);
        if team.is_over() {
            let id = team.owner.id();
            if let Some(index) = self.sleeping.iter().position(|other| other.thread.id() == id) {
                self.sleeping.remove(index).thread.unpark();
            }
        }
    }

    /// Looks for jobs that can start now.
    fn find_ready_jobs(&mut self) {
        let ready: Vec<Place> =
            self.later.iter().filter(|(_, job)| job.0()).map(|(&place, _)| place).collect();
        for place in ready {
            self.jobs.extend(self.later.remove(&place).map(|(_, work)| (place, work)));
        }
    }

    /// Lets the threads end after what they are doing. Gives the jobs that have not started, so that
    /// they can be dropped later.
    fn close(&mut self) -> Vec<Work> {
        self.is_closed = true;
        self.sleeping.iter().for_each(|sleeper| sleeper.thread.unpark());
        let later = std::mem::take(&mut self.later).into_values().map(|(_, work)| work);
        std::mem::take(&mut self.jobs).into_values().chain(later).collect()
    }
}

impl Team {
    fn new(step: Step<'static>, rows: usize, length: usize, lead: usize) -> Self {
        let mut team = Team {
            step,
            rows: vec![Row::default(); rows],
            length,
            lead,
            first: 0,
            ready: 0,
            busy: 0,
            owner: std::thread::current(),
            panic: None,
        };
        team.ready = (0..rows).filter(|&row| team.is_ready(row)).count();
        team
    }

    /// Whether the next step of a row can be done now.
    fn is_ready(&self, row: usize) -> bool {
        let Some(&Row { done, is_busy }) = self.rows.get(row) else { return false };
        let needed = (done + self.lead).min(self.length);
        let has_lead = self.lead == 0 || row == 0 || self.rows[row - 1].done >= needed;
        !is_busy && done < self.length && has_lead && self.panic.is_none()
    }

    /// Starts the next step of the first row that is ready, and gives its number.
    fn take_row(&mut self) -> usize {
        let row = (self.first..self.rows.len()).find(|&row| self.is_ready(row));
        let row = row.expect("a row is ready");
        self.rows[row].is_busy = true;
        self.ready -= 1;
        self.busy += 1;
        row
    }

    fn finish_step(&mut self, row: usize, panic: Option<Panic>) {
        self.busy -= 1;
        if self.panic.is_some() || panic.is_some() {
            self.panic = self.panic.take().or(panic);
            self.ready = 0;
            return;
        }
        let was_ready = self.is_ready(row + 1);
        self.rows[row] = Row { done: self.rows[row].done + 1, is_busy: false };
        self.ready += usize::from(self.is_ready(row));
        self.ready += usize::from(!was_ready && self.is_ready(row + 1));
        while self.rows.get(self.first).is_some_and(|row| row.done == self.length) {
            self.first += 1;
        }
    }

    /// Whether all steps are done, or as many as possible after something went wrong.
    fn is_over(&self) -> bool {
        self.busy == 0 && (self.first == self.rows.len() || self.panic.is_some())
    }
}

impl<R> Job<R> {
    /// Waits for the result. If the job has panicked, this does the same. This is not for threads
    /// that work on jobs themselves.
    pub fn finish(self) -> R {
        self.0.wait_for(Option::take).unwrap_or_else(|panic| resume_unwind(panic))
    }
}

impl<R> Drop for Promise<R> {
    fn drop(&mut self) {
        // Whoever waits for the result does not get one if the job has never started.
        self.0.fail();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::OnceLock;
    use std::time::Duration;

    #[test]
    fn results_are_in_order() {
        for count in [0, 1, 3, 100] {
            let results = in_parallel(count, (0..50).collect(), |i| i * i);
            assert!(results.into_iter().eq((0..50).map(|i| i * i)));
        }
    }

    /// Counts how many threads are at work.
    #[derive(Default)]
    struct Counter {
        now: AtomicUsize,
        most: AtomicUsize,
    }

    impl Counter {
        fn work(&self) {
            self.most.fetch_max(self.now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_micros(200));
            self.now.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn rows_stay_behind_those_above() {
        for (count, lead) in [(1, 2), (2, 1), (3, 2), (8, 3)] {
            let threads = Threads::new(count);
            let counter = Counter::default();
            let done = [const { AtomicUsize::new(0) }; 7];
            let rows = threads.in_rows(vec![0; done.len()], 9, lead, |row, step| {
                let above =
                    row.checked_sub(1).map_or(9, |above| done[above].load(Ordering::SeqCst));
                assert!(above >= (*step + lead).min(9), "{above} of {row}");
                counter.work();
                *step += 1;
                done[row].store(*step, Ordering::SeqCst);
            });
            assert_eq!(rows, [9; 7]);
            assert!((1..=count).contains(&counter.most.load(Ordering::SeqCst)));
        }
    }

    #[test]
    fn parts_have_all_numbers() {
        for (range, count) in [(0..0, 4), (3..4, 4), (3..15, 4), (0..9, 4)] {
            let parts = Threads::new(2).in_parts(range.clone(), count, |part| part);
            assert!(parts.iter().all(|part| (1..=count).contains(&part.len())));
            assert_eq!(parts.into_iter().flatten().collect::<Vec<_>>(), range.collect::<Vec<_>>());
        }
    }

    /// Each job needs the one before, and has parts for several threads. There are never more
    /// threads at work than allowed.
    #[test]
    fn jobs_wait_for_others() {
        for count in 1..5 {
            let threads = Threads::for_jobs(count);
            let counter: Arc<Counter> = Arc::default();
            let sums: Arc<[OnceLock<usize>; 6]> = Arc::default();
            let start = |job: usize| {
                let (needed, sums, counter) = (sums.clone(), sums.clone(), counter.clone());
                let before = job.checked_sub(1);
                let is_ready = move || before.is_none_or(|before| needed[before].get().is_some());
                threads.start(6 - job, is_ready, move |threads| {
                    let before = before.map_or(0, |before| *sums[before].get().unwrap());
                    let work = |i: usize| {
                        counter.work();
                        i
                    };
                    let sum: usize = threads.in_parallel((0..10).collect(), work).iter().sum();
                    sums[job].set(before + sum).unwrap();
                    sum
                })
            };
            let jobs: Vec<_> = (0..sums.len()).map(start).collect();
            let total: usize = jobs.into_iter().map(Job::finish).sum();
            assert_eq!((total, sums[5].get()), (6 * 45, Some(&total)));
            assert!((1..=count).contains(&counter.most.load(Ordering::SeqCst)));
        }
    }

    #[test]
    fn urgent_jobs_go_first() {
        let threads = Threads::for_jobs(2);
        let order: Arc<Mutex<Vec<usize>>> = Arc::default();
        let start = |rank: usize, seconds: f32| {
            let order = order.clone();
            threads.start(
                rank,
                || true,
                move |_| {
                    lock(&order).push(rank);
                    std::thread::sleep(Duration::from_secs_f32(seconds));
                },
            )
        };
        // One thread is busy all the time, and the other one until all jobs are there.
        let long = start(0, 0.6);
        while lock(&order).is_empty() {
            std::thread::yield_now();
        }
        let short = start(0, 0.2);
        while lock(&order).len() < 2 {
            std::thread::yield_now();
        }
        for job in [4, 2, 5, 1, 3].map(|rank| start(rank, 0.0)) {
            job.finish();
        }
        assert_eq!(*lock(&order), [0, 0, 1, 2, 3, 4, 5]);
        long.finish();
        short.finish();
    }

    /// If something panics, so does the thread that waits for the results. Nobody waits forever.
    #[test]
    fn panics_are_passed_on() {
        for count in 1..4 {
            let part = |i: usize| assert!(i != 7);
            let result = catch_unwind(|| Threads::new(count).in_parallel((0..10).collect(), part));
            assert!(result.is_err());

            let threads = Threads::for_jobs(count);
            let is_done: Arc<OnceLock<()>> = Arc::default();
            let first = threads.start(
                1,
                || true,
                move |threads| {
                    threads.in_parallel((0..10).collect(), part);
                },
            );
            let second = threads.start(0, move || is_done.get().is_some(), |_| ());
            let finish = |job: Job<()>| catch_unwind(AssertUnwindSafe(|| job.finish())).is_err();
            assert!(finish(first) && finish(second));
            assert!(finish(threads.start(0, || true, |_| ())));
        }
    }

    /// Jobs that have not started do not have to be done.
    #[test]
    fn threads_can_end_early() {
        for count in 1..4 {
            let threads = Threads::for_jobs(count);
            let value = Arc::new(());
            for is_ready in [true, false] {
                for _ in 0..10 {
                    let value = value.clone();
                    let work = move |_: &Threads| {
                        std::thread::sleep(Duration::from_millis(1));
                        drop(value);
                    };
                    threads.start(0, move || is_ready, work);
                }
            }
            drop(threads);
            while Arc::strong_count(&value) > 1 {
                std::thread::yield_now();
            }
        }
    }
}
