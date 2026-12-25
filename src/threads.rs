//! Threads that share work which borrows something.

use crate::pool::{lock, wait, Shared};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{Builder, Scope, ScopedJoinHandle};

/// Does independent pieces of work on several threads, and gives the results in the same order.
pub(crate) fn in_parallel<I: Send, R: Send>(
    threads: usize,
    items: Vec<I>,
    work: impl Fn(I) -> R + Sync,
) -> Vec<R> {
    Threads::new(threads).in_parallel(items, work)
}

/// Lets a limited number of threads work at the same time. There can be more of them, but the
/// others have to wait.
pub(crate) struct Threads {
    limit: usize,
    working: Mutex<usize>,
    /// A thread has stopped to work, or there is nothing left to do for some that wait.
    changed: Condvar,
}

/// Something that another thread may do.
pub(crate) enum Job<'scope, R> {
    Done(R),
    Running(ScopedJoinHandle<'scope, R>),
}

/// A thread at work. It stops when this is dropped.
struct Shift<'a>(&'a Threads);

/// A thread that waits for something. It goes on to work when this is dropped.
struct Break<'a>(&'a Threads);

impl Threads {
    /// The thread that calls this is the first one at work.
    pub fn new(limit: usize) -> Self {
        Threads { limit: limit.max(1), working: Mutex::new(1), changed: Condvar::new() }
    }

    /// Does independent pieces of work, and gives the results in the same order.
    pub fn in_parallel<I: Send, R: Send>(
        &self,
        items: Vec<I>,
        work: impl Fn(I) -> R + Sync,
    ) -> Vec<R> {
        let helpers = self.limit.min(items.len()).saturating_sub(1);
        if helpers == 0 {
            return items.into_iter().map(work).collect();
        }
        let items = Mutex::new(items.into_iter().enumerate());
        let run = || {
            let mut results = Vec::new();
            loop {
                // The lock must not last while the work is done.
                let mut left = lock(&items);
                let Some((index, item)) = left.next() else { return results };
                let is_last = left.len() == 0;
                drop(left);
                if is_last {
                    self.send_home();
                }
                results.push((index, work(item)));
            }
        };
        let help = || match self.start_shift(|| lock(&items).len() > 0) {
            Some(_shift) => run(),
            None => Vec::new(),
        };
        let mut results = std::thread::scope(|scope| {
            // Without another thread, the ones that are there do all the work.
            let threads: Vec<_> =
                (0..helpers).map_while(|_| builder().spawn_scoped(scope, help).ok()).collect();
            let mut results = run();
            self.pause(|| threads.into_iter().for_each(|thread| results.extend(finish(thread))));
            results
        });
        results.sort_unstable_by_key(|(index, _)| *index);
        results.into_iter().map(|(_, result)| result).collect()
    }

    /// Does something in another thread, or right now if there should be only one.
    pub fn start<'scope, R: Send + 'scope>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        work: impl FnOnce() -> R + Send + 'scope,
    ) -> Job<'scope, R> {
        if self.limit == 1 {
            return Job::Done(work());
        }
        // If no thread can be started, the work must still be there.
        let work = Arc::new(Mutex::new(Some(work)));
        let shared = work.clone();
        let take = |work: &Mutex<Option<_>>| lock(work).take().expect("this happens only once");
        let run = move || {
            let _shift = self.start_shift(|| true);
            take(&shared)()
        };
        match builder().spawn_scoped(scope, run) {
            Ok(thread) => Job::Running(thread),
            Err(_) => Job::Done(take(&work)()),
        }
    }

    /// Waits until something can be found in a value. Others can work in the meantime.
    pub fn wait_for<T, R>(
        &self,
        shared: &Shared<T>,
        mut find: impl FnMut(&mut T) -> Option<R>,
    ) -> R {
        match shared.look(&mut find) {
            Some(found) => found,
            None => self.pause(|| shared.wait_for(find)),
        }
    }

    /// Lets others work while this thread waits for something.
    fn pause<R>(&self, wait: impl FnOnce() -> R) -> R {
        self.stop_shift();
        let _break = Break(self);
        wait()
    }

    /// Starts to work as soon as this is possible, if there is still something to do then.
    fn start_shift(&self, has_work: impl Fn() -> bool) -> Option<Shift<'_>> {
        let mut working = lock(&self.working);
        while *working >= self.limit {
            if !has_work() {
                // Another thread can go on instead.
                self.changed.notify_one();
                return None;
            }
            working = wait(&self.changed, working);
        }
        *working += 1;
        Some(Shift(self))
    }

    fn stop_shift(&self) {
        *lock(&self.working) -= 1;
        self.changed.notify_one();
    }

    /// Lets the threads that wait look again whether there is something to do.
    fn send_home(&self) {
        drop(lock(&self.working));
        self.changed.notify_all();
    }
}

impl Drop for Shift<'_> {
    fn drop(&mut self) {
        self.0.stop_shift();
    }
}

impl Drop for Break<'_> {
    fn drop(&mut self) {
        // This goes on with the shift from before, which ends later.
        std::mem::forget(self.0.start_shift(|| true));
    }
}

impl<R> Job<'_, R> {
    /// Waits for the result.
    pub fn finish(self, threads: &Threads) -> R {
        match self {
            Job::Done(result) => result,
            Job::Running(thread) => threads.pause(|| finish(thread)),
        }
    }
}

fn builder() -> Builder {
    Builder::new().name("av1-tracer".into())
}

/// Waits for the result of a thread. If it has panicked, this one does the same.
fn finish<R>(thread: ScopedJoinHandle<R>) -> R {
    thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::FailureGuard;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn results_are_in_order() {
        for threads in [0, 1, 3, 100] {
            let results = in_parallel(threads, (0..50).collect(), |i| i * i);
            assert!(results.into_iter().eq((0..50).map(|i| i * i)));
        }
    }

    /// Jobs with parts that also wait for each other: there are never more threads at work than
    /// allowed, and all of them get done.
    #[test]
    fn few_threads_work_at_the_same_time() {
        for limit in 1..5 {
            let threads = &Threads::new(limit);
            let (working, most) = (&AtomicUsize::new(0), &AtomicUsize::new(0));
            let work = move |i: usize| {
                most.fetch_max(working.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_micros(200));
                working.fetch_sub(1, Ordering::SeqCst);
                i
            };
            let sums: Vec<Shared<Option<usize>>> = (0..6).map(|_| Shared::default()).collect();
            let sums = &sums;
            let total: usize = std::thread::scope(|scope| {
                let start = |job: usize| {
                    threads.start(scope, move || {
                        let before = job.checked_sub(1);
                        let before = before.map_or(0, |i| threads.wait_for(&sums[i], |sum| *sum));
                        let sum: usize = threads.in_parallel((0..10).collect(), work).iter().sum();
                        sums[job].change(|value| *value = Some(before + sum));
                        sum
                    })
                };
                let jobs: Vec<_> = (0..sums.len()).map(start).collect();
                jobs.into_iter().map(|job| job.finish(threads)).sum()
            });
            assert_eq!(total, 6 * 45);
            assert_eq!(sums[5].look(|sum| *sum), Some(total));
            let most = most.load(Ordering::SeqCst);
            assert!((1..=limit).contains(&most), "{most} instead of {limit}");
        }
    }

    /// If a thread panics, so does the one that waits for the results. Nobody waits forever.
    #[test]
    fn panics_are_passed_on() {
        for limit in 1..4 {
            let threads = &Threads::new(limit);
            let part = |i: usize| assert!(i != 7);
            let result = catch_unwind(AssertUnwindSafe(|| {
                threads.in_parallel((0..10).collect(), part);
            }));
            assert!(result.is_err());

            let (first, second) = (&Shared::<Option<()>>::default(), &Shared::default());
            let result = catch_unwind(AssertUnwindSafe(|| {
                std::thread::scope(|scope| {
                    threads.start(scope, move || {
                        let _guard = FailureGuard(first);
                        threads.in_parallel((0..10).collect(), part);
                    });
                    let job = threads.start(scope, move || {
                        let _guard = FailureGuard(second);
                        threads.wait_for(first, |value| *value);
                        second.change(|value| *value = Some(()));
                    });
                    job.finish(threads);
                });
            }));
            assert!(result.is_err());
            assert!(second.look(|value| *value).is_none());
        }
    }
}
