//! Bounded independent tile openings with work-stealing dispatch and strict
//! submission-order error reporting. The caller reads raw tile frames and
//! openings in canonical archive order on its original thread while worker
//! threads concurrently verify TOCTOU frame digests, stream-decode OBPC
//! diagonals, fold activations/rows, and verify recursive PCS openings.
use super::{invalid, OboroError};
use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};

// Includes all retained activations, packed frames, streaming scratch (or
// unpacked diagonals for legacy v1), and opening bytes, for each reply the
// openings cover. One additional tile is assembled by the source reader. A
// single larger wire-valid tile runs alone, under its existing per-cohort caps.
const PAYLOAD_BUDGET: usize = 1 << 30;
const MAX_PARALLELISM: usize = 32;
type Outcome = Result<(), OboroError>;
type Check<'a> = Box<dyn FnOnce() -> Outcome + Send + 'a>;

struct WorkQueue<'a> {
    pending: VecDeque<(usize, usize, Check<'a>)>,
    closed: bool,
}

pub(super) struct OpeningJobs<'a> {
    workers: usize,
    queue: Option<Arc<(Mutex<WorkQueue<'a>>, Condvar)>>,
    results: Option<Receiver<(usize, usize, Outcome)>>,
    next_id: usize,
    next_check: usize,
    in_flight: usize,
    completed: BTreeMap<usize, Outcome>,
    bytes: usize,
    budget: usize,
}

impl<'a> OpeningJobs<'a> {
    fn drain_ready(&mut self) -> Outcome {
        while let Some(outcome) = self.completed.remove(&self.next_check) {
            self.next_check += 1;
            outcome?;
        }
        Ok(())
    }

    fn finish_one(&mut self) -> Outcome {
        let (id, bytes, outcome) = self
            .results
            .as_ref()
            .expect("worker result channel")
            .recv()
            .map_err(|_| invalid("reply opening worker stopped"))?;
        self.in_flight -= 1;
        self.bytes -= bytes;
        self.completed.insert(id, outcome);
        self.drain_ready()
    }

    pub(super) fn submit(
        &mut self,
        bytes: usize,
        check: impl FnOnce() -> Outcome + Send + 'a,
    ) -> Outcome {
        if self.workers == 0 {
            return check();
        }
        while self.in_flight > 0
            && (self.in_flight == self.workers || bytes > self.budget.saturating_sub(self.bytes))
        {
            self.finish_one()?;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.in_flight += 1;
        self.bytes += bytes;
        let (lock, ready) = self.queue.as_ref().expect("worker queue").as_ref();
        {
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.pending.push_back((id, bytes, Box::new(check)));
        }
        ready.notify_one();
        Ok(())
    }
}

pub(super) fn verify<'a, T>(
    parallelism: usize,
    replies: usize,
    feed: impl FnOnce(&mut OpeningJobs<'a>) -> Result<T, OboroError>,
) -> Result<T, OboroError> {
    // Reserve one logical CPU for the ordered archive reader.
    let workers = parallelism.clamp(1, MAX_PARALLELISM) - 1;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let (queue, results) = if workers > 0 {
            let queue = Arc::new((
                Mutex::new(WorkQueue {
                    pending: VecDeque::with_capacity(workers),
                    closed: false,
                }),
                Condvar::new(),
            ));
            let (done_tx, done_rx) = mpsc::channel();
            for _ in 0..workers {
                let shared = Arc::clone(&queue);
                let done = done_tx.clone();
                let handle = std::thread::Builder::new().spawn_scoped(scope, move || {
                    let (lock, ready) = shared.as_ref();
                    loop {
                        let job = {
                            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while q.pending.is_empty() && !q.closed {
                                q = ready.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                            match q.pending.pop_front() {
                                Some(job) => job,
                                None => break,
                            }
                        };
                        let (id, charged, check) = job;
                        let outcome = check();
                        if done.send((id, charged, outcome)).is_err() {
                            break;
                        }
                    }
                })?;
                handles.push(handle);
            }
            drop(done_tx);
            (Some(queue), Some(done_rx))
        } else {
            (None, None)
        };
        let queue_for_shutdown = queue.as_ref().map(Arc::clone);
        let mut jobs = OpeningJobs {
            workers,
            queue,
            results,
            next_id: 0,
            next_check: 0,
            in_flight: 0,
            completed: BTreeMap::new(),
            bytes: 0,
            budget: PAYLOAD_BUDGET.saturating_mul(replies),
        };
        let checked = feed(&mut jobs).and_then(|value| {
            while jobs.in_flight > 0 {
                jobs.finish_one()?;
            }
            jobs.drain_ready()?;
            Ok(value)
        });
        if let Some(shared) = queue_for_shutdown {
            let (lock, ready) = shared.as_ref();
            {
                let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                q.closed = true;
                q.pending.clear();
            }
            ready.notify_all();
        }
        drop(jobs);
        for handle in handles {
            handle
                .join()
                .map_err(|_| invalid("reply opening worker panicked"))?;
        }
        checked
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn rejects_a_delayed_bad_opening_before_exposing_any_result() {
        let barrier = Arc::new(Barrier::new(2));
        let result = verify(3, 1, |pool| {
            let other = Arc::clone(&barrier);
            pool.submit(1, move || {
                other.wait();
                Err(invalid("first opening rejected"))
            })?;
            pool.submit(1, move || {
                barrier.wait();
                Err(invalid("second opening rejected"))
            })?;
            Ok(17)
        });
        assert!(matches!(
            result,
            Err(OboroError::Verify(crate::VerifyError::InvalidPolicy {
                reason: "first opening rejected"
            }))
        ));
    }

    #[test]
    fn out_of_order_completion_preserves_submission_order_error() {
        // Job 1 finishes immediately with an error while Job 0 blocks until
        // Job 1 has entered its closure, then fails with the earlier error.
        let gate = Arc::new(Barrier::new(2));
        let result = verify(16, 1, |pool| {
            let g0 = Arc::clone(&gate);
            pool.submit(1, move || {
                g0.wait();
                std::thread::yield_now();
                Err(invalid("earlier opening rejected"))
            })?;
            let g1 = Arc::clone(&gate);
            pool.submit(1, move || {
                g1.wait();
                Err(invalid("later opening rejected"))
            })?;
            Ok(())
        });
        assert!(matches!(
            result,
            Err(OboroError::Verify(crate::VerifyError::InvalidPolicy {
                reason: "earlier opening rejected"
            }))
        ));
    }

    #[test]
    fn charged_payload_drains_before_accepting_a_large_opening() {
        for parallelism in [1, 2, 8, 16] {
            verify(parallelism, 1, |pool| {
                pool.budget = 8;
                pool.submit(5, || Ok(()))?;
                pool.submit(5, || Ok(()))?;
                assert!(pool.bytes <= 8 && pool.in_flight <= 1);
                pool.submit(10, || Ok(()))?;
                assert!(pool.in_flight <= 1);
                pool.submit(2, || Ok(()))?;
                assert!(pool.bytes <= 8 && pool.in_flight <= 1);
                Ok(())
            })
            .unwrap();
        }
    }
}
