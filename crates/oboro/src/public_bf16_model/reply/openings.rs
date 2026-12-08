//! Bounded independent tile openings. The caller still reads all cohort inputs
//! and builds the served-word digests in canonical order on its original thread.
use super::{invalid, OboroError};
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, SyncSender};

// Includes all retained activations, served words, unpacked diagonals and
// opening bytes, for each reply the openings cover. One additional tile is
// assembled by the source reader. A single larger wire-valid tile runs alone,
// under its existing per-cohort caps.
const PAYLOAD_BUDGET: usize = 1 << 30;
type Outcome = Result<(), OboroError>;
type Check<'a> = Box<dyn FnOnce() -> Outcome + Send + 'a>;

struct Worker<'a> {
    work: SyncSender<Check<'a>>,
    result: Receiver<Outcome>,
}

pub(super) struct OpeningJobs<'a> {
    workers: Vec<Worker<'a>>,
    next: usize,
    // At most one outstanding opening per worker, in submission order.
    pending: VecDeque<(usize, usize)>,
    bytes: usize,
    budget: usize,
}

impl<'a> OpeningJobs<'a> {
    fn finish_one(&mut self) -> Outcome {
        let (index, bytes) = self.pending.pop_front().expect("outstanding opening");
        self.bytes -= bytes;
        self.workers[index]
            .result
            .recv()
            .map_err(|_| invalid("reply opening worker stopped"))?
    }

    pub(super) fn submit(
        &mut self,
        bytes: usize,
        check: impl FnOnce() -> Outcome + Send + 'a,
    ) -> Outcome {
        if self.workers.is_empty() {
            return check();
        }
        while !self.pending.is_empty()
            && (self.pending.len() == self.workers.len()
                || bytes > self.budget.saturating_sub(self.bytes))
        {
            self.finish_one()?;
        }
        let index = self.next;
        self.workers[index]
            .work
            .send(Box::new(check))
            .map_err(|_| invalid("reply opening worker stopped"))?;
        self.pending.push_back((index, bytes));
        self.bytes += bytes;
        self.next = (index + 1) % self.workers.len();
        Ok(())
    }
}

pub(super) fn verify<'a, T>(
    parallelism: usize,
    replies: usize,
    feed: impl FnOnce(&mut OpeningJobs<'a>) -> Result<T, OboroError>,
) -> Result<T, OboroError> {
    let workers = parallelism.clamp(1, 8) - 1; // Reserve one logical CPU for the ordered reader.
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut jobs = OpeningJobs {
            workers: Vec::with_capacity(workers),
            next: 0,
            pending: VecDeque::with_capacity(workers),
            bytes: 0,
            budget: PAYLOAD_BUDGET.saturating_mul(replies),
        };
        for _ in 0..workers {
            let (work, incoming) = mpsc::sync_channel::<Check<'a>>(0);
            let (done, result) = mpsc::channel();
            let handle = std::thread::Builder::new().spawn_scoped(scope, move || {
                while let Ok(check) = incoming.recv() {
                    if done.send(check()).is_err() {
                        break;
                    }
                }
            })?;
            handles.push(handle);
            jobs.workers.push(Worker { work, result });
        }
        let checked = feed(&mut jobs).and_then(|value| {
            while !jobs.pending.is_empty() {
                jobs.finish_one()?;
            }
            Ok(value)
        });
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
    fn charged_payload_drains_before_accepting_a_large_opening() {
        for parallelism in [1, 2, 8] {
            verify(parallelism, 1, |pool| {
                pool.budget = 8;
                pool.submit(5, || Ok(()))?;
                pool.submit(5, || Ok(()))?;
                assert!(pool.bytes <= 8 && pool.pending.len() <= 1);
                pool.submit(10, || Ok(()))?;
                assert!(pool.pending.len() <= 1);
                pool.submit(2, || Ok(()))?;
                assert!(pool.bytes <= 8 && pool.pending.len() <= 1);
                Ok(())
            })
            .unwrap();
        }
    }
}
