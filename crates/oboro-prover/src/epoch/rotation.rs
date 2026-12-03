//! Background preparation for the public generation-zero journal's 64-slot window.

use super::{EpochBackend, EpochError, EpochLease, EpochStore, FsWalEpochStore};
use std::fmt;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

const WINDOW: u32 = 64;
const PREPARATION_RESERVE: u32 = 8;

/// A point-in-time count from a locked journal replay. Every reservation burns
/// one slot regardless of whether a proof completes.
#[derive(Clone, Copy)]
pub struct RotationWindow {
    journal_header_hash: [u8; 64],
    model_root: [u8; 64],
    capacity: u32,
    reserved: u32,
}

impl RotationWindow {
    pub(super) fn from_journal(
        journal_header_hash: [u8; 64],
        model_root: [u8; 64],
        capacity: u32,
        reserved: u32,
    ) -> Self {
        // Replay has checked the journal capacity and contiguous reservation indices.
        Self {
            journal_header_hash,
            model_root,
            capacity,
            reserved,
        }
    }

    pub fn model_root(&self) -> &[u8; 64] {
        &self.model_root
    }
    /// The public WAL format currently admits generation zero.
    pub const fn generation(&self) -> u64 {
        0
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    pub fn reserved(&self) -> u32 {
        self.reserved
    }
    pub fn remaining(&self) -> u32 {
        self.capacity - self.reserved
    }
}

/// Stable worker key for preparing a candidate after this working registration.
/// A worker that persists a candidate should use this key to deduplicate retries
/// and process restarts.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RotationPreparationKey {
    pub model_root: [u8; 64],
    pub next_generation: u64,
}

impl fmt::Debug for RotationPreparationKey {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.debug_struct("RotationPreparationKey")
            .field("next_generation", &self.next_generation)
            .finish_non_exhaustive()
    }
}

/// Progress of the preparation callback. Only an authenticated equivalence check
/// and a durable generation transition could authorize serving the candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparationStatus {
    NotDue,
    InFlight,
    Prepared,
}

enum Job {
    Idle,
    Running(mpsc::Receiver<Result<(), EpochError>>),
    Prepared,
}

struct State {
    due: bool,
    job: Job,
}

/// Starts a background preparation callback once eight or fewer slots remain.
///
/// For automatic observations use [`FsWalEpochStore::with_rotation_preparation`].
/// For manual dispatch start one shared supervisor on service startup.
/// Call [`observe`](Self::observe) with a fresh
/// [`reservation_progress`](super::FsWalEpochStore::reservation_progress) after
/// reservations or from a periodic worker. A successful callback suppresses
/// further launches for the lifetime of that supervisor. Dropping the supervisor
/// lets an in-flight callback finish. The worker must tolerate another execution
/// with the same key after a restart or from another process.
///
/// Preparation grants no epochs. Exhausting the journal still returns
/// [`EpochError::EpochBudgetExhausted`], including after a candidate is prepared.
pub struct RotationSupervisor {
    journal_header_hash: [u8; 64],
    key: RotationPreparationKey,
    prepare: Arc<dyn Fn(RotationPreparationKey) -> Result<(), EpochError> + Send + Sync>,
    state: Mutex<State>,
}

fn unavailable(detail: &'static str) -> EpochError {
    EpochError::BackendUnavailable {
        backend: "RotationSupervisor",
        detail,
    }
}

impl RotationSupervisor {
    /// Bind one 64-slot journal and check the preparation threshold immediately.
    pub fn start(
        current: RotationWindow,
        prepare: impl Fn(RotationPreparationKey) -> Result<(), EpochError> + Send + Sync + 'static,
    ) -> Result<Self, EpochError> {
        let supervisor = Self::bind(current, prepare)?;
        supervisor.observe(current)?;
        Ok(supervisor)
    }

    fn bind(
        current: RotationWindow,
        prepare: impl Fn(RotationPreparationKey) -> Result<(), EpochError> + Send + Sync + 'static,
    ) -> Result<Self, EpochError> {
        if current.capacity != WINDOW {
            return Err(EpochError::InvalidLease);
        }
        Ok(Self {
            journal_header_hash: current.journal_header_hash,
            key: RotationPreparationKey {
                model_root: current.model_root,
                next_generation: current.generation() + 1,
            },
            prepare: Arc::new(prepare),
            state: Mutex::new(State {
                due: false,
                job: Job::Idle,
            }),
        })
    }

    /// Poll without waiting for the preparation work. Out-of-order snapshots
    /// from this journal preserve a trigger already observed. A callback failure
    /// is returned to the observer; the next poll can retry the same key.
    pub fn observe(&self, current: RotationWindow) -> Result<PreparationStatus, EpochError> {
        if current.journal_header_hash != self.journal_header_hash {
            return Err(EpochError::InvalidLease);
        }
        self.poll_remaining(current.remaining())
    }

    fn poll_remaining(&self, remaining: u32) -> Result<PreparationStatus, EpochError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| unavailable("unavailable worker state"))?;
        state.due |= remaining <= PREPARATION_RESERVE;
        if !state.due {
            return Ok(PreparationStatus::NotDue);
        }
        match &state.job {
            Job::Prepared => return Ok(PreparationStatus::Prepared),
            Job::Running(done) => {
                let outcome = match done.try_recv() {
                    Ok(result) => result,
                    Err(mpsc::TryRecvError::Empty) => return Ok(PreparationStatus::InFlight),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        Err(unavailable("preparation worker exited"))
                    }
                };
                if let Err(error) = outcome {
                    state.job = Job::Idle;
                    return Err(error);
                }
                state.job = Job::Prepared;
                return Ok(PreparationStatus::Prepared);
            }
            Job::Idle => {}
        }
        let key = self.key;
        let prepare = Arc::clone(&self.prepare);
        let (sender, done) = mpsc::channel();
        thread::Builder::new()
            .name("oboro-epoch-prepare".into())
            .spawn(move || {
                let _ = sender.send(prepare(key));
            })
            .map_err(|_| unavailable("cannot launch preparation worker"))?;
        state.job = Job::Running(done);
        Ok(PreparationStatus::InFlight)
    }
}

/// An authoritative local journal that dispatches candidate preparation after
/// durable reservations. Pass it to the prover wherever an [`EpochStore`] is accepted.
/// The journal retains its crash-only guarantees and generation-zero capacity.
pub struct PreparingEpochStore {
    journal: FsWalEpochStore,
    supervisor: RotationSupervisor,
    pending_error: Mutex<Option<EpochError>>,
}

impl FsWalEpochStore {
    /// Attach one worker to this journal. Startup covers reservations made before
    /// reopening, and each new lease issued through this wrapper checks the threshold.
    /// Share the wrapper across threads; separate processes must deduplicate work by key.
    pub fn with_rotation_preparation(
        self,
        prepare: impl Fn(RotationPreparationKey) -> Result<(), EpochError> + Send + Sync + 'static,
    ) -> Result<PreparingEpochStore, EpochError> {
        let progress = self.reservation_progress()?;
        let store = PreparingEpochStore {
            journal: self,
            supervisor: RotationSupervisor::bind(progress, prepare)?,
            pending_error: Mutex::new(None),
        };
        store.observe_remaining(progress.remaining());
        Ok(store)
    }
}

impl PreparingEpochStore {
    /// Report the first unacknowledged preparation error or poll the worker.
    /// Polling after an error allows a retry with the same idempotency key.
    pub fn poll_preparation(&self) -> Result<PreparationStatus, EpochError> {
        if let Some(error) = self
            .pending_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Err(error);
        }
        self.supervisor
            .observe(self.journal.reservation_progress()?)
    }

    fn observe_remaining(&self, remaining: u32) {
        if let Err(error) = self.supervisor.poll_remaining(remaining) {
            let mut pending = self.pending_error.lock().unwrap_or_else(|e| e.into_inner());
            pending.get_or_insert(error);
        }
    }

    fn granted(&self, lease: EpochLease) -> EpochLease {
        // The WAL has already synchronized this slot. A scheduling error must
        // leave its caller able to use or explicitly abandon the reserved lease.
        self.observe_remaining(lease.max_epochs_p - lease.epoch_index - 1);
        lease
    }
}

impl EpochStore for PreparingEpochStore {
    fn backend(&self) -> EpochBackend {
        self.journal.backend()
    }

    fn reserve_next_epoch(&self, root: &[u8; 64], limit: u32) -> Result<EpochLease, EpochError> {
        self.journal
            .reserve_next_epoch(root, limit)
            .map(|lease| self.granted(lease))
    }

    fn reserve_expected_epoch(
        &self,
        root: &[u8; 64],
        limit: u32,
        expected: u32,
    ) -> Result<EpochLease, EpochError> {
        self.journal
            .reserve_expected_epoch(root, limit, expected)
            .map(|lease| self.granted(lease))
    }

    fn commit_epoch_consumed(
        &self,
        lease: &EpochLease,
        proof: &[u8; 64],
    ) -> Result<(), EpochError> {
        self.journal.commit_epoch_consumed(lease, proof)
    }
}

#[cfg(test)]
mod tests;
