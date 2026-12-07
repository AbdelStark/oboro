//! Hash the public history concurrently with attention reading that same history.
use super::KeyValue;
use crate::public_bf16_singleton::{emit_words, trace_header, trace_row};
use oboro_core::Sha512;
use oboro_ir::native_fp::NativeFpError;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

// A chronological snapshot for the full registered reply is 4.25 MB. Avoid a
// thread handoff for short histories and bound the allocation for other shapes.
const MIN_PRIOR: usize = 64;
const MAX_SNAPSHOT: usize = 8 * 1024 * 1024;
const KEY: &[u8] = b"prior-key";
const VALUE: &[u8] = b"prior-value";
type Job = (Sha512, Vec<u8>);

pub(crate) struct PriorTraceWorker {
    work: Option<SyncSender<Job>>,
    done: Receiver<Job>,
    join: Option<JoinHandle<()>>,
    scratch: Vec<u8>,
}

impl PriorTraceWorker {
    pub(crate) fn for_reply(positions: usize, kv_width: usize) -> Option<Self> {
        if !cfg!(feature = "parallel-reply")
            || positions <= MIN_PRIOR
            || thread::available_parallelism().ok()?.get() < 2
        {
            return None;
        }
        let per_pair = kv_width
            .checked_mul(4)?
            .checked_add(32 + KEY.len() + VALUE.len())?;
        let size = (positions - 1).checked_mul(per_pair)?;
        (size <= MAX_SNAPSHOT).then(|| Self::start(size)).flatten()
    }

    fn start(capacity: usize) -> Option<Self> {
        let (work, jobs) = sync_channel::<Job>(1);
        let (results, done) = sync_channel(1);
        let join = thread::Builder::new()
            .name("oboro-public-kv-trace".into())
            .spawn(move || {
                while let Ok((mut hash, bytes)) = jobs.recv() {
                    hash.update_with::<crate::PublicWordCompressor>(&bytes);
                    if results.send((hash, bytes)).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            work: Some(work),
            done,
            join: Some(join),
            scratch: Vec::with_capacity(capacity),
        })
    }
}

impl Drop for PriorTraceWorker {
    fn drop(&mut self) {
        drop(self.work.take());
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

pub(super) fn with_prior<T>(
    worker: Option<&mut PriorTraceWorker>,
    trace: &mut Sha512,
    prior: &[KeyValue],
    compute: impl FnOnce() -> Result<T, NativeFpError>,
) -> Result<T, NativeFpError> {
    let Some(worker) = worker.filter(|_| prior.len() >= MIN_PRIOR) else {
        for kv in prior {
            trace_row(trace, KEY, &kv.key);
            trace_row(trace, VALUE, &kv.value);
        }
        return compute();
    };
    // These are precisely the already-committed rotated K and raw V rows used by
    // the numerical operation below. The worker owns an immutable snapshot. The
    // verifier does not return this block until the hash state comes back.
    let mut bytes = std::mem::take(&mut worker.scratch);
    bytes.clear();
    for kv in prior {
        for (role, words) in [(KEY, &kv.key), (VALUE, &kv.value)] {
            trace_header(role, words.len(), |part| bytes.extend_from_slice(part));
            emit_words(words, |part| bytes.extend_from_slice(part));
        }
    }
    worker
        .work
        .as_ref()
        .expect("live trace worker")
        .send((std::mem::take(trace), bytes))
        .map_err(|_| NativeFpError::ClaimMismatch)?;
    let result = compute();
    // Always drain a submitted job, including when numerical verification fails.
    (*trace, worker.scratch) = worker
        .done
        .recv()
        .map_err(|_| NativeFpError::ClaimMismatch)?;
    result
}
