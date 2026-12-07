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
const PAIR_HEADER: usize = 32 + KEY.len() + VALUE.len();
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
        let per_pair = kv_width.checked_mul(4)?.checked_add(PAIR_HEADER)?;
        let size = (positions - 1).checked_mul(per_pair)?;
        if size > MAX_SNAPSHOT {
            return None;
        }
        Self::start(size)
    }

    pub(super) fn start(capacity: usize) -> Option<Self> {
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
        let row_bytes = kv
            .key
            .len()
            .checked_add(kv.value.len())
            .and_then(|words| words.checked_mul(2))
            .and_then(|words| words.checked_add(PAIR_HEADER));
        if row_bytes.map_or(true, |n| {
            n > bytes.capacity().min(MAX_SNAPSHOT) - bytes.len()
        }) {
            worker.scratch = bytes;
            return Err(NativeFpError::Bound);
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immutable_snapshot_matches_scalar_framing_after_an_error() {
        let mut worker = PriorTraceWorker::start(32 * 1024).unwrap();
        let rows: Vec<_> = (0..MIN_PRIOR + 3)
            .map(|p| KeyValue {
                key: (0..71)
                    .map(|q| ((p * 19 + q * 103) ^ 0x8021) as u16)
                    .collect(),
                value: (0..71)
                    .map(|q| ((p * 27 + q * 59) ^ 0x4004) as u16)
                    .collect(),
            })
            .collect();
        for (case, n) in [63, 64, 65, 67, 64].into_iter().enumerate() {
            let prefix = vec![0x31; case * 63 + 1];
            let mut reference = Sha512::new();
            reference.update(&prefix);
            for kv in &rows[..n] {
                for (role, data) in [
                    (b"prior-key".as_slice(), &kv.key),
                    (b"prior-value".as_slice(), &kv.value),
                ] {
                    reference.update(&(role.len() as u64).to_le_bytes());
                    reference.update(role);
                    reference.update(&(data.len() as u64).to_le_bytes());
                    for word in data {
                        reference.update(&word.to_le_bytes());
                    }
                }
            }
            let mut actual = Sha512::new();
            actual.update(&prefix);
            let expected = if case == 2 {
                Err(NativeFpError::Overflow)
            } else {
                Ok(n)
            };
            assert_eq!(
                with_prior(Some(&mut worker), &mut actual, &rows[..n], || expected),
                expected
            );
            reference.update(b"next-role");
            actual.update(b"next-role");
            assert_eq!(actual.finalize(), reference.finalize());
        }
        let mut too_small = PriorTraceWorker::start(128).unwrap();
        let mut untouched = Sha512::new();
        untouched.update(b"prior state");
        assert_eq!(
            with_prior(Some(&mut too_small), &mut untouched, &rows, || Ok(())),
            Err(NativeFpError::Bound)
        );
        assert_eq!(untouched.finalize(), oboro_core::sha512(b"prior state"));
        assert_eq!(too_small.scratch.capacity(), 128);
        assert!(PriorTraceWorker::for_reply(usize::MAX, usize::MAX).is_none());
        assert!(PriorTraceWorker::for_reply(MIN_PRIOR, 1).is_none());
    }
}
