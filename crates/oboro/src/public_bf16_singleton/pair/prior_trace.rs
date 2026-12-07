//! Hash the public history concurrently with attention reading that same history.
use super::KeyValue;
use crate::public_bf16_singleton::{emit_words, trace_header, trace_row};
use oboro_core::Sha512;
use oboro_ir::native_fp::NativeFpError;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

// Each registered layer needs at most 4.25 MB of canonical KV. Cap both the
// per-layer and complete graph cache; keep short hashes on the calling thread.
const MIN_PRIOR: usize = 64;
const MIN_HANDOFF_BYTES: usize = 2 * 1024 * 1024;
const MAX_ALL_LAYERS: usize = 144 * 1024 * 1024;
const MAX_SNAPSHOT: usize = 8 * 1024 * 1024;
const KEY: &[u8] = b"prior-key";
const VALUE: &[u8] = b"prior-value";
const PAIR_HEADER: usize = 32 + KEY.len() + VALUE.len();
type Job = (Sha512, Vec<u8>);

pub(crate) struct PriorTraceWorker {
    work: Option<SyncSender<Job>>,
    done: Receiver<Job>,
    join: Option<JoinHandle<()>>,
    pub(super) capacity: usize,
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
        let size = positions.checked_mul(per_pair)?;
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
            capacity,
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

/// A graph owns this derived view of its authenticated numeric history. The
/// cache is never decoded from proof bytes or included in a checkpoint.
pub(in crate::public_bf16_singleton) struct FramedHistory {
    pub(super) layers: Vec<Vec<u8>>,
    capacity: usize,
}

impl FramedHistory {
    pub(super) fn from_history(history: &[Vec<KeyValue>], capacity: usize) -> Option<Self> {
        if capacity > MAX_SNAPSHOT || capacity.checked_mul(history.len())? > MAX_ALL_LAYERS {
            return None;
        }
        let mut layers = Vec::with_capacity(history.len());
        for rows in history {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(capacity).ok()?;
            for kv in rows {
                append_row(&mut bytes, kv, capacity)?;
            }
            layers.push(bytes);
        }
        Some(Self { layers, capacity })
    }

    pub(super) fn append(&mut self, pending: &[KeyValue]) -> Option<()> {
        for (bytes, row) in self.layers.iter_mut().zip(pending) {
            append_row(bytes, row, self.capacity)?;
        }
        Some(())
    }
}

fn append_row(bytes: &mut Vec<u8>, kv: &KeyValue, capacity: usize) -> Option<()> {
    let count = kv
        .key
        .len()
        .checked_add(kv.value.len())?
        .checked_mul(2)?
        .checked_add(PAIR_HEADER)?;
    if bytes.len().checked_add(count)? > capacity {
        return None;
    }
    for (role, words) in [(KEY, &kv.key), (VALUE, &kv.value)] {
        trace_header(role, words.len(), |part| bytes.extend_from_slice(part));
        emit_words(words, |part| bytes.extend_from_slice(part));
    }
    Some(())
}

pub(super) fn with_prior<T>(
    worker: Option<&mut PriorTraceWorker>,
    framed: Option<&mut Vec<u8>>,
    trace: &mut Sha512,
    prior: &[KeyValue],
    compute: impl FnOnce() -> Result<T, NativeFpError>,
) -> Result<T, NativeFpError> {
    let Some(bytes) = framed else {
        for kv in prior {
            trace_row(trace, KEY, &kv.key);
            trace_row(trace, VALUE, &kv.value);
        }
        return compute();
    };
    let Some(worker) = worker.filter(|_| bytes.len() >= MIN_HANDOFF_BYTES) else {
        trace.update_with::<crate::PublicWordCompressor>(bytes);
        return compute();
    };
    // Only the worker accesses this layer's canonical bytes until the result
    // returns. Attention concurrently reads its own authenticated numeric rows.
    worker
        .work
        .as_ref()
        .expect("live trace worker")
        .send((std::mem::take(trace), std::mem::take(bytes)))
        .map_err(|_| NativeFpError::ClaimMismatch)?;
    let result = compute();
    (*trace, *bytes) = worker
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
        let mut worker = PriorTraceWorker::start(4 * 1024 * 1024).unwrap();
        let rows: Vec<_> = (0..MIN_PRIOR + 3)
            .map(|p| KeyValue {
                key: (0..8192)
                    .map(|q| ((p * 19 + q * 103) ^ 0x8021) as u16)
                    .collect(),
                value: (0..8192)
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
            let mut framed =
                FramedHistory::from_history(&[rows[..n].to_vec()], worker.capacity).unwrap();
            assert_eq!(
                with_prior(
                    Some(&mut worker),
                    Some(&mut framed.layers[0]),
                    &mut actual,
                    &rows[..n],
                    || expected
                ),
                expected
            );
            reference.update(b"next-role");
            actual.update(b"next-role");
            assert_eq!(actual.finalize(), reference.finalize());
        }
        assert!(FramedHistory::from_history(&[rows], 128).is_none());
        assert!(FramedHistory::from_history(&[], usize::MAX).is_none());
        assert!(PriorTraceWorker::for_reply(usize::MAX, usize::MAX).is_none());
        assert!(PriorTraceWorker::for_reply(MIN_PRIOR, 1).is_none());
    }
}
