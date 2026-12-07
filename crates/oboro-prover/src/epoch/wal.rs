//! Version-one journal for one registered root and its generation-zero mask rows.
//! Integers are little-endian. Every hash has a separate header or record domain.
//! The header contains magic, root, P, random journal ID and its 64-byte digest.
//! Each record contains kind, epoch, payload, previous digest and its own digest.
//! A reservation has a zero payload and its digest is the lease token. A completion
//! names a preceding reservation by epoch and records the 64-byte proof digest.

use super::{EpochError, EpochLease, EpochStore};
use oboro_core::{observability::EpochBackend, EntropySource, OsCsprng, Sha512};
use oboro_file_lock::lock_exclusive;
use std::fmt;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

type Digest = [u8; 64];
const MAGIC: &[u8; 8] = b"OBROWAL1";
const HEADER_BYTES: usize = 8 + 64 + 4 + 64 + 64;
const RECORD_BYTES: usize = 1 + 4 + 64 + 64 + 64;
pub(crate) const MAX_EPOCHS: u32 = 64;
const RESERVE: u8 = 1;
const COMPLETE: u8 = 2;
const HEADER_DOMAIN: &[u8] = b"OBORO/epoch-wal/header/v1\0";
const RECORD_DOMAIN: &[u8] = b"OBORO/epoch-wal/record/v1\0";

fn unavailable(detail: &'static str) -> EpochError {
    EpochError::BackendUnavailable {
        backend: "FsWal",
        detail,
    }
}

fn corrupt(reason: &'static str) -> EpochError {
    EpochError::StoreCorrupted { reason }
}

fn digest(domain: &[u8], prefix: &[u8]) -> Digest {
    let mut sha = Sha512::new();
    sha.update(domain);
    sha.update(prefix);
    sha.finalize()
}

fn read_record<const N: usize>(reader: &mut impl Read) -> Result<[u8; N], EpochError> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            corrupt("incomplete epoch journal")
        } else {
            unavailable("cannot read epoch journal")
        }
    })?;
    Ok(bytes)
}

fn metadata(file: &File) -> Result<Metadata, EpochError> {
    file.metadata()
        .map_err(|_| unavailable("cannot inspect epoch journal"))
}

fn same_inode(expected: &Metadata, actual: &Metadata) -> bool {
    expected.dev() == actual.dev() && expected.ino() == actual.ino()
}

fn path_and_parent(path: &Path) -> Result<(PathBuf, File), EpochError> {
    let name = path
        .file_name()
        .ok_or_else(|| unavailable("expected a journal file name"))?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent =
        fs::canonicalize(parent).map_err(|_| unavailable("cannot locate journal directory"))?;
    let directory =
        File::open(&parent).map_err(|_| unavailable("cannot open journal directory"))?;
    Ok((parent.join(name), directory))
}

struct Reservation {
    token: Digest,
    proof: Option<Digest>,
}

struct Replay {
    model_root: Digest,
    limit: u32,
    header_hash: Digest,
    tip: Digest,
    leases: Vec<Reservation>,
}

impl Replay {
    fn read(file: &File) -> Result<Self, EpochError> {
        let length = metadata(file)?.len();
        let body = length
            .checked_sub(HEADER_BYTES as u64)
            .ok_or_else(|| corrupt("incomplete journal header"))?;
        if body % RECORD_BYTES as u64 != 0 {
            return Err(corrupt("incomplete epoch record"));
        }
        let count = body / RECORD_BYTES as u64;
        if count > 2 * u64::from(MAX_EPOCHS) {
            return Err(corrupt("journal exceeds maximum generation size"));
        }
        let mut reader = BufReader::new(file);
        let header = read_record::<HEADER_BYTES>(&mut reader)?;
        let header_hash = digest(HEADER_DOMAIN, &header[..140]);
        if &header[..8] != MAGIC || header[140..] != header_hash {
            return Err(corrupt("invalid epoch journal header"));
        }
        let limit = u32::from_le_bytes(header[72..76].try_into().unwrap());
        if !(1..=MAX_EPOCHS).contains(&limit) || count > 2 * u64::from(limit) {
            return Err(corrupt("invalid epoch journal capacity"));
        }
        let mut state = Self {
            model_root: header[8..72].try_into().unwrap(),
            limit,
            header_hash,
            tip: header_hash,
            leases: Vec::with_capacity(limit as usize),
        };
        for _ in 0..count {
            let bytes = read_record::<RECORD_BYTES>(&mut reader)?;
            state.apply(&bytes)?;
        }
        Ok(state)
    }

    fn apply(&mut self, record: &[u8; RECORD_BYTES]) -> Result<(), EpochError> {
        let next = digest(RECORD_DOMAIN, &record[..133]);
        if record[69..133] != self.tip || record[133..] != next {
            return Err(corrupt("epoch record digest or predecessor mismatch"));
        }
        let index = u32::from_le_bytes(record[1..5].try_into().unwrap());
        let payload = &record[5..69];
        match record[0] {
            RESERVE
                if index as usize == self.leases.len()
                    && index < self.limit
                    && payload == [0; 64] =>
            {
                self.leases.push(Reservation {
                    token: next,
                    proof: None,
                });
            }
            COMPLETE => {
                let item = self
                    .leases
                    .get_mut(index as usize)
                    .ok_or_else(|| corrupt("completion has no reservation"))?;
                if item.proof.is_some() {
                    return Err(corrupt("duplicate completion record"));
                }
                item.proof = Some(payload.try_into().unwrap());
            }
            _ => return Err(corrupt("invalid epoch record or reservation sequence")),
        }
        self.tip = next;
        Ok(())
    }

    fn record(&self, kind: u8, epoch: u32, payload: &Digest) -> ([u8; RECORD_BYTES], Digest) {
        let mut bytes = [0; RECORD_BYTES];
        bytes[0] = kind;
        bytes[1..5].copy_from_slice(&epoch.to_le_bytes());
        bytes[5..69].copy_from_slice(payload);
        bytes[69..133].copy_from_slice(&self.tip);
        let token = digest(RECORD_DOMAIN, &bytes[..133]);
        bytes[133..].copy_from_slice(&token);
        (bytes, token)
    }
}

/// A local crash-only journal for one registered working commitment, with 1 to 64 epochs.
///
/// Designate exactly one authoritative path for that commitment in a trusted, existing
/// directory on a local filesystem supporting advisory locks and durable file and directory
/// sync. All writers must use the same journal. A new journal requires fresh mask rows.
/// The caller controls directory selection and keeps the entry in place. Restoring a
/// coherent disk/VM snapshot also restores this counter; use an external authority when
/// rollback by the host is in scope. A writer with access to the journal can recompute
/// its checksums. The v1 journal accepts only generation zero.
///
/// An append or sync error quarantines the live handle. The operator must stop other
/// processes using the affected medium and establish healthy storage and fresh mask
/// material before serving again. A coherent journal prefix alone cannot establish
/// the durable high-water mark after a hard storage failure.
pub struct FsWalEpochStore {
    path: PathBuf,
    directory: File,
    // This unflocked descriptor pins the inode. Open each operation independently:
    // dup/try_clone would share a flock with other calls on the same store.
    pinned: File,
    header_hash: Digest,
    write_failed: AtomicBool,
}

impl fmt::Debug for FsWalEpochStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FsWalEpochStore").finish_non_exhaustive()
    }
}

impl FsWalEpochStore {
    /// Reads the durable consumed slot count under the journal lock. Pending and
    /// completed reservations both count. This snapshot allocates no new epoch.
    pub fn reservation_progress(&self) -> Result<super::RotationWindow, EpochError> {
        let (file, state) = self.locked_replay()?;
        // A writer could have exited after appending a complete record and before sync.
        self.persist(&file, None)?;
        Ok(super::RotationWindow::from_journal(
            state.header_hash,
            state.model_root,
            state.limit,
            state.leases.len() as u32,
        ))
    }

    /// Exclusively create a previously absent journal. An existing or partially
    /// initialized file is preserved for diagnosis.
    pub fn create(
        model_root: &[u8; 64],
        path: impl AsRef<Path>,
        max_epochs_p: u32,
    ) -> Result<Self, EpochError> {
        if !(1..=MAX_EPOCHS).contains(&max_epochs_p) {
            return Err(EpochError::InvalidLease);
        }
        let mut header = [0; HEADER_BYTES];
        header[..8].copy_from_slice(MAGIC);
        header[8..72].copy_from_slice(model_root);
        header[72..76].copy_from_slice(&max_epochs_p.to_le_bytes());
        OsCsprng::new()
            .and_then(|mut rng| rng.fill_bytes(&mut header[76..140]))
            .map_err(|_| unavailable("cannot generate journal identity"))?;
        let header_hash = digest(HEADER_DOMAIN, &header[..140]);
        header[140..].copy_from_slice(&header_hash);
        let (path, directory) = path_and_parent(path.as_ref())?;
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(|_| unavailable("cannot exclusively create epoch journal"))?;
        lock_exclusive(&file).map_err(|_| unavailable("cannot lock epoch journal"))?;
        file.write_all(&header)
            .map_err(|_| unavailable("cannot write epoch journal header"))?;
        Self::sync(&file, &directory)?;
        Self::pin(path, directory, &file, header_hash)
    }

    /// Reopen and replay an existing journal. A missing file, partial record or
    /// invalid chain fails closed. Reopening never truncates an uncertain suffix.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, EpochError> {
        let (path, directory) = path_and_parent(path.as_ref())?;
        let file = Self::lock_existing(&path)?;
        let state = Replay::read(&file)?;
        Self::sync(&file, &directory)?;
        Self::pin(path, directory, &file, state.header_hash)
    }

    fn pin(
        path: PathBuf,
        directory: File,
        locked: &File,
        header_hash: Digest,
    ) -> Result<Self, EpochError> {
        let pinned = File::open(&path).map_err(|_| unavailable("cannot retain epoch journal"))?;
        if !same_inode(&metadata(locked)?, &metadata(&pinned)?) {
            return Err(corrupt("epoch journal file was replaced"));
        }
        Ok(Self {
            path,
            directory,
            pinned,
            header_hash,
            write_failed: AtomicBool::new(false),
        })
    }

    fn lock_existing(path: &Path) -> Result<File, EpochError> {
        let entry =
            fs::symlink_metadata(path).map_err(|_| unavailable("cannot locate epoch journal"))?;
        if !entry.is_file() {
            return Err(corrupt("epoch journal must be a regular file"));
        }
        let file = OpenOptions::new()
            .read(true)
            .append(true)
            .open(path)
            .map_err(|_| unavailable("cannot open epoch journal"))?;
        lock_exclusive(&file).map_err(|_| unavailable("cannot lock epoch journal"))?;
        let opened = metadata(&file)?;
        let current =
            fs::symlink_metadata(path).map_err(|_| unavailable("cannot locate epoch journal"))?;
        if !same_inode(&entry, &opened) || !same_inode(&current, &opened) {
            return Err(corrupt("epoch journal file was replaced"));
        }
        Ok(file)
    }

    fn locked_replay(&self) -> Result<(File, Replay), EpochError> {
        let file = Self::lock_existing(&self.path)?;
        // An operation waiting on this lock must observe a failed write/sync
        // from the previous holder before it can read or advance this journal.
        if self.write_failed.load(Ordering::Acquire) {
            return Err(unavailable(
                "epoch journal quarantined after a persistence failure",
            ));
        }
        if !same_inode(&metadata(&file)?, &metadata(&self.pinned)?) {
            return Err(corrupt("epoch journal file was replaced"));
        }
        let state = Replay::read(&file)?;
        if state.header_hash != self.header_hash {
            return Err(corrupt("epoch journal identity changed"));
        }
        Ok((file, state))
    }

    fn sync(file: &File, directory: &File) -> Result<(), EpochError> {
        file.sync_all()
            .map_err(|_| unavailable("cannot sync epoch journal"))?;
        directory
            .sync_all()
            .map_err(|_| unavailable("cannot sync epoch journal directory"))
    }

    fn persist(
        &self,
        mut file: &File,
        record: Option<&[u8; RECORD_BYTES]>,
    ) -> Result<(), EpochError> {
        let result = (|| {
            if let Some(record) = record {
                file.write_all(record)
                    .map_err(|_| unavailable("cannot append epoch record"))?;
            }
            Self::sync(file, &self.directory)
        })();
        if result.is_err() {
            self.write_failed.store(true, Ordering::Release);
        }
        result
    }

    fn reserve(
        &self,
        model_root: &Digest,
        max_epochs_p: u32,
        expected: Option<u32>,
    ) -> Result<EpochLease, EpochError> {
        let (file, state) = self.locked_replay()?;
        if model_root != &state.model_root || max_epochs_p != state.limit {
            return Err(EpochError::InvalidLease);
        }
        let epoch_index = state.leases.len() as u32;
        if expected.is_some_and(|wanted| wanted != epoch_index) {
            return Err(EpochError::InvalidLease);
        }
        if epoch_index == state.limit {
            return Err(EpochError::EpochBudgetExhausted {
                generation: 0,
                max_epochs_p,
            });
        }
        let (record, attestation_token) = state.record(RESERVE, epoch_index, &[0; 64]);
        self.persist(&file, Some(&record))?;
        Ok(EpochLease {
            model_root: *model_root,
            generation: 0,
            epoch_index,
            max_epochs_p,
            attestation_token,
        })
    }
}

impl EpochStore for FsWalEpochStore {
    fn backend(&self) -> EpochBackend {
        EpochBackend::FsWal
    }

    fn reserve_next_epoch(
        &self,
        model_root: &Digest,
        max_epochs_p: u32,
    ) -> Result<EpochLease, EpochError> {
        self.reserve(model_root, max_epochs_p, None)
    }

    fn reserve_expected_epoch(
        &self,
        model_root: &Digest,
        max_epochs_p: u32,
        expected: u32,
    ) -> Result<EpochLease, EpochError> {
        self.reserve(model_root, max_epochs_p, Some(expected))
    }

    fn commit_epoch_consumed(
        &self,
        lease: &EpochLease,
        proof_sha512: &Digest,
    ) -> Result<(), EpochError> {
        let (file, state) = self.locked_replay()?;
        let reservation = state
            .leases
            .get(lease.epoch_index as usize)
            .ok_or(EpochError::InvalidLease)?;
        if state.model_root != lease.model_root
            || state.limit != lease.max_epochs_p
            || lease.generation != 0
            || reservation.token != lease.attestation_token
        {
            return Err(EpochError::InvalidLease);
        }
        match &reservation.proof {
            // A confirmed completion or a lost response can be retried on
            // healthy storage. Keep the durability barrier on the retry path.
            Some(existing) if existing == proof_sha512 => self.persist(&file, None),
            Some(_) => Err(EpochError::InvalidLease),
            None => self.persist(
                &file,
                Some(&state.record(COMPLETE, lease.epoch_index, proof_sha512).0),
            ),
        }
    }
}

#[cfg(test)]
mod tests;
