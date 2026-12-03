use super::*;
use std::os::unix::fs::{symlink, DirBuilderExt};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

const ROOT: Digest = [7; 64];

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "oboro-epoch-journal-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => panic!("cannot create test directory: {e}"),
            }
        }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn explicit_create_and_bound_journal_identity() {
    let dir = TestDir::new();
    let path = dir.file("first");
    assert!(matches!(
        FsWalEpochStore::open(&path),
        Err(EpochError::BackendUnavailable { .. })
    ));
    for cap in [0, 65, u32::MAX] {
        assert!(matches!(
            FsWalEpochStore::create(&ROOT, &path, cap),
            Err(EpochError::InvalidLease)
        ));
        assert!(!path.exists());
    }
    let store = FsWalEpochStore::create(&ROOT, &path, 2).unwrap();
    assert!(matches!(
        FsWalEpochStore::create(&ROOT, &path, 1),
        Err(EpochError::BackendUnavailable { .. })
    ));
    assert_eq!(
        store.reserve_next_epoch(&[1; 64], 2).unwrap_err(),
        EpochError::InvalidLease
    );
    assert_eq!(
        store.reserve_next_epoch(&ROOT, 1).unwrap_err(),
        EpochError::InvalidLease
    );
    let mut lease = store.reserve_next_epoch(&ROOT, 2).unwrap();
    assert_eq!(lease.epoch_index, 0);
    let other = FsWalEpochStore::create(&ROOT, dir.file("other"), 2).unwrap();
    let other_lease = other.reserve_next_epoch(&ROOT, 2).unwrap();
    assert_ne!(lease.attestation_token, other_lease.attestation_token);
    assert_eq!(
        store.commit_epoch_consumed(&other_lease, &[1; 64]),
        Err(EpochError::InvalidLease)
    );
    lease.generation = 1;
    assert_eq!(
        store.commit_epoch_consumed(&lease, &[1; 64]),
        Err(EpochError::InvalidLease)
    );
    lease.generation = 0;
    lease.max_epochs_p = 1;
    assert_eq!(
        store.commit_epoch_consumed(&lease, &[1; 64]),
        Err(EpochError::InvalidLease)
    );
    lease.max_epochs_p = 2;
    lease.epoch_index = 1;
    assert_eq!(
        store.commit_epoch_consumed(&lease, &[1; 64]),
        Err(EpochError::InvalidLease)
    );
    lease.epoch_index = 0;
    lease.model_root = [0; 64];
    assert_eq!(
        store.commit_epoch_consumed(&lease, &[1; 64]),
        Err(EpochError::InvalidLease)
    );
    assert_eq!(
        store.register_rotated_commitment(&ROOT, &[2; 64], &[3; 64]),
        Err(EpochError::RotationUnavailable)
    );
}

#[test]
fn completing_pending_epochs_out_of_order_stays_idempotent_after_reopen() {
    let dir = TestDir::new();
    let path = dir.file("journal");
    let store = FsWalEpochStore::create(&ROOT, &path, 2).unwrap();
    let first = store.reserve_next_epoch(&ROOT, 2).unwrap();
    let second = store.reserve_next_epoch(&ROOT, 2).unwrap();
    store.commit_epoch_consumed(&second, &[2; 64]).unwrap();
    drop(store);
    let reopened = FsWalEpochStore::open(&path).unwrap();
    reopened.commit_epoch_consumed(&first, &[1; 64]).unwrap();
    let full = fs::read(&path).unwrap();
    assert_eq!(full.len(), HEADER_BYTES + 4 * RECORD_BYTES);
    for (lease, proof) in [(&first, [1; 64]), (&second, [2; 64])] {
        reopened.commit_epoch_consumed(lease, &proof).unwrap();
        assert_eq!(
            reopened.commit_epoch_consumed(lease, &[9; 64]),
            Err(EpochError::InvalidLease)
        );
    }
    assert_eq!(
        reopened.reserve_next_epoch(&ROOT, 2),
        Err(EpochError::EpochBudgetExhausted {
            generation: 0,
            max_epochs_p: 2
        })
    );
    assert_eq!(full, fs::read(path).unwrap());
}

#[test]
fn incomplete_or_modified_journals_are_preserved_and_refused() {
    let dir = TestDir::new();
    let path = dir.file("original");
    let store = FsWalEpochStore::create(&ROOT, &path, 1).unwrap();
    let lease = store.reserve_next_epoch(&ROOT, 1).unwrap();
    store.commit_epoch_consumed(&lease, &[8; 64]).unwrap();
    let bytes = fs::read(&path).unwrap();
    let broken = dir.file("broken");
    for cut in [0, HEADER_BYTES - 1, HEADER_BYTES + 1, bytes.len() - 1] {
        fs::write(&broken, &bytes[..cut]).unwrap();
        assert!(matches!(
            FsWalEpochStore::open(&broken),
            Err(EpochError::StoreCorrupted { .. })
        ));
        assert_eq!(fs::read(&broken).unwrap(), &bytes[..cut]);
    }
    for at in [
        0,
        8,
        72,
        76,
        HEADER_BYTES + 5,
        HEADER_BYTES + 69,
        bytes.len() - 1,
    ] {
        let mut modified = bytes.clone();
        modified[at] ^= 1;
        fs::write(&broken, &modified).unwrap();
        assert!(matches!(
            FsWalEpochStore::open(&broken),
            Err(EpochError::StoreCorrupted { .. })
        ));
    }
    for extra in [1, RECORD_BYTES, RECORD_BYTES * 128] {
        let mut too_long = bytes.clone();
        too_long.resize(bytes.len() + extra, 0);
        fs::write(&broken, &too_long).unwrap();
        assert!(matches!(
            FsWalEpochStore::open(&broken),
            Err(EpochError::StoreCorrupted { .. })
        ));
    }
}

#[test]
fn replay_requires_canonical_reserved_payload_and_order() {
    let dir = TestDir::new();
    let path = dir.file("journal");
    let store = FsWalEpochStore::create(&ROOT, &path, 3).unwrap();
    let lease = store.reserve_next_epoch(&ROOT, 3).unwrap();
    store.commit_epoch_consumed(&lease, &[4; 64]).unwrap();
    let (_file, mut state) = store.locked_replay().unwrap();
    // Even with a valid record checksum, the decoded transition must be legal.
    for (kind, index, payload) in [
        (RESERVE, 1, [3; 64]),
        (RESERVE, 0, [0; 64]),
        (RESERVE, 2, [0; 64]),
        (COMPLETE, 0, [4; 64]),
        (COMPLETE, 2, [4; 64]),
        (99, 1, [0; 64]),
    ] {
        let (record, _) = state.record(kind, index, &payload);
        assert!(matches!(
            state.apply(&record),
            Err(EpochError::StoreCorrupted { .. })
        ));
    }
}

#[test]
fn existing_handle_rejects_replaced_inode_and_symbolic_links() {
    let dir = TestDir::new();
    let path = dir.file("journal");
    let store = FsWalEpochStore::create(&ROOT, &path, 2).unwrap();
    store.reserve_next_epoch(&ROOT, 2).unwrap();
    let original = dir.file("original");
    fs::rename(&path, &original).unwrap();
    fs::copy(&original, &path).unwrap();
    assert!(matches!(
        store.reserve_next_epoch(&ROOT, 2),
        Err(EpochError::StoreCorrupted { .. })
    ));
    fs::remove_file(&path).unwrap();
    symlink(original, &path).unwrap();
    assert!(matches!(
        FsWalEpochStore::open(&path),
        Err(EpochError::StoreCorrupted { .. })
    ));
}

#[test]
fn shared_and_independent_handles_serialize_reservations_and_completions() {
    let dir = TestDir::new();
    let path = dir.file("journal");
    let shared = Arc::new(FsWalEpochStore::create(&ROOT, &path, 16).unwrap());
    let ready = Arc::new(Barrier::new(8));
    let workers: Vec<_> = (0..8)
        .map(|id| {
            let store = if id % 2 == 0 {
                Arc::clone(&shared)
            } else {
                Arc::new(FsWalEpochStore::open(&path).unwrap())
            };
            let ready = Arc::clone(&ready);
            thread::spawn(move || {
                ready.wait();
                let first = store.reserve_next_epoch(&ROOT, 16).unwrap();
                let second = store.reserve_next_epoch(&ROOT, 16).unwrap();
                store.commit_epoch_consumed(&second, &[2; 64]).unwrap();
                store.commit_epoch_consumed(&first, &[1; 64]).unwrap();
                [first.epoch_index, second.epoch_index]
            })
        })
        .collect();
    let mut epochs: Vec<_> = workers
        .into_iter()
        .flat_map(|t| t.join().unwrap())
        .collect();
    epochs.sort_unstable();
    assert_eq!(epochs, (0..16).collect::<Vec<_>>());
    assert_eq!(
        fs::metadata(&path).unwrap().len(),
        (HEADER_BYTES + RECORD_BYTES * 32) as u64
    );
    assert_eq!(
        shared.reserve_next_epoch(&ROOT, 16),
        Err(EpochError::EpochBudgetExhausted {
            generation: 0,
            max_epochs_p: 16
        })
    );
}

#[test]
fn failed_write_quarantines_the_handle_for_all_later_operations() {
    let dir = TestDir::new();
    let path = dir.file("journal");
    let store = FsWalEpochStore::create(&ROOT, &path, 2).unwrap();
    let lease = store.reserve_next_epoch(&ROOT, 2).unwrap();
    // Exercise the real failed-write path using the store's read-only inode pin.
    let before = fs::read(&path).unwrap();
    assert!(matches!(
        store.persist(&store.pinned, Some(&[0; RECORD_BYTES])),
        Err(EpochError::BackendUnavailable { .. })
    ));
    for later in [
        store.reserve_next_epoch(&ROOT, 2).map(|_| ()),
        store.commit_epoch_consumed(&lease, &[0; 64]),
    ] {
        assert!(matches!(later, Err(EpochError::BackendUnavailable { .. })));
    }
    assert_eq!(before, fs::read(&path).unwrap());
}

#[test]
fn full_generation_keeps_room_for_all_outstanding_completions() {
    let dir = TestDir::new();
    let path = dir.file("journal");
    let store = FsWalEpochStore::create(&ROOT, &path, MAX_EPOCHS).unwrap();
    let leases: Vec<_> = (0..MAX_EPOCHS)
        .map(|_| store.reserve_next_epoch(&ROOT, MAX_EPOCHS).unwrap())
        .collect();
    for lease in leases.iter().rev() {
        store.commit_epoch_consumed(lease, &[0; 64]).unwrap();
    }
    assert_eq!(
        fs::metadata(&path).unwrap().len(),
        (HEADER_BYTES + RECORD_BYTES * 128) as u64
    );
    let reopened = FsWalEpochStore::open(&path).unwrap();
    reopened
        .commit_epoch_consumed(&leases[0], &[0; 64])
        .unwrap();
    assert_eq!(
        reopened.reserve_next_epoch(&ROOT, MAX_EPOCHS),
        Err(EpochError::EpochBudgetExhausted {
            generation: 0,
            max_epochs_p: MAX_EPOCHS
        })
    );
}

#[test]
fn conditional_reserve_preserves_slots_on_stale_future_or_concurrent_request() {
    let dir = TestDir::new();
    let path = dir.file("journal");
    let store = Arc::new(FsWalEpochStore::create(&ROOT, &path, 3).unwrap());
    assert_eq!(
        store.reserve_expected_epoch(&ROOT, 3, 1),
        Err(EpochError::InvalidLease)
    );
    let ready = Barrier::new(4);
    let won = thread::scope(|scope| {
        let contenders: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    ready.wait();
                    store.reserve_expected_epoch(&ROOT, 3, 0)
                })
            })
            .collect();
        contenders
            .into_iter()
            .map(|worker| match worker.join().unwrap() {
                Ok(lease) => {
                    assert_eq!(lease.epoch_index, 0);
                    1
                }
                Err(EpochError::InvalidLease) => 0,
                other => panic!("unexpected conditional reservation result: {other:?}"),
            })
            .sum::<u32>()
    });
    assert_eq!(won, 1);
    let original = fs::read(&path).unwrap();
    for invalid in [0, 2, u32::MAX] {
        assert_eq!(
            store.reserve_expected_epoch(&ROOT, 3, invalid),
            Err(EpochError::InvalidLease)
        );
    }
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(
        store
            .reserve_expected_epoch(&ROOT, 3, 1)
            .unwrap()
            .epoch_index,
        1
    );
    assert_eq!(store.reserve_next_epoch(&ROOT, 3).unwrap().epoch_index, 2);
}
