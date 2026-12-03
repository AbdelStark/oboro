//! Verify burn-on-crash through the public host store on its supported platforms.
use oboro::prover::{EpochError, EpochStore, EpochStorePolicy, FsWalEpochStore};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::process::{self, Command};

#[test]
fn nc16_epoch_reservation_survives_abrupt_prover_exit() {
    const CHILD: &str = "OBORO_NC16_CRASH_JOURNAL";
    const ROOT: [u8; 64] = [41; 64];
    if let Some(path) = std::env::var_os(CHILD) {
        let store = FsWalEpochStore::open(path).unwrap();
        let lease = store.reserve_next_epoch(&ROOT, 2).unwrap();
        assert_eq!(lease.epoch_index, 0);
        // Bypass destructors and commit_epoch_consumed.
        process::exit(42);
    }

    let dir = std::env::temp_dir().join(format!("oboro-nc16-crash-{}", process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("epochs.wal");
    let store = FsWalEpochStore::create(&ROOT, &path, 2).unwrap();
    assert_eq!(
        EpochStorePolicy::default().check(store.backend()),
        Err(EpochError::LocalWalNotAllowed)
    );
    drop(store);
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "epoch_persistence::nc16_epoch_reservation_survives_abrupt_prover_exit",
        ])
        .env(CHILD, &path)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(42));
    let store = FsWalEpochStore::open(&path).unwrap();
    let next = store.reserve_next_epoch(&ROOT, 2).unwrap();
    assert_eq!(next.epoch_index, 1);
    store.commit_epoch_consumed(&next, &[7; 64]).unwrap();
    assert!(matches!(
        store.reserve_next_epoch(&ROOT, 2),
        Err(EpochError::EpochBudgetExhausted { .. })
    ));
    drop(store);

    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    let mut last = [0];
    file.read_exact(&mut last).unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    file.write_all(&[last[0] ^ 1]).unwrap();
    file.sync_all().unwrap();
    drop(file);
    assert!(matches!(
        FsWalEpochStore::open(&path),
        Err(EpochError::StoreCorrupted { .. })
    ));
    fs::remove_dir_all(dir).unwrap();
}
