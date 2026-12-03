use super::*;
use crate::epoch::{EpochStore, FsWalEpochStore};
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("oboro-prepare-{}-{id}", std::process::id()));
            match fs::DirBuilder::new().mode(0o700).create(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => panic!("cannot create test directory: {e}"),
            }
        }
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn outcome(
    poll: impl Fn() -> Result<PreparationStatus, EpochError>,
) -> Result<PreparationStatus, EpochError> {
    let start = Instant::now();
    loop {
        let status = poll()?;
        if status != PreparationStatus::InFlight {
            return Ok(status);
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "worker did not finish"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn committed_candidate_from_real_weights_never_unlocks_an_exhausted_journal() {
    use crate::{
        commit_model_cached, prove_public_fixture_with_epoch_store, EpochStorePolicy,
        PrivateStepWitness,
    };
    use oboro_core::{ArithmeticProfile, RegimeFlags};
    use oboro_pcs::wire::{SingleMatrixProof, SingleMatrixStatement};

    // Both registrations use the same public matrix and independently sampled
    // masks and salts. The host can prepare a candidate while old epochs finish.
    let register = || {
        commit_model_cached(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            vec![7; 8 * 16],
            8,
            16,
            5,
            2,
            9,
            64,
            1024,
        )
        .unwrap()
    };
    let model = register();
    let root = model.certificate.model_root;
    let dir = TestDir::new();
    let journal = FsWalEpochStore::create(&root, dir.0.join("journal"), WINDOW).unwrap();
    let reader = FsWalEpochStore::open(dir.0.join("journal")).unwrap();
    let initial = journal.reservation_progress().unwrap();
    assert_eq!(
        (
            *initial.model_root(),
            initial.generation(),
            initial.capacity()
        ),
        (root, 0, 64)
    );
    let (send, received) = mpsc::channel();
    let (started, worker_started) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let gate = Mutex::new(gate);
    let journal = journal
        .with_rotation_preparation(move |key| {
            started.send(()).unwrap();
            gate.lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10))
                .unwrap();
            send.send((key, register())).unwrap();
            Ok(())
        })
        .unwrap();
    assert_eq!(
        journal.poll_preparation().unwrap(),
        PreparationStatus::NotDue
    );
    for next in 0..55 {
        journal.reserve_expected_epoch(&root, WINDOW, next).unwrap();
    }
    let before = reader.reservation_progress().unwrap();
    assert_eq!(before.remaining(), 9);
    assert_eq!(
        journal.poll_preparation().unwrap(),
        PreparationStatus::NotDue
    );
    let statement = SingleMatrixStatement {
        model: model.certificate.clone(),
        epoch_index: 55,
        public_io_digest: [42; 64],
        world_b_numerator: 347_463,
    };
    let witness = PrivateStepWitness {
        activations_i16: vec![3; 16],
        moe_router: None,
    };
    let proof = prove_public_fixture_with_epoch_store(
        &model,
        &statement,
        &witness,
        &journal,
        EpochStorePolicy::AllowLocalEpochWal,
    )
    .unwrap();
    assert_eq!(
        SingleMatrixProof::from_obp_bytes(&proof, true)
            .unwrap()
            .anchor
            .epoch,
        55
    );
    // The proof returned while the candidate worker is gated. Its own reservation
    // had to start that worker, before any subsequent reservation or poll.
    worker_started
        .recv_timeout(Duration::from_secs(10))
        .unwrap();
    let due = reader.reservation_progress().unwrap();
    assert_eq!((due.reserved(), due.remaining()), (56, 8));
    thread::scope(|scope| {
        for _ in 0..12 {
            scope.spawn(|| {
                assert_eq!(
                    journal.poll_preparation().unwrap(),
                    PreparationStatus::InFlight
                );
            });
        }
    });
    journal.reserve_expected_epoch(&root, WINDOW, 56).unwrap();
    assert_eq!(
        journal.poll_preparation().unwrap(),
        PreparationStatus::InFlight,
    );
    release.send(()).unwrap();
    let (key, candidate) = received.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(
        key,
        RotationPreparationKey {
            model_root: root,
            next_generation: 1
        }
    );
    assert_eq!(candidate.weights_s8, model.weights_s8);
    assert_eq!(
        candidate.merkle_tree.root(),
        candidate.certificate.model_root
    );
    assert_ne!(candidate.certificate.model_root, root);
    assert!(candidate.certificate.to_obm_bytes().is_ok());
    assert_eq!(
        outcome(|| journal.poll_preparation()).unwrap(),
        PreparationStatus::Prepared
    );
    for next in 57..WINDOW {
        journal.reserve_expected_epoch(&root, WINDOW, next).unwrap();
    }
    assert_eq!(reader.reservation_progress().unwrap().remaining(), 0);
    assert!(matches!(
        journal.reserve_next_epoch(&root, WINDOW),
        Err(EpochError::EpochBudgetExhausted { .. })
    ));
    assert!(matches!(
        journal.reserve_expected_epoch(&candidate.certificate.model_root, WINDOW, 0),
        Err(EpochError::InvalidLease)
    ));
    assert!(matches!(
        received.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
}

#[test]
fn failed_preparation_is_reported_separately_from_durable_leases() {
    let dir = TestDir::new();
    let root = [1; 64];
    let journal = FsWalEpochStore::create(&root, dir.0.join("journal"), WINDOW).unwrap();
    for _ in 0..55 {
        journal.reserve_next_epoch(&root, WINDOW).unwrap();
    }
    let store = journal
        .with_rotation_preparation(|_| Err(EpochError::RotationUnavailable))
        .unwrap();
    let first = store.reserve_next_epoch(&root, WINDOW).unwrap();
    assert_eq!(first.epoch_index, 55);
    let second = store.reserve_expected_epoch(&root, WINDOW, 56).unwrap();
    assert_eq!(second.epoch_index, 56);
    assert_eq!(
        outcome(|| store.poll_preparation()),
        Err(EpochError::RotationUnavailable)
    );
    store.commit_epoch_consumed(&first, &[9; 64]).unwrap();
    store.commit_epoch_consumed(&second, &[8; 64]).unwrap();
    assert_eq!(
        store.reserve_next_epoch(&root, WINDOW).unwrap().epoch_index,
        57
    );
}

#[test]
fn restart_and_retry_share_key_and_bind_the_observed_journal() {
    let dir = TestDir::new();
    let root = [0x33; 64];
    let path = dir.0.join("journal");
    let journal = FsWalEpochStore::create(&root, &path, WINDOW).unwrap();
    let old = journal.reservation_progress().unwrap();
    for _ in 0..60 {
        journal.reserve_next_epoch(&root, WINDOW).unwrap();
    }
    let calls = AtomicUsize::new(0);
    let (keys, seen) = mpsc::channel();
    let supervisor =
        RotationSupervisor::start(journal.reservation_progress().unwrap(), move |key| {
            keys.send(key).unwrap();
            if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                Err(EpochError::RotationUnavailable)
            } else {
                Ok(())
            }
        })
        .unwrap();
    assert_eq!(
        outcome(|| supervisor.observe(old)),
        Err(EpochError::RotationUnavailable)
    );
    assert_eq!(
        outcome(|| supervisor.observe(old)).unwrap(),
        PreparationStatus::Prepared
    );
    let first = seen.recv().unwrap();
    assert_eq!(seen.recv().unwrap(), first);
    let unrelated = FsWalEpochStore::create(&root, dir.0.join("another"), WINDOW).unwrap();
    assert_eq!(
        supervisor.observe(unrelated.reservation_progress().unwrap()),
        Err(EpochError::InvalidLease)
    );
    let shorter = FsWalEpochStore::create(&root, dir.0.join("short"), 4).unwrap();
    assert!(matches!(
        RotationSupervisor::start(shorter.reservation_progress().unwrap(), |_| Ok(())),
        Err(EpochError::InvalidLease)
    ));
    drop(supervisor);
    drop(journal);
    let reopened = FsWalEpochStore::open(path)
        .unwrap()
        .reservation_progress()
        .unwrap();
    let restarted = RotationSupervisor::start(reopened, move |key| {
        assert_eq!(key, first);
        Ok(())
    })
    .unwrap();
    assert_eq!(
        outcome(|| restarted.observe(reopened)).unwrap(),
        PreparationStatus::Prepared
    );
}
