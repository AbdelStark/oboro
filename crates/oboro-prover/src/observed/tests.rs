#![cfg(unix)]
use super::*;
use crate::{commit_model_cached, ArithmeticProfile, RegimeFlags};
use oboro_core::observability::AuditChainError;
use oboro_core::ErrorCode;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Mutex,
};

#[derive(Default)]
struct Store {
    next: AtomicU32,
    completed: Mutex<Vec<[u8; 64]>>,
    completion_error: AtomicBool,
}

impl EpochStore for Store {
    fn backend(&self) -> EpochBackend {
        EpochBackend::FsWal
    }
    fn reserve_next_epoch(&self, _: &[u8; 64], _: u32) -> Result<EpochLease, EpochError> {
        panic!("observed prover must compare and reserve the expected epoch")
    }
    fn reserve_expected_epoch(
        &self,
        root: &[u8; 64],
        limit: u32,
        expected: u32,
    ) -> Result<EpochLease, EpochError> {
        self.next
            .compare_exchange(expected, expected + 1, Ordering::SeqCst, Ordering::SeqCst)
            .map_err(|_| EpochError::InvalidLease)?;
        Ok(EpochLease {
            model_root: *root,
            generation: 0,
            epoch_index: expected,
            max_epochs_p: limit,
            attestation_token: [1; 64],
        })
    }
    fn commit_epoch_consumed(&self, _: &EpochLease, digest: &[u8; 64]) -> Result<(), EpochError> {
        if self.completion_error.load(Ordering::SeqCst) {
            return Err(EpochError::BackendUnavailable {
                backend: "test",
                detail: "unconfirmed sync",
            });
        }
        self.completed.lock().unwrap().push(*digest);
        Ok(())
    }
}

type Record = (AuditEvent, Option<[u8; 64]>);

#[derive(Default)]
struct Capture {
    audit: Mutex<Vec<Record>>,
    stages: Mutex<Vec<(ProverStage, StageStatus)>>,
    metrics: Mutex<Vec<ProverMetricsSnapshot>>,
    reject_commit: bool,
    reject_reservation: bool,
}
impl ObservabilitySink for Capture {
    fn on_stage_span(&self, _: ProverStage, _: u64) {
        panic!("no timing envelopes are implemented")
    }
    fn on_metrics(&self, s: &ProverMetricsSnapshot) {
        self.metrics.lock().unwrap().push(s.clone())
    }
    fn on_audit(&self, _: &AuditEvent) {
        panic!("use the fallible observer once per transition")
    }
    fn on_audit_record(&self, e: &AuditEvent, d: Option<[u8; 64]>) -> Result<(), AuditChainError> {
        if (self.reject_commit && matches!(e, AuditEvent::EpochCommitted { .. }))
            || (self.reject_reservation && matches!(e, AuditEvent::EpochReserved { .. }))
        {
            return Err(AuditChainError::Io(std::io::ErrorKind::BrokenPipe));
        }
        self.audit.lock().unwrap().push((*e, d));
        Ok(())
    }
    fn on_stage_status(&self, s: ProverStage, status: StageStatus) {
        self.stages.lock().unwrap().push((s, status));
    }
}

fn fixture() -> (CertifiedModelArtifact, PublicStatement, PrivateStepWitness) {
    let model = commit_model_cached(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::default_zk_cached(),
        vec![7; 8 * 16],
        8,
        16,
        5,
        2,
        9,
        8,
        871,
    )
    .unwrap();
    let statement = PublicStatement {
        model: model.certificate.clone(),
        epoch_index: 0,
        public_io_digest: sha512(b"public input"),
        world_b_numerator: 347_463,
    };
    (
        model,
        statement,
        PrivateStepWitness {
            activations_i16: vec![0; 16],
            moe_router: None,
        },
    )
}

#[test]
fn public_proofs_report_fixed_stage_shape_and_measured_transport_length() {
    let (model, mut stmt, mut witness) = fixture();
    let store = Store::default();
    let mut previous = None;
    for epoch_index in 0..2 {
        stmt.epoch_index = epoch_index;
        witness
            .activations_i16
            .fill(if epoch_index == 0 { 0 } else { -1234 });
        let sink = Capture::default();
        let proof = prove_public_fixture_with_observability(
            &model,
            &stmt,
            &witness,
            &store,
            EpochStorePolicy::AllowLocalEpochWal,
            &sink,
        )
        .unwrap();
        let metrics = sink.metrics.lock().unwrap();
        assert_eq!(metrics.len(), 1);
        let snap = &metrics[0];
        assert_eq!(snap.session_id_hex_opt(), None);
        assert_eq!(snap.proof_bytes(), proof.len());
        assert_eq!(snap.model_root_prefix(), model.certificate.model_root[..8]);
        assert_eq!(snap.world_b_margin(), Some(520191 - 347463));
        assert_eq!(snap.batch_size(), 1);
        assert_eq!(snap.epoch_index(), u64::from(epoch_index));
        assert_eq!(snap.epoch_remaining_in_window(), 7 - epoch_index);
        assert_eq!(
            (
                snap.stage_durations_us(),
                snap.peak_hbm_bytes_per_gpu(),
                snap.host_qcol_dma_bytes()
            ),
            (None, None, None)
        );

        let records = sink.audit.lock().unwrap();
        assert_eq!(records.len(), 2);
        let prefix = snap.model_root_prefix();
        let i = u64::from(epoch_index);
        assert_eq!(
            records[0],
            (
                AuditEvent::EpochReserved {
                    model_root_prefix: prefix,
                    epoch_index: i,
                    backend: EpochBackend::FsWal
                },
                None
            )
        );
        let digest = sha512(&proof);
        assert_eq!(
            records[1],
            (
                AuditEvent::EpochCommitted {
                    model_root_prefix: prefix,
                    epoch_index: i
                },
                Some(digest)
            )
        );
        assert_eq!(
            store.completed.lock().unwrap()[epoch_index as usize],
            digest
        );

        let stages = sink.stages.into_inner().unwrap();
        assert_eq!(stages.len(), 10);
        for ((stage, status), expected) in stages.iter().zip(ProverStage::ALL) {
            assert_eq!(stage, &expected);
            let applicable = matches!(
                expected,
                ProverStage::IntakeAndTranscriptInit
                    | ProverStage::Phase1WitnessCommit
                    | ProverStage::SinglePassWeightGemv
                    | ProverStage::CoupledPcsOpeningAndQ44
                    | ProverStage::SerializationAndEpochCommit
            );
            assert_eq!(*status == StageStatus::Executed, applicable);
        }
        if let Some(first) = previous {
            assert_eq!(first, stages);
        }
        previous = Some(stages);
    }
}

#[test]
fn pre_reservation_refusal_pre_completion_burn_and_uncertain_ack_are_distinct() {
    let (model, mut stmt, witness) = fixture();
    let store = Store::default();
    let allow = EpochStorePolicy::AllowLocalEpochWal;
    let run = |s: &PublicStatement, w: &PrivateStepWitness, policy, sink: &Capture| {
        prove_public_fixture_with_observability(&model, s, w, &store, policy, sink)
    };
    let rejected = Capture::default();
    let e = run(&stmt, &witness, EpochStorePolicy::default(), &rejected).unwrap_err();
    assert_eq!(
        rejected.audit.into_inner().unwrap(),
        [(
            AuditEvent::SecurityPolicyRejected {
                code: e.code(),
                stage: ProverStage::IntakeAndTranscriptInit
            },
            None
        )]
    );
    assert_eq!(store.next.load(Ordering::SeqCst), 0);

    let aborted = Capture::default();
    let invalid = PrivateStepWitness {
        activations_i16: vec![],
        moe_router: None,
    };
    assert_eq!(
        run(&stmt, &invalid, allow, &aborted).unwrap_err().code(),
        ErrorCode::PRVR_003
    );
    assert!(matches!(
        aborted.audit.into_inner().unwrap().as_slice(),
        [
            (AuditEvent::EpochReserved { .. }, None),
            (
                AuditEvent::EpochAbortedAndBurned {
                    epoch_index: 0,
                    code: ErrorCode::PRVR_003,
                    ..
                },
                None
            )
        ]
    ));
    assert!(aborted.metrics.into_inner().unwrap().is_empty());
    assert!(aborted.stages.into_inner().unwrap().is_empty());

    stmt.epoch_index = 1;
    let unconfirmed = Capture::default();
    store.completion_error.store(true, Ordering::SeqCst);
    assert_eq!(
        run(&stmt, &witness, allow, &unconfirmed)
            .unwrap_err()
            .code(),
        ErrorCode::EPCH_004
    );
    assert!(matches!(
        unconfirmed.audit.into_inner().unwrap().as_slice(),
        [
            (AuditEvent::EpochReserved { .. }, None),
            (
                AuditEvent::SecurityPolicyRejected {
                    code: ErrorCode::EPCH_004,
                    stage: ProverStage::SerializationAndEpochCommit
                },
                None
            )
        ]
    ));
    assert!(unconfirmed.stages.into_inner().unwrap().is_empty());
    assert!(store.completed.lock().unwrap().is_empty());

    stmt.epoch_index = 2;
    store.completion_error.store(false, Ordering::SeqCst);
    let failed_log = Capture {
        reject_commit: true,
        ..Capture::default()
    };
    assert!(matches!(
        run(&stmt, &witness, allow, &failed_log),
        Err(ProverError::Audit(AuditChainError::Io(_)))
    ));
    assert_eq!(store.completed.lock().unwrap().len(), 1);
    assert!(failed_log.metrics.into_inner().unwrap().is_empty());
    stmt.epoch_index = 3;
    let failed_reservation_log = Capture {
        reject_reservation: true,
        ..Capture::default()
    };
    // A malformed witness would fail further downstream. Reservation audit
    // acknowledgement is required first, and its failure still spends this slot.
    assert_eq!(
        run(&stmt, &invalid, allow, &failed_reservation_log)
            .unwrap_err()
            .code(),
        ErrorCode::AUDT_002
    );
    assert_eq!(store.next.load(Ordering::SeqCst), 4);
    assert_eq!(store.completed.lock().unwrap().len(), 1);
    assert!(failed_reservation_log
        .metrics
        .into_inner()
        .unwrap()
        .is_empty());
}
