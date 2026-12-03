//! Synchronous observation of the public, epoch-reserved single-matrix relation.

use super::{
    prove_public_fixture_recording, CertifiedModelArtifact, EpochError, EpochLease, EpochStore,
    EpochStorePolicy, PrivateStepWitness, ProverError, PublicStatement, VerifyError,
};
use oboro_core::observability::{
    AuditEvent, EpochBackend, ObservabilitySink, ProverMetricsSnapshot, ProverStage, StageStatus,
};
use oboro_core::{sha512, OboroErrorCode};

/// Prove the public fixture using the same store and numerical policy as
/// [`crate::prove_public_fixture_with_epoch_store`]. The observer receives each
/// durable epoch transition synchronously. An observer error withholds the proof,
/// including after store completion. All reserved slots stay spent.
///
/// Successful calls deliver the public metrics and all ten stage dispositions
/// together after completion. The API reads no clock and measures no GPU counters.
pub fn prove_public_fixture_with_observability(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
    store: &dyn EpochStore,
    policy: EpochStorePolicy,
    sink: &dyn ObservabilitySink,
) -> Result<Vec<u8>, ProverError> {
    prove_checked(model, stmt, witness, store, policy, Some(sink))
}

fn reserve(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    store: &dyn EpochStore,
    policy: EpochStorePolicy,
    backend: EpochBackend,
) -> Result<EpochLease, EpochError> {
    policy.check(backend)?;
    let cert = &model.certificate;
    if &stmt.model != cert || model.merkle_tree.root() != cert.model_root {
        return Err(EpochError::InvalidLease);
    }
    if stmt.epoch_index >= cert.epochs_p {
        return Err(EpochError::EpochBudgetExhausted {
            generation: 0,
            max_epochs_p: cert.epochs_p,
        });
    }
    let lease = store.reserve_expected_epoch(&cert.model_root, cert.epochs_p, stmt.epoch_index)?;
    if lease.model_root != cert.model_root
        || lease.generation != 0
        || lease.max_epochs_p != cert.epochs_p
        || lease.epoch_index != stmt.epoch_index
    {
        return Err(EpochError::InvalidLease);
    }
    Ok(lease)
}

pub(super) fn prove_checked(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
    store: &dyn EpochStore,
    policy: EpochStorePolicy,
    sink: Option<&dyn ObservabilitySink>,
) -> Result<Vec<u8>, ProverError> {
    let audit = |event, digest| {
        if let Some(sink) = sink {
            sink.on_audit_record(&event, digest)
                .map_err(ProverError::Audit)?;
        }
        Ok::<(), ProverError>(())
    };
    let backend = store.backend();
    let lease = match reserve(model, stmt, store, policy, backend) {
        Ok(lease) => lease,
        Err(e) => {
            audit(
                AuditEvent::SecurityPolicyRejected {
                    code: e.code(),
                    stage: ProverStage::IntakeAndTranscriptInit,
                },
                None,
            )?;
            return Err(e.into());
        }
    };
    let mut model_root_prefix = [0; 8];
    model_root_prefix.copy_from_slice(&lease.model_root[..8]);
    let epoch_index = u64::from(lease.epoch_index);
    audit(
        AuditEvent::EpochReserved {
            model_root_prefix,
            epoch_index,
            backend,
        },
        None,
    )?;

    let mut stages = [StageStatus::NotApplicable; 10];
    let prepared = prove_public_fixture_recording(
        model,
        stmt,
        witness,
        &oboro_cuda::CpuReferenceGpuBackend,
        |stage| {
            stages[stage as usize] = StageStatus::Executed;
        },
    )
    .and_then(|proof| {
        let metrics = sink
            .map(|_| {
                ProverMetricsSnapshot::from_public_matrix(
                    stmt,
                    &proof,
                    &lease.model_root,
                    stmt.model.flags,
                    lease.max_epochs_p,
                )
            })
            .transpose()
            .map_err(VerifyError::Wire)?;
        Ok((proof, metrics))
    });
    let (proof, metrics) = match prepared {
        Ok(result) => result,
        Err(e) => {
            audit(
                AuditEvent::EpochAbortedAndBurned {
                    model_root_prefix,
                    epoch_index,
                    code: e.code(),
                },
                None,
            )?;
            return Err(e);
        }
    };
    let digest = sha512(&proof);
    if let Err(e) = store.commit_epoch_consumed(&lease, &digest) {
        // The record may have been written before a sync/acknowledgement error.
        // We cannot attest either successful completion or a pre-completion abort.
        audit(
            AuditEvent::SecurityPolicyRejected {
                code: e.code(),
                stage: ProverStage::SerializationAndEpochCommit,
            },
            None,
        )?;
        return Err(e.into());
    }
    audit(
        AuditEvent::EpochCommitted {
            model_root_prefix,
            epoch_index,
        },
        Some(digest),
    )?;
    if let (Some(sink), Some(metrics)) = (sink, metrics) {
        stages[ProverStage::SerializationAndEpochCommit as usize] = StageStatus::Executed;
        for stage in ProverStage::ALL {
            sink.on_stage_status(stage, stages[stage as usize]);
        }
        metrics.emit(sink);
    }
    Ok(proof)
}

#[cfg(test)]
mod tests;
