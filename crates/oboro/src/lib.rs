//! Public SDK for the Oboro single-matrix reference protocol and LLM protocol components.
//! Use public weights and inputs with the reference prover. Full transcript privacy and
//! whole-model soundness remain research targets.

#![forbid(unsafe_code)]

mod error;
pub use error::{OboroError, PcsError};
pub use oboro_core::observability::{
    AuditEvent, EpochBackend, ObservabilitySink, ProverMetricsSnapshot, ProverStage,
};
pub use oboro_core::redact::Redacted;
pub use oboro_core::{ErrorCode, OboroErrorCode};

pub use oboro_core as core;
#[cfg(feature = "proving")]
pub use oboro_cuda as cuda;
pub use oboro_ir as ir;
pub use oboro_moe as moe;
pub use oboro_pcs as pcs;
#[cfg(feature = "proving")]
pub use oboro_prover as prover;
pub use oboro_verifier as verifier;

pub use oboro_core::{
    ArithmeticProfile, ChallengePhase, Ext12M31, GaussianW6, ObrmHeader, ObroHeader,
    QromWorldBBudget, RegimeFlags, Transcript512, CM31, HALF_M31, M31, M31_PRIME, OBRM_MAGIC,
    OBRO_MAGIC, QM31,
};
pub use oboro_ir::{llama3_1_8b, llama4_maverick_17b_128e, ModelBlueprint};
#[cfg(feature = "proving")]
pub use oboro_prover::{
    commit_model_cached, prove_single_pass, CertifiedModelArtifact, EpochError, MoeStepWitness,
    PrivateStepWitness, ProverError,
};
pub use oboro_verifier::{
    verify_obp_bytes, verify_obp_bytes_with_policy, ObmCertificate, ObpProof, PublicStatement,
    VerificationReport, VerifyError, VerifyPolicy,
};
