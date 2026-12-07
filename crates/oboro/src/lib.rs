//! Rust SDK for registering, proving and verifying Oboro's public single-matrix fixture.
//!
//! A verifier needs proof bytes, an independently authorized model manifest and the expected
//! statement for this request. [`verify_public_fixture_obp_bytes`] checks the public
//! contraction and sampled openings. [`verify_obp_bytes`] requests confidential verification
//! and currently returns [`VerifyError::ConfidentialProfileUnavailable`]. Applications
//! that only verify can disable default features and select `verifier-only`. The default
//! `proving` feature also exposes the model registration and proving APIs.
//!
//! The following function checks that the statement names the supplied manifest before
//! verifying. A proof truncated to its four-byte magic fails the wire check.
//!
//! ```
//! use oboro::{verify_public_fixture_obp_bytes, ObmCertificate, VerificationReport};
//! use oboro::verifier::{bind_public_matrix_anchor, parse_public_matrix_anchor_json};
//!
//! fn verify_public_matrix(
//!     registered_manifest: &[u8],
//!     expected_statement_json: &[u8],
//!     proof: &[u8],
//! ) -> Result<VerificationReport, Box<dyn std::error::Error>> {
//!     let model = ObmCertificate::from_obm_bytes(registered_manifest)?;
//!     let anchor = parse_public_matrix_anchor_json(expected_statement_json)?;
//!     let expected = bind_public_matrix_anchor(anchor, model)?;
//!     Ok(verify_public_fixture_obp_bytes(&expected, proof)?)
//! }
//! # use oboro::{ArithmeticProfile, PublicStatement, RegimeFlags};
//! # let expected = PublicStatement {
//! #     model: ObmCertificate {
//! #         profile: ArithmeticProfile::ExactCqis12M31WorldB,
//! #         flags: RegimeFlags::default_zk_cached(), model_root: [1; 64],
//! #         rows_j: 16, cols_k: 32, log_cols_c: 6, blowup_bits: 2,
//! #         r_rand: 17, epochs_p: 8, q_open: 872,
//! #     },
//! #     epoch_index: 0, public_io_digest: [2; 64], world_b_numerator: 347_463,
//! # };
//! # let manifest = expected.model.to_obm_bytes()?;
//! # let statement_json = oboro::verifier::encode_public_matrix_statement_json(&expected)?;
//! let error = verify_public_matrix(&manifest, statement_json.as_bytes(), b"OBRO").unwrap_err();
//! assert!(matches!(error.downcast_ref::<oboro::VerifyError>(),
//!     Some(oboro::VerifyError::Wire(oboro::core::WireError::BufferTooShort { actual: 4 }))));
//!
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]

mod error;
#[cfg(not(feature = "simd-sha512"))]
use oboro_core::sha512::ScalarSha512 as PublicWordCompressor;
#[cfg(feature = "simd-sha512")]
use oboro_sha512_simd::RuntimeSha512 as PublicWordCompressor;
#[cfg(feature = "proving")]
pub mod hardware_promotion;
pub mod private_cut_weights;
pub mod private_fraction_masks;
pub mod public_bf16_maverick;
pub mod public_bf16_maverick_model;
pub mod public_bf16_model;
pub mod public_bf16_prefix;
pub mod public_bf16_projection;
pub mod public_bf16_singleton;
pub mod public_cqis;
pub mod public_kv;
pub mod public_lookups;
pub use error::{OboroError, PcsError};
pub use oboro_core::observability::{
    AuditChainError, AuditEvent, EpochBackend, ObservabilitySink, ProverMetricsSnapshot,
    ProverStage, StageStatus,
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
    commit_model_cached, commit_model_stream, prove_public_fixture,
    prove_public_fixture_single_pass, prove_public_fixture_with_backend,
    prove_public_fixture_with_epoch_store, prove_public_fixture_with_observability,
    prove_single_pass, CertifiedModelArtifact, EpochError, EpochLease, EpochStore,
    EpochStorePolicy, MoeStepWitness, PrivateStepWitness, ProverError, PzkIoWitness,
};
#[cfg(all(feature = "proving", any(target_os = "linux", target_os = "macos")))]
pub use oboro_prover::{
    FsWalEpochStore, PreparationStatus, PreparingEpochStore, RotationPreparationKey,
    RotationSupervisor, RotationWindow,
};
#[cfg(feature = "parallel-q44")]
pub use oboro_verifier::verify_obp_bytes_with_policy_sequential;
pub use oboro_verifier::{
    measure_public_fixture_verification, verify_obp_bytes, verify_obp_bytes_with_policy,
    verify_public_fixture_obp_bytes, ObmCertificate, ObpProof, PublicFixtureTimings,
    PublicStatement, VerificationReport, VerifyError, VerifyPolicy,
};
