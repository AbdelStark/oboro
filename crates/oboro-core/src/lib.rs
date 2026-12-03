//! Core algebraic, transcript, QROM accounting, and binary wire primitives for Oboro (`朧`).

#![forbid(unsafe_code)]

pub mod error;
pub mod field;
pub mod observability;
pub mod redact;
pub mod secret;
pub mod sha512;
pub mod transcript;
pub mod vocabulary;
pub mod wire;

pub use error::{ErrorCode, OboroErrorCode};
pub use field::{
    check_integer_span, Ext12M31, Ext16M31, ExtScalar, ExtensionField, GaussianW6, SpanError, CM31,
    HALF_M31, INV12_M31, INV3_M31, INV45_M31, INV5_M31, M31, M31_PRIME, QM31,
};
pub use observability::{
    AuditEvent, EpochBackend, ObservabilitySink, ProverMetricsSnapshot, ProverStage,
};
pub use redact::{Redacted, ZeroizeOnDrop};
#[cfg(any(test, feature = "deterministic-test-rng"))]
pub use secret::DeterministicTestRng;
pub use secret::{sample_uniform_ext, sample_uniform_m31, EntropyError, EntropySource, OsCsprng};
pub use sha512::{sha512, Sha512};
pub use transcript::{
    ChallengePhase, QromWorldBBudget, Transcript512, TranscriptError, TranscriptStage,
    WORLD_B_C_LIFT, WORLD_B_LOOKUP_BUDGET, WORLD_B_MAX_TOTAL_NUMERATOR, WORLD_B_MIN_SECURITY_BITS,
    WORLD_B_NON_LOOKUP_ROUNDS,
};
pub use vocabulary::Vocabulary;
pub use wire::{
    ArithmeticProfile, ObrmHeader, ObroHeader, PublicStatement, RegimeFlags, WireCursor, WireError,
    WireLimits, OBRM_MAGIC, OBRO_MAGIC, PROTOCOL_VERSION_V1, WIRE_HEADER_LEN,
};
