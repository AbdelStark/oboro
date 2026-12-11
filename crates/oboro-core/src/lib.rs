//! Field arithmetic, SHA-512 Fiat–Shamir transcripts and binary wire types shared by
//! Oboro's prover and verifier. [`M31`] represents canonical residues modulo `2^31 − 1`.
//! Use [`check_integer_span`] on the worst-case residual of an integer constraint before
//! interpreting its field equation as an integer identity.
//!
//! [`Transcript512`] binds the header, commitments and challenges in protocol order.
//! For example, the lookup phase takes its expected number of pushforward roots from the
//! public relation. Here the relation requires one. The root bytes below are public
//! example values.
//!
//! ```
//! use oboro_core::{ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags,
//!                  Transcript512, TranscriptError};
//!
//! let mut transcript = Transcript512::new(b"example-lookup");
//! let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB,
//!                              RegimeFlags::default_zk_cached(), 0);
//! transcript.absorb_wire_header(&header.encode())?;
//! transcript.absorb_phase1_root(b"witness", &[1; 64])?;
//! transcript.begin_lookup_phase(&[2; 64], 1)?;
//! assert!(matches!(transcript.squeeze_lookup_challenge::<Ext12M31>(b"alpha"),
//!                  Err(TranscriptError::IncompletePushforwardRoots { remaining: 1 })));
//! transcript.absorb_phase2_lookup_root(b"pushforward", &[3; 64])?;
//! let _alpha = transcript.squeeze_lookup_challenge::<Ext12M31>(b"alpha")?;
//! # Ok::<(), TranscriptError>(())
//! ```
//!
//! [`QromWorldBBudget`] evaluates the numerical bound for a supplied round numerator,
//! PCS error and lifting factor. The protocol must justify those inputs independently.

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
    check_integer_span, Ext12M31, Ext16M31, ExtScalar, ExtSlice, ExtSliceMut, ExtVecMut,
    ExtensionField, GaussianW6, SpanError, CM31, HALF_M31, INV12_M31, INV3_M31, INV45_M31,
    INV5_M31, M31, M31_PRIME, QM31,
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
