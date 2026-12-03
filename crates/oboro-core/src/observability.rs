//! Public proof metadata for RFC-0012 observability sinks.
//!
//! The snapshot projection reads the request count and public header fields. IO
//! descriptors, routing data, activations, and prover randomness stay outside
//! the telemetry schema. Constructing or emitting a snapshot reads no clock.

use crate::{
    ArithmeticProfile, ErrorCode, ObroHeader, PublicStatement, RegimeFlags, WireError, WireLimits,
    PROTOCOL_VERSION_V1, WIRE_HEADER_LEN, WORLD_B_MAX_TOTAL_NUMERATOR,
};
use core::fmt::Write;

mod audit_chain;
mod public_matrix;
pub use audit_chain::{
    verify_audit_chain, AuditChainError, AuditChainWriter, AuditCheckpoint, AuditContext,
};
pub use public_matrix::StageStatus;

/// Public pipeline stage names shared by sinks and audit records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProverStage {
    IntakeAndTranscriptInit,
    ForwardTraceCapture,
    Phase1WitnessCommit,
    Phase2LookupCommit,
    VocabAndMoeSumcheck,
    AttentionAndKvRollover,
    SinglePassWeightGemv,
    BdtGkrNonlinearProof,
    CoupledPcsOpeningAndQ44,
    SerializationAndEpochCommit,
}

/// RFC-0012 backend identifiers for epoch audit records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochBackend {
    FsWal,
    TpmNv,
    ExternalLog,
}

/// Audit data uses fixed-width commitment prefixes, public counters and registry codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditEvent {
    EpochReserved {
        model_root_prefix: [u8; 8],
        epoch_index: u64,
        backend: EpochBackend,
    },
    EpochCommitted {
        model_root_prefix: [u8; 8],
        epoch_index: u64,
    },
    EpochAbortedAndBurned {
        model_root_prefix: [u8; 8],
        epoch_index: u64,
        code: ErrorCode,
    },
    RollingCommitmentRotated {
        old_root_prefix: [u8; 8],
        new_root_prefix: [u8; 8],
        window_index: u64,
    },
    SecurityPolicyRejected {
        code: ErrorCode,
        stage: ProverStage,
    },
}

/// The allowlisted projection of a public statement and manifest for a single proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProverMetricsSnapshot {
    session_id_hex: Option<String>,
    model_root_prefix: [u8; 8],
    profile: ArithmeticProfile,
    flags: RegimeFlags,
    batch_size: u16,
    epoch_index: u64,
    epoch_remaining_in_window: u32,
    world_b_numerator: u64,
    world_b_margin: Option<u64>,
    proof_bytes: usize,
}

impl ProverMetricsSnapshot {
    /// Projects public metadata after checking header, batch, regime and epoch bounds.
    /// The caller obtains `model_root` and `epochs_in_window` from its authenticated
    /// model manifest. The proof size comes from the header declaration. Authenticating
    /// the statement and checking the complete proof bytes belong to the verifier.
    pub fn from_public_statement(
        statement: &PublicStatement,
        header: &ObroHeader,
        model_root: &[u8; 64],
        epochs_in_window: u32,
    ) -> Result<Self, WireError> {
        if header.version != PROTOCOL_VERSION_V1 {
            return Err(WireError::UnsupportedVersion {
                version: header.version,
            });
        }
        if !header.flags.contains(RegimeFlags::ZK_TV0) {
            return Err(WireError::MissingMandatoryZkTv0Flag);
        }
        let limits = WireLimits::default();
        let declared = header.payload_len.saturating_add(WIRE_HEADER_LEN as u64);
        if declared > limits.max_obp_bytes as u64 {
            return Err(WireError::PayloadExceedsMaxSize {
                declared,
                max_allowed: limits.max_obp_bytes,
            });
        }
        let batch = statement.batch_size();
        statement.validate_geometry(batch, header, &limits)?;
        if statement.e_epoch >= u64::from(epochs_in_window) {
            return Err(WireError::InvalidRegimeCombination {
                reason: "epoch index exceeds the certified window",
            });
        }

        let mut session_id_hex = String::with_capacity(2 * statement.session_id.len());
        for byte in statement.session_id {
            write!(session_id_hex, "{byte:02x}").expect("formatting into a String is infallible");
        }
        let mut model_root_prefix = [0; 8];
        model_root_prefix.copy_from_slice(&model_root[..8]);

        // validate_geometry enforces the GR-4 cap on each World B profile.
        let world_b_margin = (header.profile != ArithmeticProfile::ExactCqis16M31Td)
            .then(|| WORLD_B_MAX_TOTAL_NUMERATOR - statement.world_b_numerator);
        Ok(Self {
            session_id_hex: Some(session_id_hex),
            model_root_prefix,
            profile: header.profile,
            flags: header.flags,
            batch_size: batch as u16,
            epoch_index: statement.e_epoch,
            epoch_remaining_in_window: epochs_in_window - statement.e_epoch as u32 - 1,
            world_b_numerator: statement.world_b_numerator,
            world_b_margin,
            proof_bytes: declared as usize,
        })
    }

    /// Sends one snapshot. Stage timings and epoch audit events require separate public evidence.
    pub fn emit(&self, sink: &dyn ObservabilitySink) {
        sink.on_metrics(self);
    }

    /// Canonical lowercase hex of the session identifier, or an empty string for
    /// the public single-matrix relation, which has no session field.
    /// Use [`Self::session_id_hex_opt`] when serializing optional metadata.
    pub fn session_id_hex(&self) -> &str {
        self.session_id_hex.as_deref().unwrap_or("")
    }

    /// The public single-matrix relation carries no session identifier.
    pub fn session_id_hex_opt(&self) -> Option<&str> {
        self.session_id_hex.as_deref()
    }

    pub const fn model_root_prefix(&self) -> [u8; 8] {
        self.model_root_prefix
    }

    pub const fn profile(&self) -> ArithmeticProfile {
        self.profile
    }

    pub const fn flags(&self) -> RegimeFlags {
        self.flags
    }

    pub const fn batch_size(&self) -> u16 {
        self.batch_size
    }

    pub const fn epoch_index(&self) -> u64 {
        self.epoch_index
    }

    /// Number of slots following this epoch in the certified window.
    pub const fn epoch_remaining_in_window(&self) -> u32 {
        self.epoch_remaining_in_window
    }

    /// The numerator declared in the public statement.
    pub const fn world_b_numerator(&self) -> u64 {
        self.world_b_numerator
    }

    /// GR-4 numerator headroom for World B. The 16-M31 trace-distance profile uses a separate budget.
    pub const fn world_b_margin(&self) -> Option<u64> {
        self.world_b_margin
    }

    /// Declared proof length in bytes, including the 16-byte header.
    pub const fn proof_bytes(&self) -> usize {
        self.proof_bytes
    }

    /// The public statement contains no measured GPU memory usage.
    pub const fn peak_hbm_bytes_per_gpu(&self) -> Option<u64> {
        None
    }

    /// The public statement contains no measured host DMA byte counts.
    pub const fn host_qcol_dma_bytes(&self) -> Option<u64> {
        None
    }

    /// The public statement supplies no fixed, witness-independent stage durations.
    pub const fn stage_durations_us(&self) -> Option<&[(ProverStage, u64); 10]> {
        None
    }
}

/// Zero-dependency, object-safe interface for public telemetry.
pub trait ObservabilitySink: Send + Sync {
    /// Producers may emit a duration only for a public, witness-independent timing envelope.
    /// A variable prover wall clock in a protected execution must remain unobserved by the sink.
    fn on_stage_span(&self, stage: ProverStage, duration_us: u64);
    fn on_metrics(&self, snapshot: &ProverMetricsSnapshot);
    fn on_audit(&self, event: &AuditEvent);

    /// Successful public runs report all stage dispositions together after
    /// completion. They carry no duration or per-stage wall-clock timestamps.
    fn on_stage_status(&self, _stage: ProverStage, _status: StageStatus) {}

    /// Synchronously acknowledge a lifecycle event. Completion carries the exact
    /// proof digest. A durable sink must complete its required writes before returning.
    fn on_audit_record(
        &self,
        event: &AuditEvent,
        _artifact_sha512: Option<[u8; 64]>,
    ) -> Result<(), AuditChainError> {
        self.on_audit(event);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{IoDescriptors, MoeSubMode, PrivateRequestIo};

    fn private_statement() -> (PublicStatement, ObroHeader) {
        let flags = RegimeFlags::default_zk_cached().bits() | RegimeFlags::ACTIVE_MOE;
        (
            PublicStatement {
                session_id: [0xab; 32],
                trie_edge_id: [1; 32],
                e_epoch: 3,
                t_new: 1,
                t_ctx: 1024,
                t_chk: 1,
                world_b_numerator: WORLD_B_MAX_TOTAL_NUMERATOR,
                model_manifest_digest: [2; 64],
                ir_static_digest: [3; 64],
                lut_digest: [4; 64],
                rope_2d_root: [5; 64],
                kv_sys_root: [6; 64],
                kv_prev_root: [7; 64],
                kv_next_root: [8; 64],
                moe_sub_mode: MoeSubMode::MoePrivateZk,
                io_descriptors: IoDescriptors::PZk(vec![PrivateRequestIo {
                    io_commitment: [9; 64],
                    padded_t_act: 64,
                }]),
            },
            ObroHeader::new(
                ArithmeticProfile::NativeBf16Ziv,
                RegimeFlags::from_bits_checked(flags).unwrap(),
                4096,
            ),
        )
    }

    #[test]
    fn private_io_commitments_and_operational_measurements_are_excluded() {
        let (mut statement, header) = private_statement();
        let snapshot = |s: &PublicStatement| {
            ProverMetricsSnapshot::from_public_statement(s, &header, &[0x55; 64], 4).unwrap()
        };
        let first = snapshot(&statement);
        statement.io_descriptors = IoDescriptors::PZk(vec![PrivateRequestIo {
            io_commitment: [0xfe; 64],
            padded_t_act: 1024,
        }]);
        assert_eq!(first, snapshot(&statement));
        assert_eq!(first.model_root_prefix(), [0x55; 8]);
        assert_eq!(first.session_id_hex(), "ab".repeat(32));
        assert_eq!(first.epoch_remaining_in_window(), 0);
        assert_eq!(first.world_b_margin(), Some(0));
        assert_eq!(first.proof_bytes(), 4096 + WIRE_HEADER_LEN);
        assert_eq!(first.peak_hbm_bytes_per_gpu(), None);
        assert_eq!(first.host_qcol_dma_bytes(), None);
        assert_eq!(first.stage_durations_us(), None);
    }

    #[test]
    fn invalid_headers_geometry_and_budget_are_rejected() {
        let (mut statement, mut header) = private_statement();
        let snapshot = |s: &PublicStatement, h: &ObroHeader| {
            ProverMetricsSnapshot::from_public_statement(s, h, &[0; 64], 4)
        };
        header.version = 2;
        assert_eq!(
            snapshot(&statement, &header),
            Err(WireError::UnsupportedVersion { version: 2 })
        );
        header.version = PROTOCOL_VERSION_V1;
        header.payload_len = u64::MAX;
        assert!(matches!(
            snapshot(&statement, &header),
            Err(WireError::PayloadExceedsMaxSize { .. })
        ));
        header.payload_len = 4096;

        let mut bad_flags = header;
        bad_flags.flags = RegimeFlags::from_bits_checked(RegimeFlags::ACTIVE_MOE).unwrap();
        assert_eq!(
            snapshot(&statement, &bad_flags),
            Err(WireError::MissingMandatoryZkTv0Flag)
        );
        bad_flags.flags = RegimeFlags::default_zk_cached();
        assert!(matches!(
            snapshot(&statement, &bad_flags),
            Err(WireError::InvalidRegimeCombination { .. })
        ));

        statement.e_epoch = u64::MAX;
        assert!(matches!(
            snapshot(&statement, &header),
            Err(WireError::InvalidRegimeCombination { .. })
        ));
        statement.e_epoch = 0;
        statement.world_b_numerator = u64::MAX;
        assert!(matches!(
            snapshot(&statement, &header),
            Err(WireError::InvalidRegimeCombination { .. })
        ));

        header.profile = ArithmeticProfile::ExactCqis16M31Td;
        let td = snapshot(&statement, &header).unwrap();
        assert_eq!(td.world_b_numerator(), u64::MAX);
        assert_eq!(td.world_b_margin(), None);
    }
}
