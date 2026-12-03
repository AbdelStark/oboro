//! Structural metrics for the public single-matrix relation.
use super::{ProverMetricsSnapshot, ProverStage};
use crate::wire::SingleMatrixStatement;
use crate::{ArithmeticProfile, ObroHeader, RegimeFlags, WireError, WORLD_B_MAX_TOTAL_NUMERATOR};

/// Whether a completed public fixture ran a stage of the full inference pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageStatus {
    Executed,
    NotApplicable,
}

impl ProverStage {
    /// Fixed schema order for structural reporting, independent of witness data.
    pub const ALL: [Self; 10] = [
        Self::IntakeAndTranscriptInit,
        Self::ForwardTraceCapture,
        Self::Phase1WitnessCommit,
        Self::Phase2LookupCommit,
        Self::VocabAndMoeSumcheck,
        Self::AttentionAndKvRollover,
        Self::SinglePassWeightGemv,
        Self::BdtGkrNonlinearProof,
        Self::CoupledPcsOpeningAndQ44,
        Self::SerializationAndEpochCommit,
    ];
}

impl ProverMetricsSnapshot {
    /// Projects the independent public statement, registered model metadata and
    /// exact OBRO byte length. The caller authenticates the relation and model.
    /// The public matrix header uses Exact-CQIS World B with dense cached or
    /// streamed geometry. It carries neither a session ID nor hardware counters.
    pub fn from_public_matrix<C>(
        statement: &SingleMatrixStatement<C>,
        proof: &[u8],
        model_root: &[u8; 64],
        registered_flags: RegimeFlags,
        epochs_in_window: u32,
    ) -> Result<Self, WireError> {
        let (header, _) = ObroHeader::decode_prefix(proof, true)?;
        if header.profile != ArithmeticProfile::ExactCqis12M31WorldB
            || header.flags != registered_flags
            || header.flags.bits() & !(RegimeFlags::M_CACHED | RegimeFlags::ZK_TV0) != 0
            || statement.epoch_index >= epochs_in_window
        {
            return Err(WireError::InvalidRegimeCombination {
                reason: "public matrix header or epoch differs from the registered geometry",
            });
        }
        let margin = WORLD_B_MAX_TOTAL_NUMERATOR
            .checked_sub(statement.world_b_numerator)
            .ok_or(WireError::InvalidRegimeCombination {
                reason: "public matrix numerator exceeds the World B cap",
            })?;
        let mut model_root_prefix = [0; 8];
        model_root_prefix.copy_from_slice(&model_root[..8]);
        Ok(Self {
            session_id_hex: None,
            model_root_prefix,
            profile: header.profile,
            flags: header.flags,
            batch_size: 1,
            epoch_index: u64::from(statement.epoch_index),
            epoch_remaining_in_window: epochs_in_window - statement.epoch_index - 1,
            world_b_numerator: statement.world_b_numerator,
            world_b_margin: Some(margin),
            proof_bytes: proof.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn public_matrix_projection_checks_transport_and_registered_geometry() {
        let flags = RegimeFlags::default_zk_cached();
        let mut stmt = SingleMatrixStatement {
            model: (),
            epoch_index: 2,
            world_b_numerator: WORLD_B_MAX_TOTAL_NUMERATOR,
            public_io_digest: [7; 64],
        };
        let mut proof = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 1)
            .encode()
            .to_vec();
        let project = |stmt: &SingleMatrixStatement<()>, proof: &[u8], flags, window| {
            ProverMetricsSnapshot::from_public_matrix(stmt, proof, &[1; 64], flags, window)
        };
        assert!(project(&stmt, &proof, flags, 4).is_err());
        proof.push(1);
        let snap = project(&stmt, &proof, flags, 4).unwrap();
        assert_eq!(snap.session_id_hex(), "");
        assert_eq!(snap.session_id_hex_opt(), None);
        assert_eq!(snap.proof_bytes(), 17);
        assert_eq!(snap.world_b_margin(), Some(0));
        assert_eq!(snap.epoch_remaining_in_window(), 1);
        let streamed = RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0).unwrap();
        assert!(project(&stmt, &proof, streamed, 4).is_err());
        assert!(project(&stmt, &proof, flags, 2).is_err());
        stmt.world_b_numerator += 1;
        assert!(project(&stmt, &proof, flags, 4).is_err());
        stmt.world_b_numerator = 0;
        proof[5] = ArithmeticProfile::NativeBf16Ziv as u8;
        assert!(project(&stmt, &proof, flags, 4).is_err());
        proof[5] = ArithmeticProfile::ExactCqis12M31WorldB as u8;
        let active =
            RegimeFlags::from_bits_checked(flags.bits() | RegimeFlags::ACTIVE_MOE).unwrap();
        proof[6] = active.bits();
        assert!(project(&stmt, &proof, active, 4).is_err());
    }
}
