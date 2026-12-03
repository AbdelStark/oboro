//! Bind the three weight commitments of each expected Maverick expert before drawing challenges.

use crate::{MoeError, NUM_MAVERICK_EXPERTS};
use oboro_core::{wire::MoeSubMode, RegimeFlags, Transcript512, TranscriptError};

/// The three model commitments belonging to one expert in one Maverick layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertWeightRoots {
    pub gate: [u8; 64],
    pub up: [u8; 64],
    pub down: [u8; 64],
}

/// Presented commitments are ordered by zero-based expert ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertRoot {
    pub expert: u8,
    pub weights: ExpertWeightRoots,
}

/// The caller resolves the layer and each expert's gate, up and down commitments
/// from its independently trusted model source registry.
pub struct RegisteredExpertLayer<'a> {
    pub layer: u8,
    pub roots: &'a [ExpertWeightRoots; NUM_MAVERICK_EXPERTS],
}

impl RegisteredExpertLayer<'_> {
    /// Bind the whole routed layer under the mode selected by the independently expected statement.
    /// Private mode takes no touch mask. An active-touch audit supplies its authorized public
    /// set, including touched experts whose arithmetic contribution happens to be zero.
    pub fn bind(
        &self,
        transcript: &mut Transcript512,
        expected_mode: MoeSubMode,
        declared_touch: Option<[u64; 2]>,
        presented: &[ExpertRoot],
    ) -> Result<(), MoeError> {
        let flags = transcript
            .regime_flags()
            .ok_or(TranscriptError::HeaderNotBound)?;
        if self.layer >= 48 || self.layer % 2 == 0 || !flags.contains(RegimeFlags::ACTIVE_MOE) {
            return Err(MoeError::InvalidExpertRoots);
        }
        let members = match (expected_mode, declared_touch) {
            (MoeSubMode::MoePrivateZk, None) if flags.contains(RegimeFlags::ZK_TV0) => {
                if presented.len() != NUM_MAVERICK_EXPERTS {
                    return Err(MoeError::SparseTreeLeakInPrivateZk {
                        committed_trees: presented.len(),
                        required_trees: NUM_MAVERICK_EXPERTS,
                    });
                }
                [u64::MAX; 2]
            }
            (MoeSubMode::MoeActiveTouch, Some(set)) if set != [0; 2] => set,
            _ => return Err(MoeError::InvalidExpertRoots),
        };
        let count = members[0].count_ones() + members[1].count_ones();
        if presented.len() != count as usize {
            return Err(MoeError::InvalidExpertRoots);
        }
        let expected =
            (0..NUM_MAVERICK_EXPERTS).filter(|&e| members[e / 64] & (1u64 << (e % 64)) != 0);
        for (expert, record) in expected.zip(presented) {
            if usize::from(record.expert) != expert || record.weights != self.roots[expert] {
                return Err(MoeError::InvalidExpertRoots);
            }
        }

        let mut label = *b"moe-root-v1\0\0\0\0";
        let domain = b"moe-root-v1".len();
        label[domain] = expected_mode as u8;
        label[domain + 1] = self.layer;
        for record in presented {
            label[domain + 3] = record.expert;
            let weights = &record.weights;
            for (role, root) in [(1, &weights.gate), (2, &weights.up), (3, &weights.down)] {
                label[domain + 2] = role;
                transcript.absorb_phase1_root(&label, root)?;
            }
        }
        Ok(())
    }
}
