//! Model openings after the single-matrix PCS root and column-query challenges.

use crate::{zeroize::SecretVec, CertifiedModelArtifact, ProverError};
use oboro_core::{RegimeFlags, WireLimits, M31};
use oboro_pcs::{CircleFftPlan, MerkleError, Q44OpeningBundle};

impl CertifiedModelArtifact {
    /// Called after certificate/backing validation and the transcript's PCS column draws.
    pub(super) fn open_model_columns(
        &self,
        cap_depth: u8,
        queries: &[usize],
    ) -> Result<Q44OpeningBundle, ProverError> {
        let opening = if self.certificate.flags.contains(RegimeFlags::M_CACHED) {
            self.merkle_tree
                .open_q44(cap_depth, queries, &self.codeword_columns)
        } else {
            let selected = self.recompute_columns(queries)?;
            self.merkle_tree
                .open_q44_selected(cap_depth, queries, &selected)
        };
        opening.map_err(|error| match error {
            MerkleError::InvalidActiveRowCount { .. } => ProverError::InvalidGeometry {
                reason: "opened model column height differs from certificate",
            },
            other => ProverError::Merkle(other),
        })
    }

    fn recompute_columns(&self, queries: &[usize]) -> Result<SecretVec<Vec<M31>>, ProverError> {
        let cert = &self.certificate;
        let c_len = 1usize << cert.log_cols_c;
        let log_domain = u32::from(cert.log_cols_c) + u32::from(cert.blowup_bits);
        if queries.is_empty() || queries.len() > cert.q_open as usize {
            return Err(ProverError::InvalidGeometry {
                reason: "invalid number of model queries",
            });
        }
        let mut indices = queries.to_vec();
        indices.sort_unstable();
        indices.dedup();
        let height = self.coeff_rows.len();
        let limits = WireLimits::default();
        if indices.last().copied().unwrap() >= 1usize << log_domain
            || indices.len() > limits.max_q44_unique_leaves
            || indices
                .len()
                .checked_mul(height)
                .map_or(true, |n| n > limits.max_obp_bytes / 4)
        {
            return Err(ProverError::InvalidGeometry {
                reason: "selected model columns exceed geometry or wire budget",
            });
        }

        // Keep only queried columns and one row's FFT workspace. The FFT computes all N values
        // of the current row before the next row reuses the buffer. No model-wide L0 is retained.
        let plan = CircleFftPlan::new(log_domain)?;
        let mut evals = SecretVec::new(vec![M31::ZERO; plan.domain_size()]);
        let mut message = SecretVec::new(vec![M31::ZERO; c_len]);
        let mut columns = SecretVec::rows(vec![vec![M31::ZERO; height]; indices.len()]);
        let k = cert.cols_k as usize;
        let mut weight_rows = self.weights_s8.chunks_exact(k);
        for (row_index, registered) in self.coeff_rows.iter().enumerate() {
            let row = if let Some(weights) = weight_rows.next() {
                // Re-read each systematic i8 exactly once on this second online pass.
                for (dst, &weight) in message[..k].iter_mut().zip(weights) {
                    *dst = M31::from_i64(i64::from(weight));
                }
                message[k..].copy_from_slice(&registered[k..]);
                message.as_slice()
            } else {
                // The registration mask and every epoch mask remain in their committed order.
                registered.as_slice()
            };
            plan.forward_eval_m31(row, &mut evals)?;
            for (&q, column) in indices.iter().zip(columns.iter_mut()) {
                column[row_index] = evals[q];
            }
        }
        Ok(columns)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::{commit_model_cached, commit_model_stream, encode_rows_to_columns};
    use oboro_core::ArithmeticProfile;

    fn stream_model() -> CertifiedModelArtifact {
        commit_model_stream(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0).unwrap(),
            (0..32).map(|k| (k * 7 - 112) as i8).collect(),
            2,
            16,
            5,
            2,
            3,
            2,
            8,
        )
        .unwrap()
    }

    #[test]
    fn stream_recomputes_authenticated_columns_from_systematic_weights() {
        let mut model = stream_model();
        assert!(model.codeword_columns.is_empty());
        let queries = [97, 63, 0, 97, 31, 127];
        // An independent full encoding with the original registered masks/tails and salts.
        let cached = encode_rows_to_columns(&model.coeff_rows, 7).unwrap();
        let expected = model.merkle_tree.open_q44(2, &queries, &cached).unwrap();
        assert_eq!(model.open_model_columns(2, &queries).unwrap(), expected);

        // A message coefficient is read from the i8 backing even when its historical
        // field representation differs. An actual changed weight fails leaf authentication.
        model.coeff_rows[0][0] += M31::ONE;
        assert_eq!(model.open_model_columns(2, &queries).unwrap(), expected);
        model.weights_s8[0] += 1;
        assert!(matches!(
            model.open_model_columns(2, &queries),
            Err(ProverError::Merkle(MerkleError::RootMismatch))
        ));
    }

    #[test]
    fn stream_preflight_checks_codeword_absence_and_all_registered_rows() {
        let mut model = stream_model();
        model.codeword_columns.push(vec![]);
        assert!(matches!(
            model.checked_online_epoch_rows(0, 32, 7, None),
            Err(ProverError::InvalidGeometry { .. })
        ));
        model.codeword_columns.clear();
        // Registration mask is outside the twelve epoch-0 mask rows.
        model.coeff_rows[2].pop();
        assert!(matches!(
            model.checked_online_epoch_rows(0, 32, 7, None),
            Err(ProverError::InvalidGeometry { .. })
        ));
        model.coeff_rows[2].push(M31::ZERO);
        model.coeff_rows[0].pop();
        assert!(matches!(
            model.checked_online_epoch_rows(0, 32, 7, None),
            Err(ProverError::InvalidGeometry { .. })
        ));
    }

    #[test]
    fn commitment_entry_points_require_the_corresponding_flag() {
        let cached = RegimeFlags::default_zk_cached();
        let stream = RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0).unwrap();
        let profile = ArithmeticProfile::ExactCqis12M31WorldB;
        assert!(matches!(
            commit_model_cached(profile, stream, vec![0; 16], 1, 16, 5, 2, 1, 1, 8),
            Err(ProverError::InvalidGeometry { .. })
        ));
        assert!(matches!(
            commit_model_stream(profile, cached, vec![0; 16], 1, 16, 5, 2, 1, 1, 8),
            Err(ProverError::InvalidGeometry { .. })
        ));
    }
}
