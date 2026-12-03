//! Weight-free verification of public single-matrix reference proofs and model commitments.

#![forbid(unsafe_code)]

mod thresholds;
use thresholds::max_error_for_bits;

use oboro_core::{
    ChallengePhase, Ext12M31, QromWorldBBudget, TranscriptError, WireError, M31, WIRE_HEADER_LEN,
    WORLD_B_C_LIFT, WORLD_B_MIN_SECURITY_BITS,
};
use oboro_pcs::udr::require_policy3_security;
use oboro_pcs::{CirclePoint, SaltedMerkleTree512};

use oboro_pcs::wire::{
    begin_single_matrix_transcript, squeeze_digit_beta, supports_single_matrix_mode,
};

pub use oboro_pcs::wire::{
    build_eq_table, eval_boolean_mle_ext12, eval_deg2_from_012, eval_ext12_circle_coeff_row,
    eval_packed_stele_u_psc, halve_ext12, hash_u1_rows, verify_stele_u_homogeneous_subspace,
    ObmCertificate, ObpProof, OpenedColumnPair, PublicStatement, VerifyError,
    MODEL_MERKLE_SOURCE_ID, WITNESS_COMMITTED_ROWS, WITNESS_MERKLE_SOURCE_ID,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerificationMode {
    Confidential,
    PublicFixture,
    #[cfg(any(test, feature = "insecure-test-policy"))]
    ReducedQueryFixture,
}

/// Verification thresholds and total artifact byte limits for the single-matrix format.
/// Callers may tighten the numerical threshold and the default wire limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyPolicy {
    /// Requires the declared wire mode. Transcript privacy needs a separate proof.
    pub require_zk_tv0: bool,
    pub min_pq_qrom_bits: f64,
    pub max_obp_bytes: usize,
    pub max_obm_bytes: usize,
    mode: VerificationMode,
}

impl VerifyPolicy {
    /// Requests confidential verification. The single-matrix format cannot establish the
    /// required privacy guarantee and returns [`VerifyError::ConfidentialProfileUnavailable`].
    pub const fn strict_v1() -> Self {
        Self {
            require_zk_tv0: true,
            min_pq_qrom_bits: WORLD_B_MIN_SECURITY_BITS,
            max_obp_bytes: 32 * 1024 * 1024,
            max_obm_bytes: 2 * 1024 * 1024,
            mode: VerificationMode::Confidential,
        }
    }

    /// Checks reference proofs of public weights and public inputs. Requires the `ZK_TV0` wire
    /// bit, a 128-bit modeled World B threshold, and the 360-bit modeled Policy 3 threshold.
    pub const fn public_fixture_v1() -> Self {
        Self {
            mode: VerificationMode::PublicFixture,
            ..Self::strict_v1()
        }
    }

    /// Relaxes the two numerical soundness thresholds for reduced-query fixtures.
    /// All transcript, geometry, algebraic, Merkle and wire checks still apply.
    #[cfg(any(test, feature = "insecure-test-policy"))]
    pub const fn insecure_reduced_queries_for_testing() -> Self {
        Self {
            min_pq_qrom_bits: 0.0,
            mode: VerificationMode::ReducedQueryFixture,
            ..Self::public_fixture_v1()
        }
    }

    fn reduced_queries(&self) -> bool {
        match self.mode {
            #[cfg(any(test, feature = "insecure-test-policy"))]
            VerificationMode::ReducedQueryFixture => self.min_pq_qrom_bits == 0.0,
            _ => false,
        }
    }

    fn validate(&self) -> Result<(), VerifyError> {
        if !self.require_zk_tv0 {
            return Err(VerifyError::InvalidPolicy {
                reason: "single-matrix proofs require ZK_TV0",
            });
        }
        if !self.reduced_queries()
            && (!self.min_pq_qrom_bits.is_finite()
                || self.min_pq_qrom_bits < WORLD_B_MIN_SECURITY_BITS)
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "production PQ-QROM minimum must be finite and at least 128 bits",
            });
        }
        Ok(())
    }

    fn security_bits(&self, eps: f64, eps_pcs: f64) -> Result<f64, VerifyError> {
        let reduced = self.reduced_queries();
        let bits = -eps.log2(); // Diagnostic only; acceptance compares probability bounds.
        if !(eps > 0.0 && eps.is_finite())
            || (!reduced && eps > max_error_for_bits(self.min_pq_qrom_bits))
        {
            return Err(TranscriptError::InsufficientPqQromSecurity {
                achieved_bits: bits,
                required_bits: self.min_pq_qrom_bits,
            }
            .into());
        }
        if !reduced {
            require_policy3_security(eps_pcs)?;
        }
        // A reduced-query fixture can have an error bound above one.
        Ok(bits.max(0.0))
    }
}

/// Successful wire, transcript, contraction and sampled opening checks for a public fixture.
#[derive(Debug, Clone, PartialEq)]
pub struct VerificationReport {
    /// Numerical World B estimate conditional on the declared numerator and the PCS folding assumptions.
    pub pq_qrom_bits: f64,
    /// Number of transcript draws with replacement. Each authenticates a model and a witness column.
    pub verified_queries: usize,
    pub proof_bytes: usize,
}

/// Requests confidential verification under [`VerifyPolicy::strict_v1`]. No single-matrix
/// privacy profile is admitted, so this entry point cannot return a successful report.
/// For public weights and inputs, use [`verify_public_fixture_obp_bytes`].
pub fn verify_obp_bytes(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
) -> Result<VerificationReport, VerifyError> {
    verify_obp_bytes_with_policy(stmt, proof_bytes, &VerifyPolicy::strict_v1())
}

/// Verifies a single-matrix reference proof whose weights and inputs are public.
/// Checks the wire, transcript, contraction, sampled openings, and modeled soundness budgets.
/// The report carries no assurance of confidentiality.
pub fn verify_public_fixture_obp_bytes(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
) -> Result<VerificationReport, VerifyError> {
    verify_obp_bytes_with_policy(stmt, proof_bytes, &VerifyPolicy::public_fixture_v1())
}

/// Verifies the single-matrix contraction with explicit soundness and size thresholds.
pub fn verify_obp_bytes_with_policy(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
    policy: &VerifyPolicy,
) -> Result<VerificationReport, VerifyError> {
    policy.validate()?;
    // The statement embeds a fixed-width certificate in the single-matrix format.
    for (length, cap) in [
        (proof_bytes.len(), policy.max_obp_bytes),
        (
            WIRE_HEADER_LEN + ObmCertificate::PAYLOAD_BYTES,
            policy.max_obm_bytes,
        ),
    ] {
        if length > cap {
            return Err(WireError::PayloadExceedsMaxSize {
                declared: length as u64,
                max_allowed: cap,
            }
            .into());
        }
    }
    if policy.mode == VerificationMode::Confidential {
        return Err(VerifyError::ConfidentialProfileUnavailable);
    }
    // Check certificate geometry before allocating proof rows or reading openings.
    stmt.model.validate_geometry()?;
    // 1. Validate 16-byte OBRO wire header (mandatory ZK_TV0 bit, reserved == 0x00, exact payload_len).
    let proof = ObpProof::from_obp_bytes(proof_bytes, true)?;
    if proof.header.profile != stmt.model.profile || proof.header.flags != stmt.model.flags {
        return Err(VerifyError::HeaderMismatchWithStatement);
    }
    if !supports_single_matrix_mode(stmt.model.profile, stmt.model.flags) {
        return Err(VerifyError::MalformedPayload {
            reason: "single-matrix verifier requires dense M-Cached Exact-CQIS 12-M31 with ZK_TV0",
        });
    }
    if stmt.epoch_index >= stmt.model.epochs_p {
        return Err(VerifyError::EpochOutOfBounds {
            epoch: stmt.epoch_index,
            max_epochs: stmt.model.epochs_p,
        });
    }

    // 2. Validate odd Circle randomizer tail, geometry, and concrete Policy 3 D/3 UDR PCS + World B QROM soundness.
    let rows_j = stmt.model.rows_j as usize;
    let cols_k = stmt.model.cols_k as usize;
    let log_j = rows_j.trailing_zeros() as usize;
    let log_k = cols_k.trailing_zeros() as usize;
    let log_cols_c = u32::from(stmt.model.log_cols_c);
    let log_domain = log_cols_c + u32::from(stmt.model.blowup_bits);
    let c_len = 1usize << log_cols_c;
    let domain_size = 1usize << log_domain;
    let total_model_rows = stmt.model.total_model_rows() as usize;
    let eps_pcs = stmt.model.pcs_error(c_len, domain_size)?;
    let eps =
        QromWorldBBudget::zero_pow_error_bound(stmt.world_b_numerator, eps_pcs, WORLD_B_C_LIFT)?;
    let pq_qrom_bits = policy.security_bits(eps, eps_pcs)?;

    if proof.sumcheck_rounds.len() != log_k
        || proof.u1_d0.len() != c_len
        || proof.u1_d1.len() != c_len
        || proof.u1_model.len() != c_len
        || proof.u1_u.len() != c_len
        || proof.openings.len() != stmt.model.q_open as usize
    {
        return Err(VerifyError::MalformedPayload {
            reason: "proof vector dimensions mismatch model geometry",
        });
    }

    // Packing layout for U_row: [w_{0,0..2}, ..., w_{m-1,0..2}, u_{Y,1}, u_{Y,2}, r_y0, r_y1] -> 3*log_k + 4 <= cols_k.
    let u_packed_len = 3 * log_k + 4;
    // 4. Replay linear non-Clone Transcript512 with strict post-claim (r_b, beta) & NC-0630 ordering.
    let mut tr = begin_single_matrix_transcript(&proof.header, stmt, &proof.wit_root)?;

    let mut r_j = Vec::with_capacity(log_j);
    for bit in 0..log_j {
        r_j.push(tr.squeeze_ext12(ChallengePhase::Sumcheck, &[b'r', b'j', bit as u8])?);
    }

    // Post-absorb beta (defeats R2 K-basis kernel forgery).
    let beta = squeeze_digit_beta(&mut tr, proof.digit_claims)?;

    let mut current_claim = proof.digit_claims[0] + beta * proof.digit_claims[1];
    let mut r_k = Vec::with_capacity(log_k);
    for (round_idx, evals) in proof.sumcheck_rounds.iter().enumerate() {
        if evals[0] + evals[1] != current_claim {
            return Err(VerifyError::SumcheckRoundConsistencyFailed { round: round_idx });
        }
        tr.absorb_ext12(b"sc_g0", evals[0])?;
        tr.absorb_ext12(b"sc_g1", evals[1])?;
        tr.absorb_ext12(b"sc_g2", evals[2])?;
        let r_round = tr.squeeze_ext12(ChallengePhase::Sumcheck, &[b'r', b'k', round_idx as u8])?;
        current_claim = eval_deg2_from_012(evals, r_round);
        r_k.push(r_round);
    }

    // Final PSC(Y) at_zero round: g_Y(0) == claim_m.
    if proof.psc_y_poly[0] != current_claim {
        return Err(VerifyError::PscAtZeroCheckFailed);
    }
    tr.absorb_ext12(b"psc_y0", proof.psc_y_poly[0])?;
    tr.absorb_ext12(b"psc_y1", proof.psc_y_poly[1])?;
    tr.absorb_ext12(b"psc_y2", proof.psc_y_poly[2])?;
    let r_y = tr.squeeze_nonzero_ext::<Ext12M31>(ChallengePhase::Mask, b"psc_r_y")?;
    let g_y_at_ry = eval_deg2_from_012(&proof.psc_y_poly, r_y);

    // OOD mask fold for packed U_row + gamma * R_ood (preserves TV = 0 on Stele-U coefficients).
    tr.absorb_ext12(b"delta_ood", proof.delta_ood)?;
    let gamma = tr.squeeze_nonzero_ext::<Ext12M31>(ChallengePhase::Mask, b"u_ood_gamma")?;

    // Evaluate MLE of u1_d0, u1_d1, u1_model on message prefix [0..cols_k) at r_k.
    let m_d0 = eval_boolean_mle_ext12(&proof.u1_d0[..cols_k], &r_k);
    let m_d1 = eval_boolean_mle_ext12(&proof.u1_d1[..cols_k], &r_k);
    let m_w = eval_boolean_mle_ext12(&proof.u1_model[..cols_k], &r_k);

    // Both `U_row` and `R_ood` lie in the homogeneous zero-sum subspace on `[0..3*log_k)`,
    // so `u1_u = U_row + gamma * R_ood` preserves that subspace invariant while hiding all
    // round-polynomial, PSC(Y), and digit-claim blinding scalars (`r_y0, r_y1`).
    verify_stele_u_homogeneous_subspace(&proof.u1_u[..3 * log_k], log_k)?;

    let u_eval_u1 = eval_packed_stele_u_psc(&proof.u1_u[..u_packed_len], &r_k, r_y, beta);
    let u_val = u_eval_u1 - gamma * proof.delta_ood;

    if g_y_at_ry != (m_d0 + beta * m_d1) * m_w + u_val {
        return Err(VerifyError::TerminalPscIdentityFailed);
    }

    // 5. Absorb u1 digest barrier (`PcsLevelRoot`), then squeeze `q_open` column indices (`NC-0630`).
    let u1_barrier = hash_u1_rows(&proof.u1_d0, &proof.u1_d1, &proof.u1_model, &proof.u1_u);
    tr.absorb_pcs_level_root(0, b"u1_pcs_barrier", &u1_barrier)?;

    let expected_queries = tr.squeeze_query_indices(
        0,
        b"l0_col_queries",
        domain_size,
        stmt.model.q_open as usize,
    )?;

    let odd_coset_generator = CirclePoint::subgroup_generator(log_domain + 1)?;
    let eq_rj = build_eq_table(&r_j);
    let epoch_mask_offset = rows_j + 12 * (1 + stmt.epoch_index as usize);

    for (slot, (op, &expected_q)) in proof
        .openings
        .iter()
        .zip(expected_queries.iter())
        .enumerate()
    {
        if op.query_index != expected_q {
            return Err(VerifyError::QueryIndexMismatch {
                slot,
                expected: expected_q,
                actual: op.query_index,
            });
        }
        if op.model_column.len() != total_model_rows
            || op.witness_column.len() != WITNESS_COMMITTED_ROWS
        {
            return Err(VerifyError::MalformedPayload {
                reason: "opened column row count mismatch",
            });
        }

        // Authenticate both 64B-salted SHA-512 Merkle paths.
        SaltedMerkleTree512::verify_opening(
            &stmt.model.model_root,
            MODEL_MERKLE_SOURCE_ID,
            total_model_rows as u32,
            log_domain,
            &op.model_column,
            &op.model_path,
        )?;
        SaltedMerkleTree512::verify_opening(
            &proof.wit_root,
            WITNESS_MERKLE_SOURCE_ID,
            WITNESS_COMMITTED_ROWS as u32,
            log_domain,
            &op.witness_column,
            &op.witness_path,
        )?;

        // The odd Circle coset is P_j = G^(2j+1). Only queried points are needed.
        let pt = odd_coset_generator.mul_scalar(2 * op.query_index as u64 + 1);

        // Check coupled model row fold: sum_j eq(r_j, j) * W[j, q] + r_y * c_W[q] == Enc(u1_model)[q].
        let mut folded_model_col = Ext12M31::ZERO;
        for (j, &eq_val) in eq_rj.iter().enumerate() {
            folded_model_col += eq_val.scale_m31(op.model_column[j]);
        }
        let c_w_q = pack_12_m31(&op.model_column[epoch_mask_offset..epoch_mask_offset + 12]);
        folded_model_col += r_y * c_w_q;
        let rhs_model = eval_ext12_circle_coeff_row(&proof.u1_model, log_cols_c, pt);
        if folded_model_col != rhs_model {
            return Err(VerifyError::ModelCodewordConsistencyFailed {
                query_index: op.query_index,
            });
        }

        // Check coupled witness row folds:
        // u1_d0[q] == d_0[q] + r_y * c_d0[q]
        // u1_d1[q] == d_1[q] + r_y * c_d1[q]
        // u1_u[q]  == U_row[q] + gamma * R_ood[q]
        let d0_q = Ext12M31::from_m31(op.witness_column[0]);
        let d1_q = Ext12M31::from_m31(op.witness_column[1]);
        let c_d0_q = pack_12_m31(&op.witness_column[2..14]);
        let c_d1_q = pack_12_m31(&op.witness_column[14..26]);
        let u_row_q = pack_12_m31(&op.witness_column[26..38]);
        let r_ood_q = pack_12_m31(&op.witness_column[38..50]);

        if d0_q + r_y * c_d0_q != eval_ext12_circle_coeff_row(&proof.u1_d0, log_cols_c, pt)
            || d1_q + r_y * c_d1_q != eval_ext12_circle_coeff_row(&proof.u1_d1, log_cols_c, pt)
            || u_row_q + gamma * r_ood_q != eval_ext12_circle_coeff_row(&proof.u1_u, log_cols_c, pt)
        {
            return Err(VerifyError::WitnessCodewordConsistencyFailed {
                query_index: op.query_index,
            });
        }
    }

    Ok(VerificationReport {
        pq_qrom_bits,
        verified_queries: proof.openings.len(),
        proof_bytes: proof_bytes.len(),
    })
}

fn pack_12_m31(slice: &[M31]) -> Ext12M31 {
    let mut arr = [M31::ZERO; 12];
    arr.copy_from_slice(&slice[..12]);
    Ext12M31::from_m31_limbs(arr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_domain_statement() -> PublicStatement {
        PublicStatement {
            model: ObmCertificate {
                profile: oboro_core::ArithmeticProfile::ExactCqis12M31WorldB,
                flags: oboro_core::RegimeFlags::default_zk_cached(),
                rows_j: 1,
                cols_k: 16,
                log_cols_c: 5,
                blowup_bits: 1,
                r_rand: 1,
                epochs_p: 1,
                q_open: 8,
                model_root: [0; 64],
            },
            epoch_index: 0,
            public_io_digest: [0; 64],
            world_b_numerator: 1,
        }
    }

    #[test]
    fn confidential_policy_stops_before_certificate_validation_or_proof_decoding() {
        let stmt = small_domain_statement();
        let mut policy = VerifyPolicy::strict_v1();
        policy.min_pq_qrom_bits = 256.0;
        assert_eq!(
            verify_obp_bytes(&stmt, &[]),
            Err(VerifyError::ConfidentialProfileUnavailable)
        );
        assert_eq!(
            verify_obp_bytes_with_policy(&stmt, &[], &policy),
            Err(VerifyError::ConfidentialProfileUnavailable)
        );
    }

    #[test]
    fn confidential_policy_preserves_invalid_threshold_and_size_cap_diagnostics() {
        let stmt = small_domain_statement();
        let mut policy = VerifyPolicy::strict_v1();
        policy.min_pq_qrom_bits = 0.0;
        assert!(matches!(
            verify_obp_bytes_with_policy(&stmt, &[], &policy),
            Err(VerifyError::InvalidPolicy { .. })
        ));
        let mut policy = VerifyPolicy::strict_v1();
        policy.max_obp_bytes = 2;
        assert!(matches!(
            verify_obp_bytes_with_policy(&stmt, &[0; 3], &policy),
            Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize {
                declared: 3,
                max_allowed: 2
            }))
        ));
    }

    #[test]
    fn fixture_policies_reject_small_mask_domains_before_decoding() {
        let stmt = small_domain_statement();
        for policy in [
            VerifyPolicy::public_fixture_v1(),
            VerifyPolicy::insecure_reduced_queries_for_testing(),
        ] {
            assert_eq!(
                verify_obp_bytes_with_policy(&stmt, &[], &policy),
                Err(VerifyError::MaskLedger(
                    oboro_pcs::MaskLedgerError::MaskCodeRateTooHigh {
                        mask_log_n: 6,
                        min_required: 7,
                    }
                ))
            );
        }
    }

    #[test]
    fn verifier_compares_probability_at_dyadic_and_fractional_floors() {
        let mut policy = VerifyPolicy::public_fixture_v1();
        // 2^-128 in the binary64 wire-independent IEEE encoding.
        let strict_cutoff = 0x37f0_0000_0000_0000;
        for (minimum, cutoff) in [
            (WORLD_B_MIN_SECURITY_BITS, strict_cutoff),
            (128.5, max_error_for_bits(128.5).to_bits()),
        ] {
            policy.min_pq_qrom_bits = minimum;
            for bits in [cutoff - 1, cutoff] {
                assert!(policy.security_bits(f64::from_bits(bits), 0.0).is_ok());
            }
            assert!(matches!(
                policy.security_bits(f64::from_bits(cutoff + 1), 0.0),
                Err(VerifyError::Transcript(
                    TranscriptError::InsufficientPqQromSecurity { .. }
                ))
            ));
        }
    }

    #[test]
    fn aggregate_error_must_be_positive_and_finite_even_for_reduced_queries() {
        for policy in [
            VerifyPolicy::public_fixture_v1(),
            VerifyPolicy::insecure_reduced_queries_for_testing(),
        ] {
            for invalid in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(matches!(
                    policy.security_bits(invalid, 0.0),
                    Err(VerifyError::Transcript(
                        TranscriptError::InsufficientPqQromSecurity { .. }
                    ))
                ));
            }
        }
    }
}
