//! Weight-free CPU verification of the public single-matrix contraction.
//!
//! The caller supplies an independently authorized statement and verifier manifest.
//! [`bind_public_matrix_anchor`] checks their digest binding.
//! [`verify_public_fixture_obp_bytes`] then replays the transcript, checks the
//! contraction and authenticates the queried model and witness columns. Its
//! [`VerificationReport`] gives a World B estimate conditional on the supplied
//! numerator and PCS assumptions. The confidential entry point [`verify_obp_bytes`]
//! returns [`VerifyError::ConfidentialProfileUnavailable`].
//!
//! Bind the expected inputs before reading a public proof. An incomplete proof
//! header returns a typed wire error even when the expected inputs match.
//!
//! ```
//! use oboro_core::WireError;
//! use oboro_verifier::{
//!     bind_public_matrix_anchor, parse_public_matrix_anchor_json, verify_public_fixture_obp_bytes,
//!     ObmCertificate, VerifyError,
//! };
//! # use oboro_core::{ArithmeticProfile, RegimeFlags};
//! # use oboro_verifier::{PublicStatement, encode_public_matrix_statement_json};
//! # let expected = PublicStatement {
//! #     model: ObmCertificate {
//! #         profile: ArithmeticProfile::ExactCqis12M31WorldB, flags: RegimeFlags::default_zk_cached(),
//! #         rows_j: 8, cols_k: 16, log_cols_c: 5, blowup_bits: 2, r_rand: 9,
//! #         epochs_p: 4, q_open: 871, model_root: [0x33; 64],
//! #     }, epoch_index: 0, public_io_digest: [0x44; 64], world_b_numerator: 347_463,
//! # };
//! # let authorized_json = encode_public_matrix_statement_json(&expected)?;
//! # let verifier_manifest = expected.model.to_obm_bytes()?;
//! let anchor = parse_public_matrix_anchor_json(authorized_json.as_bytes())?;
//! let model = ObmCertificate::from_obm_bytes(&verifier_manifest)?;
//! let statement = bind_public_matrix_anchor(anchor, model)?;
//! assert_eq!(
//!     verify_public_fixture_obp_bytes(&statement, b"OBRO"),
//!     Err(VerifyError::Wire(WireError::BufferTooShort { actual: 4 })),
//! );
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]

pub use oboro_pcs::wire::{
    bind_private_inference_prefix_v2, bind_private_lookup_roots_v2,
    replay_private_witness_mask_prefix_v2, ApprovedMatrixCenterV1, PrivateApprovedProjection,
    PrivateDigitChallengesV2, PrivateDigitProjectionV2, PrivateDigitReductionV2,
    PrivateLookupCountsV2, PrivateLookupPlanV2, PrivateMatrixCenterCheckV1,
    PrivateMatrixCenterDrawV1, PrivateMatrixCenterReceiptV1, PrivateMatrixSelfReceiptV1,
    PrivateMatrixSelfRegistrationV1, PrivateModelFoldCountsV2, PrivateModelFoldVerifierV2,
    PrivateSingleDigitVerifierV2, PrivateSingletonModelPlanV2, PrivateTokenFoldDrawV2,
    PrivateTokenFoldEndpointsV2, PrivateTokenFoldVerifierV2, PrivateTokenPscProjectionV2,
    PrivateTokenQ44SourceV2, PrivateTokenQ44VerifierV2, PrivateWitnessFoldVerifierV2,
    PrivateWitnessMaskReplayV2,
};

mod timings;
use timings::CompletedPhase;
pub use timings::{measure_public_fixture_verification, PublicFixtureTimings};

mod statement_json;
pub use statement_json::{
    bind_public_matrix_anchor, encode_public_matrix_statement_json,
    parse_public_matrix_anchor_json, MAX_STATEMENT_JSON_BYTES,
};

mod q44;
mod thresholds;
use thresholds::max_error_for_bits;

use oboro_core::{
    ChallengePhase, Ext12M31, ObroHeader, QromWorldBBudget, TranscriptError, WireError, WireLimits,
    M31, WIRE_HEADER_LEN, WORLD_B_C_LIFT, WORLD_B_MIN_SECURITY_BITS,
};
use oboro_pcs::merkle_q44::Q44VerificationPlan;
use oboro_pcs::udr::require_policy3_security;
use oboro_pcs::{CirclePoint, Q44SegmentGeometry};

use oboro_pcs::wire::{
    begin_single_matrix_transcript, single_matrix_cap_depth, squeeze_digit_beta,
    supports_single_matrix_mode, PublicMatrixAnchor,
};

pub use oboro_pcs::wire::{
    build_eq_table, eval_boolean_mle_ext12, eval_deg2_from_012, eval_ext12_circle_coeff_row,
    eval_packed_stele_u_psc, halve_ext12, hash_u1_rows, verify_stele_u_homogeneous_subspace,
    OpenedColumnPair, SingleMatrixCertificate as ObmCertificate, SingleMatrixProof as ObpProof,
    SingleMatrixStatement as PublicStatement, VerifyError, MODEL_MERKLE_SOURCE_ID,
    WITNESS_COMMITTED_ROWS, WITNESS_MERKLE_SOURCE_ID,
};

/// Reads inference Section 0 under the default private IO bucket schedule.
/// Checks the artifact size, exact header length, inference tag and descriptor geometry.
/// A private IO descriptor requires the `ZK_TV0` bit. The returned statement is
/// untrusted. Later sections, token inclusion and inference claims need separate verification.
pub fn read_inference_statement_v1(
    proof_bytes: &[u8],
    limits: &WireLimits,
) -> Result<oboro_core::wire::PublicStatement, WireError> {
    let (header, payload) = ObroHeader::decode_prefix_with_limits(proof_bytes, false, limits)?;
    let (_, body) = oboro_core::wire::WireCursor::new(payload).read_section(0)?;
    let statement = oboro_core::wire::PublicStatement::decode_section_body(body, &header, limits)?;
    statement.validate_pzk_buckets()?;
    Ok(statement)
}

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
///
/// A service requesting confidential verification can surface the typed rejection.
/// Supply the expected statement from the caller's trusted session context.
///
/// ```
/// use oboro_verifier::{verify_obp_bytes, VerifyError};
/// # use oboro_verifier::PublicStatement;
/// # use oboro_core::{ArithmeticProfile, RegimeFlags};
/// # use oboro_verifier::ObmCertificate;
/// # let expected = PublicStatement {
/// #     model: ObmCertificate {
/// #         profile: ArithmeticProfile::ExactCqis12M31WorldB, flags: RegimeFlags::default_zk_cached(),
/// #         rows_j: 1, cols_k: 16, log_cols_c: 5, blowup_bits: 2, r_rand: 1,
/// #         epochs_p: 1, q_open: 871, model_root: [0; 64],
/// #     }, epoch_index: 0, public_io_digest: [0; 64], world_b_numerator: 1,
/// # };
/// // The privacy check runs before the verifier reads the proof body.
/// assert_eq!(
///     verify_obp_bytes(&expected, &[]),
///     Err(VerifyError::ConfidentialProfileUnavailable),
/// );
/// ```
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
///
/// An application checking publicly disclosed weights and inputs can tighten the proof cap.
/// The verifier reports the actual encoded size when it exceeds that cap.
///
/// ```
/// use oboro_core::WireError;
/// use oboro_verifier::{verify_obp_bytes_with_policy, VerifyError, VerifyPolicy};
/// # use oboro_verifier::PublicStatement;
/// # use oboro_core::{ArithmeticProfile, RegimeFlags};
/// # use oboro_verifier::ObmCertificate;
/// # let expected = PublicStatement {
/// #     model: ObmCertificate {
/// #         profile: ArithmeticProfile::ExactCqis12M31WorldB, flags: RegimeFlags::default_zk_cached(),
/// #         rows_j: 1, cols_k: 16, log_cols_c: 5, blowup_bits: 2, r_rand: 1,
/// #         epochs_p: 1, q_open: 871, model_root: [0; 64],
/// #     }, epoch_index: 0, public_io_digest: [0; 64], world_b_numerator: 1,
/// # };
/// let mut policy = VerifyPolicy::public_fixture_v1();
/// policy.max_obp_bytes = 64 * 1024;
/// let bytes = vec![0; policy.max_obp_bytes + 1];
/// assert_eq!(
///     verify_obp_bytes_with_policy(&expected, &bytes, &policy),
///     Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize {
///         declared: 65_537, max_allowed: 65_536,
///     })),
/// );
/// ```
pub fn verify_obp_bytes_with_policy(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
    policy: &VerifyPolicy,
) -> Result<VerificationReport, VerifyError> {
    verify_with_phases(
        stmt,
        proof_bytes,
        policy,
        cfg!(feature = "parallel-q44"),
        |_| {},
    )
}

/// Verify with the same policy using sequential, portable scalar Q44 hashing.
/// This provides an exact reference when comparing the runtime-selected workers.
#[cfg(feature = "parallel-q44")]
pub fn verify_obp_bytes_with_policy_sequential(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
    policy: &VerifyPolicy,
) -> Result<VerificationReport, VerifyError> {
    verify_with_phases(stmt, proof_bytes, policy, false, |_| {})
}

fn verify_with_phases(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
    policy: &VerifyPolicy,
    parallel: bool,
    mut completed: impl FnMut(CompletedPhase),
) -> Result<VerificationReport, VerifyError> {
    policy.validate()?;
    // The fixture certificate projects to a fixed-size verifier manifest.
    for (length, cap) in [
        (proof_bytes.len(), policy.max_obp_bytes),
        (
            ObmCertificate::VERIFIER_MANIFEST_BYTES,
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
    let max_payload = stmt.model.validated_payload_bound()?;
    let (header, _) = ObroHeader::decode_prefix(proof_bytes, true)?;
    if header.profile != stmt.model.profile || header.flags != stmt.model.flags {
        return Err(VerifyError::HeaderMismatchWithStatement);
    }
    if !supports_single_matrix_mode(stmt.model.profile, stmt.model.flags) {
        return Err(VerifyError::MalformedPayload {
            reason: "single-matrix verifier requires dense Exact-CQIS 12-M31 with ZK_TV0",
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

    // The certified dimensions bound all possible Q44 draw patterns. Reject excess
    // wire bytes before allocating section records, coupled rows, or opening bundles.
    let max_bytes = WIRE_HEADER_LEN + max_payload;
    if proof_bytes.len() > max_bytes {
        return Err(WireError::PayloadExceedsMaxSize {
            declared: proof_bytes.len() as u64,
            max_allowed: max_bytes,
        }
        .into());
    }
    let proof = ObpProof::from_obp_bytes(proof_bytes, true)?;
    let anchor = PublicMatrixAnchor::from_statement(stmt)?;
    if proof.anchor != anchor {
        return Err(VerifyError::HeaderMismatchWithStatement);
    }

    if proof.sumcheck_rounds.len() != log_k
        || proof.u1_d0.len() != c_len
        || proof.u1_d1.len() != c_len
        || proof.u1_model.len() != c_len
        || proof.u1_u.len() != c_len
    {
        return Err(VerifyError::MalformedPayload {
            reason: "proof vector dimensions mismatch model geometry",
        });
    }

    // Packing layout for U_row: [w_{0,0..2}, ..., w_{m-1,0..2}, u_{Y,1}, u_{Y,2}, r_y0, r_y1] -> 3*log_k + 4 <= cols_k.
    let u_packed_len = 3 * log_k + 4;
    // 4. Replay linear non-Clone Transcript512 with strict post-claim (r_b, beta) & NC-0630 ordering.
    let [model_opening, witness_opening] = proof.openings.segments.as_slice() else {
        return Err(VerifyError::MalformedPayload {
            reason: "single-matrix proof requires one model segment and one witness segment",
        });
    };
    completed(CompletedPhase::PreflightAndDecode);
    let mut tr = begin_single_matrix_transcript(&proof.header, &anchor, &proof.wit_root)?;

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

    let queries = tr.squeeze_query_indices(
        0,
        b"l0_col_queries",
        domain_size,
        stmt.model.q_open as usize,
    )?;

    completed(CompletedPhase::TranscriptAndSumcheck);
    let model_geometry = Q44SegmentGeometry {
        source_id: MODEL_MERKLE_SOURCE_ID,
        active_rows: total_model_rows as u32,
        tree_depth: log_domain as u8,
        cap_depth: single_matrix_cap_depth(log_domain as u8),
    };
    let witness_geometry = Q44SegmentGeometry {
        source_id: WITNESS_MERKLE_SOURCE_ID,
        active_rows: WITNESS_COMMITTED_ROWS as u32,
        ..model_geometry
    };
    let limits = WireLimits {
        max_obp_bytes: policy.max_obp_bytes,
        ..WireLimits::default()
    };
    let plan = Q44VerificationPlan::new(
        model_geometry.tree_depth,
        model_geometry.cap_depth,
        &queries,
    )?;
    q44::authenticate_openings(
        q44::Opening {
            bundle: model_opening,
            geometry: model_geometry,
            root: &stmt.model.model_root,
        },
        q44::Opening {
            bundle: witness_opening,
            geometry: witness_geometry,
            root: &proof.wit_root,
        },
        &plan,
        &limits,
        parallel,
    )?;

    completed(CompletedPhase::Merkle);
    // Both authenticated bundles use ascending distinct leaf order. Sampling and
    // the Policy 3 budget use the original number of draws, including repeats.
    let verified_queries = queries.len();
    let odd_coset_generator = CirclePoint::subgroup_generator(log_domain + 1)?;
    let eq_rj = build_eq_table(&r_j);
    let epoch_mask_offset = rows_j + 12 * (1 + stmt.epoch_index as usize);
    for ((&query_index, model_column), witness_column) in plan
        .indices()
        .iter()
        .zip(&model_opening.opened_columns)
        .zip(&witness_opening.opened_columns)
    {
        let pt = odd_coset_generator.mul_scalar(2 * query_index as u64 + 1);

        // Check coupled model row fold: sum_j eq(r_j, j) * W[j, q] + r_y * c_W[q] == Enc(u1_model)[q].
        let mut folded_model_col = Ext12M31::ZERO;
        for (j, &eq_val) in eq_rj.iter().enumerate() {
            folded_model_col += eq_val.scale_m31(model_column[j]);
        }
        let c_w_q = pack_12_m31(&model_column[epoch_mask_offset..epoch_mask_offset + 12]);
        folded_model_col += r_y * c_w_q;
        let rhs_model = eval_ext12_circle_coeff_row(&proof.u1_model, log_cols_c, pt);
        if folded_model_col != rhs_model {
            return Err(VerifyError::ModelCodewordConsistencyFailed { query_index });
        }

        // Check coupled witness row folds:
        // u1_d0[q] == d_0[q] + r_y * c_d0[q]
        // u1_d1[q] == d_1[q] + r_y * c_d1[q]
        // u1_u[q]  == U_row[q] + gamma * R_ood[q]
        let d0_q = Ext12M31::from_m31(witness_column[0]);
        let d1_q = Ext12M31::from_m31(witness_column[1]);
        let c_d0_q = pack_12_m31(&witness_column[2..14]);
        let c_d1_q = pack_12_m31(&witness_column[14..26]);
        let u_row_q = pack_12_m31(&witness_column[26..38]);
        let r_ood_q = pack_12_m31(&witness_column[38..50]);

        if d0_q + r_y * c_d0_q != eval_ext12_circle_coeff_row(&proof.u1_d0, log_cols_c, pt)
            || d1_q + r_y * c_d1_q != eval_ext12_circle_coeff_row(&proof.u1_d1, log_cols_c, pt)
            || u_row_q + gamma * r_ood_q != eval_ext12_circle_coeff_row(&proof.u1_u, log_cols_c, pt)
        {
            return Err(VerifyError::WitnessCodewordConsistencyFailed { query_index });
        }
    }

    completed(CompletedPhase::ColumnChecks);
    Ok(VerificationReport {
        pq_qrom_bits,
        verified_queries,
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
    mod algebra;
    mod errors;
    mod wire;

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
    fn public_fixture_preflights_the_certified_geometry_before_reading_sections() {
        let mut stmt = small_domain_statement();
        stmt.model.blowup_bits = 2;
        stmt.model.q_open = 871;
        // 128 distinct leaves need zero siblings, 128 salts and 128 full columns per
        // segment. The fixture has 25 model rows, 50 witness rows, C=32 and log K=4.
        let max_payload = 848 + 4 * 144 + 192 * 32 + 2 * (27 + 128 * 64) + 128 * (25 + 50) * 4;
        for extra in [0, 1] {
            let payload = max_payload + extra;
            let mut proof = ObroHeader::new(stmt.model.profile, stmt.model.flags, payload as u64)
                .encode()
                .to_vec();
            proof.resize(WIRE_HEADER_LEN + payload, 0xff);
            let error = verify_public_fixture_obp_bytes(&stmt, &proof).unwrap_err();
            let expected = if extra == 0 {
                WireError::UnexpectedSectionId {
                    expected: 0,
                    actual: 0xff,
                }
            } else {
                WireError::PayloadExceedsMaxSize {
                    declared: proof.len() as u64,
                    max_allowed: WIRE_HEADER_LEN + max_payload,
                }
            };
            assert_eq!(error, VerifyError::Wire(expected));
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
    fn only_the_reduced_query_fixture_policy_passes_a_sub_128_bit_budget() {
        let mut stmt = small_domain_statement();
        stmt.model.blowup_bits = 2;
        let header = ObroHeader::new(stmt.model.profile, stmt.model.flags, 0).encode();
        let strict = VerifyPolicy::strict_v1();
        assert_eq!(
            verify_obp_bytes_with_policy(&stmt, &header, &strict),
            Err(VerifyError::ConfidentialProfileUnavailable)
        );
        let weak = verify_public_fixture_obp_bytes(&stmt, &header);
        assert!(matches!(weak, Err(VerifyError::Transcript(
            TranscriptError::InsufficientPqQromSecurity { achieved_bits, required_bits }
        )) if achieved_bits < 128.0 && required_bits == 128.0));

        let reduced = VerifyPolicy::insecure_reduced_queries_for_testing();
        // The same declared budget now reaches the first missing proof section.
        assert_eq!(
            verify_obp_bytes_with_policy(&stmt, &header, &reduced),
            Err(VerifyError::Wire(WireError::UnexpectedEof {
                needed: 1,
                remaining: 0
            }))
        );
        let eps = oboro_core::transcript::binary64_power_of_two(-127);
        for policy in [strict, VerifyPolicy::public_fixture_v1()] {
            assert!(matches!(
                policy.security_bits(eps, 0.0),
                Err(VerifyError::Transcript(
                    TranscriptError::InsufficientPqQromSecurity { .. }
                ))
            ));
        }
        let diagnostic = reduced.security_bits(eps, 0.0).unwrap();
        assert!((126.99..127.01).contains(&diagnostic));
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
