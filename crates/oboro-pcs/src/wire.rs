//! Canonical RFC-0001 containers and the public single-matrix reference relation.

mod anchor;
pub mod manifest;
mod reference_proof;
pub use anchor::{ProofStatement, PublicMatrixAnchor};
pub mod openings;
mod reference_manifest;
pub use openings::Q44DeduplicatedProof;
mod private_digit;
pub use private_digit::{
    PrivateDigitChallengesV2, PrivateDigitProjectionV2, PrivateDigitReductionV2,
    PrivateSingleDigitVerifierV2,
};
mod private_model_fold;
pub use private_model_fold::{
    ApprovedMatrixCenterV1, PrivateApprovedProjection, PrivateMatrixCenterCheckV1,
    PrivateMatrixCenterDrawV1, PrivateMatrixCenterReceiptV1, PrivateMatrixSelfReceiptV1,
    PrivateMatrixSelfRegistrationV1, PrivateModelFoldCountsV2, PrivateModelFoldVerifierV2,
    PrivateSingletonModelPlanV2, PrivateTokenFoldDrawV2, PrivateTokenFoldEndpointsV2,
    PrivateTokenFoldVerifierV2, PrivateTokenPscProjectionV2, PrivateWitnessFoldVerifierV2,
};
mod private_masks;
pub use private_masks::{replay_private_witness_mask_prefix_v2, PrivateWitnessMaskReplayV2};
mod private_roots;
pub use private_roots::{
    begin_private_lookup_roots_v2, bind_private_lookup_roots_v2, PrivateLookupCountsV2,
    PrivateLookupPlanV2,
};
mod private_token_q44;
mod private_v2;
pub use private_token_q44::{PrivateTokenQ44SourceV2, PrivateTokenQ44VerifierV2};
pub mod proof;
pub use manifest::{ObmCertificate, ObmDecodeMode};
pub use oboro_core::wire::PublicStatement;
pub use private_v2::{begin_private_inference_v2, bind_private_inference_prefix_v2};
pub use proof::ObpProof;
pub mod sections;

mod error;
pub use error::VerifyError;

mod single_matrix;
pub use single_matrix::{
    begin_single_matrix_transcript, checked_obp_payload_bound, single_matrix_cap_depth,
    squeeze_digit_beta, supports_single_matrix_mode,
};

use crate::circle::eval_circle_coeff_row_ext;
use crate::{validate_circle_randomizer_tail, CirclePoint, MerkleAuthPath512, UdrError};
use oboro_core::{ArithmeticProfile, Ext12M31, ExtensionField, ObroHeader, RegimeFlags, M31};

/// Statement carrying the certified single-matrix model geometry.
pub type SingleMatrixStatement = oboro_core::wire::SingleMatrixStatement<SingleMatrixCertificate>;

// Single-matrix proof limits from docs/spec/10-data-model.md §6.
pub const MAX_OPENINGS: usize = 8_192;
pub const MAX_U1_LOG_COLS: u8 = 20;

/// Source ID tags bound into VZP `SaltedMerkleTree512` leaf headers.
pub const MODEL_MERKLE_SOURCE_ID: u32 = 1;
pub const WITNESS_MERKLE_SOURCE_ID: u32 = 2;

/// Number of base `M31` rows in the witness commitment:
/// - `0`: `d_0` narrow digit row
/// - `1`: `d_1` narrow quotient row
/// - `2..14`: `PSC` mask `c_d0` (`12` `M31` limbs)
/// - `14..26`: `PSC` mask `c_d1` (`12` `M31` limbs)
/// - `26..38`: `Stele-U + PSC` packed mask polynomial `U_row` (`12` `M31` limbs)
/// - `38..50`: OOD blinding polynomial `R_ood` (`12` `M31` limbs)
pub const WITNESS_COMMITTED_ROWS: usize = 50;

/// Public model commitment certificate serialized inside `.obm` (`OBRM`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleMatrixCertificate {
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub rows_j: u32,
    pub cols_k: u32,
    pub log_cols_c: u8,
    pub blowup_bits: u8,
    pub r_rand: u32,
    pub epochs_p: u32,
    pub q_open: u32,
    pub model_root: [u8; 64],
}

impl SingleMatrixCertificate {
    /// Check all dimensions required to commit and open one matrix proof.
    pub fn validate_geometry(&self) -> Result<(), VerifyError> {
        self.validated_payload_bound().map(|_| ())
    }

    /// Validate the geometry and return the largest compact proof payload any draw can produce.
    /// The fixed outer wire header is excluded.
    pub fn validated_payload_bound(&self) -> Result<usize, VerifyError> {
        if self.q_open == 0 {
            return Err(UdrError::ZeroOpeningQueries.into());
        }
        let log_cols = u32::from(self.log_cols_c);
        let blowup = u32::from(self.blowup_bits);
        let bound = checked_obp_payload_bound(
            self.rows_j as usize,
            self.cols_k as usize,
            log_cols,
            blowup,
            self.epochs_p as usize,
            self.q_open as usize,
        )
        .map_err(|reason| VerifyError::MalformedPayload { reason })?;
        crate::SteleUMask::<Ext12M31>::validate_packing(log_cols + blowup)?;
        validate_circle_randomizer_tail(self.cols_k as usize, self.r_rand as usize, log_cols)?;
        Ok(bound)
    }

    /// Numerical union bound using uncertified model and witness geometries.
    /// Applying the tensor-folding proximity theorem to the prototype's coupled
    /// mask challenges requires a separate argument.
    pub fn pcs_error(&self, c_cols: usize, n_domain: usize) -> Result<f64, UdrError> {
        let column_bits = u32::from(self.log_cols_c);
        let domain_bits = column_bits + u32::from(self.blowup_bits);
        if 1usize.checked_shl(column_bits) != Some(c_cols)
            || 1usize.checked_shl(domain_bits) != Some(n_domain)
        {
            return Err(UdrError::InvalidCodeGeometry { c_cols, n_domain });
        }
        let table_error = |rows: u64| {
            crate::compute_policy3_udr_pcs_error(
                c_cols,
                n_domain,
                rows.next_power_of_two().trailing_zeros(),
                self.q_open as usize,
            )
        };
        let model = table_error(self.total_model_rows())?;
        let witness = table_error(WITNESS_COMMITTED_ROWS as u64)?;
        Ok(oboro_core::transcript::round_error_up(model + witness))
    }

    /// Exact data and mask row count, including on 32-bit hosts.
    pub const fn total_model_rows(&self) -> u64 {
        self.rows_j as u64 + 12 * (1 + self.epochs_p as u64)
    }
}

/// Opened column bundle at a single `Transcript512`-squeezed Circle domain index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenedColumnPair {
    pub query_index: usize,
    pub model_column: Vec<M31>,
    pub model_path: MerkleAuthPath512,
    pub witness_column: Vec<M31>,
    pub witness_path: MerkleAuthPath512,
}

/// The public single-matrix projection of the six-section `OBRO` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleMatrixProof {
    pub header: ObroHeader,
    pub anchor: PublicMatrixAnchor,
    pub wit_root: [u8; 64],
    pub digit_claims: [Ext12M31; 2],
    /// Degree-2 round polynomials `[g_l(0), g_l(1), g_l(2)]` for `l in 0..log_k`.
    pub sumcheck_rounds: Vec<[Ext12M31; 3]>,
    /// Final `PSC(Y)` degree-2 polynomial `[g_Y(0), g_Y(1), g_Y(2)]`.
    pub psc_y_poly: [Ext12M31; 3],
    /// OOD mask scalar `delta_ood = sum_i basis[i] * R_ood[i]`.
    pub delta_ood: Ext12M31,
    /// Coupled `PSC`-masked coefficient rows (`len = 2^log_cols_c` each, in `Ext12M31`):
    /// `u1_d0 = d_0 + r_Y * c_d0`, `u1_d1 = d_1 + r_Y * c_d1`, `u1_model = W_fold + r_Y * c_W`,
    /// and `u1_u = U_row + gamma * R_ood`.
    pub u1_d0: Vec<Ext12M31>,
    pub u1_d1: Vec<Ext12M31>,
    pub u1_model: Vec<Ext12M31>,
    pub u1_u: Vec<Ext12M31>,
    pub openings: Q44DeduplicatedProof,
}

/// Evaluates a degree-2 polynomial given `[g(0), g(1), g(2)]` at a point in the same field:
/// `g(X) = c0 + c1 X + c2 X^2`, where `c0 = g(0)`, `c2 = (g(2) - 2 g(1) + g(0)) / 2`, `c1 = g(1) - g(0) - c2`.
pub fn eval_deg2_from_012<F: ExtensionField>(evals: &[F; 3], x: F) -> F {
    let g0 = evals[0];
    let g1 = evals[1];
    let g2 = evals[2];
    let num_c2 = g2 - (g1 + g1) + g0;
    let c2 = num_c2.halve();
    let c1 = g1 - g0 - c2;
    g0 + x * (c1 + x * c2)
}

pub fn halve_ext12(x: Ext12M31) -> Ext12M31 {
    Ext12M31([x.0[0].halve(), x.0[1].halve(), x.0[2].halve()])
}

pub fn build_eq_table(r: &[Ext12M31]) -> Vec<Ext12M31> {
    let mut table = vec![Ext12M31::ONE];
    for &ri in r {
        let mut next = Vec::with_capacity(table.len() * 2);
        let one_minus = Ext12M31::ONE - ri;
        for &v in &table {
            next.push(v * one_minus);
        }
        for &v in &table {
            next.push(v * ri);
        }
        table = next;
    }
    table
}

pub fn eval_boolean_mle_ext12(evals: &[Ext12M31], r: &[Ext12M31]) -> Ext12M31 {
    let eq = build_eq_table(r);
    assert_eq!(evals.len(), eq.len());
    let mut sum = Ext12M31::ZERO;
    for (&v, &e) in evals.iter().zip(eq.iter()) {
        sum += v * e;
    }
    sum
}

pub fn verify_stele_u_homogeneous_subspace(
    packed: &[Ext12M31],
    log_k: usize,
) -> Result<(), VerifyError> {
    verify_stele_subspace(packed, log_k)
}

fn verify_stele_subspace<F: ExtensionField>(packed: &[F], log_k: usize) -> Result<(), VerifyError> {
    let prefix = log_k
        .checked_mul(3)
        .and_then(|len| packed.get(..len))
        .ok_or(VerifyError::MalformedPayload {
            reason: "truncated packed Stele-U coefficients",
        })?;
    let mut total_sum = F::ZERO;
    // The Plain reduction of each earlier absent variable contributes
    // phi(1) = 2. Thus round j contributes 2^j * (w_j(0) + w_j(1)).
    for (round, w) in prefix.chunks_exact(3).enumerate().rev() {
        if round + 1 < log_k && w[0] != F::ZERO {
            return Err(VerifyError::SteleUZeroSumViolated);
        }
        total_sum = total_sum + total_sum + w[0] + w[0] + w[1] + w[2];
    }
    if total_sum != F::ZERO {
        return Err(VerifyError::SteleUZeroSumViolated);
    }
    Ok(())
}

pub fn eval_packed_stele_u_psc(
    packed: &[Ext12M31],
    r_k: &[Ext12M31],
    r_y: Ext12M31,
    beta: Ext12M31,
) -> Ext12M31 {
    eval_stele_psc(packed, r_k, r_y, beta, 2)
}

/// Evaluate the occupied part of a registered singleton's packed Stele/PSC row.
pub fn eval_private_singleton_stele_psc<F: ExtensionField>(
    packed: &[F],
    r_k: &[F],
    r_y: F,
    beta: F,
    groups: usize,
) -> Result<F, VerifyError> {
    if !(1..=30).contains(&r_k.len())
        || !matches!(groups, 2 | 4)
        || packed.len() < 3 * r_k.len() + 2 + groups
    {
        return Err(VerifyError::MalformedPayload {
            reason: "invalid packed private singleton Stele/PSC dimensions",
        });
    }
    Ok(eval_stele_psc(packed, r_k, r_y, beta, groups))
}

fn eval_stele_psc<F: ExtensionField>(packed: &[F], r_k: &[F], r_y: F, beta: F, groups: usize) -> F {
    let m = r_k.len();
    let mut acc = F::ZERO;
    let mut prod_all_rk = F::ONE;
    // Each w_l(X_l) is multiplied by the product of the subsequent X_j.
    for (&rk, w) in r_k.iter().zip(packed.chunks_exact(3)) {
        let w_at_r = w[0] + rk * (w[1] + rk * w[2]);
        acc = acc * rk + w_at_r;
        prod_all_rk *= rk;
    }
    let u_y1 = packed[3 * m];
    let u_y2 = packed[3 * m + 1];
    let masks = &packed[3 * m + 2..3 * m + 2 + groups];
    let combined = masks.iter().rev().fold(F::ZERO, |s, &x| s * beta + x);
    acc + combined * prod_all_rk + r_y * (u_y1 + r_y * u_y2)
}

pub fn eval_ext12_circle_coeff_row(
    coeffs: &[Ext12M31],
    log_cols: u32,
    point: CirclePoint,
) -> Ext12M31 {
    eval_circle_coeff_row_ext(coeffs, log_cols, point)
}

pub fn hash_u1_rows(
    u1_d0: &[Ext12M31],
    u1_d1: &[Ext12M31],
    u1_model: &[Ext12M31],
    u1_u: &[Ext12M31],
) -> [u8; 64] {
    let mut h = oboro_core::Sha512::new();
    h.update(b"OBORO-U1-ROWS-V1:");
    for row in [u1_d0, u1_d1, u1_model, u1_u] {
        h.update(&(row.len() as u64).to_le_bytes());
        for &x in row {
            h.update(&x.to_le_bytes());
        }
    }
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certificate_budget_uses_its_own_geometry_and_wide_row_count() {
        let mut cert = SingleMatrixCertificate {
            profile: ArithmeticProfile::ExactCqis12M31WorldB,
            flags: RegimeFlags::default_zk_cached(),
            rows_j: 8,
            cols_k: 16,
            log_cols_c: 5,
            blowup_bits: 2,
            r_rand: 9,
            epochs_p: 4,
            q_open: 871,
            model_root: [0; 64],
        };
        assert!(cert.pcs_error(32, 128).is_ok());
        assert!(cert.pcs_error(32, 256).is_err());
        assert!(cert.pcs_error(16, 128).is_err());
        cert.log_cols_c = u8::MAX;
        assert!(cert.pcs_error(32, 128).is_err());
        cert.epochs_p = u32::MAX;
        cert.rows_j = u32::MAX;
        assert_eq!(cert.total_model_rows(), 55_834_574_847);
    }
}
