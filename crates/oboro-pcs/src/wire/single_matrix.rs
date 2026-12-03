//! Fiat-Shamir messages common to both endpoints of the single-matrix proof.

use super::{PublicStatement, MAX_OPENINGS, MAX_U1_LOG_COLS, WITNESS_COMMITTED_ROWS};
use crate::LEAF_SALT_BYTES;
use oboro_core::{
    sha512, ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags, Transcript512, TranscriptError,
};
use oboro_core::{WireLimits, WIRE_HEADER_LEN};

/// The single-matrix relation supports one dense, cached Exact-CQIS 12-M31 contraction.
pub fn supports_single_matrix_mode(profile: ArithmeticProfile, flags: RegimeFlags) -> bool {
    profile == ArithmeticProfile::ExactCqis12M31WorldB && flags == RegimeFlags::default_zk_cached()
}

/// Binds the wire header, model certificate, statement and salted witness commitment.
/// The witness root also commits the mask rows. The v3 transcript binds the
/// suffix-product Stele-U relation and the nonzero OOD blinding challenge.
pub fn begin_single_matrix_transcript(
    header: &ObroHeader,
    stmt: &PublicStatement,
    wit_root: &[u8; 64],
) -> Result<Transcript512, TranscriptError> {
    let mut tr = Transcript512::new(b"OBRO-single-matrix-v3");
    tr.absorb_wire_header(&header.encode())?;
    tr.absorb_phase1_root(
        b"model_manifest_digest",
        &sha512(&stmt.model.to_obm_bytes()),
    )?;
    tr.absorb_u64(b"epoch_index", u64::from(stmt.epoch_index))?;
    tr.absorb_u64(b"world_b_numerator", stmt.world_b_numerator)?;
    tr.absorb_digest(b"public_io_digest", &stmt.public_io_digest)?;
    tr.absorb_phase1_root(b"wit_root", wit_root)?;
    Ok(tr)
}

/// Binds both PSC-blinded digit claims before deriving their combination challenge.
pub fn squeeze_digit_beta(
    tr: &mut Transcript512,
    claims: [Ext12M31; 2],
) -> Result<Ext12M31, TranscriptError> {
    tr.begin_claim_batch(claims.len())?;
    tr.absorb_virtual_claim(b"digit_claim:0", claims[0])?;
    tr.absorb_virtual_claim(b"digit_claim:1", claims[1])?;
    tr.squeeze_batch_rlc_challenge(b"digit_rlc_beta")
}

/// Compute the exact .obp body size for the bounded single-matrix format.
/// All dimensions are checked before using them as shifts, sizes or row counts.
pub fn checked_obp_payload_len(
    rows_j: usize,
    cols_k: usize,
    log_cols_c: u32,
    blowup_bits: u32,
    epochs_p: usize,
    q_open: usize,
) -> Result<usize, &'static str> {
    let limits = WireLimits::default();
    if !(1..=MAX_OPENINGS).contains(&q_open) {
        return Err("q_open outside supported wire range");
    }
    let tree_depth = u64::from(log_cols_c) + u64::from(blowup_bits);
    if log_cols_c > u32::from(MAX_U1_LOG_COLS) || tree_depth > 30 {
        return Err("coefficient or Circle domain exceeds supported geometry");
    }
    if !rows_j.is_power_of_two() || !cols_k.is_power_of_two() {
        return Err("rows_j and cols_k must be powers of two");
    }
    if cols_k < 3 * cols_k.trailing_zeros() as usize + 4 {
        return Err("cols_k too small for packed Stele-U + PSC + digit-claim mask coefficients");
    }
    if blowup_bits == 0 {
        return Err("single-matrix Circle domain must exceed the coefficient row width");
    }
    if epochs_p == 0 {
        return Err("single-matrix certificate requires at least one online epoch");
    }
    let total_model_rows = epochs_p
        .saturating_add(1)
        .saturating_mul(12)
        .saturating_add(rows_j);
    if total_model_rows > limits.max_active_rows as usize {
        return Err("model column exceeds wire row limit");
    }
    let c_len = 1u64 << log_cols_c;
    let log_k = u64::from(cols_k.trailing_zeros());
    let fixed_prefix = 64 // wit_root
        + 2 * 48 // digit_claims
        + 4 // sumcheck_rounds len
        + log_k * 3 * 48 // sumcheck_rounds
        + 3 * 48 // psc_y_poly
        + 48; // delta_ood
    let u1_bytes = 4 * (4 + c_len * 48);
    let per_opening = 4 // query_index
        + (4 + total_model_rows as u64 * 4)
        + (LEAF_SALT_BYTES as u64 + 4 + tree_depth * 64)
        + (4 + WITNESS_COMMITTED_ROWS as u64 * 4)
        + (LEAF_SALT_BYTES as u64 + 4 + tree_depth * 64);
    let payload_len = fixed_prefix + u1_bytes + 4 + q_open as u64 * per_opening;
    if WIRE_HEADER_LEN as u64 + payload_len > limits.max_obp_bytes as u64 {
        return Err("proof exceeds artifact byte limit");
    }
    Ok(payload_len as usize)
}
