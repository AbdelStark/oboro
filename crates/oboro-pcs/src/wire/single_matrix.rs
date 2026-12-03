//! Fiat-Shamir messages common to both endpoints of the single-matrix proof.

use super::PublicStatement;
use oboro_core::{
    sha512, ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags, Transcript512, TranscriptError,
};

/// The single-matrix relation supports one dense, cached Exact-CQIS 12-M31 contraction.
pub fn supports_single_matrix_mode(profile: ArithmeticProfile, flags: RegimeFlags) -> bool {
    profile == ArithmeticProfile::ExactCqis12M31WorldB && flags == RegimeFlags::default_zk_cached()
}

/// Binds the wire header, model certificate, statement and salted witness commitment.
/// The single matrix has no lookup subproof. Its witness root also commits the mask rows.
pub fn begin_single_matrix_transcript(
    header: &ObroHeader,
    stmt: &PublicStatement,
    wit_root: &[u8; 64],
) -> Result<Transcript512, TranscriptError> {
    let mut tr = Transcript512::new(b"OBRO-single-matrix-v2");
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
