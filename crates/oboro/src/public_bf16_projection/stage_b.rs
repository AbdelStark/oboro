//! End-to-end RFC-0015 Stage B committed-output succinct BF16 single-rounding proofs
//! (`OBRB` v2 + compact `OBPO` v3), requiring ZERO `OBRY` served-output bytes and ZERO
//! `OBPC` diagonal bytes on disk.
//!
//! Hidden-layer BF16 outputs `Y[p, o]` stay committed inside the `W_wit` Circle-Ligerito
//! matrix (`wit_root`, column `y_col_index`) and are authenticated via a batched weighted
//! `LogUp-Star` binary fraction-tree GKR lookup over the finite BF16 cell table.

#[cfg(feature = "proving")]
use super::obrs_packed::{
    encode_mu_sparse_compact_into, write_ext16_packed31, write_gkr_packed31, write_uleb128,
};
use super::obrs_packed::{
    read_ext16_packed31, read_gkr_packed31, read_mu_sparse_compact, read_uleb128_canon,
    EXT16_PACKED_BYTES,
};
use super::succinct::{
    build_weight_opening_vectors, joint_context_digest, read_f, read_gkr,
    witness_compact_l0_layout, witness_pcs_weights,
};
#[cfg(feature = "proving")]
use super::succinct::{
    commit_m31_columns_matrix, fold_witness_coeff_rows, write_f, write_gkr, WitnessCommitment,
};
#[cfg(feature = "proving")]
use super::wire::{begin_frame, check_size};
use super::wire::{invalid, open_frame, HEADER_BYTES};
use super::*;
use oboro_core::{transcript::round_error_up, ExtensionField, WireCursor, WireLimits};
#[cfg(feature = "proving")]
use oboro_ir::native_fp::carry_collapse::{
    build_carry_collapse_witness, prove_stage_b_committed_rounding, prove_stage_b_compact_rounding,
    StageBCompactWitness, StageBWitness,
};
use oboro_ir::native_fp::carry_collapse::{
    verify_stage_b_committed_rounding, verify_stage_b_compact_rounding, CarryRegime,
    CompactGkrLayerProof, CompactGkrProof, FractionPair, StageBCommittedRoundingProof,
    StageBCompactPushforwardEntry, StageBCompactRoundingProof, StageBGridSchedule,
    StageBPushforwardEntry, MAX_CARRY_DEPTH, MAX_LOOKUP_PARTITION_SIZE, MAX_STAGE_B_UNIQUE_GRIDS,
    RANGE14_TABLE_LEN, RANGE16_TABLE_LEN,
};
use oboro_pcs::interlevel::{
    composed_recursive_error, validate_recursive_geometry, validate_recursive_geometry_compact,
};
use oboro_pcs::udr::require_policy3_security;
#[cfg(feature = "proving")]
use oboro_pcs::CompactL0Layout;

const OBRB_MAGIC: [u8; 4] = *b"OBRB";
const OBPO_MAGIC: [u8; 4] = *b"OBPO";
const MAX_FRAME_BYTES: usize = 32 << 20;
const MAX_STAGE_B_POSITIONS: usize = MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * 32;

/// Complete Stage B committed-output receipt for one registered weight tile over `P` positions:
/// ZERO `OBRY` bytes and ZERO `OBPC` diagonal bytes!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBCommittedReceipt {
    /// `OBRB` v2 committed-output rounding proof + compact witness Circle-Ligerito opening.
    pub obrb: Vec<u8>,
    /// `OBPO` v3 compact registered weight-tile opening bound to `(Hc, wit_root, pf_root, V_W)`.
    pub obpo: Vec<u8>,
}

/// Authenticated Stage B witness commitment returned by [`Bf16ProjectionAnchor::verify_stage_b_committed_projection`]
/// so downstream layer sumchecks can bind directly to the committed `y_words` column (`y_col_index`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBVerifiedCommitment {
    pub wit_root: [u8; 64],
    pub pushforward_root: [u8; 64],
    pub y_col_index: usize,
    pub live_rows: usize,
    pub padded_rows: usize,
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for Stage B committed-output
/// proofs, charging the weight opening, unified sumcheck, both range GKR trees, and the
/// Stage B weighted `cell_lut` GKR + `lambda_w`/`alpha_cell` pole degrees.
pub fn stage_b_interactive_error(
    anchor: &Bf16ProjectionAnchor,
    positions: usize,
    wit_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("invalid Stage B position count"));
    }
    let row_bits = anchor.row_bits()?;
    let pos_bits = positions.next_power_of_two().ilog2();
    let weight_deg = pos_bits + row_bits + (MAX_CARRY_DEPTH as u32 - 1);
    let err_weight = composed_recursive_error::<F>(&anchor.levels, weight_deg)?;

    let n = pos_bits + row_bits;
    let wit_deg = 5 * n
        + (MAX_CARRY_DEPTH as u32)
        + 4
        + 2 * n
        + 36
        + 4
        + 4
        + 65_536
        + 16_384
        + 3 * 1_161
        + 3 * (MAX_LOOKUP_PARTITION_SIZE as u32)
        + (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    let err_wit = composed_recursive_error::<F>(wit_levels, wit_deg)?;
    let total = round_error_up(err_weight + err_wit);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

fn init_stage_b_transcript(
    anchor: &Bf16ProjectionAnchor,
    hc: &[u8; 64],
    positions: usize,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-succinct-bf16-stage-b-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
    tr.absorb_u64(b"stage-b-positions", positions as u64)?;
    tr.absorb_digest(b"joint-context", hc)?;
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn init_stage_b_obpo3_transcript(
    anchor: &Bf16ProjectionAnchor,
    hc: &[u8; 64],
    wit_root: &[u8; 64],
    mu_stack_root: &[u8; 64],
    pushforward_root: &[u8; 64],
    r_idx: &[F],
    z: F,
    v_w: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-obpo3-stage-b-weight-opening-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
    tr.absorb_digest(b"joint-context", hc)?;
    tr.absorb_digest(b"rounding-witness-root", wit_root)?;
    tr.absorb_digest(b"rounding-mu-stack-root", mu_stack_root)?;
    tr.absorb_digest(b"stage-b-pushforward-root", pushforward_root)?;
    let mut bytes = Vec::with_capacity((r_idx.len() + 2) * F::WIRE_BYTES);
    for &c in r_idx {
        c.write_le_bytes(&mut bytes);
    }
    z.write_le_bytes(&mut bytes);
    v_w.write_le_bytes(&mut bytes);
    tr.absorb_bytes(b"obpo3-stage-b-weight-statement", &bytes)?;
    Ok(tr)
}

/// Packs Stage B committed witness columns (including `y_words` as the final column) into an
/// `M31` matrix, encodes active rows in parallel via `forward_eval_m31_batch8`, and commits with
/// `SaltedMerkleTree512`.
#[cfg(feature = "proving")]
pub fn commit_stage_b_witness_matrix(
    witness: &StageBWitness,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_id: u32,
    base_salts: Vec<[u8; 64]>,
) -> Result<WitnessCommitment, OboroError> {
    commit_m31_columns_matrix(
        &witness.committed_columns(),
        witness.inner.padded_rows,
        wit_levels,
        wit_source_id,
        base_salts,
    )
}

/// Encodes `OBRB` v1 fail-closed wire envelope containing the Stage B committed-output rounding
/// proof, `V_W`, and compact 31-bit Circle-Ligerito witness PCS opening (`CompactL0Layout`).
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrb_v1(
    proof: &StageBCommittedRoundingProof,
    v_w: F,
    flags: RegimeFlags,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_l0_layout: CompactL0Layout,
    wit_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = vec![
        proof.regime as u8,
        proof.carry_depth as u8,
        proof.u_limbs as u8,
        flags.bits(),
    ];
    payload.extend_from_slice(&(proof.live_rows as u32).to_le_bytes());
    payload.extend_from_slice(&(proof.k_width as u32).to_le_bytes());
    payload.extend_from_slice(&proof.wit_root);
    payload.extend_from_slice(&proof.mu_stack_root);
    payload.extend_from_slice(&proof.pushforward_root);
    write_f(&mut payload, v_w);

    payload.extend_from_slice(&(proof.mu_16_sparse.len() as u32).to_le_bytes());
    for &(val, count) in &proof.mu_16_sparse {
        payload.extend_from_slice(&val.to_le_bytes());
        payload.extend_from_slice(&count.to_le_bytes());
    }
    payload.extend_from_slice(&(proof.mu_14_sparse.len() as u32).to_le_bytes());
    for &(val, count) in &proof.mu_14_sparse {
        payload.extend_from_slice(&val.to_le_bytes());
        payload.extend_from_slice(&count.to_le_bytes());
    }
    payload.extend_from_slice(&(proof.pushforwards.len() as u32).to_le_bytes());
    for e in &proof.pushforwards {
        payload.extend_from_slice(&e.key.to_le_bytes());
        write_f(&mut payload, e.p_r);
        write_f(&mut payload, e.p_rs);
        write_f(&mut payload, e.p_ts);
        write_f(&mut payload, e.p_lut);
    }

    payload.extend_from_slice(&(proof.unified_rounds.len() as u32).to_le_bytes());
    for round in &proof.unified_rounds {
        for &v in round {
            write_f(&mut payload, v);
        }
    }
    payload.extend_from_slice(&(proof.col_evals_at_s.len() as u32).to_le_bytes());
    for &v in &proof.col_evals_at_s {
        write_f(&mut payload, v);
    }
    write_gkr(&mut payload, &proof.range16_gkr);
    payload.extend_from_slice(&(proof.col_evals_at_lut16.len() as u32).to_le_bytes());
    for &v in &proof.col_evals_at_lut16 {
        write_f(&mut payload, v);
    }
    write_gkr(&mut payload, &proof.cell_lut_gkr);
    payload.extend_from_slice(&(proof.col_evals_at_cell.len() as u32).to_le_bytes());
    for &v in &proof.col_evals_at_cell {
        write_f(&mut payload, v);
    }
    match &proof.range14_gkr {
        Some(gkr14) => {
            payload.push(1);
            write_gkr(&mut payload, gkr14);
        }
        None => payload.push(0),
    }
    payload.extend_from_slice(&(proof.col_evals_at_lut14.len() as u32).to_le_bytes());
    for &v in &proof.col_evals_at_lut14 {
        write_f(&mut payload, v);
    }
    payload.extend_from_slice(&(proof.fold_rounds.len() as u32).to_le_bytes());
    for round in &proof.fold_rounds {
        for &v in round {
            write_f(&mut payload, v);
        }
    }

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len() - 4,
        ..*limits
    };
    let len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let body_start = payload.len();
    wit_pcs.encode_compact_into(
        wit_levels,
        wit_source_ids,
        SourceKind::M31,
        Some(wit_l0_layout),
        &nested,
        &mut payload,
    )?;
    let pcs_len = payload.len() - body_start;
    payload[len_at..len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRB_MAGIC, 1, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes an `OBRB` v1 frame fail-closed into `(flags, v_w, StageBCommittedRoundingProof, pcs_body)`.
pub fn decode_obrb_v1<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(RegimeFlags, F, StageBCommittedRoundingProof, &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRB_MAGIC, 1, cap)?;
    let regime = CarryRegime::from_u8(cur.read_u8()?)
        .ok_or_else(|| invalid("unknown OBRB carry regime byte"))?;
    let carry_depth = usize::from(cur.read_u8()?);
    let u_limbs = usize::from(cur.read_u8()?);
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    if !(2..=MAX_CARRY_DEPTH).contains(&carry_depth) || u_limbs > (carry_depth - 1) / 2 {
        return Err(invalid("OBRB carry_depth or u_limbs out of range"));
    }
    let live_rows = cur.read_u32()? as usize;
    let k_width = cur.read_u32()? as usize;
    if live_rows == 0 || live_rows > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("OBRB live_rows out of range"));
    }
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k_width) {
        return Err(invalid("OBRB k_width outside 1..=16384"));
    }
    let wit_root = cur.read_digest512()?;
    let mu_stack_root = cur.read_digest512()?;
    let pushforward_root = cur.read_digest512()?;
    let v_w = read_f(&mut cur)?;

    let read_sparse =
        |cur: &mut WireCursor<'_>, max_entries: usize| -> Result<Vec<(u16, u32)>, OboroError> {
            let len = cur.read_u32()? as usize;
            if len > max_entries || cur.remaining() < len.saturating_mul(6) {
                return Err(invalid(
                    "OBRB sparse multiplicity count exceeds limit or remaining bytes",
                ));
            }
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let val = u16::from_le_bytes(cur.read_exact(2)?.try_into().expect("two bytes"));
                let cnt = cur.read_u32()?;
                out.push((val, cnt));
            }
            Ok(out)
        };
    let mu_16_sparse = read_sparse(&mut cur, RANGE16_TABLE_LEN)?;
    let mu_14_sparse = read_sparse(&mut cur, RANGE14_TABLE_LEN)?;

    let pf_len = cur.read_u32()? as usize;
    let pf_entry_bytes = 4 + 4 * F::WIRE_BYTES;
    if pf_len == 0
        || pf_len > MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN
        || cur.remaining() < pf_len.saturating_mul(pf_entry_bytes)
    {
        return Err(invalid(
            "OBRB pushforward count exceeds limit or remaining bytes",
        ));
    }
    let mut pushforwards = Vec::with_capacity(pf_len);
    for _ in 0..pf_len {
        let key = cur.read_u32()?;
        let p_r = read_f(&mut cur)?;
        let p_rs = read_f(&mut cur)?;
        let p_ts = read_f(&mut cur)?;
        let p_lut = read_f(&mut cur)?;
        pushforwards.push(StageBPushforwardEntry {
            key,
            p_r,
            p_rs,
            p_ts,
            p_lut,
        });
    }

    let unified_len = cur.read_u32()? as usize;
    if unified_len > 30 || cur.remaining() < unified_len.saturating_mul(4 * F::WIRE_BYTES) {
        return Err(invalid(
            "OBRB unified sumcheck depth exceeds 30 or remaining bytes",
        ));
    }
    let mut unified_rounds = Vec::with_capacity(unified_len);
    for _ in 0..unified_len {
        unified_rounds.push([
            read_f(&mut cur)?,
            read_f(&mut cur)?,
            read_f(&mut cur)?,
            read_f(&mut cur)?,
        ]);
    }
    let read_vec_f = |cur: &mut WireCursor<'_>, max_len: usize| -> Result<Vec<F>, OboroError> {
        let len = cur.read_u32()? as usize;
        if len > max_len || cur.remaining() < len.saturating_mul(F::WIRE_BYTES) {
            return Err(invalid(
                "OBRB scalar vector exceeds bound or remaining bytes",
            ));
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(read_f(cur)?);
        }
        Ok(out)
    };
    let max_cols = 2 * MAX_CARRY_DEPTH + 5;
    let col_evals_at_s = read_vec_f(&mut cur, max_cols)?;
    let range16_gkr = read_gkr(&mut cur)?;
    let col_evals_at_lut16 = read_vec_f(&mut cur, max_cols)?;
    let cell_lut_gkr = read_gkr(&mut cur)?;
    let col_evals_at_cell = read_vec_f(&mut cur, max_cols)?;
    let has_r14 = cur.read_u8()?;
    let range14_gkr = match has_r14 {
        0 => None,
        1 => Some(read_gkr(&mut cur)?),
        _ => return Err(invalid("invalid OBRB range14 presence tag")),
    };
    let col_evals_at_lut14 = read_vec_f(&mut cur, max_cols)?;

    let fold_len = cur.read_u32()? as usize;
    if fold_len > 30 || cur.remaining() < fold_len.saturating_mul(3 * F::WIRE_BYTES) {
        return Err(invalid(
            "OBRB fold sumcheck depth exceeds 30 or remaining bytes",
        ));
    }
    let mut fold_rounds = Vec::with_capacity(fold_len);
    for _ in 0..fold_len {
        fold_rounds.push([read_f(&mut cur)?, read_f(&mut cur)?, read_f(&mut cur)?]);
    }

    let pcs_len = cur.read_u32()? as usize;
    if pcs_len == 0 || pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRB witness PCS body length mismatch or trailing bytes",
        ));
    }
    let pcs_body = cur.read_exact(pcs_len)?;
    cur.ensure_empty(None)?;

    Ok((
        flags,
        v_w,
        StageBCommittedRoundingProof {
            live_rows,
            k_width,
            regime,
            carry_depth,
            u_limbs,
            wit_root,
            mu_stack_root,
            pushforward_root,
            mu_16_sparse,
            mu_14_sparse,
            pushforwards,
            unified_rounds,
            col_evals_at_s,
            range16_gkr,
            col_evals_at_lut16,
            cell_lut_gkr,
            col_evals_at_cell,
            range14_gkr,
            col_evals_at_lut14,
            fold_rounds,
        },
        pcs_body,
    ))
}

/// Encodes `OBRB` v2 canonical compact wire envelope for Stage B committed-output rounding:
/// - Bijective compact lookup multiplicities (`mu_16`, `mu_14`),
/// - Strictly ascending canonical delta-ULEB128 pushforward keys + 31-bit packed `Ext16M31`
///   (`248 B` vs `256 B` per entry + `~2.8 B` saved per key),
/// - Canonical 31-bit packed `Ext16M31` (`62 B/scalar`) and compact `u8` depth/GKR framing,
/// - Compact 31-bit Circle-Ligerito witness PCS opening (`CompactL0Layout`).
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrb_v2(
    proof: &StageBCommittedRoundingProof,
    v_w: F,
    flags: RegimeFlags,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_l0_layout: CompactL0Layout,
    wit_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let max_cols = 2 * MAX_CARRY_DEPTH + 5;
    let max_pf_key = (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    if proof.pushforwards.is_empty()
        || proof.pushforwards.len() > MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN
        || proof.unified_rounds.len() > 30
        || proof.fold_rounds.len() > 30
        || proof.col_evals_at_s.len() > max_cols
        || proof.col_evals_at_lut16.len() > max_cols
        || proof.col_evals_at_cell.len() > max_cols
        || proof.col_evals_at_lut14.len() > max_cols
    {
        return Err(invalid("OBRB v2 algebraic vector count exceeds wire bound"));
    }
    let mut payload = vec![
        proof.regime as u8,
        proof.carry_depth as u8,
        proof.u_limbs as u8,
        flags.bits(),
    ];
    payload.extend_from_slice(&(proof.live_rows as u32).to_le_bytes());
    payload.extend_from_slice(&(proof.k_width as u32).to_le_bytes());
    payload.extend_from_slice(&proof.wit_root);
    payload.extend_from_slice(&proof.mu_stack_root);
    payload.extend_from_slice(&proof.pushforward_root);
    write_ext16_packed31(v_w, &mut payload);

    let max_tot = MAX_LOOKUP_PARTITION_SIZE as u64;
    encode_mu_sparse_compact_into(
        &proof.mu_16_sparse,
        RANGE16_TABLE_LEN,
        max_tot,
        cap,
        &mut payload,
    )?;
    encode_mu_sparse_compact_into(
        &proof.mu_14_sparse,
        RANGE14_TABLE_LEN,
        max_tot,
        cap,
        &mut payload,
    )?;

    payload.extend_from_slice(&(proof.pushforwards.len() as u32).to_le_bytes());
    let mut prev_key: Option<u32> = None;
    for e in &proof.pushforwards {
        if e.key >= max_pf_key {
            return Err(invalid("OBRB v2 pushforward key out of range"));
        }
        let gap = match prev_key {
            None => e.key,
            Some(prev) => {
                if e.key <= prev {
                    return Err(invalid(
                        "OBRB v2 pushforward keys must be strictly ascending",
                    ));
                }
                e.key - prev - 1
            }
        };
        prev_key = Some(e.key);
        write_uleb128(gap, &mut payload);
        write_ext16_packed31(e.p_r, &mut payload);
        write_ext16_packed31(e.p_rs, &mut payload);
        write_ext16_packed31(e.p_ts, &mut payload);
        write_ext16_packed31(e.p_lut, &mut payload);
    }

    payload.push(proof.unified_rounds.len() as u8);
    for round in &proof.unified_rounds {
        for &v in round {
            write_ext16_packed31(v, &mut payload);
        }
    }
    payload.push(proof.col_evals_at_s.len() as u8);
    for &v in &proof.col_evals_at_s {
        write_ext16_packed31(v, &mut payload);
    }
    write_gkr_packed31(&proof.range16_gkr, &mut payload)?;
    payload.push(proof.col_evals_at_lut16.len() as u8);
    for &v in &proof.col_evals_at_lut16 {
        write_ext16_packed31(v, &mut payload);
    }
    write_gkr_packed31(&proof.cell_lut_gkr, &mut payload)?;
    payload.push(proof.col_evals_at_cell.len() as u8);
    for &v in &proof.col_evals_at_cell {
        write_ext16_packed31(v, &mut payload);
    }
    match &proof.range14_gkr {
        Some(gkr14) => {
            payload.push(1);
            write_gkr_packed31(gkr14, &mut payload)?;
        }
        None => payload.push(0),
    }
    payload.push(proof.col_evals_at_lut14.len() as u8);
    for &v in &proof.col_evals_at_lut14 {
        write_ext16_packed31(v, &mut payload);
    }
    payload.push(proof.fold_rounds.len() as u8);
    for round in &proof.fold_rounds {
        for &v in round {
            write_ext16_packed31(v, &mut payload);
        }
    }

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len() - 4,
        ..*limits
    };
    let len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let body_start = payload.len();
    wit_pcs.encode_compact_into(
        wit_levels,
        wit_source_ids,
        SourceKind::M31,
        Some(wit_l0_layout),
        &nested,
        &mut payload,
    )?;
    let pcs_len = payload.len() - body_start;
    payload[len_at..len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRB_MAGIC, 2, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes a canonical `OBRB` v2 frame fail-closed into `(flags, v_w, StageBCommittedRoundingProof, pcs_body)`.
pub fn decode_obrb_v2<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(RegimeFlags, F, StageBCommittedRoundingProof, &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRB_MAGIC, 2, cap)?;
    let regime = CarryRegime::from_u8(cur.read_u8()?)
        .ok_or_else(|| invalid("unknown OBRB v2 carry regime byte"))?;
    let carry_depth = usize::from(cur.read_u8()?);
    let u_limbs = usize::from(cur.read_u8()?);
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    if !(2..=MAX_CARRY_DEPTH).contains(&carry_depth) || u_limbs > (carry_depth - 1) / 2 {
        return Err(invalid("OBRB v2 carry_depth or u_limbs out of range"));
    }
    let live_rows = cur.read_u32()? as usize;
    let k_width = cur.read_u32()? as usize;
    if live_rows == 0 || live_rows > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("OBRB v2 live_rows out of range"));
    }
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k_width) {
        return Err(invalid("OBRB v2 k_width outside 1..=16384"));
    }
    let wit_root = cur.read_digest512()?;
    let mu_stack_root = cur.read_digest512()?;
    let pushforward_root = cur.read_digest512()?;
    let v_w = read_ext16_packed31(&mut cur)?;

    let max_tot = MAX_LOOKUP_PARTITION_SIZE as u64;
    let mu_16_sparse = read_mu_sparse_compact(&mut cur, RANGE16_TABLE_LEN, max_tot)?;
    let mu_14_sparse = read_mu_sparse_compact(&mut cur, RANGE14_TABLE_LEN, max_tot)?;

    let pf_len = cur.read_u32()? as usize;
    let max_pf_entries = MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN;
    let min_pf_entry_bytes = 1 + 4 * EXT16_PACKED_BYTES;
    if pf_len == 0
        || pf_len > max_pf_entries
        || cur.remaining() < pf_len.saturating_mul(min_pf_entry_bytes)
    {
        return Err(invalid(
            "OBRB v2 pushforward count exceeds limit or remaining bytes",
        ));
    }
    let max_pf_key = max_pf_entries as u32;
    let mut pushforwards = Vec::with_capacity(pf_len);
    let mut prev_key: Option<u32> = None;
    for _ in 0..pf_len {
        let gap = read_uleb128_canon(&mut cur)?;
        let key = match prev_key {
            None => gap,
            Some(prev) => prev
                .checked_add(1)
                .and_then(|v| v.checked_add(gap))
                .ok_or_else(|| invalid("OBRB v2 pushforward key overflow"))?,
        };
        if key >= max_pf_key {
            return Err(invalid("OBRB v2 pushforward key out of range"));
        }
        prev_key = Some(key);
        let p_r = read_ext16_packed31(&mut cur)?;
        let p_rs = read_ext16_packed31(&mut cur)?;
        let p_ts = read_ext16_packed31(&mut cur)?;
        let p_lut = read_ext16_packed31(&mut cur)?;
        pushforwards.push(StageBPushforwardEntry {
            key,
            p_r,
            p_rs,
            p_ts,
            p_lut,
        });
    }

    let unified_len = usize::from(cur.read_u8()?);
    if unified_len > 30 || cur.remaining() < unified_len.saturating_mul(4 * EXT16_PACKED_BYTES) {
        return Err(invalid(
            "OBRB v2 unified sumcheck depth exceeds 30 or remaining bytes",
        ));
    }
    let mut unified_rounds = Vec::with_capacity(unified_len);
    for _ in 0..unified_len {
        unified_rounds.push([
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
        ]);
    }
    let read_vec_f31 = |cur: &mut WireCursor<'_>, max_len: usize| -> Result<Vec<F>, OboroError> {
        let len = usize::from(cur.read_u8()?);
        if len > max_len || cur.remaining() < len.saturating_mul(EXT16_PACKED_BYTES) {
            return Err(invalid(
                "OBRB v2 scalar vector exceeds bound or remaining bytes",
            ));
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(read_ext16_packed31(cur)?);
        }
        Ok(out)
    };
    let max_cols = 2 * MAX_CARRY_DEPTH + 5;
    let col_evals_at_s = read_vec_f31(&mut cur, max_cols)?;
    let range16_gkr = read_gkr_packed31(&mut cur)?;
    let col_evals_at_lut16 = read_vec_f31(&mut cur, max_cols)?;
    let cell_lut_gkr = read_gkr_packed31(&mut cur)?;
    let col_evals_at_cell = read_vec_f31(&mut cur, max_cols)?;
    let has_r14 = cur.read_u8()?;
    let range14_gkr = match has_r14 {
        0 => None,
        1 => Some(read_gkr_packed31(&mut cur)?),
        _ => return Err(invalid("invalid OBRB v2 range14 presence tag")),
    };
    let col_evals_at_lut14 = read_vec_f31(&mut cur, max_cols)?;

    let fold_len = usize::from(cur.read_u8()?);
    if fold_len > 30 || cur.remaining() < fold_len.saturating_mul(3 * EXT16_PACKED_BYTES) {
        return Err(invalid(
            "OBRB v2 fold sumcheck depth exceeds 30 or remaining bytes",
        ));
    }
    let mut fold_rounds = Vec::with_capacity(fold_len);
    for _ in 0..fold_len {
        fold_rounds.push([
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
        ]);
    }

    let pcs_len = cur.read_u32()? as usize;
    if pcs_len == 0 || pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRB v2 witness PCS body length mismatch or trailing bytes",
        ));
    }
    let pcs_body = cur.read_exact(pcs_len)?;
    cur.ensure_empty(None)?;

    Ok((
        flags,
        v_w,
        StageBCommittedRoundingProof {
            live_rows,
            k_width,
            regime,
            carry_depth,
            u_limbs,
            wit_root,
            mu_stack_root,
            pushforward_root,
            mu_16_sparse,
            mu_14_sparse,
            pushforwards,
            unified_rounds,
            col_evals_at_s,
            range16_gkr,
            col_evals_at_lut16,
            cell_lut_gkr,
            col_evals_at_cell,
            range14_gkr,
            col_evals_at_lut14,
            fold_rounds,
        },
        pcs_body,
    ))
}

impl Bf16ProjectionAnchor {
    /// Issues a Stage B committed-output succinct BF16 projection receipt (`OBRB` v2 + compact
    /// `OBPO` v3). ZERO `OBRY` served-output bytes and ZERO `OBPC` diagonal bytes are emitted;
    /// `Y[p, o]` stays committed inside `wit_root` at column `y_col_index`.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_stage_b_committed_projection(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        served_outputs: &[Vec<u16>],
        diagonals_per_position: &[Vec<i32>],
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        weight_tree: &SaltedMerkleTree512,
        weight_source: &dyn SourceColumns,
        weight_successor_salts: Vec<Vec<[u8; 64]>>,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        wit_base_salts: Vec<[u8; 64]>,
        wit_successor_salts: Vec<Vec<[u8; 64]>>,
        force_wide23: bool,
        limits: &WireLimits,
    ) -> Result<StageBCommittedReceipt, OboroError> {
        self.validate_portable(limits)?;
        if activations.is_empty()
            || activations.len() != served_outputs.len()
            || activations.len() != diagonals_per_position.len()
        {
            return Err(invalid("Stage B projection position count mismatch"));
        }
        stage_b_interactive_error(self, activations.len(), wit_levels)?;
        validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES,
            ..*limits
        };
        let w_l0_layout = self.validate_portable_compact(&nested)?;

        let mut grids = Vec::with_capacity(activations.len());
        let mut pos_grids = Vec::with_capacity(activations.len());
        for x in activations {
            if x.len() != self.k {
                return Err(invalid("Stage B activation width differs from tile"));
            }
            let g = Bf16DigitGrid::from_words(x)?;
            pos_grids.push((
                self.weight_grid.exponent() + g.exponent(),
                self.weight_grid.len() + g.len() - 1,
            ));
            grids.push(g);
        }
        let hc = joint_context_digest(self, context, activations, &grids);
        let row_bits = self.row_bits()?;
        let r_pow2 = 1usize << row_bits;
        let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits)?;

        let mut flat_words = Vec::with_capacity(activations.len() * r_pow2);
        let mut e0s = Vec::with_capacity(activations.len() * r_pow2);
        let mut flat_diags = Vec::with_capacity(activations.len() * r_pow2);
        for (((row_y, pos_diags), &(e0, width)), _) in served_outputs
            .iter()
            .zip(diagonals_per_position)
            .zip(&pos_grids)
            .zip(&grids)
        {
            if row_y.len() != self.rows || pos_diags.len() != self.rows * width {
                return Err(invalid("Stage B output or diagonal row width mismatch"));
            }
            flat_words.extend_from_slice(row_y);
            flat_words.resize(flat_words.len() + (r_pow2 - self.rows), 0x0000);
            e0s.resize(e0s.len() + r_pow2, e0);
            for d_row in pos_diags.chunks_exact(width) {
                flat_diags.push(d_row.to_vec());
            }
            for _ in self.rows..r_pow2 {
                flat_diags.push(vec![0i32; width]);
            }
        }

        let inner =
            build_carry_collapse_witness(&flat_diags, &e0s, self.k, &flat_words, force_wide23)?;
        let sb_witness = StageBWitness::new(inner, &flat_words, &schedule)?;
        let wit_l0_layout = witness_compact_l0_layout(
            sb_witness.committed_column_count(),
            sb_witness.inner.padded_rows,
            wit_levels,
        )?;
        validate_recursive_geometry_compact::<F>(
            wit_levels,
            wit_source_ids,
            SourceKind::M31,
            Some(wit_l0_layout),
            limits,
        )?;

        let wit_commit = commit_stage_b_witness_matrix(
            &sb_witness,
            wit_levels,
            wit_source_ids[0],
            wit_base_salts,
        )?;
        let wit_root = wit_commit.tree.root();

        let flags = RegimeFlags::from_bits_checked(0).expect("Stage B public prototype flags");
        let mut tr = init_stage_b_transcript(self, &hc, activations.len(), flags)?;

        let mut weight_opening_data: Option<(Vec<F>, Vec<F>, Vec<F>)> = None;
        let (v_w, sb_proof, open_claim) = prove_stage_b_committed_rounding(
            &mut tr,
            &sb_witness,
            &schedule,
            wit_root,
            |r_idx, z| {
                let (w_rows, w_cols) =
                    build_weight_opening_vectors(self, activations, &grids, r_idx, z).map_err(
                        |_| oboro_ir::IrError::InvalidCqis {
                            reason: "failed to construct Stage B weight opening vectors",
                        },
                    )?;
                let folded = backend
                    .tensor_core_split_gemv_ext16(&w_rows, packed_weights, w_cols.len())
                    .map_err(|_| oboro_ir::IrError::InvalidCqis {
                        reason: "Stage B weight split GEMV failed",
                    })?;
                let v_w = F::dot(&folded, &w_cols);
                weight_opening_data = Some((w_rows, w_cols, folded));
                Ok(v_w)
            },
        )?;

        let (wit_row_weights, wit_col_weights) = witness_pcs_weights(
            sb_witness.committed_column_count(),
            sb_witness.inner.padded_rows,
            &open_claim.r_pcs,
            open_claim.eta_col,
            wit_levels,
            wit_source_ids,
            limits,
        )?;
        let phys_cols = 1usize << wit_levels[0].log_cols;
        let wit_folded =
            fold_witness_coeff_rows(&wit_commit.coeff_rows, &wit_row_weights, phys_cols);
        let wit_claim = PublicRecursiveClaim {
            levels: wit_levels,
            source_ids: wit_source_ids,
            source_kind: SourceKind::M31,
            root: wit_root,
            row_weights: &wit_row_weights,
            running_weights: &wit_col_weights,
            value: open_claim.value,
        };
        let wit_pcs_proof = wit_claim.open(
            &mut tr,
            &wit_folded,
            &wit_commit.tree,
            &wit_commit.encoded_columns,
            wit_successor_salts,
        )?;
        let obrb = encode_obrb_v2(
            &sb_proof,
            v_w,
            flags,
            wit_levels,
            wit_source_ids,
            wit_l0_layout,
            &wit_pcs_proof,
            limits,
        )?;

        let (w_rows, w_cols, w_folded) = weight_opening_data.expect("compute_v_w ran");
        let mut obpo_tr = init_stage_b_obpo3_transcript(
            self,
            &hc,
            &wit_root,
            &sb_proof.mu_stack_root,
            &open_claim.pushforward_root,
            &open_claim.r_idx,
            open_claim.z,
            v_w,
            flags,
        )?;
        let w_pcs_proof = self
            .claim(&w_rows, &w_cols, v_w)
            .open_selected_with_encoder(
                &mut obpo_tr,
                &w_folded,
                weight_tree,
                |indices| weight_source.select(indices),
                weight_successor_salts,
                |log, width, row| Ok(encode_circle_extension_rows(backend, log, width, row)?),
            )?;
        let mut obpo = begin_frame(OBPO_MAGIC, 3, 0, cap)?;
        w_pcs_proof.encode_compact_into(
            &self.levels,
            &self.source_ids,
            SourceKind::M31,
            Some(w_l0_layout),
            &nested,
            &mut obpo,
        )?;
        let obpo_payload = (obpo.len() - HEADER_BYTES) as u64;
        obpo[8..16].copy_from_slice(&obpo_payload.to_le_bytes());

        Ok(StageBCommittedReceipt { obrb, obpo })
    }

    /// Verifies a Stage B committed-output receipt (`OBRB` v2 + compact `OBPO` v3) WITHOUT reading
    /// weights, diagonals, or served `OBRY` outputs, returning the authenticated [`StageBVerifiedCommitment`].
    #[allow(clippy::too_many_arguments)]
    pub fn verify_stage_b_committed_projection(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        receipt: &StageBCommittedReceipt,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        limits: &WireLimits,
    ) -> Result<StageBVerifiedCommitment, OboroError> {
        self.validate_portable(limits)?;
        if activations.is_empty() {
            return Err(invalid("empty Stage B activations"));
        }
        stage_b_interactive_error(self, activations.len(), wit_levels)?;
        validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES,
            ..*limits
        };
        let w_l0_layout = self.validate_portable_compact(&nested)?;

        let mut grids = Vec::with_capacity(activations.len());
        let mut pos_grids = Vec::with_capacity(activations.len());
        for x in activations {
            if x.len() != self.k {
                return Err(invalid("Stage B activation width differs from tile"));
            }
            let g = Bf16DigitGrid::from_words(x)?;
            pos_grids.push((
                self.weight_grid.exponent() + g.exponent(),
                self.weight_grid.len() + g.len() - 1,
            ));
            grids.push(g);
        }
        let hc = joint_context_digest(self, context, activations, &grids);
        let row_bits = self.row_bits()?;
        let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits)?;

        let (flags, v_w, sb_proof, wit_pcs_body) = decode_obrb_v2(&receipt.obrb, limits)?;
        let expected_live = schedule.live_rows()?;
        if sb_proof.live_rows != expected_live || sb_proof.k_width != self.k {
            return Err(invalid(
                "OBRB live_rows or k_width disagrees with tile statement",
            ));
        }

        let mut tr = init_stage_b_transcript(self, &hc, activations.len(), flags)?;
        let open_claim = verify_stage_b_committed_rounding(&mut tr, &sb_proof, &schedule, v_w)?;

        let padded_rows = sb_proof.live_rows.next_power_of_two();
        let num_carries = sb_proof.carry_depth - 1;
        let num_cols = sb_proof.u_limbs
            + 2
            + match sb_proof.regime {
                CarryRegime::Narrow16 => num_carries,
                CarryRegime::Wide23 => 2 * num_carries,
            }
            + 1; // +1 committed y_words column
        let wit_l0_layout = witness_compact_l0_layout(num_cols, padded_rows, wit_levels)?;
        validate_recursive_geometry_compact::<F>(
            wit_levels,
            wit_source_ids,
            SourceKind::M31,
            Some(wit_l0_layout),
            limits,
        )?;
        let (wit_row_weights, wit_col_weights) = witness_pcs_weights(
            num_cols,
            padded_rows,
            &open_claim.r_pcs,
            open_claim.eta_col,
            wit_levels,
            wit_source_ids,
            limits,
        )?;
        let wit_claim = PublicRecursiveClaim {
            levels: wit_levels,
            source_ids: wit_source_ids,
            source_kind: SourceKind::M31,
            root: sb_proof.wit_root,
            row_weights: &wit_row_weights,
            running_weights: &wit_col_weights,
            value: open_claim.value,
        };
        let verify_obpo = || -> Result<(), OboroError> {
            let mut obpo_cur = open_frame(&receipt.obpo, OBPO_MAGIC, 3, cap)?;
            let obpo_body = obpo_cur.read_exact(obpo_cur.remaining())?;
            if obpo_body.is_empty() {
                return Err(invalid("empty Stage B OBPO v3 weight opening body"));
            }
            let (w_rows, w_cols) = build_weight_opening_vectors(
                self,
                activations,
                &grids,
                &open_claim.r_idx,
                open_claim.z,
            )?;
            let mut obpo_tr = init_stage_b_obpo3_transcript(
                self,
                &hc,
                &sb_proof.wit_root,
                &sb_proof.mu_stack_root,
                &open_claim.pushforward_root,
                &open_claim.r_idx,
                open_claim.z,
                v_w,
                flags,
            )?;
            self.claim(&w_rows, &w_cols, v_w).verify_encoded_compact(
                &mut obpo_tr,
                obpo_body,
                Some(w_l0_layout),
                &nested,
            )?;
            Ok(())
        };
        if cfg!(miri) {
            wit_claim.verify_encoded_compact(
                &mut tr,
                wit_pcs_body,
                Some(wit_l0_layout),
                &nested,
            )?;
            verify_obpo()?;
        } else {
            let (wit_res, obpo_res) = std::thread::scope(|scope| {
                let h = scope.spawn(move || {
                    wit_claim.verify_encoded_compact(
                        &mut tr,
                        wit_pcs_body,
                        Some(wit_l0_layout),
                        &nested,
                    )
                });
                let obpo_r = verify_obpo();
                let wit_r = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                (wit_r, obpo_r)
            });
            wit_res?;
            obpo_res?;
        }

        Ok(StageBVerifiedCommitment {
            wit_root: open_claim.wit_root,
            pushforward_root: open_claim.pushforward_root,
            y_col_index: open_claim.y_col_index,
            live_rows: sb_proof.live_rows,
            padded_rows,
        })
    }

    /// Proves a Stage B v3 single-scalar (`p_rs`-only) committed-output BF16 single-rounding
    /// receipt (`OBRB` v3 + compact `OBPO` v3), shrinking pushforwards `4x` and omitting `g(1)`
    /// across all unified, GKR, and multi-point fold rounds.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_stage_b_committed_projection_v3<B: GpuKernelBackend>(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        served_outputs: &[Vec<u16>],
        diagonals_per_position: &[Vec<i32>],
        packed_weights: &[i8],
        weight_tree: &SaltedMerkleTree512,
        weight_source: &dyn SourceColumns,
        weight_successor_salts: Vec<Vec<[u8; 64]>>,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        wit_base_salts: Vec<[u8; 64]>,
        wit_successor_salts: Vec<Vec<[u8; 64]>>,
        backend: &B,
        force_wide23: bool,
        limits: &WireLimits,
    ) -> Result<StageBCommittedReceipt, OboroError> {
        self.prove_stage_b_committed_projection_v3_with_state(
            context,
            activations,
            served_outputs,
            diagonals_per_position,
            packed_weights,
            weight_tree,
            weight_source,
            weight_successor_salts,
            wit_levels,
            wit_source_ids,
            wit_base_salts,
            wit_successor_salts,
            backend,
            force_wide23,
            limits,
        )
        .map(|(receipt, _)| receipt)
    }

    /// Proves a Stage B v3 single-scalar (`p_rs`-only) committed-output receipt (`OBRB` v3 +
    /// compact `OBPO` v3) and returns the retained [`super::stage_b_chain::StageBCommittedLayerState`]
    /// so downstream `OBRU` v2, `OBRP` v2, and `OBRL` v2 can chain directly onto `wit_root` with
    /// ZERO hidden-layer `OBRY` frames!
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_stage_b_committed_projection_v3_with_state<B: GpuKernelBackend>(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        served_outputs: &[Vec<u16>],
        diagonals_per_position: &[Vec<i32>],
        packed_weights: &[i8],
        weight_tree: &SaltedMerkleTree512,
        weight_source: &dyn SourceColumns,
        weight_successor_salts: Vec<Vec<[u8; 64]>>,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        wit_base_salts: Vec<[u8; 64]>,
        wit_successor_salts: Vec<Vec<[u8; 64]>>,
        backend: &B,
        force_wide23: bool,
        limits: &WireLimits,
    ) -> Result<
        (
            StageBCommittedReceipt,
            super::stage_b_chain::StageBCommittedLayerState,
        ),
        OboroError,
    > {
        self.validate_portable(limits)?;
        if activations.is_empty()
            || activations.len() != served_outputs.len()
            || activations.len() != diagonals_per_position.len()
        {
            return Err(invalid(
                "Stage B v3 activation, output, and diagonal position count mismatch",
            ));
        }
        stage_b_v3_interactive_error(self, activations.len(), wit_levels)?;
        validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES,
            ..*limits
        };
        let w_l0_layout = self.validate_portable_compact(&nested)?;

        let row_bits = self.row_bits()?;
        let r_pow2 = 1usize << row_bits;
        let mut grids = Vec::with_capacity(activations.len());
        let mut pos_grids = Vec::with_capacity(activations.len());
        let mut flat_words = Vec::with_capacity(activations.len() * r_pow2);
        let mut e0s = Vec::with_capacity(activations.len() * r_pow2);
        let mut flat_diags = Vec::with_capacity(activations.len() * r_pow2);

        for (p, x) in activations.iter().enumerate() {
            if x.len() != self.k {
                return Err(invalid("Stage B v3 activation width differs from tile"));
            }
            let g = Bf16DigitGrid::from_words(x)?;
            let width = self.weight_grid.len() + g.len() - 1;
            let e0 = self.weight_grid.exponent() + g.exponent();
            pos_grids.push((e0, width));
            let row_y = &served_outputs[p];
            let pos_d = &diagonals_per_position[p];
            if row_y.len() != self.rows || pos_d.len() != self.rows * width {
                return Err(invalid("Stage B v3 output or diagonal row width mismatch"));
            }
            flat_words.extend_from_slice(row_y);
            flat_words.resize(flat_words.len() + (r_pow2 - self.rows), 0x0000);
            e0s.resize(e0s.len() + r_pow2, e0);
            for d_row in pos_d.chunks_exact(width) {
                flat_diags.push(d_row.to_vec());
            }
            for _ in self.rows..r_pow2 {
                flat_diags.push(vec![0i32; width]);
            }
            grids.push(g);
        }

        let hc = joint_context_digest(self, context, activations, &grids);
        let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits)?;
        let inner =
            build_carry_collapse_witness(&flat_diags, &e0s, self.k, &flat_words, force_wide23)?;
        let sb_witness = StageBCompactWitness::new(inner, &flat_words, &schedule)?;
        let wit_l0_layout = witness_compact_l0_layout(
            sb_witness.committed_column_count(),
            sb_witness.inner.padded_rows,
            wit_levels,
        )?;
        validate_recursive_geometry_compact::<F>(
            wit_levels,
            wit_source_ids,
            SourceKind::M31,
            Some(wit_l0_layout),
            limits,
        )?;

        let wit_commit = commit_stage_b_compact_witness_matrix(
            &sb_witness,
            wit_levels,
            wit_source_ids[0],
            wit_base_salts,
        )?;
        let wit_root = wit_commit.tree.root();

        let flags = RegimeFlags::from_bits_checked(0).expect("Stage B v3 public flags");
        let mut tr = init_stage_b_transcript(self, &hc, activations.len(), flags)?;
        let mut weight_opening_data: Option<(Vec<F>, Vec<F>, Vec<F>)> = None;

        let (v_w, sb_proof, open_claim) = prove_stage_b_compact_rounding(
            &mut tr,
            &sb_witness,
            &schedule,
            wit_root,
            |r_idx, z| {
                let (w_rows, w_cols) =
                    build_weight_opening_vectors(self, activations, &grids, r_idx, z).map_err(
                        |_| oboro_ir::IrError::InvalidCqis {
                            reason: "failed to construct Stage B v3 weight opening vectors",
                        },
                    )?;
                let folded = backend
                    .tensor_core_split_gemv_ext16(&w_rows, packed_weights, w_cols.len())
                    .map_err(|_| oboro_ir::IrError::InvalidCqis {
                        reason: "Stage B v3 weight split GEMV failed",
                    })?;
                let v_w = F::dot(&folded, &w_cols);
                weight_opening_data = Some((w_rows, w_cols, folded));
                Ok(v_w)
            },
        )?;

        let (wit_row_weights, wit_col_weights) = witness_pcs_weights(
            sb_witness.committed_column_count(),
            sb_witness.inner.padded_rows,
            &open_claim.r_pcs,
            open_claim.eta_col,
            wit_levels,
            wit_source_ids,
            limits,
        )?;
        let phys_cols = 1usize << wit_levels[0].log_cols;
        let wit_folded =
            fold_witness_coeff_rows(&wit_commit.coeff_rows, &wit_row_weights, phys_cols);
        let wit_claim = PublicRecursiveClaim {
            levels: wit_levels,
            source_ids: wit_source_ids,
            source_kind: SourceKind::M31,
            root: wit_root,
            row_weights: &wit_row_weights,
            running_weights: &wit_col_weights,
            value: open_claim.value,
        };
        let wit_pcs_proof = wit_claim.open(
            &mut tr,
            &wit_folded,
            &wit_commit.tree,
            &wit_commit.encoded_columns,
            wit_successor_salts,
        )?;
        let obrb = encode_obrb_v3(
            &sb_proof,
            v_w,
            flags,
            wit_levels,
            wit_source_ids,
            wit_l0_layout,
            &wit_pcs_proof,
            limits,
        )?;

        let (w_rows, w_cols, w_folded) = weight_opening_data.expect("compute_v_w ran");
        let mut obpo_tr = init_stage_b_obpo3_transcript(
            self,
            &hc,
            &wit_root,
            &sb_proof.mu_stack_root,
            &open_claim.pushforward_root,
            &open_claim.r_idx,
            open_claim.z,
            v_w,
            flags,
        )?;
        let w_pcs_proof = self
            .claim(&w_rows, &w_cols, v_w)
            .open_selected_with_encoder(
                &mut obpo_tr,
                &w_folded,
                weight_tree,
                |indices| weight_source.select(indices),
                weight_successor_salts,
                |log, width, row| Ok(encode_circle_extension_rows(backend, log, width, row)?),
            )?;
        let mut obpo = begin_frame(OBPO_MAGIC, 3, 0, cap)?;
        w_pcs_proof.encode_compact_into(
            &self.levels,
            &self.source_ids,
            SourceKind::M31,
            Some(w_l0_layout),
            &nested,
            &mut obpo,
        )?;
        let obpo_payload = (obpo.len() - HEADER_BYTES) as u64;
        obpo[8..16].copy_from_slice(&obpo_payload.to_le_bytes());

        let commitment = StageBVerifiedCommitment {
            wit_root: open_claim.wit_root,
            pushforward_root: open_claim.pushforward_root,
            y_col_index: open_claim.y_col_index,
            live_rows: sb_proof.live_rows,
            padded_rows: sb_witness.inner.padded_rows,
        };
        let state = super::stage_b_chain::StageBCommittedLayerState {
            commitment,
            wit_commit,
            y_words: sb_witness.y_words,
            rows: self.rows,
            positions: activations.len(),
            wit_levels: wit_levels.to_vec(),
            wit_source_ids: wit_source_ids.to_vec(),
        };
        Ok((StageBCommittedReceipt { obrb, obpo }, state))
    }

    /// Verifies a Stage B v3 single-scalar-pushforward receipt (`OBRB` v3 + compact `OBPO` v3)
    /// WITHOUT reading weights, diagonals, or served `OBRY` outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_stage_b_committed_projection_v3(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        receipt: &StageBCommittedReceipt,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        limits: &WireLimits,
    ) -> Result<StageBVerifiedCommitment, OboroError> {
        self.validate_portable(limits)?;
        if activations.is_empty() {
            return Err(invalid("empty Stage B v3 activations"));
        }
        stage_b_v3_interactive_error(self, activations.len(), wit_levels)?;
        validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES,
            ..*limits
        };
        let w_l0_layout = self.validate_portable_compact(&nested)?;

        let mut grids = Vec::with_capacity(activations.len());
        let mut pos_grids = Vec::with_capacity(activations.len());
        for x in activations {
            if x.len() != self.k {
                return Err(invalid("Stage B v3 activation width differs from tile"));
            }
            let g = Bf16DigitGrid::from_words(x)?;
            pos_grids.push((
                self.weight_grid.exponent() + g.exponent(),
                self.weight_grid.len() + g.len() - 1,
            ));
            grids.push(g);
        }
        let hc = joint_context_digest(self, context, activations, &grids);
        let row_bits = self.row_bits()?;
        let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits)?;

        let (flags, v_w, sb_proof, wit_pcs_body) = decode_obrb_v3(&receipt.obrb, limits)?;
        let expected_live = schedule.live_rows()?;
        if sb_proof.live_rows != expected_live || sb_proof.k_width != self.k {
            return Err(invalid(
                "OBRB v3 live_rows or k_width disagrees with tile statement",
            ));
        }

        let mut tr = init_stage_b_transcript(self, &hc, activations.len(), flags)?;
        let open_claim = verify_stage_b_compact_rounding(&mut tr, &sb_proof, &schedule, v_w)?;

        let padded_rows = sb_proof.live_rows.next_power_of_two();
        let num_carries = sb_proof.carry_depth - 1;
        let num_cols = sb_proof.u_limbs
            + 2
            + match sb_proof.regime {
                CarryRegime::Narrow16 => num_carries,
                CarryRegime::Wide23 => 2 * num_carries,
            }
            + 2; // +1 committed g_top +1 committed y_words
        let wit_l0_layout = witness_compact_l0_layout(num_cols, padded_rows, wit_levels)?;
        validate_recursive_geometry_compact::<F>(
            wit_levels,
            wit_source_ids,
            SourceKind::M31,
            Some(wit_l0_layout),
            limits,
        )?;
        let (wit_row_weights, wit_col_weights) = witness_pcs_weights(
            num_cols,
            padded_rows,
            &open_claim.r_pcs,
            open_claim.eta_col,
            wit_levels,
            wit_source_ids,
            limits,
        )?;
        let wit_claim = PublicRecursiveClaim {
            levels: wit_levels,
            source_ids: wit_source_ids,
            source_kind: SourceKind::M31,
            root: sb_proof.wit_root,
            row_weights: &wit_row_weights,
            running_weights: &wit_col_weights,
            value: open_claim.value,
        };
        let verify_obpo = || -> Result<(), OboroError> {
            let mut obpo_cur = open_frame(&receipt.obpo, OBPO_MAGIC, 3, cap)?;
            let obpo_body = obpo_cur.read_exact(obpo_cur.remaining())?;
            if obpo_body.is_empty() {
                return Err(invalid("empty Stage B v3 OBPO v3 weight opening body"));
            }
            let (w_rows, w_cols) = build_weight_opening_vectors(
                self,
                activations,
                &grids,
                &open_claim.r_idx,
                open_claim.z,
            )?;
            let mut obpo_tr = init_stage_b_obpo3_transcript(
                self,
                &hc,
                &sb_proof.wit_root,
                &sb_proof.mu_stack_root,
                &open_claim.pushforward_root,
                &open_claim.r_idx,
                open_claim.z,
                v_w,
                flags,
            )?;
            self.claim(&w_rows, &w_cols, v_w).verify_encoded_compact(
                &mut obpo_tr,
                obpo_body,
                Some(w_l0_layout),
                &nested,
            )?;
            Ok(())
        };
        if cfg!(miri) {
            wit_claim.verify_encoded_compact(
                &mut tr,
                wit_pcs_body,
                Some(wit_l0_layout),
                &nested,
            )?;
            verify_obpo()?;
        } else {
            let (wit_res, obpo_res) = std::thread::scope(|scope| {
                let h = scope.spawn(move || {
                    wit_claim.verify_encoded_compact(
                        &mut tr,
                        wit_pcs_body,
                        Some(wit_l0_layout),
                        &nested,
                    )
                });
                let obpo_r = verify_obpo();
                let wit_r = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                (wit_r, obpo_r)
            });
            wit_res?;
            obpo_res?;
        }

        Ok(StageBVerifiedCommitment {
            wit_root: open_claim.wit_root,
            pushforward_root: open_claim.pushforward_root,
            y_col_index: open_claim.y_col_index,
            live_rows: sb_proof.live_rows,
            padded_rows,
        })
    }
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for Stage B v3 single-scalar
/// pushforward proofs (charging `rho` degree 5 for `g_top`, `lambda_pad` degree 1, and full
/// uncertified `W_wit` PCS).
pub fn stage_b_v3_interactive_error(
    anchor: &Bf16ProjectionAnchor,
    positions: usize,
    wit_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("invalid Stage B v3 position count"));
    }
    let row_bits = anchor.row_bits()?;
    let pos_bits = positions.next_power_of_two().ilog2();
    let weight_deg = pos_bits + row_bits + (MAX_CARRY_DEPTH as u32 - 1);
    let err_weight = composed_recursive_error::<F>(&anchor.levels, weight_deg)?;

    let n = pos_bits + row_bits;
    let wit_deg = 5 * n
        + (MAX_CARRY_DEPTH as u32)
        + 5 // rho^5 g_top + d_top - (m_top - 1)
        + 2 * n
        + 38 // col RLC (inner_cols + g_top + y_words)
        + 4
        + 1 // lambda_pad degree 1
        + 65_536
        + 16_384
        + 3 * 1_161
        + 3 * (MAX_LOOKUP_PARTITION_SIZE as u32)
        + (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    let err_wit = composed_recursive_error::<F>(wit_levels, wit_deg)?;
    let total = round_error_up(err_weight + err_wit);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

/// Commits Stage B v3 witness columns (`[inner_cols..., g_top, y_words]`) under `SaltedMerkleTree512`.
#[cfg(feature = "proving")]
pub fn commit_stage_b_compact_witness_matrix(
    witness: &StageBCompactWitness,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_id: u32,
    base_salts: Vec<[u8; 64]>,
) -> Result<WitnessCommitment, OboroError> {
    commit_m31_columns_matrix(
        &witness.committed_columns(),
        witness.inner.padded_rows,
        wit_levels,
        wit_source_id,
        base_salts,
    )
}

#[cfg(feature = "proving")]
fn write_compact_gkr_packed31(
    proof: &CompactGkrProof,
    out: &mut Vec<u8>,
) -> Result<(), OboroError> {
    if proof.layers.len() > 30 {
        return Err(invalid("OBRB v3 compact GKR depth exceeds 30"));
    }
    write_ext16_packed31(proof.root.num, out);
    write_ext16_packed31(proof.root.den, out);
    out.push(proof.layers.len() as u8);
    for (d, layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len() != d {
            return Err(invalid("OBRB v3 compact GKR layer round count mismatch"));
        }
        for round in &layer.rounds {
            for &v in round {
                write_ext16_packed31(v, out);
            }
        }
        write_ext16_packed31(layer.children[0].num, out);
        write_ext16_packed31(layer.children[0].den, out);
        write_ext16_packed31(layer.children[1].num, out);
        write_ext16_packed31(layer.children[1].den, out);
    }
    Ok(())
}

fn read_compact_gkr_packed31(cur: &mut WireCursor<'_>) -> Result<CompactGkrProof, OboroError> {
    let root = FractionPair {
        num: read_ext16_packed31(cur)?,
        den: read_ext16_packed31(cur)?,
    };
    let layer_count = usize::from(cur.read_u8()?);
    if layer_count > 30 {
        return Err(invalid("OBRB v3 compact GKR depth exceeds 30"));
    }
    let total_rounds = layer_count * layer_count.saturating_sub(1) / 2;
    let expected_rem = total_rounds * 3 * EXT16_PACKED_BYTES + layer_count * 4 * EXT16_PACKED_BYTES;
    if cur.remaining() < expected_rem {
        return Err(invalid("truncated OBRB v3 compact GKR payload"));
    }
    let mut layers = Vec::with_capacity(layer_count);
    for d in 0..layer_count {
        let mut rounds = Vec::with_capacity(d);
        for _ in 0..d {
            rounds.push([
                read_ext16_packed31(cur)?,
                read_ext16_packed31(cur)?,
                read_ext16_packed31(cur)?,
            ]);
        }
        let c0 = FractionPair {
            num: read_ext16_packed31(cur)?,
            den: read_ext16_packed31(cur)?,
        };
        let c1 = FractionPair {
            num: read_ext16_packed31(cur)?,
            den: read_ext16_packed31(cur)?,
        };
        layers.push(CompactGkrLayerProof {
            rounds,
            children: [c0, c1],
        });
    }
    Ok(CompactGkrProof { root, layers })
}

/// Encodes `OBRB` v3 canonical compact wire envelope for Stage B single-scalar (`p_rs`-only)
/// committed-output rounding:
/// - Single `p_rs` (`62 B` packed31 vs `248 B`, `4.00x` smaller pushforwards!) + delta-ULEB128 key,
/// - `g(1)`-omitted 31-bit packed unified rounds (`186 B/round`), GKR trees (`-25%`), and fold rounds (`124 B/round`),
/// - Bijective compact `mu_16`/`mu_14` histograms + compact 31-bit witness PCS (`CompactL0Layout`).
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrb_v3(
    proof: &StageBCompactRoundingProof,
    v_w: F,
    flags: RegimeFlags,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_l0_layout: CompactL0Layout,
    wit_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let max_cols = 2 * MAX_CARRY_DEPTH + 6;
    let max_pf_key = (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    if proof.pushforwards.is_empty()
        || proof.pushforwards.len() > MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN
        || proof.unified_rounds.len() > 30
        || proof.fold_rounds.len() > 30
        || proof.col_evals_at_s.len() > max_cols
        || proof.col_evals_at_lut16.len() > max_cols
        || proof.col_evals_at_cell.len() > max_cols
        || proof.col_evals_at_lut14.len() > max_cols
    {
        return Err(invalid("OBRB v3 algebraic vector count exceeds wire bound"));
    }
    let mut payload = vec![
        proof.regime as u8,
        proof.carry_depth as u8,
        proof.u_limbs as u8,
        flags.bits(),
    ];
    payload.extend_from_slice(&(proof.live_rows as u32).to_le_bytes());
    payload.extend_from_slice(&(proof.k_width as u32).to_le_bytes());
    payload.extend_from_slice(&proof.wit_root);
    payload.extend_from_slice(&proof.mu_stack_root);
    payload.extend_from_slice(&proof.pushforward_root);
    write_ext16_packed31(v_w, &mut payload);

    let max_tot = MAX_LOOKUP_PARTITION_SIZE as u64;
    encode_mu_sparse_compact_into(
        &proof.mu_16_sparse,
        RANGE16_TABLE_LEN,
        max_tot,
        cap,
        &mut payload,
    )?;
    encode_mu_sparse_compact_into(
        &proof.mu_14_sparse,
        RANGE14_TABLE_LEN,
        max_tot,
        cap,
        &mut payload,
    )?;

    payload.extend_from_slice(&(proof.pushforwards.len() as u32).to_le_bytes());
    let mut prev_key: Option<u32> = None;
    for e in &proof.pushforwards {
        if e.key >= max_pf_key {
            return Err(invalid("OBRB v3 pushforward key out of range"));
        }
        let gap = match prev_key {
            None => e.key,
            Some(prev) => {
                if e.key <= prev {
                    return Err(invalid(
                        "OBRB v3 pushforward keys must be strictly ascending",
                    ));
                }
                e.key - prev - 1
            }
        };
        prev_key = Some(e.key);
        write_uleb128(gap, &mut payload);
        write_ext16_packed31(e.p_rs, &mut payload);
    }

    payload.push(proof.unified_rounds.len() as u8);
    for round in &proof.unified_rounds {
        for &v in round {
            write_ext16_packed31(v, &mut payload);
        }
    }
    payload.push(proof.col_evals_at_s.len() as u8);
    for &v in &proof.col_evals_at_s {
        write_ext16_packed31(v, &mut payload);
    }
    write_compact_gkr_packed31(&proof.range16_gkr, &mut payload)?;
    payload.push(proof.col_evals_at_lut16.len() as u8);
    for &v in &proof.col_evals_at_lut16 {
        write_ext16_packed31(v, &mut payload);
    }
    write_compact_gkr_packed31(&proof.cell_lut_gkr, &mut payload)?;
    payload.push(proof.col_evals_at_cell.len() as u8);
    for &v in &proof.col_evals_at_cell {
        write_ext16_packed31(v, &mut payload);
    }
    match &proof.range14_gkr {
        Some(gkr14) => {
            payload.push(1);
            write_compact_gkr_packed31(gkr14, &mut payload)?;
        }
        None => payload.push(0),
    }
    payload.push(proof.col_evals_at_lut14.len() as u8);
    for &v in &proof.col_evals_at_lut14 {
        write_ext16_packed31(v, &mut payload);
    }
    payload.push(proof.fold_rounds.len() as u8);
    for round in &proof.fold_rounds {
        for &v in round {
            write_ext16_packed31(v, &mut payload);
        }
    }

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len() - 4,
        ..*limits
    };
    let len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let body_start = payload.len();
    wit_pcs.encode_compact_into(
        wit_levels,
        wit_source_ids,
        SourceKind::M31,
        Some(wit_l0_layout),
        &nested,
        &mut payload,
    )?;
    let pcs_len = payload.len() - body_start;
    payload[len_at..len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRB_MAGIC, 3, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes a canonical `OBRB` v3 frame fail-closed into `(flags, v_w, StageBCompactRoundingProof, pcs_body)`.
pub fn decode_obrb_v3<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(RegimeFlags, F, StageBCompactRoundingProof, &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRB_MAGIC, 3, cap)?;
    let regime = CarryRegime::from_u8(cur.read_u8()?)
        .ok_or_else(|| invalid("unknown OBRB v3 carry regime byte"))?;
    let carry_depth = usize::from(cur.read_u8()?);
    let u_limbs = usize::from(cur.read_u8()?);
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    if !(2..=MAX_CARRY_DEPTH).contains(&carry_depth) || u_limbs > (carry_depth - 1) / 2 {
        return Err(invalid("OBRB v3 carry_depth or u_limbs out of range"));
    }
    let live_rows = cur.read_u32()? as usize;
    let k_width = cur.read_u32()? as usize;
    if live_rows == 0 || live_rows > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("OBRB v3 live_rows out of range"));
    }
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k_width) {
        return Err(invalid("OBRB v3 k_width outside 1..=16384"));
    }
    let wit_root = cur.read_digest512()?;
    let mu_stack_root = cur.read_digest512()?;
    let pushforward_root = cur.read_digest512()?;
    let v_w = read_ext16_packed31(&mut cur)?;

    let max_tot = MAX_LOOKUP_PARTITION_SIZE as u64;
    let mu_16_sparse = read_mu_sparse_compact(&mut cur, RANGE16_TABLE_LEN, max_tot)?;
    let mu_14_sparse = read_mu_sparse_compact(&mut cur, RANGE14_TABLE_LEN, max_tot)?;

    let pf_len = cur.read_u32()? as usize;
    let max_pf_entries = MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN;
    let min_pf_entry_bytes = 1 + EXT16_PACKED_BYTES;
    if pf_len == 0
        || pf_len > max_pf_entries
        || cur.remaining() < pf_len.saturating_mul(min_pf_entry_bytes)
    {
        return Err(invalid("OBRB v3 pushforward count invalid or truncated"));
    }
    let max_pf_key = max_pf_entries as u32;
    let mut pushforwards = Vec::with_capacity(pf_len);
    let mut prev_key: Option<u32> = None;
    for _ in 0..pf_len {
        let gap = read_uleb128_canon(&mut cur)?;
        let key = match prev_key {
            None => gap,
            Some(prev) => prev
                .checked_add(1)
                .and_then(|v| v.checked_add(gap))
                .ok_or_else(|| invalid("OBRB v3 pushforward key overflow"))?,
        };
        if key >= max_pf_key {
            return Err(invalid("OBRB v3 pushforward key out of range"));
        }
        prev_key = Some(key);
        let p_rs = read_ext16_packed31(&mut cur)?;
        pushforwards.push(StageBCompactPushforwardEntry { key, p_rs });
    }

    let unified_len = usize::from(cur.read_u8()?);
    if unified_len > 30 || cur.remaining() < unified_len.saturating_mul(3 * EXT16_PACKED_BYTES) {
        return Err(invalid("OBRB v3 unified round count invalid or truncated"));
    }
    let mut unified_rounds = Vec::with_capacity(unified_len);
    for _ in 0..unified_len {
        unified_rounds.push([
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
        ]);
    }

    let max_cols = 2 * MAX_CARRY_DEPTH + 6;
    let read_vec_packed = |cur: &mut WireCursor<'_>, max_n: usize| -> Result<Vec<F>, OboroError> {
        let n = usize::from(cur.read_u8()?);
        if n > max_n || cur.remaining() < n.saturating_mul(EXT16_PACKED_BYTES) {
            return Err(invalid("OBRB v3 column eval vector exceeds bound or bytes"));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(read_ext16_packed31(cur)?);
        }
        Ok(out)
    };
    let col_evals_at_s = read_vec_packed(&mut cur, max_cols)?;
    let range16_gkr = read_compact_gkr_packed31(&mut cur)?;
    let col_evals_at_lut16 = read_vec_packed(&mut cur, max_cols)?;
    let cell_lut_gkr = read_compact_gkr_packed31(&mut cur)?;
    let col_evals_at_cell = read_vec_packed(&mut cur, max_cols)?;
    let has_r14 = cur.read_u8()?;
    let range14_gkr = match has_r14 {
        0 => None,
        1 => Some(read_compact_gkr_packed31(&mut cur)?),
        _ => return Err(invalid("invalid OBRB v3 range14 presence tag")),
    };
    let col_evals_at_lut14 = read_vec_packed(&mut cur, max_cols)?;

    let fold_len = usize::from(cur.read_u8()?);
    if fold_len > 30 || cur.remaining() < fold_len.saturating_mul(2 * EXT16_PACKED_BYTES) {
        return Err(invalid("OBRB v3 fold round count invalid or truncated"));
    }
    let mut fold_rounds = Vec::with_capacity(fold_len);
    for _ in 0..fold_len {
        fold_rounds.push([
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
        ]);
    }

    let pcs_len = cur.read_u32()? as usize;
    if pcs_len == 0 || pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRB v3 witness PCS body length mismatch or trailing bytes",
        ));
    }
    let pcs_body = cur.read_exact(pcs_len)?;
    cur.ensure_empty(None)?;

    Ok((
        flags,
        v_w,
        StageBCompactRoundingProof {
            live_rows,
            k_width,
            regime,
            carry_depth,
            u_limbs,
            wit_root,
            mu_stack_root,
            pushforward_root,
            mu_16_sparse,
            mu_14_sparse,
            pushforwards,
            unified_rounds,
            col_evals_at_s,
            range16_gkr,
            col_evals_at_lut16,
            cell_lut_gkr,
            col_evals_at_cell,
            range14_gkr,
            col_evals_at_lut14,
            fold_rounds,
        },
        pcs_body,
    ))
}
