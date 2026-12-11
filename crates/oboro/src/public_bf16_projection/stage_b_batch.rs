//! Multi-tile `r_tile` batching for RFC-0015 Stage B committed-output succinct BF16 rounding
//! (`OBRC` v2 + `T` compact `OBPO` v3 weight openings).
//!
//! Batches `T` registered weight tiles (`1 <= T <= 32`) sharing `P` positions into **ONE**
//! committed witness matrix `W_wit`, **ONE** merged active-BF16 pushforward table, and **ONE**
//! canonical compact `OBRB` v2 rounding proof (`0 B` `OBRY`, `0 B` `OBPC`), authenticating
//! `V_W_chunk = sum_{t < T} eq(r_tile, t) * pad_scale_t * V_W[t]` against each tile's
//! registered `Bf16ProjectionAnchor` via domain-separated compact `OBPO` v3 openings.

use super::batched_obpo::{
    batched_obpo_interactive_error, decode_obpb_v1, verify_batched_obpo, BatchedObpoTileVerifier,
};
#[cfg(feature = "proving")]
use super::batched_obpo::{
    build_weight_opening_factors, dot_folded_rank1, prove_batched_obpo, BatchedObpoTileProver,
    WeightOpeningFactors,
};
#[cfg(feature = "proving")]
use super::obrs_packed::write_ext16_packed31;
use super::obrs_packed::{read_ext16_packed31, EXT16_PACKED_BYTES};
#[cfg(feature = "proving")]
use super::stage_b::{
    commit_stage_b_compact_witness_matrix, commit_stage_b_witness_matrix, encode_obrb_v2,
    encode_obrb_v3,
};
use super::stage_b::{decode_obrb_v2, decode_obrb_v3};
use super::succinct::{
    build_weight_opening_vectors, joint_context_digest, read_f, witness_compact_l0_layout,
    witness_pcs_weights,
};
#[cfg(feature = "proving")]
use super::succinct::{fold_witness_coeff_rows, write_f};
#[cfg(feature = "proving")]
use super::wire::{begin_frame, check_size};
use super::wire::{invalid, open_frame, HEADER_BYTES};
use super::*;
use oboro_core::{transcript::round_error_up, ExtensionField, WireLimits};
#[cfg(feature = "proving")]
use oboro_ir::native_fp::carry_collapse::{
    build_carry_collapse_witness, prove_stage_b_committed_rounding, prove_stage_b_compact_rounding,
    StageBCompactWitness, StageBWitness,
};
use oboro_ir::native_fp::carry_collapse::{
    build_eq_table_lsb, verify_stage_b_committed_rounding, verify_stage_b_compact_rounding,
    CarryRegime, StageBGridSchedule, MAX_CARRY_DEPTH, MAX_LOOKUP_PARTITION_SIZE,
    MAX_STAGE_B_UNIQUE_GRIDS, RANGE16_TABLE_LEN,
};
use oboro_pcs::interlevel::{
    composed_recursive_error, validate_recursive_geometry, validate_recursive_geometry_compact,
};
use oboro_pcs::udr::{require_policy3_security, L0CodewordMode};

const OBRC_MAGIC: [u8; 4] = *b"OBRC";
const OBPO_MAGIC: [u8; 4] = *b"OBPO";
const MAX_FRAME_BYTES: usize = 32 << 20;
const MAX_STAGE_B_POSITIONS: usize = MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * 32;

/// Maximum registered tiles batched under a single Stage B `r_tile` chunk witness opening.
pub const MAX_STAGE_B_BATCH_TILES: usize = 32;

/// One registered tile's prover inputs inside a multi-tile Stage B `r_tile` chunk.
#[cfg(feature = "proving")]
pub struct StageBChunkTileProver<'a> {
    pub anchor: &'a Bf16ProjectionAnchor,
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
    pub served_outputs: &'a [Vec<u16>],
    pub diagonals_per_position: &'a [Vec<i32>],
    pub packed_weights: &'a [i8],
    pub weight_tree: &'a SaltedMerkleTree512,
    pub weight_source: &'a dyn SourceColumns,
    pub weight_successor_salts: Vec<Vec<[u8; 64]>>,
}

/// One registered tile's public verifier inputs inside a multi-tile Stage B `r_tile` chunk.
pub struct StageBChunkTileVerifier<'a> {
    pub anchor: &'a Bf16ProjectionAnchor,
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
}

/// Complete multi-tile Stage B chunk receipt using **ONE** cross-tile batched `OBPB` v1 weight
/// opening instead of `T` separate `OBPO` v3 recursive openings (collapsing `T` `L1..L3` trees
/// into **ONE** shared uncertified `L1..L_k` tail!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBChunkBatchedReceipt {
    pub obrc: Vec<u8>,
    pub obpb: Vec<u8>,
}

/// Complete multi-tile Stage B chunk receipt: ONE `OBRC` v2 frame (wrapping 31-bit packed
/// `v_w_tiles[0..T]` and ONE canonical compact `OBRB` v2 rounding + witness opening) plus `T`
/// compact `OBPO` v3 weight openings — ZERO `OBRY` bytes and ZERO `OBPC` bytes on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBChunkReceipt {
    pub obrc: Vec<u8>,
    pub obpo_per_tile: Vec<Vec<u8>>,
}

/// Authenticated multi-tile Stage B commitment returned by [`verify_stage_b_chunk`],
/// binding all `T` tiles' committed `y_words` under one `wit_root` at `y_col_index`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBChunkVerifiedCommitment {
    pub wit_root: [u8; 64],
    pub pushforward_root: [u8; 64],
    pub y_col_index: usize,
    pub tile_count: usize,
    pub tile_bits: u32,
    pub row_bits: u32,
    pub positions: usize,
    pub live_rows: usize,
    pub padded_rows: usize,
    pub v_w_chunk: F,
    pub v_w_tiles: Vec<F>,
    pub r_idx: Vec<F>,
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for a `T`-tile Stage B `r_tile`
/// chunk, union-bounding all `T` weight openings and the single batched witness opening.
pub fn stage_b_batch_interactive_error(
    anchors: &[&Bf16ProjectionAnchor],
    positions: usize,
    wit_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&anchors.len()) {
        return Err(invalid("invalid Stage B batch tile count"));
    }
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("invalid Stage B batch position count"));
    }
    let pos_bits = positions.next_power_of_two().ilog2();
    let tile_bits = anchors.len().next_power_of_two().ilog2();
    let mut max_row_bits = 0u32;
    let mut err_weights = 0.0f64;
    for anchor in anchors {
        let rb = anchor.row_bits()?;
        max_row_bits = max_row_bits.max(rb);
        let w_deg = pos_bits + rb + (MAX_CARRY_DEPTH as u32 - 1);
        err_weights =
            round_error_up(err_weights + composed_recursive_error::<F>(&anchor.levels, w_deg)?);
    }

    let n = max_row_bits + tile_bits + pos_bits;
    let wit_deg = 5 * n
        + (MAX_CARRY_DEPTH as u32)
        + 4
        + 2 * n
        + 36
        + 4
        + 4
        + tile_bits
        + 65_536
        + 16_384
        + 3 * 1_161
        + 3 * (MAX_LOOKUP_PARTITION_SIZE as u32)
        + (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    let err_wit = composed_recursive_error::<F>(wit_levels, wit_deg)?;
    let total = round_error_up(err_weights + err_wit);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

fn batch_tiles_digest(
    anchors: &[&Bf16ProjectionAnchor],
    hcs: &[[u8; 64]],
    positions: usize,
    row_bits: u32,
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-stage-b-batch-tiles-v1");
    h.update(&(anchors.len() as u32).to_le_bytes());
    h.update(&(positions as u32).to_le_bytes());
    h.update(&row_bits.to_le_bytes());
    for (anchor, hc) in anchors.iter().zip(hcs) {
        h.update(&anchor.root);
        h.update(hc);
    }
    h.finalize()
}

fn init_stage_b_batch_transcript(
    anchors: &[&Bf16ProjectionAnchor],
    hcs: &[[u8; 64]],
    positions: usize,
    row_bits: u32,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-succinct-bf16-stage-b-batch-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_u64(b"stage-b-batch-tiles", anchors.len() as u64)?;
    tr.absorb_u64(b"stage-b-batch-positions", positions as u64)?;
    tr.absorb_u64(b"stage-b-batch-row-bits", u64::from(row_bits))?;
    for (anchor, hc) in anchors.iter().zip(hcs) {
        tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
        tr.absorb_digest(b"joint-context", hc)?;
    }
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn init_stage_b_batch_obpo3_transcript(
    anchor: &Bf16ProjectionAnchor,
    batch_digest: &[u8; 64],
    tile_index: usize,
    hc: &[u8; 64],
    wit_root: &[u8; 64],
    mu_stack_root: &[u8; 64],
    pushforward_root: &[u8; 64],
    r_idx: &[F],
    z: F,
    v_w_chunk: F,
    v_w_tile: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-obpo3-stage-b-batch-weight-opening-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
    tr.absorb_digest(b"stage-b-batch-digest", batch_digest)?;
    tr.absorb_u64(b"stage-b-tile-index", tile_index as u64)?;
    tr.absorb_digest(b"joint-context", hc)?;
    tr.absorb_digest(b"rounding-witness-root", wit_root)?;
    tr.absorb_digest(b"rounding-mu-stack-root", mu_stack_root)?;
    tr.absorb_digest(b"stage-b-pushforward-root", pushforward_root)?;
    let mut bytes = Vec::with_capacity((r_idx.len() + 3) * F::WIRE_BYTES);
    for &c in r_idx {
        c.write_le_bytes(&mut bytes);
    }
    z.write_le_bytes(&mut bytes);
    v_w_chunk.write_le_bytes(&mut bytes);
    v_w_tile.write_le_bytes(&mut bytes);
    tr.absorb_bytes(b"obpo3-stage-b-batch-weight-statement", &bytes)?;
    Ok(tr)
}

/// Encodes `OBRC` v1 fail-closed wire envelope containing `v_w_tiles[0..T]` and the batched
/// `OBRB` v1 rounding + witness PCS frame.
#[cfg(feature = "proving")]
pub fn encode_obrc_v1(
    v_w_tiles: &[F],
    obrb: &[u8],
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&v_w_tiles.len()) || obrb.is_empty() {
        return Err(invalid("invalid OBRC tile count or empty OBRB body"));
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let payload_len = 2 + v_w_tiles.len() * F::WIRE_BYTES + 4 + obrb.len();
    check_size(HEADER_BYTES + payload_len, cap)?;
    let mut frame = begin_frame(OBRC_MAGIC, 1, payload_len, cap)?;
    frame.extend_from_slice(&(v_w_tiles.len() as u16).to_le_bytes());
    for &v in v_w_tiles {
        write_f(&mut frame, v);
    }
    frame.extend_from_slice(&(obrb.len() as u32).to_le_bytes());
    frame.extend_from_slice(obrb);
    Ok(frame)
}

/// Decodes an `OBRC` v1 frame fail-closed into `(v_w_tiles, obrb_bytes)`.
pub fn decode_obrc_v1<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(Vec<F>, &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRC_MAGIC, 1, cap)?;
    let tile_count = usize::from(u16::from_le_bytes(
        cur.read_exact(2)?.try_into().expect("two bytes"),
    ));
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tile_count) {
        return Err(invalid("OBRC tile_count outside 1..=32"));
    }
    if cur.remaining() < tile_count * F::WIRE_BYTES + 4 {
        return Err(invalid("OBRC truncated before v_w_tiles or obrb length"));
    }
    let mut v_w_tiles = Vec::with_capacity(tile_count);
    for _ in 0..tile_count {
        v_w_tiles.push(read_f(&mut cur)?);
    }
    let obrb_len = cur.read_u32()? as usize;
    if obrb_len == 0 || obrb_len != cur.remaining() {
        return Err(invalid(
            "OBRC embedded OBRB length mismatch or trailing bytes",
        ));
    }
    let obrb = cur.read_exact(obrb_len)?;
    cur.ensure_empty(None)?;
    Ok((v_w_tiles, obrb))
}

/// Encodes `OBRC` v2 canonical compact wire envelope containing `tile_count: u8`, 31-bit packed
/// `v_w_tiles[0..T]` (`62 B/scalar`), and the batched compact `OBRB` v2 rounding + witness frame.
#[cfg(feature = "proving")]
pub fn encode_obrc_v2(
    v_w_tiles: &[F],
    obrb: &[u8],
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&v_w_tiles.len()) || obrb.is_empty() {
        return Err(invalid("invalid OBRC v2 tile count or empty OBRB v2 body"));
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let payload_len = 1 + v_w_tiles.len() * EXT16_PACKED_BYTES + 4 + obrb.len();
    check_size(HEADER_BYTES + payload_len, cap)?;
    let mut frame = begin_frame(OBRC_MAGIC, 2, payload_len, cap)?;
    frame.push(v_w_tiles.len() as u8);
    for &v in v_w_tiles {
        write_ext16_packed31(v, &mut frame);
    }
    frame.extend_from_slice(&(obrb.len() as u32).to_le_bytes());
    frame.extend_from_slice(obrb);
    Ok(frame)
}

/// Decodes a canonical `OBRC` v2 frame fail-closed into `(v_w_tiles, obrb_v2_bytes)`.
pub fn decode_obrc_v2<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(Vec<F>, &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRC_MAGIC, 2, cap)?;
    let tile_count = usize::from(cur.read_u8()?);
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tile_count) {
        return Err(invalid("OBRC v2 tile_count outside 1..=32"));
    }
    if cur.remaining() < tile_count * EXT16_PACKED_BYTES + 4 {
        return Err(invalid(
            "OBRC v2 truncated before v_w_tiles or obrb v2 length",
        ));
    }
    let mut v_w_tiles = Vec::with_capacity(tile_count);
    for _ in 0..tile_count {
        v_w_tiles.push(read_ext16_packed31(&mut cur)?);
    }
    let obrb_len = cur.read_u32()? as usize;
    if obrb_len == 0 || obrb_len != cur.remaining() {
        return Err(invalid(
            "OBRC v2 embedded OBRB v2 length mismatch or trailing bytes",
        ));
    }
    let obrb = cur.read_exact(obrb_len)?;
    cur.ensure_empty(None)?;
    Ok((v_w_tiles, obrb))
}

fn compute_tile_r_and_scale(
    r_idx: &[F],
    row_bits: usize,
    tile_bits: usize,
    tile_row_bits: usize,
) -> (Vec<F>, F) {
    let r_row = &r_idx[..row_bits];
    let r_pos = &r_idx[row_bits + tile_bits..];
    let mut pad_scale = F::ONE;
    for &bit in &r_row[tile_row_bits..row_bits] {
        pad_scale *= F::ONE - bit;
    }
    let mut r_idx_t = Vec::with_capacity(tile_row_bits + r_pos.len());
    r_idx_t.extend_from_slice(&r_row[..tile_row_bits]);
    r_idx_t.extend_from_slice(r_pos);
    (r_idx_t, pad_scale)
}

/// Proves a multi-tile Stage B committed-output chunk (`1 <= T <= 32` registered tiles sharing
/// `P` positions) under **ONE** compact `OBRC` v2 (`OBRB` v2) witness opening + `T` compact
/// `OBPO` v3 weight openings.
///
/// Row index layout: `idx = (p * T_pow2 + t) * R_tile + o`, keeping `[0..live_rows)` strictly
/// contiguous even for ragged `P`, ragged `T`, and heterogeneous `rows_t` across tiles.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_chunk(
    tiles: &[StageBChunkTileProver<'_>],
    backend: &dyn GpuKernelBackend,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_base_salts: Vec<[u8; 64]>,
    wit_successor_salts: Vec<Vec<[u8; 64]>>,
    force_wide23: bool,
    limits: &WireLimits,
) -> Result<StageBChunkReceipt, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tiles.len()) {
        return Err(invalid("Stage B chunk tile count outside 1..=32"));
    }
    let positions = tiles[0].activations.len();
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("Stage B chunk position count out of range"));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    for tile in tiles {
        tile.anchor.validate_portable(limits)?;
        if tile.activations.len() != positions
            || tile.served_outputs.len() != positions
            || tile.diagonals_per_position.len() != positions
        {
            return Err(invalid("Stage B chunk tile position count mismatch"));
        }
    }
    stage_b_batch_interactive_error(&anchors, positions, wit_levels)?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    let mut w_l0_layouts = Vec::with_capacity(tiles.len());
    let mut tile_row_bits = Vec::with_capacity(tiles.len());
    let mut max_row_bits = 0u32;
    let mut chunk_k = 0usize;
    let mut tile_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(tiles.len());
    let mut hcs: Vec<[u8; 64]> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        w_l0_layouts.push(tile.anchor.validate_portable_compact(&nested)?);
        let rb = tile.anchor.row_bits()?;
        tile_row_bits.push(rb as usize);
        max_row_bits = max_row_bits.max(rb);
        chunk_k = chunk_k.max(tile.anchor.k);
        let mut grids = Vec::with_capacity(positions);
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid("Stage B chunk activation width differs from tile"));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        hcs.push(joint_context_digest(
            tile.anchor,
            &tile.context,
            tile.activations,
            &grids,
        ));
        tile_grids.push(grids);
    }

    let r_tile = 1usize << max_row_bits;
    let t_pow2 = tiles.len().next_power_of_two();
    let tile_bits = t_pow2.ilog2() as usize;
    let live_rows = positions * t_pow2 * r_tile;

    let mut pos_tile_grids: Vec<(i32, usize)> = Vec::with_capacity(positions * t_pow2);
    let mut flat_words = Vec::with_capacity(live_rows);
    let mut e0s = Vec::with_capacity(live_rows);
    let mut flat_diags = Vec::with_capacity(live_rows);

    for p in 0..positions {
        let g0 = tile_grids[0][p];
        let pad_grid = (
            tiles[0].anchor.weight_grid.exponent() + g0.exponent(),
            tiles[0].anchor.weight_grid.len() + g0.len() - 1,
        );
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = tile_grids[t][p];
                let width = tile.anchor.weight_grid.len() + g.len() - 1;
                let e0 = tile.anchor.weight_grid.exponent() + g.exponent();
                pos_tile_grids.push((e0, width));
                let row_y = &tile.served_outputs[p];
                let pos_d = &tile.diagonals_per_position[p];
                if row_y.len() != tile.anchor.rows || pos_d.len() != tile.anchor.rows * width {
                    return Err(invalid(
                        "Stage B chunk output or diagonal row width mismatch",
                    ));
                }
                flat_words.extend_from_slice(row_y);
                flat_words.resize(flat_words.len() + (r_tile - tile.anchor.rows), 0x0000);
                e0s.resize(e0s.len() + r_tile, e0);
                for d_row in pos_d.chunks_exact(width) {
                    flat_diags.push(d_row.to_vec());
                }
                for _ in tile.anchor.rows..r_tile {
                    flat_diags.push(vec![0i32; width]);
                }
            } else {
                pos_tile_grids.push(pad_grid);
                flat_words.resize(flat_words.len() + r_tile, 0x0000);
                e0s.resize(e0s.len() + r_tile, pad_grid.0);
                for _ in 0..r_tile {
                    flat_diags.push(vec![0i32; pad_grid.1]);
                }
            }
        }
    }

    let schedule = StageBGridSchedule::from_position_grids(&pos_tile_grids, max_row_bits)?;
    let inner =
        build_carry_collapse_witness(&flat_diags, &e0s, chunk_k, &flat_words, force_wide23)?;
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

    let wit_commit =
        commit_stage_b_witness_matrix(&sb_witness, wit_levels, wit_source_ids[0], wit_base_salts)?;
    let wit_root = wit_commit.tree.root();

    let flags = RegimeFlags::from_bits_checked(0).expect("Stage B batch public flags");
    let mut tr = init_stage_b_batch_transcript(&anchors, &hcs, positions, max_row_bits, flags)?;

    struct TileOpening {
        w_rows: Vec<F>,
        w_cols: Vec<F>,
        folded: Vec<F>,
        v_w: F,
    }

    let mut tile_openings: Vec<TileOpening> = Vec::new();
    let (v_w_chunk, sb_proof, open_claim) =
        prove_stage_b_committed_rounding(&mut tr, &sb_witness, &schedule, wit_root, |r_idx, z| {
            let eq_tile = build_eq_table_lsb(
                &r_idx[max_row_bits as usize..max_row_bits as usize + tile_bits],
            );
            let mut sum = F::ZERO;
            let mut per_tile = Vec::with_capacity(tiles.len());
            for (t, tile) in tiles.iter().enumerate() {
                let (r_idx_t, pad_scale) = compute_tile_r_and_scale(
                    r_idx,
                    max_row_bits as usize,
                    tile_bits,
                    tile_row_bits[t],
                );
                let (w_rows, w_cols) = build_weight_opening_vectors(
                    tile.anchor,
                    tile.activations,
                    &tile_grids[t],
                    &r_idx_t,
                    z,
                )
                .map_err(|_| oboro_ir::IrError::InvalidCqis {
                    reason: "failed to construct Stage B batch weight opening vectors",
                })?;
                let folded = backend
                    .tensor_core_split_gemv_ext16(&w_rows, tile.packed_weights, w_cols.len())
                    .map_err(|_| oboro_ir::IrError::InvalidCqis {
                        reason: "Stage B batch weight split GEMV failed",
                    })?;
                let v_w_t = F::dot(&folded, &w_cols);
                sum += eq_tile[t] * pad_scale * v_w_t;
                per_tile.push(TileOpening {
                    w_rows,
                    w_cols,
                    folded,
                    v_w: v_w_t,
                });
            }
            tile_openings = per_tile;
            Ok(sum)
        })?;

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
    let wit_folded = fold_witness_coeff_rows(&wit_commit.coeff_rows, &wit_row_weights, phys_cols);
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
        v_w_chunk,
        flags,
        wit_levels,
        wit_source_ids,
        wit_l0_layout,
        &wit_pcs_proof,
        limits,
    )?;
    let v_w_tiles: Vec<F> = tile_openings.iter().map(|o| o.v_w).collect();
    let obrc = encode_obrc_v2(&v_w_tiles, &obrb, limits)?;

    let batch_digest = batch_tiles_digest(&anchors, &hcs, positions, max_row_bits);
    let mut obpo_per_tile = Vec::with_capacity(tiles.len());
    for (t, (tile, opening)) in tiles.iter().zip(tile_openings).enumerate() {
        let mut obpo_tr = init_stage_b_batch_obpo3_transcript(
            tile.anchor,
            &batch_digest,
            t,
            &hcs[t],
            &wit_root,
            &sb_proof.mu_stack_root,
            &open_claim.pushforward_root,
            &open_claim.r_idx,
            open_claim.z,
            v_w_chunk,
            opening.v_w,
            flags,
        )?;
        let w_pcs_proof = tile
            .anchor
            .claim(&opening.w_rows, &opening.w_cols, opening.v_w)
            .open_selected_with_encoder(
                &mut obpo_tr,
                &opening.folded,
                tile.weight_tree,
                |indices| tile.weight_source.select(indices),
                tile.weight_successor_salts.clone(),
                |log, width, row| Ok(encode_circle_extension_rows(backend, log, width, row)?),
            )?;
        let mut obpo = begin_frame(OBPO_MAGIC, 3, 0, cap)?;
        w_pcs_proof.encode_compact_into(
            &tile.anchor.levels,
            &tile.anchor.source_ids,
            SourceKind::M31,
            Some(w_l0_layouts[t]),
            &nested,
            &mut obpo,
        )?;
        let obpo_payload = (obpo.len() - HEADER_BYTES) as u64;
        obpo[8..16].copy_from_slice(&obpo_payload.to_le_bytes());
        obpo_per_tile.push(obpo);
    }

    Ok(StageBChunkReceipt {
        obrc,
        obpo_per_tile,
    })
}

/// Verifies a multi-tile Stage B committed-output chunk (`OBRC` v2 + `T` compact `OBPO` v3)
/// WITHOUT reading weights, diagonals, or served `OBRY` outputs, enforcing Policy 3 `<= 2^-360`
/// and `V_W_chunk == sum_{t < T} eq(r_tile, t) * pad_scale_t * V_W[t]` fail-closed.
pub fn verify_stage_b_chunk(
    tiles: &[StageBChunkTileVerifier<'_>],
    receipt: &StageBChunkReceipt,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    limits: &WireLimits,
) -> Result<StageBChunkVerifiedCommitment, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tiles.len()) {
        return Err(invalid("Stage B chunk tile count outside 1..=32"));
    }
    if receipt.obpo_per_tile.len() != tiles.len() {
        return Err(invalid(
            "Stage B chunk OBPO count disagrees with tile count",
        ));
    }
    let positions = tiles[0].activations.len();
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("Stage B chunk position count out of range"));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    for tile in tiles {
        tile.anchor.validate_portable(limits)?;
        if tile.activations.len() != positions {
            return Err(invalid("Stage B chunk tile position count mismatch"));
        }
    }
    stage_b_batch_interactive_error(&anchors, positions, wit_levels)?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    let mut w_l0_layouts = Vec::with_capacity(tiles.len());
    let mut tile_row_bits = Vec::with_capacity(tiles.len());
    let mut max_row_bits = 0u32;
    let mut chunk_k = 0usize;
    let mut tile_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(tiles.len());
    let mut hcs: Vec<[u8; 64]> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        w_l0_layouts.push(tile.anchor.validate_portable_compact(&nested)?);
        let rb = tile.anchor.row_bits()?;
        tile_row_bits.push(rb as usize);
        max_row_bits = max_row_bits.max(rb);
        chunk_k = chunk_k.max(tile.anchor.k);
        let mut grids = Vec::with_capacity(positions);
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid("Stage B chunk activation width differs from tile"));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        hcs.push(joint_context_digest(
            tile.anchor,
            &tile.context,
            tile.activations,
            &grids,
        ));
        tile_grids.push(grids);
    }

    let t_pow2 = tiles.len().next_power_of_two();
    let tile_bits = t_pow2.ilog2() as usize;
    let mut pos_tile_grids: Vec<(i32, usize)> = Vec::with_capacity(positions * t_pow2);
    for p in 0..positions {
        let g0 = tile_grids[0][p];
        let pad_grid = (
            tiles[0].anchor.weight_grid.exponent() + g0.exponent(),
            tiles[0].anchor.weight_grid.len() + g0.len() - 1,
        );
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = tile_grids[t][p];
                pos_tile_grids.push((
                    tile.anchor.weight_grid.exponent() + g.exponent(),
                    tile.anchor.weight_grid.len() + g.len() - 1,
                ));
            } else {
                pos_tile_grids.push(pad_grid);
            }
        }
    }
    let schedule = StageBGridSchedule::from_position_grids(&pos_tile_grids, max_row_bits)?;

    let (v_w_tiles, obrb_bytes) = decode_obrc_v2(&receipt.obrc, limits)?;
    if v_w_tiles.len() != tiles.len() {
        return Err(invalid(
            "OBRC v2 v_w_tiles length disagrees with tile count",
        ));
    }
    let (flags, v_w_chunk, sb_proof, wit_pcs_body) = decode_obrb_v2(obrb_bytes, limits)?;
    let expected_live = schedule.live_rows()?;
    if sb_proof.live_rows != expected_live || sb_proof.k_width != chunk_k {
        return Err(invalid(
            "OBRC embedded OBRB live_rows or k_width disagrees with chunk statement",
        ));
    }

    let mut tr = init_stage_b_batch_transcript(&anchors, &hcs, positions, max_row_bits, flags)?;
    let open_claim = verify_stage_b_committed_rounding(&mut tr, &sb_proof, &schedule, v_w_chunk)?;

    // Check V_W_chunk == sum_{t < T} eq(r_tile, t) * pad_scale_t * v_w_tiles[t].
    let eq_tile = build_eq_table_lsb(
        &open_claim.r_idx[max_row_bits as usize..max_row_bits as usize + tile_bits],
    );
    let mut expected_chunk_vw = F::ZERO;
    let mut tile_r_indices = Vec::with_capacity(tiles.len());
    for (t, &v_w_t) in v_w_tiles.iter().enumerate() {
        let (r_idx_t, pad_scale) = compute_tile_r_and_scale(
            &open_claim.r_idx,
            max_row_bits as usize,
            tile_bits,
            tile_row_bits[t],
        );
        expected_chunk_vw += eq_tile[t] * pad_scale * v_w_t;
        tile_r_indices.push(r_idx_t);
    }
    if expected_chunk_vw != v_w_chunk {
        return Err(invalid(
            "Stage B chunk V_W disagrees with r_tile linear combination of tile V_W claims",
        ));
    }

    // Verify the single compact witness PCS opening.
    let padded_rows = sb_proof.live_rows.next_power_of_two();
    let num_carries = sb_proof.carry_depth - 1;
    let num_cols = sb_proof.u_limbs
        + 2
        + match sb_proof.regime {
            CarryRegime::Narrow16 => num_carries,
            CarryRegime::Wide23 => 2 * num_carries,
        }
        + 1;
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
    let batch_digest = batch_tiles_digest(&anchors, &hcs, positions, max_row_bits);
    let verify_tile_obpo = |t: usize| -> Result<(), OboroError> {
        let tile = &tiles[t];
        let obpo_bytes = &receipt.obpo_per_tile[t];
        let v_w_t = v_w_tiles[t];
        let r_idx_t = &tile_r_indices[t];
        let mut obpo_cur = open_frame(obpo_bytes, OBPO_MAGIC, 3, cap)?;
        let obpo_body = obpo_cur.read_exact(obpo_cur.remaining())?;
        if obpo_body.is_empty() {
            return Err(invalid("empty Stage B chunk OBPO v3 weight opening body"));
        }
        let (w_rows, w_cols) = build_weight_opening_vectors(
            tile.anchor,
            tile.activations,
            &tile_grids[t],
            r_idx_t,
            open_claim.z,
        )?;
        let mut obpo_tr = init_stage_b_batch_obpo3_transcript(
            tile.anchor,
            &batch_digest,
            t,
            &hcs[t],
            &sb_proof.wit_root,
            &sb_proof.mu_stack_root,
            &open_claim.pushforward_root,
            &open_claim.r_idx,
            open_claim.z,
            v_w_chunk,
            v_w_t,
            flags,
        )?;
        tile.anchor
            .claim(&w_rows, &w_cols, v_w_t)
            .verify_encoded_compact(&mut obpo_tr, obpo_body, Some(w_l0_layouts[t]), &nested)?;
        Ok(())
    };

    // Verify witness PCS and all T independent compact OBPO v3 weight openings in parallel,
    // checking errors strictly in canonical order (witness first, then tiles 0..T).
    if cfg!(miri) || tiles.is_empty() {
        wit_claim.verify_encoded_compact(&mut tr, wit_pcs_body, Some(wit_l0_layout), &nested)?;
        for t in 0..tiles.len() {
            verify_tile_obpo(t)?;
        }
    } else {
        let (wit_res, tile_results) = std::thread::scope(|scope| {
            let wit_handle = scope.spawn(move || {
                wit_claim.verify_encoded_compact(
                    &mut tr,
                    wit_pcs_body,
                    Some(wit_l0_layout),
                    &nested,
                )
            });
            let tile_handles: Vec<_> = (0..tiles.len())
                .map(|t| {
                    let f = &verify_tile_obpo;
                    scope.spawn(move || f(t))
                })
                .collect();
            let wit_r = wit_handle
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e));
            let tiles_r: Vec<Result<(), OboroError>> = tile_handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect();
            (wit_r, tiles_r)
        });
        wit_res?;
        for r in tile_results {
            r?;
        }
    }

    Ok(StageBChunkVerifiedCommitment {
        wit_root: open_claim.wit_root,
        pushforward_root: open_claim.pushforward_root,
        y_col_index: open_claim.y_col_index,
        tile_count: tiles.len(),
        tile_bits: tile_bits as u32,
        row_bits: max_row_bits,
        positions,
        live_rows: sb_proof.live_rows,
        padded_rows,
        v_w_chunk,
        v_w_tiles,
        r_idx: open_claim.r_idx,
    })
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for a `T`-tile Stage B `r_tile`
/// chunk paired with **ONE** cross-tile batched `OBPB` v1 weight opening (explicit `l0_mode` on
/// registered weight L0 only; witness `W_wit` and weight `tail_levels` are ALWAYS `Uncertified`).
pub fn stage_b_chunk_batched_interactive_error(
    anchors: &[&Bf16ProjectionAnchor],
    positions: usize,
    wit_levels: &[LigeritoLevelSpec],
    weight_tail_levels: &[LigeritoLevelSpec],
    weight_l0_mode: L0CodewordMode,
) -> Result<f64, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&anchors.len()) {
        return Err(invalid("invalid Stage B batched chunk tile count"));
    }
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("invalid Stage B batched chunk position count"));
    }
    let pos_bits = positions.next_power_of_two().ilog2();
    let tile_bits = anchors.len().next_power_of_two().ilog2();
    let mut max_row_bits = 0u32;
    for anchor in anchors {
        max_row_bits = max_row_bits.max(anchor.row_bits()?);
    }
    let positions_vec = vec![positions; anchors.len()];
    let err_weights = batched_obpo_interactive_error(
        anchors,
        &positions_vec,
        weight_tail_levels,
        weight_l0_mode,
    )?;

    let n = max_row_bits + tile_bits + pos_bits;
    let wit_deg = 5 * n
        + (MAX_CARRY_DEPTH as u32)
        + 4
        + 2 * n
        + 36
        + 4
        + 4
        + tile_bits
        + 65_536
        + 16_384
        + 3 * 1_161
        + 3 * (MAX_LOOKUP_PARTITION_SIZE as u32)
        + (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    // Witness W_wit is ALWAYS uncertified (`far_ratio` + proximity).
    let err_wit = composed_recursive_error::<F>(wit_levels, wit_deg)?;
    let total = round_error_up(err_weights + err_wit);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn stage_b_batch_binding_digest(
    batch_digest: &[u8; 64],
    tile_index: usize,
    wit_root: &[u8; 64],
    mu_stack_root: &[u8; 64],
    pushforward_root: &[u8; 64],
    r_idx: &[F],
    z: F,
    v_w_chunk: F,
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-obpb1-stage-b-batch-binding-v1");
    h.update(batch_digest);
    h.update(&(tile_index as u64).to_le_bytes());
    h.update(wit_root);
    h.update(mu_stack_root);
    h.update(pushforward_root);
    let mut buf = Vec::with_capacity((r_idx.len() + 2) * F::WIRE_BYTES);
    for &c in r_idx {
        c.write_le_bytes(&mut buf);
    }
    z.write_le_bytes(&mut buf);
    v_w_chunk.write_le_bytes(&mut buf);
    h.update(&buf);
    h.finalize()
}

/// Proves a multi-tile Stage B committed-output chunk (`1 <= T <= 32` registered tiles sharing
/// `P` positions) under **ONE** compact `OBRC` v2 witness opening + **ONE** cross-tile batched
/// `OBPB` v1 weight opening sharing ONE uncertified `L1..L_k` recursive tail.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_chunk_batched(
    tiles: &[StageBChunkTileProver<'_>],
    backend: &dyn GpuKernelBackend,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_base_salts: Vec<[u8; 64]>,
    wit_successor_salts: Vec<Vec<[u8; 64]>>,
    weight_l0_mode: L0CodewordMode,
    weight_tail_levels: &[LigeritoLevelSpec],
    weight_tail_source_ids: &[u32],
    weight_tail_salts: Vec<Vec<[u8; 64]>>,
    force_wide23: bool,
    limits: &WireLimits,
) -> Result<StageBChunkBatchedReceipt, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tiles.len()) {
        return Err(invalid("Stage B batched chunk tile count outside 1..=32"));
    }
    let positions = tiles[0].activations.len();
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("Stage B batched chunk position count out of range"));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    for tile in tiles {
        tile.anchor.compact_l0_layout()?;
        if tile.activations.len() != positions
            || tile.served_outputs.len() != positions
            || tile.diagonals_per_position.len() != positions
        {
            return Err(invalid(
                "Stage B batched chunk tile position count mismatch",
            ));
        }
    }
    stage_b_chunk_batched_interactive_error(
        &anchors,
        positions,
        wit_levels,
        weight_tail_levels,
        weight_l0_mode,
    )?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

    let mut tile_row_bits = Vec::with_capacity(tiles.len());
    let mut max_row_bits = 0u32;
    let mut chunk_k = 0usize;
    let mut tile_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(tiles.len());
    let mut hcs: Vec<[u8; 64]> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let rb = tile.anchor.row_bits()?;
        tile_row_bits.push(rb as usize);
        max_row_bits = max_row_bits.max(rb);
        chunk_k = chunk_k.max(tile.anchor.k);
        let mut grids = Vec::with_capacity(positions);
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid(
                    "Stage B batched chunk activation width differs from tile",
                ));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        hcs.push(joint_context_digest(
            tile.anchor,
            &tile.context,
            tile.activations,
            &grids,
        ));
        tile_grids.push(grids);
    }

    let r_tile = 1usize << max_row_bits;
    let t_pow2 = tiles.len().next_power_of_two();
    let tile_bits = t_pow2.ilog2() as usize;
    let live_rows = positions * t_pow2 * r_tile;

    let mut pos_tile_grids: Vec<(i32, usize)> = Vec::with_capacity(positions * t_pow2);
    let mut flat_words = Vec::with_capacity(live_rows);
    let mut e0s = Vec::with_capacity(live_rows);
    let mut flat_diags = Vec::with_capacity(live_rows);

    for p in 0..positions {
        let g0 = tile_grids[0][p];
        let pad_grid = (
            tiles[0].anchor.weight_grid.exponent() + g0.exponent(),
            tiles[0].anchor.weight_grid.len() + g0.len() - 1,
        );
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = tile_grids[t][p];
                let width = tile.anchor.weight_grid.len() + g.len() - 1;
                let e0 = tile.anchor.weight_grid.exponent() + g.exponent();
                pos_tile_grids.push((e0, width));
                let row_y = &tile.served_outputs[p];
                let pos_d = &tile.diagonals_per_position[p];
                if row_y.len() != tile.anchor.rows || pos_d.len() != tile.anchor.rows * width {
                    return Err(invalid(
                        "Stage B batched chunk output or diagonal row width mismatch",
                    ));
                }
                flat_words.extend_from_slice(row_y);
                flat_words.resize(flat_words.len() + (r_tile - tile.anchor.rows), 0x0000);
                e0s.resize(e0s.len() + r_tile, e0);
                for d_row in pos_d.chunks_exact(width) {
                    flat_diags.push(d_row.to_vec());
                }
                for _ in tile.anchor.rows..r_tile {
                    flat_diags.push(vec![0i32; width]);
                }
            } else {
                pos_tile_grids.push(pad_grid);
                flat_words.resize(flat_words.len() + r_tile, 0x0000);
                e0s.resize(e0s.len() + r_tile, pad_grid.0);
                for _ in 0..r_tile {
                    flat_diags.push(vec![0i32; pad_grid.1]);
                }
            }
        }
    }

    let schedule = StageBGridSchedule::from_position_grids(&pos_tile_grids, max_row_bits)?;
    let inner =
        build_carry_collapse_witness(&flat_diags, &e0s, chunk_k, &flat_words, force_wide23)?;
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

    let wit_commit =
        commit_stage_b_witness_matrix(&sb_witness, wit_levels, wit_source_ids[0], wit_base_salts)?;
    let wit_root = wit_commit.tree.root();

    let flags = RegimeFlags::from_bits_checked(0).expect("Stage B batched public flags");
    let mut tr = init_stage_b_batch_transcript(&anchors, &hcs, positions, max_row_bits, flags)?;

    struct BatchedTileEval {
        r_idx_t: Vec<F>,
        folded: Vec<F>,
        v_w: F,
    }
    let mut tile_evals: Vec<BatchedTileEval> = Vec::new();
    let (v_w_chunk, sb_proof, open_claim) =
        prove_stage_b_committed_rounding(&mut tr, &sb_witness, &schedule, wit_root, |r_idx, z| {
            let eq_tile = build_eq_table_lsb(
                &r_idx[max_row_bits as usize..max_row_bits as usize + tile_bits],
            );
            let mut sum = F::ZERO;
            let mut per_tile = Vec::with_capacity(tiles.len());
            for (t, tile) in tiles.iter().enumerate() {
                let (r_idx_t, pad_scale) = compute_tile_r_and_scale(
                    r_idx,
                    max_row_bits as usize,
                    tile_bits,
                    tile_row_bits[t],
                );
                let WeightOpeningFactors {
                    rows: w_rows,
                    outer: lo,
                    inner: input,
                } = build_weight_opening_factors(
                    tile.anchor,
                    tile.activations,
                    &tile_grids[t],
                    &r_idx_t,
                    z,
                )
                .map_err(|_| oboro_ir::IrError::InvalidCqis {
                    reason: "failed to construct Stage B batched weight opening factors",
                })?;
                let col_len = 1usize << tile.anchor.levels[0].log_cols;
                let folded = backend
                    .tensor_core_split_gemv_ext16(&w_rows, tile.packed_weights, col_len)
                    .map_err(|_| oboro_ir::IrError::InvalidCqis {
                        reason: "Stage B batched weight split GEMV failed",
                    })?;
                let v_w_t = dot_folded_rank1(&folded, &lo, &input);
                sum += eq_tile[t] * pad_scale * v_w_t;
                per_tile.push(BatchedTileEval {
                    r_idx_t,
                    folded,
                    v_w: v_w_t,
                });
            }
            tile_evals = per_tile;
            Ok(sum)
        })?;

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
    let wit_folded = fold_witness_coeff_rows(&wit_commit.coeff_rows, &wit_row_weights, phys_cols);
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
        v_w_chunk,
        flags,
        wit_levels,
        wit_source_ids,
        wit_l0_layout,
        &wit_pcs_proof,
        limits,
    )?;
    let v_w_tiles: Vec<F> = tile_evals.iter().map(|o| o.v_w).collect();
    let obrc = encode_obrc_v2(&v_w_tiles, &obrb, limits)?;

    let batch_digest = batch_tiles_digest(&anchors, &hcs, positions, max_row_bits);
    let batched_provers: Vec<BatchedObpoTileProver<'_>> = tiles
        .iter()
        .zip(&tile_evals)
        .enumerate()
        .map(|(t, (tile, eval))| BatchedObpoTileProver {
            anchor: tile.anchor,
            context: tile.context,
            activations: tile.activations,
            r_idx: &eval.r_idx_t,
            z: open_claim.z,
            binding_digest: stage_b_batch_binding_digest(
                &batch_digest,
                t,
                &wit_root,
                &sb_proof.mu_stack_root,
                &open_claim.pushforward_root,
                &open_claim.r_idx,
                open_claim.z,
                v_w_chunk,
            ),
            packed_weights: tile.packed_weights,
            weight_tree: tile.weight_tree,
            weight_source: tile.weight_source,
            precomputed_folded: Some(&eval.folded),
            claimed_v_w: Some(eval.v_w),
        })
        .collect();
    let (obpb, _) = prove_batched_obpo(
        &batched_provers,
        weight_l0_mode,
        weight_tail_levels,
        weight_tail_source_ids,
        weight_tail_salts,
        backend,
        limits,
    )?;

    Ok(StageBChunkBatchedReceipt { obrc, obpb })
}

/// Verifies a multi-tile Stage B committed-output chunk backed by **ONE** cross-tile batched
/// `OBPB` v1 weight opening WITHOUT reading weights, diagonals, or served `OBRY` outputs.
pub fn verify_stage_b_chunk_batched(
    tiles: &[StageBChunkTileVerifier<'_>],
    receipt: &StageBChunkBatchedReceipt,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    expected_weight_l0_mode: L0CodewordMode,
    limits: &WireLimits,
) -> Result<StageBChunkVerifiedCommitment, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tiles.len()) {
        return Err(invalid("Stage B batched chunk tile count outside 1..=32"));
    }
    let positions = tiles[0].activations.len();
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("Stage B batched chunk position count out of range"));
    }
    let (wire_mode, _, obpb_tiles, weight_tail_levels, _, _) =
        decode_obpb_v1(&receipt.obpb, limits)?;
    if wire_mode != expected_weight_l0_mode || obpb_tiles != tiles.len() {
        return Err(invalid(
            "Stage B batched chunk OBPB l0_mode or tile count disagrees with statement",
        ));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    for tile in tiles {
        tile.anchor.compact_l0_layout()?;
        if tile.activations.len() != positions {
            return Err(invalid(
                "Stage B batched chunk tile position count mismatch",
            ));
        }
    }
    stage_b_chunk_batched_interactive_error(
        &anchors,
        positions,
        wit_levels,
        &weight_tail_levels,
        expected_weight_l0_mode,
    )?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    let mut tile_row_bits = Vec::with_capacity(tiles.len());
    let mut max_row_bits = 0u32;
    let mut chunk_k = 0usize;
    let mut tile_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(tiles.len());
    let mut hcs: Vec<[u8; 64]> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let rb = tile.anchor.row_bits()?;
        tile_row_bits.push(rb as usize);
        max_row_bits = max_row_bits.max(rb);
        chunk_k = chunk_k.max(tile.anchor.k);
        let mut grids = Vec::with_capacity(positions);
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid(
                    "Stage B batched chunk activation width differs from tile",
                ));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        hcs.push(joint_context_digest(
            tile.anchor,
            &tile.context,
            tile.activations,
            &grids,
        ));
        tile_grids.push(grids);
    }

    let t_pow2 = tiles.len().next_power_of_two();
    let tile_bits = t_pow2.ilog2() as usize;
    let mut pos_tile_grids: Vec<(i32, usize)> = Vec::with_capacity(positions * t_pow2);
    for p in 0..positions {
        let g0 = tile_grids[0][p];
        let pad_grid = (
            tiles[0].anchor.weight_grid.exponent() + g0.exponent(),
            tiles[0].anchor.weight_grid.len() + g0.len() - 1,
        );
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = tile_grids[t][p];
                pos_tile_grids.push((
                    tile.anchor.weight_grid.exponent() + g.exponent(),
                    tile.anchor.weight_grid.len() + g.len() - 1,
                ));
            } else {
                pos_tile_grids.push(pad_grid);
            }
        }
    }
    let schedule = StageBGridSchedule::from_position_grids(&pos_tile_grids, max_row_bits)?;

    let (v_w_tiles, obrb_bytes) = decode_obrc_v2(&receipt.obrc, limits)?;
    if v_w_tiles.len() != tiles.len() {
        return Err(invalid(
            "OBRC v2 v_w_tiles length disagrees with tile count",
        ));
    }
    let (flags, v_w_chunk, sb_proof, wit_pcs_body) = decode_obrb_v2(obrb_bytes, limits)?;
    let expected_live = schedule.live_rows()?;
    if sb_proof.live_rows != expected_live || sb_proof.k_width != chunk_k {
        return Err(invalid(
            "OBRC embedded OBRB live_rows or k_width disagrees with chunk statement",
        ));
    }

    let mut tr = init_stage_b_batch_transcript(&anchors, &hcs, positions, max_row_bits, flags)?;
    let open_claim = verify_stage_b_committed_rounding(&mut tr, &sb_proof, &schedule, v_w_chunk)?;

    let eq_tile = build_eq_table_lsb(
        &open_claim.r_idx[max_row_bits as usize..max_row_bits as usize + tile_bits],
    );
    let mut expected_chunk_vw = F::ZERO;
    let mut tile_r_indices = Vec::with_capacity(tiles.len());
    for (t, &v_w_t) in v_w_tiles.iter().enumerate() {
        let (r_idx_t, pad_scale) = compute_tile_r_and_scale(
            &open_claim.r_idx,
            max_row_bits as usize,
            tile_bits,
            tile_row_bits[t],
        );
        expected_chunk_vw += eq_tile[t] * pad_scale * v_w_t;
        tile_r_indices.push(r_idx_t);
    }
    if expected_chunk_vw != v_w_chunk {
        return Err(invalid(
            "Stage B batched chunk V_W disagrees with r_tile linear combination of tile V_W claims",
        ));
    }

    let padded_rows = sb_proof.live_rows.next_power_of_two();
    let num_carries = sb_proof.carry_depth - 1;
    let num_cols = sb_proof.u_limbs
        + 2
        + match sb_proof.regime {
            CarryRegime::Narrow16 => num_carries,
            CarryRegime::Wide23 => 2 * num_carries,
        }
        + 1;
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

    let batch_digest = batch_tiles_digest(&anchors, &hcs, positions, max_row_bits);
    let batched_verifiers: Vec<BatchedObpoTileVerifier<'_>> = tiles
        .iter()
        .enumerate()
        .map(|(t, tile)| BatchedObpoTileVerifier {
            anchor: tile.anchor,
            context: tile.context,
            activations: tile.activations,
            r_idx: &tile_r_indices[t],
            z: open_claim.z,
            binding_digest: stage_b_batch_binding_digest(
                &batch_digest,
                t,
                &sb_proof.wit_root,
                &sb_proof.mu_stack_root,
                &open_claim.pushforward_root,
                &open_claim.r_idx,
                open_claim.z,
                v_w_chunk,
            ),
            claimed_v_w: v_w_tiles[t],
        })
        .collect();

    if cfg!(miri) {
        wit_claim.verify_encoded_compact(&mut tr, wit_pcs_body, Some(wit_l0_layout), &nested)?;
        verify_batched_obpo(
            &batched_verifiers,
            expected_weight_l0_mode,
            &receipt.obpb,
            limits,
        )?;
    } else {
        let (wit_res, obpb_res) = std::thread::scope(|scope| {
            let wit_handle = scope.spawn(move || {
                wit_claim.verify_encoded_compact(
                    &mut tr,
                    wit_pcs_body,
                    Some(wit_l0_layout),
                    &nested,
                )
            });
            let obpb_r = verify_batched_obpo(
                &batched_verifiers,
                expected_weight_l0_mode,
                &receipt.obpb,
                limits,
            );
            let wit_r = wit_handle
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e));
            (wit_r, obpb_r)
        });
        wit_res?;
        obpb_res?;
    }

    Ok(StageBChunkVerifiedCommitment {
        wit_root: open_claim.wit_root,
        pushforward_root: open_claim.pushforward_root,
        y_col_index: open_claim.y_col_index,
        tile_count: tiles.len(),
        tile_bits: tile_bits as u32,
        row_bits: max_row_bits,
        positions,
        live_rows: sb_proof.live_rows,
        padded_rows,
        v_w_chunk,
        v_w_tiles,
        r_idx: open_claim.r_idx,
    })
}

/// Encodes `OBRC` v3 fail-closed envelope wrapping 31-bit packed `v_w_tiles` and an embedded
/// `OBRB` v3 single-scalar (`p_rs`-only) committed-output rounding frame (`4x` smaller pushforwards).
#[cfg(feature = "proving")]
pub fn encode_obrc_v3(
    v_w_tiles: &[F],
    obrb_v3: &[u8],
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&v_w_tiles.len()) {
        return Err(invalid("OBRC v3 tile count outside 1..=32"));
    }
    if obrb_v3.is_empty() {
        return Err(invalid("empty embedded OBRB v3 frame inside OBRC v3"));
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = Vec::with_capacity(1 + v_w_tiles.len() * EXT16_PACKED_BYTES + obrb_v3.len());
    payload.push(v_w_tiles.len() as u8);
    for &v in v_w_tiles {
        write_ext16_packed31(v, &mut payload);
    }
    payload.extend_from_slice(obrb_v3);
    check_size(HEADER_BYTES + payload.len(), cap)?;
    let mut frame = begin_frame(OBRC_MAGIC, 3, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes an `OBRC` v3 frame fail-closed into `(v_w_tiles, embedded_obrb_v3_bytes)`.
pub fn decode_obrc_v3<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(Vec<F>, &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRC_MAGIC, 3, cap)?;
    let tile_count = usize::from(cur.read_u8()?);
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tile_count) {
        return Err(invalid("OBRC v3 tile count outside 1..=32"));
    }
    if cur.remaining() < tile_count * EXT16_PACKED_BYTES + HEADER_BYTES {
        return Err(invalid("truncated OBRC v3 payload"));
    }
    let mut v_w_tiles = Vec::with_capacity(tile_count);
    for _ in 0..tile_count {
        v_w_tiles.push(read_ext16_packed31(&mut cur)?);
    }
    let obrb = cur.read_exact(cur.remaining())?;
    cur.ensure_empty(None)?;
    Ok((v_w_tiles, obrb))
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for a multi-tile Stage B v3 chunk
/// (`OBRC` v3 + `T` `OBPO` v3 weight openings).
pub fn stage_b_chunk_v3_interactive_error(
    anchors: &[&Bf16ProjectionAnchor],
    positions: usize,
    wit_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&anchors.len()) {
        return Err(invalid("Stage B v3 chunk tile count outside 1..=32"));
    }
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("invalid Stage B v3 chunk position count"));
    }
    let pos_bits = positions.next_power_of_two().ilog2();
    let tile_bits = anchors.len().next_power_of_two().ilog2();
    let mut max_row_bits = 0u32;
    let mut err_weights = 0.0f64;
    for anchor in anchors {
        let rb = anchor.row_bits()?;
        max_row_bits = max_row_bits.max(rb);
        let weight_deg = pos_bits + rb + (MAX_CARRY_DEPTH as u32 - 1);
        err_weights = round_error_up(
            err_weights + composed_recursive_error::<F>(&anchor.levels, weight_deg)?,
        );
    }
    let n = pos_bits + tile_bits + max_row_bits;
    let wit_deg = 5 * n
        + (MAX_CARRY_DEPTH as u32)
        + 5 // rho^5 g_top relation
        + 2 * n
        + 38 // col RLC (inner_cols + g_top + y_words)
        + 4
        + 1 // lambda_pad
        + tile_bits
        + 65_536
        + 16_384
        + 3 * 1_161
        + 3 * (MAX_LOOKUP_PARTITION_SIZE as u32)
        + (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    let err_wit = composed_recursive_error::<F>(wit_levels, wit_deg)?;
    let total = round_error_up(err_weights + err_wit);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for a multi-tile Stage B v3 chunk
/// backed by **ONE** cross-tile batched `OBPB` v1 weight opening (`OBRC` v3 + `OBPB` v1).
/// Witness PCS `wit_levels` is ALWAYS charged under uncertified `far_ratio` (`L0CodewordMode::Uncertified`).
pub fn stage_b_chunk_v3_batched_interactive_error(
    anchors: &[&Bf16ProjectionAnchor],
    positions: usize,
    wit_levels: &[LigeritoLevelSpec],
    weight_tail_levels: &[LigeritoLevelSpec],
    weight_l0_mode: L0CodewordMode,
) -> Result<f64, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&anchors.len()) {
        return Err(invalid(
            "Stage B v3 batched chunk tile count outside 1..=32",
        ));
    }
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("invalid Stage B v3 batched chunk position count"));
    }
    let pos_bits = positions.next_power_of_two().ilog2();
    let tile_bits = anchors.len().next_power_of_two().ilog2();
    let mut max_row_bits = 0u32;
    let mut pos_counts = Vec::with_capacity(anchors.len());
    for anchor in anchors {
        max_row_bits = max_row_bits.max(anchor.row_bits()?);
        pos_counts.push(positions);
    }
    let err_weights =
        batched_obpo_interactive_error(anchors, &pos_counts, weight_tail_levels, weight_l0_mode)?;
    let n = pos_bits + tile_bits + max_row_bits;
    let wit_deg = 5 * n
        + (MAX_CARRY_DEPTH as u32)
        + 5
        + 2 * n
        + 38
        + 4
        + 1
        + tile_bits
        + 65_536
        + 16_384
        + 3 * 1_161
        + 3 * (MAX_LOOKUP_PARTITION_SIZE as u32)
        + (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    let err_wit = composed_recursive_error::<F>(wit_levels, wit_deg)?;
    let total = round_error_up(err_weights + err_wit);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

/// Proves a multi-tile Stage B v3 committed-output chunk (`OBRC` v3 + `T` compact `OBPO` v3)
/// with `4x` smaller single-scalar (`p_rs`-only) pushforwards and `g(1)`-omitted sumcheck/GKR rounds.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_chunk_v3<B: GpuKernelBackend>(
    tiles: &[StageBChunkTileProver<'_>],
    backend: &B,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_base_salts: Vec<[u8; 64]>,
    wit_successor_salts: Vec<Vec<[u8; 64]>>,
    force_wide23: bool,
    limits: &WireLimits,
) -> Result<StageBChunkReceipt, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tiles.len()) {
        return Err(invalid("Stage B v3 chunk tile count outside 1..=32"));
    }
    let positions = tiles[0].activations.len();
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("Stage B v3 chunk position count out of range"));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    let mut w_l0_layouts = Vec::with_capacity(tiles.len());
    for tile in tiles {
        tile.anchor.validate_portable(limits)?;
        w_l0_layouts.push(tile.anchor.validate_portable_compact(&nested)?);
        if tile.activations.len() != positions
            || tile.served_outputs.len() != positions
            || tile.diagonals_per_position.len() != positions
        {
            return Err(invalid(
                "Stage B v3 chunk tile activation/output/diagonal position count mismatch",
            ));
        }
    }
    stage_b_chunk_v3_interactive_error(&anchors, positions, wit_levels)?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

    let mut tile_row_bits = Vec::with_capacity(tiles.len());
    let mut max_row_bits = 0u32;
    let mut chunk_k = 0usize;
    let mut tile_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(tiles.len());
    let mut hcs: Vec<[u8; 64]> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let rb = tile.anchor.row_bits()?;
        tile_row_bits.push(rb as usize);
        max_row_bits = max_row_bits.max(rb);
        chunk_k = chunk_k.max(tile.anchor.k);
        let mut grids = Vec::with_capacity(positions);
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid(
                    "Stage B v3 chunk activation width differs from tile",
                ));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        hcs.push(joint_context_digest(
            tile.anchor,
            &tile.context,
            tile.activations,
            &grids,
        ));
        tile_grids.push(grids);
    }

    let r_tile = 1usize << max_row_bits;
    let t_pow2 = tiles.len().next_power_of_two();
    let tile_bits = t_pow2.ilog2() as usize;
    let live_rows = positions * t_pow2 * r_tile;

    let mut pos_tile_grids: Vec<(i32, usize)> = Vec::with_capacity(positions * t_pow2);
    let mut flat_words = Vec::with_capacity(live_rows);
    let mut e0s = Vec::with_capacity(live_rows);
    let mut flat_diags = Vec::with_capacity(live_rows);

    for p in 0..positions {
        let g0 = tile_grids[0][p];
        let pad_grid = (
            tiles[0].anchor.weight_grid.exponent() + g0.exponent(),
            tiles[0].anchor.weight_grid.len() + g0.len() - 1,
        );
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = tile_grids[t][p];
                let width = tile.anchor.weight_grid.len() + g.len() - 1;
                let e0 = tile.anchor.weight_grid.exponent() + g.exponent();
                pos_tile_grids.push((e0, width));
                let row_y = &tile.served_outputs[p];
                let pos_d = &tile.diagonals_per_position[p];
                if row_y.len() != tile.anchor.rows || pos_d.len() != tile.anchor.rows * width {
                    return Err(invalid(
                        "Stage B v3 chunk output or diagonal row width mismatch",
                    ));
                }
                flat_words.extend_from_slice(row_y);
                flat_words.resize(flat_words.len() + (r_tile - tile.anchor.rows), 0x0000);
                e0s.resize(e0s.len() + r_tile, e0);
                for d_row in pos_d.chunks_exact(width) {
                    flat_diags.push(d_row.to_vec());
                }
                for _ in tile.anchor.rows..r_tile {
                    flat_diags.push(vec![0i32; width]);
                }
            } else {
                pos_tile_grids.push(pad_grid);
                flat_words.resize(flat_words.len() + r_tile, 0x0000);
                e0s.resize(e0s.len() + r_tile, pad_grid.0);
                for _ in 0..r_tile {
                    flat_diags.push(vec![0i32; pad_grid.1]);
                }
            }
        }
    }

    let schedule = StageBGridSchedule::from_position_grids(&pos_tile_grids, max_row_bits)?;
    let inner =
        build_carry_collapse_witness(&flat_diags, &e0s, chunk_k, &flat_words, force_wide23)?;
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

    let flags = RegimeFlags::from_bits_checked(0).expect("Stage B v3 batch public flags");
    let mut tr = init_stage_b_batch_transcript(&anchors, &hcs, positions, max_row_bits, flags)?;

    struct TileOpening {
        w_rows: Vec<F>,
        w_cols: Vec<F>,
        folded: Vec<F>,
        v_w: F,
    }

    let mut tile_openings: Vec<TileOpening> = Vec::new();
    let (v_w_chunk, sb_proof, open_claim) =
        prove_stage_b_compact_rounding(&mut tr, &sb_witness, &schedule, wit_root, |r_idx, z| {
            let eq_tile = build_eq_table_lsb(
                &r_idx[max_row_bits as usize..max_row_bits as usize + tile_bits],
            );
            let mut sum = F::ZERO;
            let mut per_tile = Vec::with_capacity(tiles.len());
            for (t, tile) in tiles.iter().enumerate() {
                let (r_idx_t, pad_scale) = compute_tile_r_and_scale(
                    r_idx,
                    max_row_bits as usize,
                    tile_bits,
                    tile_row_bits[t],
                );
                let (w_rows, w_cols) = build_weight_opening_vectors(
                    tile.anchor,
                    tile.activations,
                    &tile_grids[t],
                    &r_idx_t,
                    z,
                )
                .map_err(|_| oboro_ir::IrError::InvalidCqis {
                    reason: "failed to construct Stage B v3 batch weight opening vectors",
                })?;
                let folded = backend
                    .tensor_core_split_gemv_ext16(&w_rows, tile.packed_weights, w_cols.len())
                    .map_err(|_| oboro_ir::IrError::InvalidCqis {
                        reason: "Stage B v3 batch weight split GEMV failed",
                    })?;
                let v_w_t = F::dot(&folded, &w_cols);
                sum += eq_tile[t] * pad_scale * v_w_t;
                per_tile.push(TileOpening {
                    w_rows,
                    w_cols,
                    folded,
                    v_w: v_w_t,
                });
            }
            tile_openings = per_tile;
            Ok(sum)
        })?;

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
    let wit_folded = fold_witness_coeff_rows(&wit_commit.coeff_rows, &wit_row_weights, phys_cols);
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
        v_w_chunk,
        flags,
        wit_levels,
        wit_source_ids,
        wit_l0_layout,
        &wit_pcs_proof,
        limits,
    )?;
    let v_w_tiles: Vec<F> = tile_openings.iter().map(|o| o.v_w).collect();
    let obrc = encode_obrc_v3(&v_w_tiles, &obrb, limits)?;

    let batch_digest = batch_tiles_digest(&anchors, &hcs, positions, max_row_bits);
    let mut obpo_per_tile = Vec::with_capacity(tiles.len());
    for (t, (tile, opening)) in tiles.iter().zip(tile_openings).enumerate() {
        let mut obpo_tr = init_stage_b_batch_obpo3_transcript(
            tile.anchor,
            &batch_digest,
            t,
            &hcs[t],
            &wit_root,
            &sb_proof.mu_stack_root,
            &open_claim.pushforward_root,
            &open_claim.r_idx,
            open_claim.z,
            v_w_chunk,
            opening.v_w,
            flags,
        )?;
        let w_pcs_proof = tile
            .anchor
            .claim(&opening.w_rows, &opening.w_cols, opening.v_w)
            .open_selected_with_encoder(
                &mut obpo_tr,
                &opening.folded,
                tile.weight_tree,
                |indices| tile.weight_source.select(indices),
                tile.weight_successor_salts.clone(),
                |log, width, row| Ok(encode_circle_extension_rows(backend, log, width, row)?),
            )?;
        let mut obpo = begin_frame(OBPO_MAGIC, 3, 0, cap)?;
        w_pcs_proof.encode_compact_into(
            &tile.anchor.levels,
            &tile.anchor.source_ids,
            SourceKind::M31,
            Some(w_l0_layouts[t]),
            &nested,
            &mut obpo,
        )?;
        let obpo_payload = (obpo.len() - HEADER_BYTES) as u64;
        obpo[8..16].copy_from_slice(&obpo_payload.to_le_bytes());
        obpo_per_tile.push(obpo);
    }

    Ok(StageBChunkReceipt {
        obrc,
        obpo_per_tile,
    })
}

/// Verifies a multi-tile Stage B v3 committed-output chunk (`OBRC` v3 + `T` compact `OBPO` v3)
/// WITHOUT reading weights, diagonals, or served `OBRY` outputs.
pub fn verify_stage_b_chunk_v3(
    tiles: &[StageBChunkTileVerifier<'_>],
    receipt: &StageBChunkReceipt,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    limits: &WireLimits,
) -> Result<StageBChunkVerifiedCommitment, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tiles.len()) {
        return Err(invalid("Stage B v3 chunk tile count outside 1..=32"));
    }
    if receipt.obpo_per_tile.len() != tiles.len() {
        return Err(invalid(
            "Stage B v3 chunk OBPO count disagrees with tile count",
        ));
    }
    let positions = tiles[0].activations.len();
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("Stage B v3 chunk position count out of range"));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    let mut w_l0_layouts = Vec::with_capacity(tiles.len());
    for tile in tiles {
        tile.anchor.validate_portable(limits)?;
        w_l0_layouts.push(tile.anchor.validate_portable_compact(&nested)?);
        if tile.activations.len() != positions {
            return Err(invalid("Stage B v3 chunk tile position count mismatch"));
        }
    }
    stage_b_chunk_v3_interactive_error(&anchors, positions, wit_levels)?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

    let mut tile_row_bits = Vec::with_capacity(tiles.len());
    let mut max_row_bits = 0u32;
    let mut chunk_k = 0usize;
    let mut tile_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(tiles.len());
    let mut hcs: Vec<[u8; 64]> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let rb = tile.anchor.row_bits()?;
        tile_row_bits.push(rb as usize);
        max_row_bits = max_row_bits.max(rb);
        chunk_k = chunk_k.max(tile.anchor.k);
        let mut grids = Vec::with_capacity(positions);
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid(
                    "Stage B v3 chunk activation width differs from tile",
                ));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        hcs.push(joint_context_digest(
            tile.anchor,
            &tile.context,
            tile.activations,
            &grids,
        ));
        tile_grids.push(grids);
    }

    let t_pow2 = tiles.len().next_power_of_two();
    let tile_bits = t_pow2.ilog2() as usize;
    let mut pos_tile_grids: Vec<(i32, usize)> = Vec::with_capacity(positions * t_pow2);
    for p in 0..positions {
        let g0 = tile_grids[0][p];
        let pad_grid = (
            tiles[0].anchor.weight_grid.exponent() + g0.exponent(),
            tiles[0].anchor.weight_grid.len() + g0.len() - 1,
        );
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = tile_grids[t][p];
                pos_tile_grids.push((
                    tile.anchor.weight_grid.exponent() + g.exponent(),
                    tile.anchor.weight_grid.len() + g.len() - 1,
                ));
            } else {
                pos_tile_grids.push(pad_grid);
            }
        }
    }
    let schedule = StageBGridSchedule::from_position_grids(&pos_tile_grids, max_row_bits)?;

    let (v_w_tiles, obrb_bytes) = decode_obrc_v3(&receipt.obrc, limits)?;
    if v_w_tiles.len() != tiles.len() {
        return Err(invalid(
            "OBRC v3 v_w_tiles length disagrees with tile count",
        ));
    }
    let (flags, v_w_chunk, sb_proof, wit_pcs_body) = decode_obrb_v3(obrb_bytes, limits)?;
    let expected_live = schedule.live_rows()?;
    if sb_proof.live_rows != expected_live || sb_proof.k_width != chunk_k {
        return Err(invalid(
            "OBRC v3 embedded OBRB v3 live_rows or k_width disagrees with chunk statement",
        ));
    }

    let mut tr = init_stage_b_batch_transcript(&anchors, &hcs, positions, max_row_bits, flags)?;
    let open_claim = verify_stage_b_compact_rounding(&mut tr, &sb_proof, &schedule, v_w_chunk)?;

    let eq_tile = build_eq_table_lsb(
        &open_claim.r_idx[max_row_bits as usize..max_row_bits as usize + tile_bits],
    );
    let mut expected_chunk_vw = F::ZERO;
    let mut tile_r_indices = Vec::with_capacity(tiles.len());
    for (t, &v_w_t) in v_w_tiles.iter().enumerate() {
        let (r_idx_t, pad_scale) = compute_tile_r_and_scale(
            &open_claim.r_idx,
            max_row_bits as usize,
            tile_bits,
            tile_row_bits[t],
        );
        expected_chunk_vw += eq_tile[t] * pad_scale * v_w_t;
        tile_r_indices.push(r_idx_t);
    }
    if expected_chunk_vw != v_w_chunk {
        return Err(invalid(
            "Stage B v3 chunk V_W disagrees with r_tile linear combination of tile V_W claims",
        ));
    }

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

    let batch_digest = batch_tiles_digest(&anchors, &hcs, positions, max_row_bits);
    let verify_tile_obpo = |t: usize| -> Result<(), OboroError> {
        let mut obpo_cur = open_frame(&receipt.obpo_per_tile[t], OBPO_MAGIC, 3, cap)?;
        let obpo_body = obpo_cur.read_exact(obpo_cur.remaining())?;
        if obpo_body.is_empty() {
            return Err(invalid("empty Stage B v3 chunk OBPO v3 weight body"));
        }
        let tile = &tiles[t];
        let (w_rows, w_cols) = build_weight_opening_vectors(
            tile.anchor,
            tile.activations,
            &tile_grids[t],
            &tile_r_indices[t],
            open_claim.z,
        )?;
        let mut obpo_tr = init_stage_b_batch_obpo3_transcript(
            tile.anchor,
            &batch_digest,
            t,
            &hcs[t],
            &sb_proof.wit_root,
            &sb_proof.mu_stack_root,
            &open_claim.pushforward_root,
            &open_claim.r_idx,
            open_claim.z,
            v_w_chunk,
            v_w_tiles[t],
            flags,
        )?;
        tile.anchor
            .claim(&w_rows, &w_cols, v_w_tiles[t])
            .verify_encoded_compact(&mut obpo_tr, obpo_body, Some(w_l0_layouts[t]), &nested)?;
        Ok(())
    };

    if cfg!(miri) {
        wit_claim.verify_encoded_compact(&mut tr, wit_pcs_body, Some(wit_l0_layout), &nested)?;
        for t in 0..tiles.len() {
            verify_tile_obpo(t)?;
        }
    } else {
        let (wit_res, obpo_res) = std::thread::scope(|scope| {
            let wit_handle = scope.spawn(move || {
                wit_claim.verify_encoded_compact(
                    &mut tr,
                    wit_pcs_body,
                    Some(wit_l0_layout),
                    &nested,
                )
            });
            let obpo_handles: Vec<_> = (0..tiles.len())
                .map(|t| {
                    let f = &verify_tile_obpo;
                    scope.spawn(move || f(t))
                })
                .collect();
            let wit_r = wit_handle
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e));
            let mut obpo_r = Ok(());
            for h in obpo_handles {
                let r = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                if obpo_r.is_ok() {
                    obpo_r = r;
                }
            }
            (wit_r, obpo_r)
        });
        wit_res?;
        obpo_res?;
    }

    Ok(StageBChunkVerifiedCommitment {
        wit_root: open_claim.wit_root,
        pushforward_root: open_claim.pushforward_root,
        y_col_index: open_claim.y_col_index,
        tile_count: tiles.len(),
        tile_bits: tile_bits as u32,
        row_bits: max_row_bits,
        positions,
        live_rows: sb_proof.live_rows,
        padded_rows,
        v_w_chunk,
        v_w_tiles,
        r_idx: open_claim.r_idx,
    })
}

/// Proves a multi-tile Stage B v3 committed-output chunk backed by **ONE** cross-tile batched
/// `OBPB` v1 weight opening (`OBRC` v3 + `OBPB` v1) — combining `4x` smaller pushforwards with
/// `~8x–11.4x` smaller cross-tile weight openings!
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_chunk_v3_batched<B: GpuKernelBackend>(
    tiles: &[StageBChunkTileProver<'_>],
    backend: &B,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_base_salts: Vec<[u8; 64]>,
    wit_successor_salts: Vec<Vec<[u8; 64]>>,
    weight_l0_mode: L0CodewordMode,
    weight_tail_levels: &[LigeritoLevelSpec],
    weight_tail_source_ids: &[u32],
    weight_tail_salts: Vec<Vec<[u8; 64]>>,
    force_wide23: bool,
    limits: &WireLimits,
) -> Result<StageBChunkBatchedReceipt, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tiles.len()) {
        return Err(invalid(
            "Stage B v3 batched chunk tile count outside 1..=32",
        ));
    }
    let positions = tiles[0].activations.len();
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid(
            "Stage B v3 batched chunk position count out of range",
        ));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    for tile in tiles {
        tile.anchor.compact_l0_layout()?;
        if tile.activations.len() != positions
            || tile.served_outputs.len() != positions
            || tile.diagonals_per_position.len() != positions
        {
            return Err(invalid(
                "Stage B v3 batched chunk tile activation/output/diagonal position count mismatch",
            ));
        }
    }
    stage_b_chunk_v3_batched_interactive_error(
        &anchors,
        positions,
        wit_levels,
        weight_tail_levels,
        weight_l0_mode,
    )?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

    let mut tile_row_bits = Vec::with_capacity(tiles.len());
    let mut max_row_bits = 0u32;
    let mut chunk_k = 0usize;
    let mut tile_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(tiles.len());
    let mut hcs: Vec<[u8; 64]> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let rb = tile.anchor.row_bits()?;
        tile_row_bits.push(rb as usize);
        max_row_bits = max_row_bits.max(rb);
        chunk_k = chunk_k.max(tile.anchor.k);
        let mut grids = Vec::with_capacity(positions);
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid(
                    "Stage B v3 batched chunk activation width differs from tile",
                ));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        hcs.push(joint_context_digest(
            tile.anchor,
            &tile.context,
            tile.activations,
            &grids,
        ));
        tile_grids.push(grids);
    }

    let r_tile = 1usize << max_row_bits;
    let t_pow2 = tiles.len().next_power_of_two();
    let tile_bits = t_pow2.ilog2() as usize;
    let live_rows = positions * t_pow2 * r_tile;

    let mut pos_tile_grids: Vec<(i32, usize)> = Vec::with_capacity(positions * t_pow2);
    let mut flat_words = Vec::with_capacity(live_rows);
    let mut e0s = Vec::with_capacity(live_rows);
    let mut flat_diags = Vec::with_capacity(live_rows);

    for p in 0..positions {
        let g0 = tile_grids[0][p];
        let pad_grid = (
            tiles[0].anchor.weight_grid.exponent() + g0.exponent(),
            tiles[0].anchor.weight_grid.len() + g0.len() - 1,
        );
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = tile_grids[t][p];
                let width = tile.anchor.weight_grid.len() + g.len() - 1;
                let e0 = tile.anchor.weight_grid.exponent() + g.exponent();
                pos_tile_grids.push((e0, width));
                let row_y = &tile.served_outputs[p];
                let pos_d = &tile.diagonals_per_position[p];
                if row_y.len() != tile.anchor.rows || pos_d.len() != tile.anchor.rows * width {
                    return Err(invalid(
                        "Stage B v3 batched chunk output or diagonal row width mismatch",
                    ));
                }
                flat_words.extend_from_slice(row_y);
                flat_words.resize(flat_words.len() + (r_tile - tile.anchor.rows), 0x0000);
                e0s.resize(e0s.len() + r_tile, e0);
                for d_row in pos_d.chunks_exact(width) {
                    flat_diags.push(d_row.to_vec());
                }
                for _ in tile.anchor.rows..r_tile {
                    flat_diags.push(vec![0i32; width]);
                }
            } else {
                pos_tile_grids.push(pad_grid);
                flat_words.resize(flat_words.len() + r_tile, 0x0000);
                e0s.resize(e0s.len() + r_tile, pad_grid.0);
                for _ in 0..r_tile {
                    flat_diags.push(vec![0i32; pad_grid.1]);
                }
            }
        }
    }

    let schedule = StageBGridSchedule::from_position_grids(&pos_tile_grids, max_row_bits)?;
    let inner =
        build_carry_collapse_witness(&flat_diags, &e0s, chunk_k, &flat_words, force_wide23)?;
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

    let flags = RegimeFlags::from_bits_checked(0).expect("Stage B v3 batched public flags");
    let mut tr = init_stage_b_batch_transcript(&anchors, &hcs, positions, max_row_bits, flags)?;

    struct BatchedTileEval {
        r_idx_t: Vec<F>,
        folded: Vec<F>,
        v_w: F,
    }
    let mut tile_evals: Vec<BatchedTileEval> = Vec::new();
    let (v_w_chunk, sb_proof, open_claim) =
        prove_stage_b_compact_rounding(&mut tr, &sb_witness, &schedule, wit_root, |r_idx, z| {
            let eq_tile = build_eq_table_lsb(
                &r_idx[max_row_bits as usize..max_row_bits as usize + tile_bits],
            );
            let mut sum = F::ZERO;
            let mut per_tile = Vec::with_capacity(tiles.len());
            for (t, tile) in tiles.iter().enumerate() {
                let (r_idx_t, pad_scale) = compute_tile_r_and_scale(
                    r_idx,
                    max_row_bits as usize,
                    tile_bits,
                    tile_row_bits[t],
                );
                let WeightOpeningFactors {
                    rows: w_rows,
                    outer: lo,
                    inner: input,
                } = build_weight_opening_factors(
                    tile.anchor,
                    tile.activations,
                    &tile_grids[t],
                    &r_idx_t,
                    z,
                )
                .map_err(|_| oboro_ir::IrError::InvalidCqis {
                    reason: "failed to construct Stage B v3 batched weight opening factors",
                })?;
                let col_len = 1usize << tile.anchor.levels[0].log_cols;
                let folded = backend
                    .tensor_core_split_gemv_ext16(&w_rows, tile.packed_weights, col_len)
                    .map_err(|_| oboro_ir::IrError::InvalidCqis {
                        reason: "Stage B v3 batched weight split GEMV failed",
                    })?;
                let v_w_t = dot_folded_rank1(&folded, &lo, &input);
                sum += eq_tile[t] * pad_scale * v_w_t;
                per_tile.push(BatchedTileEval {
                    r_idx_t,
                    folded,
                    v_w: v_w_t,
                });
            }
            tile_evals = per_tile;
            Ok(sum)
        })?;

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
    let wit_folded = fold_witness_coeff_rows(&wit_commit.coeff_rows, &wit_row_weights, phys_cols);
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
        v_w_chunk,
        flags,
        wit_levels,
        wit_source_ids,
        wit_l0_layout,
        &wit_pcs_proof,
        limits,
    )?;
    let v_w_tiles: Vec<F> = tile_evals.iter().map(|o| o.v_w).collect();
    let obrc = encode_obrc_v3(&v_w_tiles, &obrb, limits)?;

    let batch_digest = batch_tiles_digest(&anchors, &hcs, positions, max_row_bits);
    let batched_provers: Vec<BatchedObpoTileProver<'_>> = tiles
        .iter()
        .zip(&tile_evals)
        .enumerate()
        .map(|(t, (tile, eval))| BatchedObpoTileProver {
            anchor: tile.anchor,
            context: tile.context,
            activations: tile.activations,
            r_idx: &eval.r_idx_t,
            z: open_claim.z,
            binding_digest: stage_b_batch_binding_digest(
                &batch_digest,
                t,
                &wit_root,
                &sb_proof.mu_stack_root,
                &open_claim.pushforward_root,
                &open_claim.r_idx,
                open_claim.z,
                v_w_chunk,
            ),
            packed_weights: tile.packed_weights,
            weight_tree: tile.weight_tree,
            weight_source: tile.weight_source,
            precomputed_folded: Some(&eval.folded),
            claimed_v_w: Some(eval.v_w),
        })
        .collect();
    let (obpb, _) = prove_batched_obpo(
        &batched_provers,
        weight_l0_mode,
        weight_tail_levels,
        weight_tail_source_ids,
        weight_tail_salts,
        backend,
        limits,
    )?;

    Ok(StageBChunkBatchedReceipt { obrc, obpb })
}

/// Verifies a multi-tile Stage B v3 committed-output chunk backed by **ONE** cross-tile batched
/// `OBPB` v1 weight opening (`OBRC` v3 + `OBPB` v1).
pub fn verify_stage_b_chunk_v3_batched(
    tiles: &[StageBChunkTileVerifier<'_>],
    receipt: &StageBChunkBatchedReceipt,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    expected_weight_l0_mode: L0CodewordMode,
    limits: &WireLimits,
) -> Result<StageBChunkVerifiedCommitment, OboroError> {
    if !(1..=MAX_STAGE_B_BATCH_TILES).contains(&tiles.len()) {
        return Err(invalid(
            "Stage B v3 batched chunk tile count outside 1..=32",
        ));
    }
    let positions = tiles[0].activations.len();
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid(
            "Stage B v3 batched chunk position count out of range",
        ));
    }
    let (wire_mode, _, obpb_tiles, weight_tail_levels, _, _) =
        decode_obpb_v1(&receipt.obpb, limits)?;
    if wire_mode != expected_weight_l0_mode || obpb_tiles != tiles.len() {
        return Err(invalid(
            "Stage B v3 batched chunk OBPB l0_mode or tile count disagrees with statement",
        ));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    for tile in tiles {
        tile.anchor.compact_l0_layout()?;
        if tile.activations.len() != positions {
            return Err(invalid(
                "Stage B v3 batched chunk tile position count mismatch",
            ));
        }
    }
    stage_b_chunk_v3_batched_interactive_error(
        &anchors,
        positions,
        wit_levels,
        &weight_tail_levels,
        expected_weight_l0_mode,
    )?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    let mut tile_row_bits = Vec::with_capacity(tiles.len());
    let mut max_row_bits = 0u32;
    let mut chunk_k = 0usize;
    let mut tile_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(tiles.len());
    let mut hcs: Vec<[u8; 64]> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let rb = tile.anchor.row_bits()?;
        tile_row_bits.push(rb as usize);
        max_row_bits = max_row_bits.max(rb);
        chunk_k = chunk_k.max(tile.anchor.k);
        let mut grids = Vec::with_capacity(positions);
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid(
                    "Stage B v3 batched chunk activation width differs from tile",
                ));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        hcs.push(joint_context_digest(
            tile.anchor,
            &tile.context,
            tile.activations,
            &grids,
        ));
        tile_grids.push(grids);
    }

    let t_pow2 = tiles.len().next_power_of_two();
    let tile_bits = t_pow2.ilog2() as usize;
    let mut pos_tile_grids: Vec<(i32, usize)> = Vec::with_capacity(positions * t_pow2);
    for p in 0..positions {
        let g0 = tile_grids[0][p];
        let pad_grid = (
            tiles[0].anchor.weight_grid.exponent() + g0.exponent(),
            tiles[0].anchor.weight_grid.len() + g0.len() - 1,
        );
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = tile_grids[t][p];
                pos_tile_grids.push((
                    tile.anchor.weight_grid.exponent() + g.exponent(),
                    tile.anchor.weight_grid.len() + g.len() - 1,
                ));
            } else {
                pos_tile_grids.push(pad_grid);
            }
        }
    }
    let schedule = StageBGridSchedule::from_position_grids(&pos_tile_grids, max_row_bits)?;

    let (v_w_tiles, obrb_bytes) = decode_obrc_v3(&receipt.obrc, limits)?;
    if v_w_tiles.len() != tiles.len() {
        return Err(invalid(
            "OBRC v3 v_w_tiles length disagrees with tile count",
        ));
    }
    let (flags, v_w_chunk, sb_proof, wit_pcs_body) = decode_obrb_v3(obrb_bytes, limits)?;
    let expected_live = schedule.live_rows()?;
    if sb_proof.live_rows != expected_live || sb_proof.k_width != chunk_k {
        return Err(invalid(
            "OBRC v3 embedded OBRB v3 live_rows or k_width disagrees with chunk statement",
        ));
    }

    let mut tr = init_stage_b_batch_transcript(&anchors, &hcs, positions, max_row_bits, flags)?;
    let open_claim = verify_stage_b_compact_rounding(&mut tr, &sb_proof, &schedule, v_w_chunk)?;

    let eq_tile = build_eq_table_lsb(
        &open_claim.r_idx[max_row_bits as usize..max_row_bits as usize + tile_bits],
    );
    let mut expected_chunk_vw = F::ZERO;
    let mut tile_r_indices = Vec::with_capacity(tiles.len());
    for (t, &v_w_t) in v_w_tiles.iter().enumerate() {
        let (r_idx_t, pad_scale) = compute_tile_r_and_scale(
            &open_claim.r_idx,
            max_row_bits as usize,
            tile_bits,
            tile_row_bits[t],
        );
        expected_chunk_vw += eq_tile[t] * pad_scale * v_w_t;
        tile_r_indices.push(r_idx_t);
    }
    if expected_chunk_vw != v_w_chunk {
        return Err(invalid(
            "Stage B v3 batched chunk V_W disagrees with r_tile linear combination of tile V_W claims",
        ));
    }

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

    let batch_digest = batch_tiles_digest(&anchors, &hcs, positions, max_row_bits);
    let batched_verifiers: Vec<BatchedObpoTileVerifier<'_>> = tiles
        .iter()
        .enumerate()
        .map(|(t, tile)| BatchedObpoTileVerifier {
            anchor: tile.anchor,
            context: tile.context,
            activations: tile.activations,
            r_idx: &tile_r_indices[t],
            z: open_claim.z,
            binding_digest: stage_b_batch_binding_digest(
                &batch_digest,
                t,
                &sb_proof.wit_root,
                &sb_proof.mu_stack_root,
                &open_claim.pushforward_root,
                &open_claim.r_idx,
                open_claim.z,
                v_w_chunk,
            ),
            claimed_v_w: v_w_tiles[t],
        })
        .collect();

    if cfg!(miri) {
        wit_claim.verify_encoded_compact(&mut tr, wit_pcs_body, Some(wit_l0_layout), &nested)?;
        verify_batched_obpo(
            &batched_verifiers,
            expected_weight_l0_mode,
            &receipt.obpb,
            limits,
        )?;
    } else {
        let (wit_res, obpb_res) = std::thread::scope(|scope| {
            let wit_handle = scope.spawn(move || {
                wit_claim.verify_encoded_compact(
                    &mut tr,
                    wit_pcs_body,
                    Some(wit_l0_layout),
                    &nested,
                )
            });
            let obpb_r = verify_batched_obpo(
                &batched_verifiers,
                expected_weight_l0_mode,
                &receipt.obpb,
                limits,
            );
            let wit_r = wit_handle
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e));
            (wit_r, obpb_r)
        });
        wit_res?;
        obpb_res?;
    }

    Ok(StageBChunkVerifiedCommitment {
        wit_root: open_claim.wit_root,
        pushforward_root: open_claim.pushforward_root,
        y_col_index: open_claim.y_col_index,
        tile_count: tiles.len(),
        tile_bits: tile_bits as u32,
        row_bits: max_row_bits,
        positions,
        live_rows: sb_proof.live_rows,
        padded_rows,
        v_w_chunk,
        v_w_tiles,
        r_idx: open_claim.r_idx,
    })
}
