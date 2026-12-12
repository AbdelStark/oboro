//! Cross-tile batched recursive BF16 weight opening (`OBPB` v1).
//!
//! Batches `T` registered weight tiles (`1 <= T <= 512`, e.g. `T = 4` Stage B chunk, `T = 10`
//! Llama 3.1 8B layer, `T = 32` chunk, or all `T = 336` Llama 3.1 8B tiles) sharing Level-0
//! systematic column width `2^{m_0}` and `(blowup_bits, q_queries)` into **ONE** shared
//! uncertified `L1 -> ... -> L_k` recursive Circle-Ligerito proof.
//!
//! ## Security invariants
//! - Strictly unconditional Policy 3 (`e = floor((D - 1) / 3) < D / 3`, aggregate `eps_PCS <= 2^-360`):
//!   ZERO Johnson MCA, ZERO capacity MCA, ZERO `e = 0` skip.
//! - Explicit [`L0CodewordMode`] bound both on wire (`OBPB` v1 byte 0) and inside linear
//!   `Transcript512`:
//!   - [`L0CodewordMode::Uncertified`] (default) uses `far_ratio` + proximity everywhere.
//!   - [`L0CodewordMode::RegisteredExactCodeword`] is strictly opt-in for verifier-pinned,
//!     registrar-authenticated `Bf16ProjectionAnchor` weight bases (`M_0^{reg}`, RFC-0009 §1/§3),
//!     charging Policy 3 UDR `near_ratio = (C_0 + e_0) / N_0` at Level 0 ONLY (`b=1: q=616/636`,
//!     `b=2: q=360/372`, `b=3: q=286/295`), while ALL shared tail levels `L1..L_k` remain
//!     unconditionally `Uncertified` (`far_ratio` + proximity).
//! - Strict causal pre-absorption (`R2` / `MF-3` / `NC-0630`): ALL `T` tile roots, anchors,
//!   contexts, `(r_idx, z)`, row/column weights, and claimed `v_w` are absorbed via
//!   `Transcript512` (including `begin_typed_claim_batch` / `absorb_virtual_claim`) strictly
//!   BEFORE squeezing independent `alpha_t`; ALL `e_t = <u_t, eq(r_col)>` are absorbed strictly
//!   BEFORE squeezing `r_tile`; and `l0_successor_root` is absorbed strictly BEFORE squeezing `Q_0`.

use super::succinct::joint_context_digest;
#[cfg(feature = "proving")]
use super::wire::{begin_frame, check_size, HEADER_BYTES};
use super::wire::{invalid, open_frame};
use super::*;
use oboro_core::{ExtensionField, Sha512, WireLimits};
use oboro_ir::native_fp::carry_collapse::{build_eq_table_lsb, powers, MAX_CARRY_DEPTH};
use oboro_pcs::interlevel::{
    batched_recursive_error, validate_batched_recursive_geometry_compact, BatchedL0RecursiveClaim,
    BatchedL0TileClaim, RunningWeights, MAX_BATCHED_L0_TILES,
};
use oboro_pcs::udr::{
    optimal_q44_cap_depth, optimal_recursive_tail_schedule, require_policy3_security,
    L0CodewordMode, PcsQuerySchedule, PcsSoundnessRegime, RecursivePcsSchedule,
};
use oboro_pcs::wire::MAX_U1_LOG_COLS;

/// Canonical 4-byte wire magic for cross-tile batched weight openings (`OBPB` v1).
pub const OBPB_MAGIC: [u8; 4] = *b"OBPB";
/// Canonical wire version for `OBPB` v1.
pub const OBPB_VERSION: u8 = 1;

const LEVEL_ENTRY_BYTES: usize = 4 + 5 + 2; // source_id(u32) + 5*u8 + q_queries(u16)

/// Constructs a Policy-3-exact Level-0 weight spec (`e < D/3`, `target_bits >= 360`) for
/// `log_cols` (e.g. `18`) and `blowup_bits` (`1, 2, 3, 4`) under explicit `l0_mode`.
///
/// Exact query counts at `log_cols = 18`:
/// - `RegisteredExactCodeword` (`near_ratio = (C_0 + e_0) / N_0`):
///   `b = 1 -> 616 (360b) / 636 (372b)`, `b = 2 -> 360 (360b) / 372 (372b)`,
///   `b = 3 -> 286 (360b) / 295 (372b)`.
/// - `Uncertified` (`far_ratio = (N_0 - e_0 - 1) / N_0`):
///   `b = 1 -> 1,369 (360b) / 1,415 (372b)`, `b = 2 -> 868 (360b) / 897 (372b)`,
///   `b = 3 -> 724 (360b) / 748 (372b)`.
pub fn policy3_weight_l0_level(
    log_rows: u32,
    log_cols: u32,
    blowup_bits: u32,
    target_bits: u32,
    l0_mode: L0CodewordMode,
) -> Result<LigeritoLevelSpec, OboroError> {
    if !(2..=u32::from(MAX_U1_LOG_COLS)).contains(&log_cols) || !(1..=4).contains(&blowup_bits) {
        return Err(invalid("weight L0 log_cols or blowup_bits out of bounds"));
    }
    let depth = log_cols
        .checked_add(blowup_bits)
        .filter(|&d| d <= 30)
        .ok_or_else(|| invalid("weight L0 Circle domain depth exceeds 30"))?;
    let q_queries = PcsQuerySchedule::policy3_queries_for_mode(
        1usize << log_cols,
        1usize << depth,
        target_bits,
        l0_mode,
    )
    .map_err(VerifyError::from)?;
    Ok(LigeritoLevelSpec {
        level: 0,
        log_rows,
        log_cols,
        blowup_bits,
        q_queries,
        cap_depth: optimal_q44_cap_depth(depth),
    })
}

/// Computes the DP-optimal **UNCERTIFIED** (`far_ratio` + proximity) shared recursive tail
/// `L1..L_k` and contiguous `tail_source_ids` starting from Level-0 width `2^{l0_log_cols}`.
pub fn optimal_batched_weight_tail(
    l0_log_cols: u32,
    base_tail_source_id: u32,
    max_blowup_bits: u32,
    target_bits: u32,
) -> Result<(Vec<LigeritoLevelSpec>, Vec<u32>), OboroError> {
    let tail = optimal_recursive_tail_schedule::<F>(l0_log_cols, max_blowup_bits, target_bits)
        .map_err(VerifyError::from)?;
    let ids = (0..tail.len())
        .map(|i| base_tail_source_id.wrapping_add(i as u32))
        .collect();
    Ok((tail, ids))
}

/// Builds a complete `[L0, L1, ..., L_k]` Policy-3-validated level schedule for a registered
/// BF16 weight tile (`Bf16ProjectionAnchor`), validated fail-closed via
/// `RecursivePcsSchedule::validate_with_l0_mode::<Ext16M31>(l0_mode)`.
pub fn policy3_weight_anchor_levels(
    log_rows: u32,
    log_cols: u32,
    l0_blowup_bits: u32,
    tail_max_blowup_bits: u32,
    l0_target_bits: u32,
    tail_target_bits: u32,
    l0_mode: L0CodewordMode,
) -> Result<Vec<LigeritoLevelSpec>, OboroError> {
    let l0 = policy3_weight_l0_level(log_rows, log_cols, l0_blowup_bits, l0_target_bits, l0_mode)?;
    let tail =
        optimal_recursive_tail_schedule::<F>(log_cols, tail_max_blowup_bits, tail_target_bits)
            .map_err(VerifyError::from)?;
    let mut levels = Vec::with_capacity(1 + tail.len());
    levels.push(l0);
    levels.extend(tail);
    let check = RecursivePcsSchedule {
        regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
        target_bits: 360,
        levels: levels.clone(),
    };
    check
        .validate_with_l0_mode::<F>(l0_mode)
        .map_err(VerifyError::from)?;
    Ok(levels)
}

/// Rank-1 weight opening factors `(rows, outer = eq_lo, inner = input_k)` without
/// materializing the dense `2^{log_cols}` (`16 MiB` at `m_0 = 18`) column weight vector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightOpeningFactors {
    pub rows: Vec<F>,
    pub outer: Vec<F>,
    pub inner: Vec<F>,
}

/// Builds the rank-1 weight opening factors `(rows, outer = eq_lo, inner = input_k)` without
/// materializing the dense `2^{log_cols}` (`16 MiB` at `m_0 = 18`) column weight vector.
///
/// The logical column weight vector is `RunningWeights::Rank1 { outer: &f.outer, inner: &f.inner }`,
/// matching `build_weight_opening_vectors` bit-for-bit.
pub fn build_weight_opening_factors(
    anchor: &Bf16ProjectionAnchor,
    activations: &[impl AsRef<[u16]>],
    grids: &[Bf16DigitGrid],
    r_idx: &[F],
    z: F,
) -> Result<WeightOpeningFactors, OboroError> {
    const MAX_I64_FOLD_POSITIONS: usize = 1_000_000;
    const _: () = assert!(
        MAX_I64_FOLD_POSITIONS as i128 * 2 * 127 * (oboro_core::M31_PRIME - 1) as i128
            <= i64::MAX as i128
    );
    if activations.is_empty() || grids.len() != activations.len() {
        return Err(invalid("activation dimensions disagree with weight tile"));
    }
    let row_bits = anchor.row_bits()? as usize;
    let lo_bits = anchor.low_output_bits as usize;
    let pos_bits = activations.len().next_power_of_two().ilog2() as usize;
    if r_idx.len() != row_bits + pos_bits {
        return Err(invalid(
            "r_idx length disagrees with tile row and position bits",
        ));
    }
    let lo = build_eq_table_lsb(&r_idx[..lo_bits]);
    let hi = build_eq_table_lsb(&r_idx[lo_bits..row_bits]);
    let pos_eq = build_eq_table_lsb(&r_idx[row_bits..]);

    let dw = anchor.weight_grid.len();
    let dx_max = grids.iter().map(|g| g.len()).max().unwrap_or(1);
    let z_pows = powers(z, dw + dx_max);
    let mut rows = vec![F::ZERO; dw.next_power_of_two() * hi.len()];
    F::outer_product_into(&z_pows[..dw], &hi, &mut rows[..dw * hi.len()]);

    let k = anchor.k;
    let k_pow2 = k.next_power_of_two();
    let mut input = vec![F::ZERO; k_pow2];
    let pos_items: Vec<(F, &[u16], Bf16DigitGrid)> = pos_eq
        .iter()
        .zip(activations)
        .zip(grids)
        .map(|((&peq, x), &grid)| (peq, x.as_ref(), grid))
        .collect();
    if pos_items.iter().any(|(_, x, _)| x.len() != k) {
        return Err(invalid("activation width disagrees with weight tile"));
    }
    if pos_items.len() <= MAX_I64_FOLD_POSITIONS {
        let workers = if cfg!(miri) || pos_items.len() < 16 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min(pos_items.len() / 8)
                .max(1)
        };
        let acc: Vec<[i64; 16]> = if workers <= 1 {
            let mut local = vec![[0i64; 16]; k];
            super::joint::fold_activations_tiled(&mut local, &pos_items, &z_pows)?;
            local
        } else {
            let chunk = pos_items.len().div_ceil(workers);
            let z_ref = &z_pows;
            let parts: Vec<Vec<[i64; 16]>> = std::thread::scope(|scope| {
                let handles: Vec<_> = pos_items
                    .chunks(chunk)
                    .map(|slice| {
                        scope.spawn(move || -> Result<Vec<[i64; 16]>, OboroError> {
                            let mut local = vec![[0i64; 16]; k];
                            super::joint::fold_activations_tiled(&mut local, slice, z_ref)?;
                            Ok(local)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect::<Result<Vec<_>, _>>()
            })?;
            let mut iter = parts.into_iter();
            let mut merged = iter.next().unwrap_or_else(|| vec![[0i64; 16]; k]);
            for part in iter {
                for (dst, src) in merged.iter_mut().zip(part) {
                    for j in 0..16 {
                        dst[j] += src[j];
                    }
                }
            }
            merged
        };
        for (dst, limbs) in input[..k].iter_mut().zip(acc) {
            *dst = F::from_m31_limbs(limbs.map(M31::from_i64));
        }
    } else {
        for chunk in pos_items.chunks(MAX_I64_FOLD_POSITIONS) {
            let mut local = vec![[0i64; 16]; k];
            super::joint::fold_activations_tiled(&mut local, chunk, &z_pows)?;
            for (dst, limbs) in input[..k].iter_mut().zip(local) {
                *dst += F::from_m31_limbs(limbs.map(M31::from_i64));
            }
        }
    }

    Ok(WeightOpeningFactors {
        rows,
        outer: lo,
        inner: input,
    })
}

/// Evaluates the dot product `<folded, Rank1 { outer, inner }>` without materializing a dense
/// `outer.len() * inner.len()` vector.
#[cfg(feature = "proving")]
pub fn dot_folded_rank1(folded: &[F], outer: &[F], inner: &[F]) -> F {
    debug_assert_eq!(folded.len(), outer.len() * inner.len());
    let mut total = F::ZERO;
    for (block, &o) in folded.chunks_exact(inner.len()).zip(outer) {
        total += o * F::dot(block, inner);
    }
    total
}

/// One registered weight tile's prover inputs for cross-tile [`prove_batched_obpo`].
#[cfg(feature = "proving")]
pub struct BatchedObpoTileProver<'a> {
    pub anchor: &'a Bf16ProjectionAnchor,
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
    pub r_idx: &'a [F],
    pub z: F,
    /// Domain-specific binding digest pinning the enclosing Stage A/B statement
    /// (e.g. witness/mu/pushforward roots and `v_w_chunk`).
    pub binding_digest: [u8; 64],
    pub packed_weights: &'a [i8],
    pub weight_tree: &'a SaltedMerkleTree512,
    pub weight_source: &'a dyn SourceColumns,
    /// Optional precomputed Level-0 row fold `w_rows^T A_t` (saves repeating the split GEMV
    /// when Stage B already evaluated it).
    pub precomputed_folded: Option<&'a [F]>,
    /// Optional precomputed `v_w_t` checked against `<folded, w_cols>` fail-closed.
    pub claimed_v_w: Option<F>,
}

/// One registered weight tile's public verifier inputs for [`verify_batched_obpo`].
pub struct BatchedObpoTileVerifier<'a> {
    pub anchor: &'a Bf16ProjectionAnchor,
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
    pub r_idx: &'a [F],
    pub z: F,
    pub binding_digest: [u8; 64],
    pub claimed_v_w: F,
}

/// Verified metadata returned by [`verify_batched_obpo`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchedObpoVerifiedSummary {
    pub l0_mode: L0CodewordMode,
    pub tile_count: usize,
    pub tail_levels: Vec<LigeritoLevelSpec>,
    pub tail_source_ids: Vec<u32>,
    pub frame_bytes: usize,
    pub body_bytes: usize,
}

/// Upward-rounded Policy 3 (`<= 2^{-360}`) interactive soundness error for a cross-tile
/// batched BF16 weight opening across `anchors`, charging all enclosing BF16 carry-collapse
/// polynomial degrees, column-reduction sumcheck, `r_tile` fold, L0 (under explicit `l0_mode`),
/// and ALL shared tail levels `L1..L_k` (unconditionally `Uncertified`).
pub fn batched_obpo_interactive_error(
    anchors: &[&Bf16ProjectionAnchor],
    positions_per_tile: &[usize],
    tail_levels: &[LigeritoLevelSpec],
    l0_mode: L0CodewordMode,
) -> Result<f64, OboroError> {
    if !(1..=MAX_BATCHED_L0_TILES).contains(&anchors.len())
        || anchors.len() != positions_per_tile.len()
    {
        return Err(invalid(
            "invalid batched OBPO tile or position slice length",
        ));
    }
    let mut tile_l0s = Vec::with_capacity(anchors.len());
    let mut weight_deg = 0u32;
    for (anchor, &positions) in anchors.iter().zip(positions_per_tile) {
        if positions == 0 {
            return Err(invalid("batched OBPO tile requires at least one position"));
        }
        let rb = anchor.row_bits()?;
        let pb = positions.next_power_of_two().ilog2();
        weight_deg = weight_deg.saturating_add(pb + rb + (MAX_CARRY_DEPTH as u32 - 1));
        tile_l0s.push(anchor.levels[0].clone());
    }
    let err = batched_recursive_error::<F>(l0_mode, &tile_l0s, tail_levels, weight_deg)?;
    require_policy3_security(err).map_err(VerifyError::from)?;
    Ok(err)
}

fn tile_context_digest(
    tile_index: usize,
    anchor: &Bf16ProjectionAnchor,
    hc: &[u8; 64],
    binding_digest: &[u8; 64],
    r_idx: &[F],
    z: F,
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-batched-obpo-tile-ctx-v1");
    h.update(&(tile_index as u32).to_le_bytes());
    h.update(&oboro_core::sha512(&anchor.canonical_payload()));
    h.update(hc);
    h.update(binding_digest);
    h.update(&(r_idx.len() as u32).to_le_bytes());
    let mut buf = Vec::with_capacity((r_idx.len() + 1) * F::WIRE_BYTES);
    for &c in r_idx {
        c.write_le_bytes(&mut buf);
    }
    z.write_le_bytes(&mut buf);
    h.update(&buf);
    h.finalize()
}

fn init_batched_obpo_transcript(
    anchors: &[&Bf16ProjectionAnchor],
    l0_mode: L0CodewordMode,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-batched-obpo-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    for anchor in anchors {
        tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
    }
    tr.absorb_bytes(b"batched-obpo-l0-mode", &[l0_mode as u8])?;
    tr.absorb_u64(b"batched-obpo-tile-count", anchors.len() as u64)?;
    Ok(tr)
}

/// Decodes an `OBPB` v1 frame envelope fail-closed into `(l0_mode, flags, tile_count, tail_levels, tail_source_ids, body)`.
#[allow(clippy::type_complexity)]
pub fn decode_obpb_v1<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<
    (
        L0CodewordMode,
        RegimeFlags,
        usize,
        Vec<LigeritoLevelSpec>,
        Vec<u32>,
        &'a [u8],
    ),
    OboroError,
> {
    let mut cur = open_frame(bytes, OBPB_MAGIC, OBPB_VERSION, limits.max_obp_bytes)?;
    let l0_mode = L0CodewordMode::from_u8(cur.read_u8()?)
        .ok_or_else(|| invalid("unknown OBPB v1 l0_mode byte"))?;
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let tile_count = usize::from(u16::from_le_bytes(
        cur.read_exact(2)?.try_into().expect("two bytes"),
    ));
    if !(1..=MAX_BATCHED_L0_TILES).contains(&tile_count) {
        return Err(invalid("OBPB v1 tile_count outside 1..=512"));
    }
    let tail_count = usize::from(cur.read_u8()?);
    if !(1..=8).contains(&tail_count) {
        return Err(invalid("OBPB v1 tail_level_count outside 1..=8"));
    }
    let tail_bytes = tail_count * LEVEL_ENTRY_BYTES;
    if cur.remaining() < tail_bytes + 4 {
        return Err(invalid("OBPB v1 truncated before tail levels or body_len"));
    }
    let mut tail_levels = Vec::with_capacity(tail_count);
    let mut tail_source_ids = Vec::with_capacity(tail_count);
    for _ in 0..tail_count {
        let source_id = cur.read_u32()?;
        let level = cur.read_u8()?;
        let log_rows = u32::from(cur.read_u8()?);
        let log_cols = u32::from(cur.read_u8()?);
        let blowup_bits = u32::from(cur.read_u8()?);
        let cap_depth = u32::from(cur.read_u8()?);
        let q_queries = usize::from(u16::from_le_bytes(
            cur.read_exact(2)?.try_into().expect("two bytes"),
        ));
        tail_source_ids.push(source_id);
        tail_levels.push(LigeritoLevelSpec {
            level,
            log_rows,
            log_cols,
            blowup_bits,
            q_queries,
            cap_depth,
        });
    }
    let body_len = cur.read_u32()? as usize;
    if body_len == 0 || body_len != cur.remaining() {
        return Err(invalid("OBPB v1 body length mismatch or trailing bytes"));
    }
    let body = cur.read_exact(body_len)?;
    cur.ensure_empty(None)?;
    Ok((
        l0_mode,
        flags,
        tile_count,
        tail_levels,
        tail_source_ids,
        body,
    ))
}

/// Proves `T` registered BF16 weight openings in **ONE** compact `OBPB` v1 frame sharing a
/// single uncertified `L1..L_k` recursive tail. Returns `(obpb_v1_bytes, v_w_per_tile)`.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_batched_obpo(
    tiles: &[BatchedObpoTileProver<'_>],
    l0_mode: L0CodewordMode,
    tail_levels: &[LigeritoLevelSpec],
    tail_source_ids: &[u32],
    tail_salts: Vec<Vec<[u8; 64]>>,
    backend: &dyn GpuKernelBackend,
    limits: &WireLimits,
) -> Result<(Vec<u8>, Vec<F>), OboroError> {
    if !(1..=MAX_BATCHED_L0_TILES).contains(&tiles.len())
        || !(1..=8).contains(&tail_levels.len())
        || tail_levels.len() != tail_source_ids.len()
    {
        return Err(invalid("invalid batched OBPO tile or tail level count"));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    let positions_per_tile: Vec<usize> = tiles.iter().map(|t| t.activations.len()).collect();
    batched_obpo_interactive_error(&anchors, &positions_per_tile, tail_levels, l0_mode)?;

    let mut l0_layouts = Vec::with_capacity(tiles.len());
    let mut row_weights_list = Vec::with_capacity(tiles.len());
    let mut lo_list = Vec::with_capacity(tiles.len());
    let mut input_list = Vec::with_capacity(tiles.len());
    let mut ctx_digests = Vec::with_capacity(tiles.len());
    let mut owned_folded: Vec<Option<Vec<F>>> = Vec::with_capacity(tiles.len());
    let mut v_w_tiles = Vec::with_capacity(tiles.len());

    for (t, tile) in tiles.iter().enumerate() {
        let layout = tile.anchor.compact_l0_layout()?;
        if tile.anchor.levels[0].log_cols > u32::from(MAX_U1_LOG_COLS) {
            return Err(invalid("batched OBPO tile exceeds MAX_U1_LOG_COLS"));
        }
        let mut grids = Vec::with_capacity(tile.activations.len());
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid("batched OBPO activation width differs from tile"));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        let hc = joint_context_digest(tile.anchor, &tile.context, tile.activations, &grids);
        let WeightOpeningFactors {
            rows,
            outer: lo,
            inner: input,
        } = build_weight_opening_factors(
            tile.anchor,
            tile.activations,
            &grids,
            tile.r_idx,
            tile.z,
        )?;
        let col_len = 1usize << tile.anchor.levels[0].log_cols;
        let folded_ref: &[F] = if let Some(pre) = tile.precomputed_folded {
            if pre.len() != col_len {
                return Err(invalid("precomputed folded row length mismatch"));
            }
            owned_folded.push(None);
            pre
        } else {
            let computed = checked_weight_gemv(backend, &rows, tile.packed_weights, col_len)?;
            owned_folded.push(Some(computed));
            owned_folded
                .last()
                .expect("pushed")
                .as_deref()
                .expect("some")
        };
        let v_w = dot_folded_rank1(folded_ref, &lo, &input);
        if let Some(expected_v) = tile.claimed_v_w {
            if expected_v != v_w {
                return Err(invalid(
                    "batched OBPO claimed_v_w differs from folded dot product",
                ));
            }
        }
        ctx_digests.push(tile_context_digest(
            t,
            tile.anchor,
            &hc,
            &tile.binding_digest,
            tile.r_idx,
            tile.z,
        ));
        l0_layouts.push(layout);
        row_weights_list.push(rows);
        lo_list.push(lo);
        input_list.push(input);
        v_w_tiles.push(v_w);
    }

    let tile_claims: Vec<BatchedL0TileClaim<'_, F>> = tiles
        .iter()
        .enumerate()
        .map(|(t, tile)| BatchedL0TileClaim {
            source_id: tile.anchor.source_ids[0],
            level0: tile.anchor.levels[0].clone(),
            root: tile.anchor.root,
            context_digest: ctx_digests[t],
            row_weights: &row_weights_list[t],
            running_weights: RunningWeights::Rank1 {
                outer: &lo_list[t],
                inner: &input_list[t],
            },
            value: v_w_tiles[t],
            l0_layout: Some(l0_layouts[t]),
        })
        .collect();
    let claim = BatchedL0RecursiveClaim {
        l0_mode,
        source_kind: SourceKind::M31,
        tiles: &tile_claims,
        tail_levels,
        tail_source_ids,
    };

    let prefix_len = 1 + 1 + 2 + 1 + tail_levels.len() * LEVEL_ENTRY_BYTES + 4;
    check_size(HEADER_BYTES + prefix_len, limits.max_obp_bytes)?;
    let nested = WireLimits {
        max_obp_bytes: limits.max_obp_bytes - HEADER_BYTES - prefix_len,
        ..*limits
    };
    validate_batched_recursive_geometry_compact::<F>(&claim, &nested)?;

    let flags = RegimeFlags::from_bits_checked(0).expect("public batched OBPO flags");
    let mut tr = init_batched_obpo_transcript(&anchors, l0_mode, flags)?;
    let folded_refs: Vec<&[F]> = tiles
        .iter()
        .zip(&owned_folded)
        .map(|(tile, owned)| match owned {
            Some(v) => v.as_slice(),
            None => tile.precomputed_folded.expect("precomputed"),
        })
        .collect();
    let tree_refs: Vec<&SaltedMerkleTree512> = tiles.iter().map(|t| t.weight_tree).collect();

    let proof = claim.open_selected_with_encoder(
        &mut tr,
        &folded_refs,
        &tree_refs,
        |t, indices| tiles[t].weight_source.select(indices),
        tail_salts,
        |log, width, row| Ok(encode_circle_extension_rows(backend, log, width, row)?),
    )?;

    let mut frame = begin_frame(OBPB_MAGIC, OBPB_VERSION, 0, limits.max_obp_bytes)?;
    frame.push(l0_mode as u8);
    frame.push(flags.bits());
    frame.extend_from_slice(&(tiles.len() as u16).to_le_bytes());
    frame.push(tail_levels.len() as u8);
    for (l, &id) in tail_levels.iter().zip(tail_source_ids) {
        if l.q_queries > usize::from(u16::MAX) {
            return Err(invalid("OBPB v1 tail q_queries exceeds u16"));
        }
        frame.extend_from_slice(&id.to_le_bytes());
        frame.push(l.level);
        frame.push(l.log_rows as u8);
        frame.push(l.log_cols as u8);
        frame.push(l.blowup_bits as u8);
        frame.push(l.cap_depth as u8);
        frame.extend_from_slice(&(l.q_queries as u16).to_le_bytes());
    }
    let body_len_at = frame.len();
    frame.extend_from_slice(&0u32.to_le_bytes());
    let body_start = frame.len();
    proof.encode_compact_into(&claim, &nested, &mut frame)?;
    let body_len = frame.len() - body_start;
    frame[body_len_at..body_len_at + 4].copy_from_slice(&(body_len as u32).to_le_bytes());
    let payload_len = (frame.len() - HEADER_BYTES) as u64;
    frame[8..16].copy_from_slice(&payload_len.to_le_bytes());
    Ok((frame, v_w_tiles))
}

/// Verifies an `OBPB` v1 cross-tile batched weight opening WITHOUT reading weights,
/// enforcing `expected_l0_mode` match, Policy 3 (`<= 2^{-360}`), and exact `Transcript512` replay.
pub fn verify_batched_obpo(
    tiles: &[BatchedObpoTileVerifier<'_>],
    expected_l0_mode: L0CodewordMode,
    obpb_bytes: &[u8],
    limits: &WireLimits,
) -> Result<BatchedObpoVerifiedSummary, OboroError> {
    let (wire_mode, flags, tile_count, tail_levels, tail_source_ids, body) =
        decode_obpb_v1(obpb_bytes, limits)?;
    if wire_mode != expected_l0_mode {
        return Err(invalid(
            "OBPB v1 wire l0_mode differs from caller expected L0CodewordMode",
        ));
    }
    if tile_count != tiles.len() {
        return Err(invalid(
            "OBPB v1 tile_count disagrees with verifier statement",
        ));
    }
    let anchors: Vec<&Bf16ProjectionAnchor> = tiles.iter().map(|t| t.anchor).collect();
    let positions_per_tile: Vec<usize> = tiles.iter().map(|t| t.activations.len()).collect();
    batched_obpo_interactive_error(&anchors, &positions_per_tile, &tail_levels, wire_mode)?;

    let mut l0_layouts = Vec::with_capacity(tiles.len());
    let mut row_weights_list = Vec::with_capacity(tiles.len());
    let mut lo_list = Vec::with_capacity(tiles.len());
    let mut input_list = Vec::with_capacity(tiles.len());
    let mut ctx_digests = Vec::with_capacity(tiles.len());

    for (t, tile) in tiles.iter().enumerate() {
        let layout = tile.anchor.compact_l0_layout()?;
        if tile.anchor.levels[0].log_cols > u32::from(MAX_U1_LOG_COLS) {
            return Err(invalid("batched OBPO tile exceeds MAX_U1_LOG_COLS"));
        }
        let mut grids = Vec::with_capacity(tile.activations.len());
        for x in tile.activations {
            if x.len() != tile.anchor.k {
                return Err(invalid("batched OBPO activation width differs from tile"));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        let hc = joint_context_digest(tile.anchor, &tile.context, tile.activations, &grids);
        let WeightOpeningFactors {
            rows,
            outer: lo,
            inner: input,
        } = build_weight_opening_factors(
            tile.anchor,
            tile.activations,
            &grids,
            tile.r_idx,
            tile.z,
        )?;
        ctx_digests.push(tile_context_digest(
            t,
            tile.anchor,
            &hc,
            &tile.binding_digest,
            tile.r_idx,
            tile.z,
        ));
        l0_layouts.push(layout);
        row_weights_list.push(rows);
        lo_list.push(lo);
        input_list.push(input);
    }

    let tile_claims: Vec<BatchedL0TileClaim<'_, F>> = tiles
        .iter()
        .enumerate()
        .map(|(t, tile)| BatchedL0TileClaim {
            source_id: tile.anchor.source_ids[0],
            level0: tile.anchor.levels[0].clone(),
            root: tile.anchor.root,
            context_digest: ctx_digests[t],
            row_weights: &row_weights_list[t],
            running_weights: RunningWeights::Rank1 {
                outer: &lo_list[t],
                inner: &input_list[t],
            },
            value: tile.claimed_v_w,
            l0_layout: Some(l0_layouts[t]),
        })
        .collect();
    let claim = BatchedL0RecursiveClaim {
        l0_mode: wire_mode,
        source_kind: SourceKind::M31,
        tiles: &tile_claims,
        tail_levels: &tail_levels,
        tail_source_ids: &tail_source_ids,
    };
    validate_batched_recursive_geometry_compact::<F>(
        &claim,
        &WireLimits {
            max_obp_bytes: body.len(),
            ..*limits
        },
    )?;

    // Keep room for expanded Q44 segments inside the checked envelope budget.
    let nested = WireLimits {
        max_obp_bytes: limits.max_obp_bytes - (obpb_bytes.len() - body.len()),
        ..*limits
    };
    let mut tr = init_batched_obpo_transcript(&anchors, wire_mode, flags)?;
    claim.verify_encoded_compact(&mut tr, body, &nested)?;

    Ok(BatchedObpoVerifiedSummary {
        l0_mode: wire_mode,
        tile_count,
        tail_levels,
        tail_source_ids,
        frame_bytes: obpb_bytes.len(),
        body_bytes: body.len(),
    })
}
