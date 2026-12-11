//! Cross-tile batched recursive Circle-Ligerito openings (`BatchedL0RecursiveClaim`).
//!
//! Reduces `T >= 1` Level-0 sources sharing column width `2^{m_0}` and `(blowup_bits, q_queries)`
//! (even with distinct `log_rows`, distinct `CompactL0Layout`, and arbitrary distinct
//! `running_weights_t`) into **ONE** shared `L1 -> ... -> L_k` recursive Circle-Ligerito proof:
//!
//! 1. **Pre-absorption (`R2` / `MF-3` guard)**: Absorb `l0_mode`, all `T` tiles'
//!    `(root, source_id, geometry, context_digest, l0_layout, row_weights, running_weights, value)`,
//!    and all `tail_levels` into linear `Transcript512` (`begin_typed_claim_batch` +
//!    `absorb_virtual_claim` for all `T` values) strictly BEFORE squeezing independent uniform
//!    batching scalars `alpha_1..alpha_{T-1}` (`alpha_0 = 1`, `grind_bits == 0`).
//! 2. **Column-reduction deg-2 sumcheck (`T > 1`, `m_0` rounds = `2.2 KB` at `m_0 = 18`)**:
//!    Proves `sum_{x in {0,1}^{m_0}} sum_t alpha_t * u_t(x) * w_t(x) == sum_t alpha_t * v_t`,
//!    producing ONE shared random column point `r_col in F^{m_0}` and `T` scalar evaluations
//!    `e_t = <u_t, eq(r_col)>`. Verifier checks `sum_t alpha_t * e_t * w_t(r_col) == claim`.
//! 3. **Multilinear cross-tile folding (`eq(r_tile, t)`)**: Strictly AFTER absorbing all `e_0..e_{T-1}`,
//!    squeeze `tile_bits = ceil(log2 T)` independent tensor coins `r_tile` and fold
//!    `u* = sum_t eq(r_tile, t) * u_t` (`0` row growth in `L1`!), committing `u*` into ONE
//!    Level-1 matrix (`l0_successor_root`).
//! 4. **Shared L0 barrier (`NC-0630`) & shared uncertified `L1..L_k` tail**:
//!    Absorb `l0_successor_root` strictly BEFORE squeezing shared L0 query indices `Q_0`,
//!    authenticate all `T` tiles' compact Q44 openings at `Q_0` (in parallel), combine
//!    `y*_k = sum_t eq(r_tile, t) * y_{t,k}`, and prove the single `L1 -> ... -> L_k` tail
//!    using unconditionally uncertified (`far_ratio` + proximity) Policy 3 bounds and compact
//!    `g(1)`-omitted 31-bit packed rounds and terminal scalars.

use super::check_size;
use crate::interlevel::{algebra, encode_rows, invalid, PublicReduction, RunningClaim, SourceKind};
use crate::merkle_q44::{
    CompactL0Layout, Q44QueryPlan, Q44VerificationPlan, Q44VerificationScratch,
};
use crate::udr::{
    compute_policy3_certified_l0_error, field_error, level_error, require_policy3_security,
    L0CodewordMode,
};
use crate::wire::{VerifyError, MAX_OPENINGS};
use crate::{LigeritoLevelSpec, Q44OpeningBundle, Q44SegmentGeometry, SaltedMerkleTree512};
use oboro_core::transcript::round_error_up;
use oboro_core::wire::{WireCursor, WireError};
use oboro_core::{
    ChallengePhase, ExtensionField, RegimeFlags, Sha512, Transcript512, WireLimits, M31,
};
use std::borrow::Cow;

/// Maximum Level-0 tiles batched into one shared `L1..L_k` recursive opening (`>= 336` Llama 3.1 8B tiles).
pub const MAX_BATCHED_L0_TILES: usize = 512;

const MASK31: u64 = 0x7fff_ffff;

/// Canonical 31-bit packed wire width of one `ExtensionField` scalar (`62` B for `Ext16M31`, `47` B for `Ext12M31`).
#[inline]
pub const fn packed_ext_wire_bytes<F: ExtensionField>() -> usize {
    (F::DEGREE * 31).div_ceil(8)
}

#[inline]
fn pack_ext_31<F: ExtensionField>(value: F, out: &mut Vec<u8>) {
    let mut limbs = [M31::ZERO; 16];
    value.write_m31_limbs(&mut limbs[..F::DEGREE]);
    let (mut pending, mut used) = (0u64, 0u32);
    for &limb in &limbs[..F::DEGREE] {
        pending |= u64::from(limb.value()) << used;
        used += 31;
        while used >= 8 {
            out.push(pending as u8);
            pending >>= 8;
            used -= 8;
        }
    }
    if used > 0 {
        out.push(pending as u8);
    }
}

#[inline]
fn unpack_ext_31<F: ExtensionField>(cur: &mut WireCursor<'_>) -> Result<F, VerifyError> {
    let nbytes = packed_ext_wire_bytes::<F>();
    let bytes = cur.read_exact(nbytes)?;
    let mut limbs = [M31::ZERO; 16];
    let (mut acc, mut avail, mut at) = (0u64, 0u32, 0usize);
    for slot in &mut limbs[..F::DEGREE] {
        while avail < 31 {
            acc |= u64::from(bytes[at]) << avail;
            at += 1;
            avail += 8;
        }
        let raw = (acc & MASK31) as u32;
        *slot = M31::from_canonical_checked(raw).ok_or(WireError::NonCanonicalM31 { raw })?;
        acc >>= 31;
        avail -= 31;
    }
    debug_assert_eq!(at, bytes.len());
    if acc != 0 {
        return Err(VerifyError::MalformedPayload {
            reason: "nonzero compact extension scalar padding",
        });
    }
    F::from_m31_limbs_slice(&limbs[..F::DEGREE]).ok_or(VerifyError::MalformedPayload {
        reason: "noncanonical packed recursive extension scalar",
    })
}

#[inline]
fn pack_compact_quad<F: ExtensionField>(
    poly: [F; 3],
    running: F,
    out: &mut Vec<u8>,
) -> Result<(), VerifyError> {
    if poly[0] + poly[1] != running {
        return Err(VerifyError::SumcheckRoundConsistencyFailed { round: 0 });
    }
    pack_ext_31(poly[0], out);
    pack_ext_31(poly[2], out);
    Ok(())
}

#[inline]
fn unpack_compact_quad<F: ExtensionField>(
    cur: &mut WireCursor<'_>,
    running: F,
) -> Result<[F; 3], VerifyError> {
    let g0 = unpack_ext_31::<F>(cur)?;
    let g2 = unpack_ext_31::<F>(cur)?;
    Ok([g0, running - g0, g2])
}

/// Column running-weight representation for one Level-0 tile claim.
#[derive(Clone, Copy, Debug)]
pub enum RunningWeights<'a, F> {
    /// Dense vector of length `2^{log_cols}`.
    Dense(&'a [F]),
    /// Rank-1 Kronecker product `outer[h] * inner[l]` at index `h * inner.len() + l`,
    /// where `outer.len()` and `inner.len()` are nonzero powers of two multiplying to `2^{log_cols}`.
    Rank1 { outer: &'a [F], inner: &'a [F] },
}

impl<F: ExtensionField> RunningWeights<'_, F> {
    fn validate(&self, expected_len: usize) -> Result<(), VerifyError> {
        match self {
            Self::Dense(w) => {
                if w.len() != expected_len {
                    return Err(invalid(
                        "batched tile dense running_weights length mismatch",
                    ));
                }
            }
            Self::Rank1 { outer, inner } => {
                if outer.is_empty()
                    || inner.is_empty()
                    || !outer.len().is_power_of_two()
                    || !inner.len().is_power_of_two()
                    || outer.len().checked_mul(inner.len()) != Some(expected_len)
                {
                    return Err(invalid(
                        "batched tile rank-1 running_weights shape mismatch",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Evaluates `<w, eq(r_col)>` (`r_col` LSB-first, matching `row_equality(&r_col)`).
    pub fn eval_at_point(&self, r_col: &[F]) -> F {
        match self {
            Self::Dense(w) => {
                let eq = algebra::row_equality(r_col);
                F::dot(w, &eq)
            }
            Self::Rank1 { outer, inner } => {
                let inner_bits = inner.len().ilog2() as usize;
                let eq_in = algebra::row_equality(&r_col[..inner_bits]);
                let eq_out = algebra::row_equality(&r_col[inner_bits..]);
                F::dot(outer, &eq_out) * F::dot(inner, &eq_in)
            }
        }
    }

    /// Materializes a dense vector (used only for the `T == 1` direct path).
    fn to_dense(self) -> Vec<F> {
        match self {
            Self::Dense(w) => w.to_vec(),
            Self::Rank1 { outer, inner } => {
                let mut out = vec![F::ZERO; outer.len() * inner.len()];
                F::outer_product_into(outer, inner, &mut out);
                out
            }
        }
    }

    fn hash_into(&self, h: &mut Sha512, buf: &mut Vec<u8>) {
        fn feed<F: ExtensionField>(h: &mut Sha512, buf: &mut Vec<u8>, slice: &[F]) {
            for &v in slice {
                if buf.len() + F::WIRE_BYTES > 4096 {
                    h.update_with::<crate::merkle_q44::MerkleCompressor>(buf);
                    buf.clear();
                }
                v.write_le_bytes(buf);
            }
            if !buf.is_empty() {
                h.update_with::<crate::merkle_q44::MerkleCompressor>(buf);
                buf.clear();
            }
        }
        match self {
            Self::Dense(w) => {
                h.update(&[0x00]);
                h.update(&(w.len() as u64).to_le_bytes());
                feed(h, buf, w);
            }
            Self::Rank1 { outer, inner } => {
                h.update(&[0x01]);
                h.update(&(outer.len() as u64).to_le_bytes());
                h.update(&(inner.len() as u64).to_le_bytes());
                feed(h, buf, outer);
                feed(h, buf, inner);
            }
        }
    }
}

/// One Level-0 tile claim inside a cross-tile [`BatchedL0RecursiveClaim`].
pub struct BatchedL0TileClaim<'a, F> {
    pub source_id: u32,
    pub level0: LigeritoLevelSpec,
    pub root: [u8; 64],
    /// Domain-bound application context digest (binds registry/request/anchor/witness state).
    pub context_digest: [u8; 64],
    pub row_weights: &'a [F],
    pub running_weights: RunningWeights<'a, F>,
    pub value: F,
    /// Optional known-zero L0 row layout (permitted only for public `SourceKind::M31`).
    pub l0_layout: Option<CompactL0Layout>,
}

/// Verifier-owned cross-tile batched recursive opening claim sharing ONE `L1..L_k` tail.
pub struct BatchedL0RecursiveClaim<'a, F> {
    pub l0_mode: L0CodewordMode,
    pub source_kind: SourceKind,
    pub tiles: &'a [BatchedL0TileClaim<'a, F>],
    /// Shared recursive tail levels `L1..L_k` (`levels[i].level == i + 1`, `len in 1..=8`).
    /// ALL tail levels are UNCONDITIONALLY validated as uncertified (`far_ratio` + proximity).
    pub tail_levels: &'a [LigeritoLevelSpec],
    pub tail_source_ids: &'a [u32],
}

/// Complete typed cross-tile batched recursive opening proof.
#[derive(Clone, Debug)]
pub struct BatchedL0RecursiveProof<F> {
    /// `m_0` quadratic rounds reducing `sum_t alpha_t <u_t, w_t>` to shared `r_col` (empty iff `T == 1`).
    pub column_rounds: Vec<[F; 3]>,
    /// `T` claimed evaluations `e_t = <u_t, eq(r_col)>` (empty iff `T == 1`).
    pub tile_evals: Vec<F>,
    /// Merkle root of the single shared Level-1 matrix folding `u* = sum_t eq(r_tile, t) u_t`.
    pub l0_successor_root: [u8; 64],
    /// `T` Level-0 Q44 openings at the shared transcript-derived `Q_0` indices.
    pub l0_openings: Vec<Q44OpeningBundle>,
    /// `tail_levels[0].log_rows` quadratic partial-sumcheck rounds for `L0 -> L1`.
    pub l0_rounds: Vec<[F; 3]>,
    /// `tail_levels.len() - 1` subsequent reductions `L1 -> L2 -> ... -> L_k`.
    pub tail_reductions: Vec<PublicReduction<F>>,
    /// Terminal coefficient vector of length `1 << tail_levels.last().log_cols`.
    pub terminal: Vec<F>,
    /// Terminal Q44 opening against the final tail tree.
    pub terminal_opening: Q44OpeningBundle,
}

/// Upward-rounded unconditional Policy 3 interactive soundness error for a cross-tile batched
/// recursive opening (`T` Level-0 sources sharing one uncertified `L1..L_k` tail) plus
/// `additional_degree` from the enclosing relation.
///
/// Enforces:
/// - Level 0: [`L0CodewordMode::RegisteredExactCodeword`] uses Policy 3 near-code
///   `((C_0 + e_0) / N_0)^{q_0}` (`e_0 = floor((D_0 - 1) / 3)`); [`L0CodewordMode::Uncertified`]
///   uses `max(far_ratio, near_ratio)^{q_0} + 2 * (max_l0_log_rows + ceil(log2 T)) * (e_0 + 1) / |F|`.
/// - ALL tail levels `L1..L_k`: UNCONDITIONALLY uncertified `max(far_ratio, near_ratio)^q + proximity`.
/// - Algebraic reduction degree: `(1 + 2 * m_0 + ceil(log2 T)) / |F|` when `T > 1`, plus
///   `sum_{l in tail} (1 + 2 * l.log_rows) / |F|` and `additional_degree / |F|`.
pub fn batched_recursive_error<F: ExtensionField>(
    l0_mode: L0CodewordMode,
    tile_l0_levels: &[LigeritoLevelSpec],
    tail_levels: &[LigeritoLevelSpec],
    additional_degree: u32,
) -> Result<f64, VerifyError> {
    if !(1..=MAX_BATCHED_L0_TILES).contains(&tile_l0_levels.len())
        || !(1..=8).contains(&tail_levels.len())
    {
        return Err(invalid(
            "invalid batched recursive tile or tail level count",
        ));
    }
    let first = &tile_l0_levels[0];
    let m_0 = first.log_cols;
    let b_0 = first.blowup_bits;
    let q_0 = first.q_queries;
    if first.level != 0 || !(2..=24).contains(&m_0) || b_0 == 0 || m_0 + b_0 > 30 {
        return Err(invalid("invalid batched Level-0 code geometry"));
    }
    let mut max_l0_log_rows = 0u32;
    for l0 in tile_l0_levels {
        if l0.level != 0 || l0.log_cols != m_0 || l0.blowup_bits != b_0 || l0.q_queries != q_0 {
            return Err(invalid(
                "all batched tiles must share identical Level-0 (log_cols, blowup_bits, q_queries)",
            ));
        }
        let depth0 = l0.log_cols + l0.blowup_bits;
        Q44QueryPlan::bitmap_len_for_geometry(depth0, l0.cap_depth)?;
        max_l0_log_rows = max_l0_log_rows.max(l0.log_rows);
    }

    let mut prev_cols = m_0;
    for (idx, l) in tail_levels.iter().enumerate() {
        let expected_lvl = (idx + 1) as u8;
        if l.level != expected_lvl
            || l.log_rows == 0
            || l.log_cols.checked_add(l.log_rows) != Some(prev_cols)
            || l.blowup_bits == 0
            || l.log_cols
                .checked_add(l.blowup_bits)
                .map_or(true, |d| d > 30)
        {
            return Err(invalid("invalid batched recursive tail level reshape"));
        }
        Q44QueryPlan::bitmap_len_for_geometry(l.log_cols + l.blowup_bits, l.cap_depth)?;
        prev_cols = l.log_cols;
    }
    if tail_levels.last().expect("nonempty tail").log_cols > 8 {
        return Err(invalid(
            "batched recursive terminal width exceeds 256 coefficients",
        ));
    }

    let tile_bits = tile_l0_levels.len().next_power_of_two().ilog2();
    let c_0 = 1usize << m_0;
    let n_0 = 1usize << (m_0 + b_0);
    let mut total = match l0_mode {
        L0CodewordMode::RegisteredExactCodeword => {
            compute_policy3_certified_l0_error(c_0, n_0, q_0)?
        }
        L0CodewordMode::Uncertified => {
            level_error::<F>(c_0, n_0, max_l0_log_rows.saturating_add(tile_bits), q_0)?
        }
    };

    let mut alg_charges: u64 = u64::from(additional_degree);
    if tile_l0_levels.len() > 1 {
        alg_charges = alg_charges
            .saturating_add(1)
            .saturating_add(2 * u64::from(m_0))
            .saturating_add(u64::from(tile_bits));
    }
    for l in tail_levels {
        let tail_e = level_error::<F>(
            1usize << l.log_cols,
            1usize << (l.log_cols + l.blowup_bits),
            l.log_rows,
            l.q_queries,
        )?;
        total = round_error_up(total + tail_e);
        alg_charges = alg_charges.saturating_add(1 + 2 * u64::from(l.log_rows));
    }
    let reductions = field_error::<F>(alg_charges as f64);
    Ok(round_error_up(total + reductions))
}

/// Fail-closed Policy 3 (`<= 2^{-360}`) gate for a cross-tile batched recursive opening.
pub fn require_batched_recursive_budget<F: ExtensionField>(
    l0_mode: L0CodewordMode,
    tile_l0_levels: &[LigeritoLevelSpec],
    tail_levels: &[LigeritoLevelSpec],
    additional_degree: u32,
) -> Result<(), VerifyError> {
    let err =
        batched_recursive_error::<F>(l0_mode, tile_l0_levels, tail_levels, additional_degree)?;
    Ok(require_policy3_security(err)?)
}

struct ValidatedBatchedGeometry {
    m_0: u32,
    depth_0: u32,
    q_0: usize,
    l0_geoms: Vec<Q44SegmentGeometry>,
    tail_geoms: Vec<Q44SegmentGeometry>,
}

fn validate_batched_geometries<F: ExtensionField>(
    claim: &BatchedL0RecursiveClaim<'_, F>,
    limits: &WireLimits,
) -> Result<ValidatedBatchedGeometry, VerifyError> {
    if !(1..=MAX_BATCHED_L0_TILES).contains(&claim.tiles.len())
        || !(1..=8).contains(&claim.tail_levels.len())
        || claim.tail_levels.len() != claim.tail_source_ids.len()
        || claim.tail_levels.len() > limits.max_sumcheck_blocks
    {
        return Err(invalid("invalid batched recursive tile or tail counts"));
    }
    let tile_l0s: Vec<LigeritoLevelSpec> = claim.tiles.iter().map(|t| t.level0.clone()).collect();
    require_batched_recursive_budget::<F>(claim.l0_mode, &tile_l0s, claim.tail_levels, 0)?;

    let m_0 = claim.tiles[0].level0.log_cols;
    let b_0 = claim.tiles[0].level0.blowup_bits;
    let depth_0 = m_0 + b_0;
    let q_0 = claim.tiles[0].level0.q_queries;
    if q_0 > MAX_OPENINGS {
        return Err(invalid("batched L0 query count exceeds MAX_OPENINGS"));
    }
    let col_len = 1usize << m_0;
    let l0_limbs = match claim.source_kind {
        SourceKind::M31 => 1usize,
        SourceKind::Extension => F::DEGREE,
    };

    let mut min_total_bytes = 0u64;
    let packed_f = packed_ext_wire_bytes::<F>() as u64;
    if claim.tiles.len() > 1 {
        min_total_bytes += (u64::from(m_0) * 2 + claim.tiles.len() as u64) * packed_f;
    }

    let mut l0_geoms = Vec::with_capacity(claim.tiles.len());
    for tile in claim.tiles {
        if tile.l0_layout.is_some() && claim.source_kind != SourceKind::M31 {
            return Err(invalid(
                "compact L0 zero-row omission requires public M31 source",
            ));
        }
        let rows_logical = 1usize
            .checked_shl(tile.level0.log_rows)
            .ok_or_else(|| invalid("batched L0 log_rows overflow"))?;
        let phys_rows = rows_logical
            .checked_mul(l0_limbs)
            .filter(|&n| n <= limits.max_active_rows as usize)
            .ok_or_else(|| invalid("batched L0 physical row count exceeds limit"))?;
        if tile.row_weights.len() != rows_logical {
            return Err(invalid("batched L0 row_weights length mismatch"));
        }
        tile.running_weights.validate(col_len)?;
        let g = Q44SegmentGeometry {
            source_id: tile.source_id,
            active_rows: phys_rows as u32,
            tree_depth: depth_0 as u8,
            cap_depth: tile.level0.cap_depth as u8,
        };
        min_total_bytes = min_total_bytes
            .saturating_add(g.compact_minimum_extent(tile.l0_layout, limits)? as u64);
        l0_geoms.push(g);
    }

    let mut tail_geoms = Vec::with_capacity(claim.tail_levels.len());
    for (l, &id) in claim.tail_levels.iter().zip(claim.tail_source_ids) {
        if l.q_queries > MAX_OPENINGS || l.log_rows > u32::from(limits.max_sumcheck_rounds) {
            return Err(invalid("batched tail query or round count exceeds limits"));
        }
        let phys_rows = 1usize
            .checked_shl(l.log_rows)
            .and_then(|r| r.checked_mul(F::DEGREE))
            .filter(|&n| n <= limits.max_active_rows as usize)
            .ok_or_else(|| invalid("batched tail physical rows exceed limit"))?;
        let g = Q44SegmentGeometry {
            source_id: id,
            active_rows: phys_rows as u32,
            tree_depth: (l.log_cols + l.blowup_bits) as u8,
            cap_depth: l.cap_depth as u8,
        };
        min_total_bytes = min_total_bytes
            .saturating_add(64)
            .saturating_add(u64::from(l.log_rows) * 2 * packed_f)
            .saturating_add(g.compact_minimum_extent(None, limits)? as u64);
        tail_geoms.push(g);
    }
    let last_cols = 1u64 << claim.tail_levels.last().expect("nonempty tail").log_cols;
    min_total_bytes = min_total_bytes.saturating_add(last_cols * packed_f);
    check_size(min_total_bytes, limits)?;

    Ok(ValidatedBatchedGeometry {
        m_0,
        depth_0,
        q_0,
        l0_geoms,
        tail_geoms,
    })
}

fn statement_digest<F: ExtensionField>(claim: &BatchedL0RecursiveClaim<'_, F>) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-BATCHED-L0-RECURSIVE-V1");
    let kind_byte = match claim.source_kind {
        SourceKind::M31 => 0u8,
        SourceKind::Extension => 1u8,
    };
    let first = &claim.tiles[0].level0;
    h.update(&[
        F::DEGREE as u8,
        claim.l0_mode as u8,
        kind_byte,
        first.log_cols as u8,
        first.blowup_bits as u8,
        claim.tail_levels.len() as u8,
    ]);
    h.update(&(claim.tiles.len() as u32).to_le_bytes());
    h.update(&(first.q_queries as u32).to_le_bytes());
    for (l, &id) in claim.tail_levels.iter().zip(claim.tail_source_ids) {
        h.update(&id.to_le_bytes());
        h.update(&[
            l.level,
            l.log_rows as u8,
            l.log_cols as u8,
            l.blowup_bits as u8,
            l.cap_depth as u8,
        ]);
        h.update(&(l.q_queries as u32).to_le_bytes());
    }
    let mut buf = Vec::with_capacity(4096);
    for (t, tile) in claim.tiles.iter().enumerate() {
        h.update(&(t as u32).to_le_bytes());
        h.update(&tile.source_id.to_le_bytes());
        h.update(&[tile.level0.log_rows as u8, tile.level0.cap_depth as u8]);
        h.update(&tile.root);
        h.update(&tile.context_digest);
        match tile.l0_layout {
            None => h.update(&[0u8]),
            Some(layout) => {
                h.update(&[1u8]);
                h.update(&(layout.logical_digits as u32).to_le_bytes());
                h.update(&(layout.high_stride as u32).to_le_bytes());
                h.update(&(layout.occupied_high as u32).to_le_bytes());
            }
        }
        for &rw in tile.row_weights {
            if buf.len() + F::WIRE_BYTES > 4096 {
                h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
                buf.clear();
            }
            rw.write_le_bytes(&mut buf);
        }
        if !buf.is_empty() {
            h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
            buf.clear();
        }
        tile.running_weights.hash_into(&mut h, &mut buf);
        tile.value.write_le_bytes(&mut buf);
        h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
        buf.clear();
    }
    h.finalize()
}

fn hash_scalars<F: ExtensionField>(tag: &[u8], scalars: &[F]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(tag);
    h.update(&(scalars.len() as u64).to_le_bytes());
    let mut buf = Vec::with_capacity(F::WIRE_BYTES * 64);
    for &v in scalars {
        if buf.len() + F::WIRE_BYTES > 4096 {
            h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
            buf.clear();
        }
        v.write_le_bytes(&mut buf);
    }
    if !buf.is_empty() {
        h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
    }
    h.finalize()
}

fn l0_barrier_digest<F: ExtensionField>(
    stmt_digest: &[u8; 64],
    successor_root_1: &[u8; 64],
    value_0: F,
    r_col: &[F],
    r_tile: &[F],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-BATCHED-L0-BARRIER-V1");
    h.update(stmt_digest);
    h.update(successor_root_1);
    let mut buf = Vec::with_capacity((1 + r_col.len() + r_tile.len()) * F::WIRE_BYTES);
    value_0.write_le_bytes(&mut buf);
    for &c in r_col {
        c.write_le_bytes(&mut buf);
    }
    for &c in r_tile {
        c.write_le_bytes(&mut buf);
    }
    h.update(&buf);
    h.finalize()
}

fn tail_barrier_digest<F: ExtensionField>(
    stmt_digest: &[u8; 64],
    level_idx: u8,
    state: &RunningClaim<'_, F>,
    successor_root: &[u8; 64],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-BATCHED-TAIL-BARRIER-V1");
    h.update(&[F::DEGREE as u8, level_idx]);
    h.update(stmt_digest);
    h.update(&state.root);
    h.update(successor_root);
    let mut buf = Vec::with_capacity(4096);
    for &v in state
        .rows
        .iter()
        .chain(state.weights.iter())
        .chain([&state.value])
    {
        if buf.len() + F::WIRE_BYTES > 4096 {
            h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
            buf.clear();
        }
        v.write_le_bytes(&mut buf);
    }
    if !buf.is_empty() {
        h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
    }
    h.finalize()
}

fn fold_l0_column<F: ExtensionField>(
    kind: SourceKind,
    row_weights: &[F],
    column: &[M31],
) -> Result<F, VerifyError> {
    let sym = match kind {
        SourceKind::M31 if column.len() == row_weights.len() => {
            Some(F::scale_dot_m31(row_weights, column))
        }
        SourceKind::M31 => None,
        SourceKind::Extension => crate::terminal::fold_column(column, row_weights),
    };
    sym.ok_or_else(|| invalid("invalid batched L0 column width"))
}

// Per-tile sumcheck state supporting both Rank-1 (zero dense w_t allocation) and Dense w_t.
enum TileColState<F> {
    Dense {
        u: Vec<F>,
        w: Vec<F>,
    },
    Rank1 {
        u: Vec<F>,
        outer: Vec<F>,
        inner: Vec<F>,
    },
}

impl<F: ExtensionField> TileColState<F> {
    fn new(u: &[F], w: RunningWeights<'_, F>) -> Self {
        match w {
            RunningWeights::Dense(slice) => Self::Dense {
                u: u.to_vec(),
                w: slice.to_vec(),
            },
            RunningWeights::Rank1 { outer, inner } => Self::Rank1 {
                u: u.to_vec(),
                outer: outer.to_vec(),
                inner: inner.to_vec(),
            },
        }
    }

    fn round_poly(&self, alpha: F) -> [F; 3] {
        match self {
            Self::Dense { u, w } => {
                let mut y0 = F::ZERO;
                let mut y1 = F::ZERO;
                let mut y2 = F::ZERO;
                for (up, wp) in u.chunks_exact(2).zip(w.chunks_exact(2)) {
                    let (u0, u1) = (up[0], up[1]);
                    let (w0, w1) = (wp[0], wp[1]);
                    y0 += u0 * w0;
                    y1 += u1 * w1;
                    y2 += (u1 + u1 - u0) * (w1 + w1 - w0);
                }
                [alpha * y0, alpha * y1, alpha * y2]
            }
            Self::Rank1 { u, outer, inner } => {
                if inner.len() >= 2 {
                    let inner_len = inner.len();
                    let mut y0 = F::ZERO;
                    let mut y1 = F::ZERO;
                    let mut y2 = F::ZERO;
                    for (blk, &out_w) in u.chunks_exact(inner_len).zip(outer.iter()) {
                        let scale = alpha * out_w;
                        let mut b0 = F::ZERO;
                        let mut b1 = F::ZERO;
                        let mut b2 = F::ZERO;
                        for (up, wp) in blk.chunks_exact(2).zip(inner.chunks_exact(2)) {
                            let (u0, u1) = (up[0], up[1]);
                            let (w0, w1) = (wp[0], wp[1]);
                            b0 += u0 * w0;
                            b1 += u1 * w1;
                            b2 += (u1 + u1 - u0) * (w1 + w1 - w0);
                        }
                        y0 += scale * b0;
                        y1 += scale * b1;
                        y2 += scale * b2;
                    }
                    [y0, y1, y2]
                } else {
                    let scale = alpha * inner[0];
                    let mut y0 = F::ZERO;
                    let mut y1 = F::ZERO;
                    let mut y2 = F::ZERO;
                    for (up, wp) in u.chunks_exact(2).zip(outer.chunks_exact(2)) {
                        let (u0, u1) = (up[0], up[1]);
                        let (w0, w1) = (wp[0], wp[1]);
                        y0 += u0 * w0;
                        y1 += u1 * w1;
                        y2 += (u1 + u1 - u0) * (w1 + w1 - w0);
                    }
                    [scale * y0, scale * y1, scale * y2]
                }
            }
        }
    }

    fn fold(&mut self, r: F) {
        let fold_vec = |v: &mut Vec<F>| {
            let half = v.len() / 2;
            for i in 0..half {
                let a = v[2 * i];
                let b = v[2 * i + 1];
                v[i] = a + r * (b - a);
            }
            v.truncate(half);
        };
        match self {
            Self::Dense { u, w } => {
                fold_vec(u);
                fold_vec(w);
            }
            Self::Rank1 { u, outer, inner } => {
                fold_vec(u);
                if inner.len() >= 2 {
                    fold_vec(inner);
                } else {
                    fold_vec(outer);
                }
            }
        }
    }

    fn final_u(&self) -> F {
        match self {
            Self::Dense { u, .. } | Self::Rank1 { u, .. } => u[0],
        }
    }
}

/// Validates a cross-tile batched recursive geometry and Policy 3 budget before allocation.
pub fn validate_batched_recursive_geometry_compact<F: ExtensionField>(
    claim: &BatchedL0RecursiveClaim<'_, F>,
    limits: &WireLimits,
) -> Result<(), VerifyError> {
    validate_batched_geometries(claim, limits).map(|_| ())
}

impl<F: ExtensionField> BatchedL0RecursiveClaim<'_, F> {
    fn check_transcript_and_geometry(
        &self,
        tr: &Transcript512,
        limits: &WireLimits,
    ) -> Result<ValidatedBatchedGeometry, VerifyError> {
        tr.require_field::<F>()?;
        if tr
            .regime_flags()
            .is_some_and(|f| f.contains(RegimeFlags::ZK_TV0))
        {
            return Err(VerifyError::ConfidentialProfileUnavailable);
        }
        validate_batched_geometries(self, limits)
    }

    /// Proves all `T` Level-0 tile claims using **ONE** shared `L1..L_k` recursive opening with
    /// the standard CPU Circle-FFT encoder (`encode_rows`).
    pub fn open(
        &self,
        tr: &mut Transcript512,
        folded_rows: &[&[F]],
        l0_trees: &[&SaltedMerkleTree512],
        l0_columns: &[&[Vec<M31>]],
        tail_salts: Vec<Vec<[u8; 64]>>,
    ) -> Result<BatchedL0RecursiveProof<F>, VerifyError> {
        self.open_with_encoder(
            tr,
            folded_rows,
            l0_trees,
            l0_columns,
            tail_salts,
            encode_rows,
        )
    }

    /// Proves all `T` Level-0 tile claims using **ONE** shared `L1..L_k` recursive opening.
    pub fn open_with_encoder<E: From<VerifyError>>(
        &self,
        tr: &mut Transcript512,
        folded_rows: &[&[F]],
        l0_trees: &[&SaltedMerkleTree512],
        l0_columns: &[&[Vec<M31>]],
        tail_salts: Vec<Vec<[u8; 64]>>,
        encode: impl FnMut(u32, usize, &[F]) -> Result<Vec<Vec<M31>>, E>,
    ) -> Result<BatchedL0RecursiveProof<F>, E> {
        if l0_columns.len() != self.tiles.len() {
            return Err(invalid("batched L0 column slice count differs from tile count").into());
        }
        for (cols, tree) in l0_columns.iter().zip(l0_trees) {
            if cols.len() != 1usize << tree.depth() {
                return Err(invalid("inconsistent batched L0 column table length").into());
            }
        }
        self.open_selected_with_encoder(
            tr,
            folded_rows,
            l0_trees,
            |t, indices| Ok(indices.iter().map(|&i| l0_columns[t][i].clone()).collect()),
            tail_salts,
            encode,
        )
    }

    /// Proves all `T` Level-0 tile claims against trees without holding full codewords in RAM;
    /// `select_tile(t, &indices)` supplies the opened L0 columns for tile `t` after `Q_0` is fixed.
    pub fn open_selected_with_encoder<E: From<VerifyError>>(
        &self,
        tr: &mut Transcript512,
        folded_rows: &[&[F]],
        l0_trees: &[&SaltedMerkleTree512],
        mut select_tile: impl FnMut(usize, &[usize]) -> Result<Vec<Vec<M31>>, E>,
        tail_salts: Vec<Vec<[u8; 64]>>,
        mut encode: impl FnMut(u32, usize, &[F]) -> Result<Vec<Vec<M31>>, E>,
    ) -> Result<BatchedL0RecursiveProof<F>, E> {
        let limits = WireLimits::default();
        let geom = self.check_transcript_and_geometry(tr, &limits)?;
        let t_count = self.tiles.len();
        let col_len = 1usize << geom.m_0;
        if folded_rows.len() != t_count
            || l0_trees.len() != t_count
            || tail_salts.len() != self.tail_levels.len()
        {
            return Err(invalid("batched prover input vector length mismatch").into());
        }
        for (t, ((tile, &folded), (&tree, &g0))) in self
            .tiles
            .iter()
            .zip(folded_rows)
            .zip(l0_trees.iter().zip(&geom.l0_geoms))
            .enumerate()
        {
            if folded.len() != col_len
                || tree.root() != tile.root
                || tree.source_id() != g0.source_id
                || tree.depth() != u32::from(g0.tree_depth)
                || tree.active_rows() != g0.active_rows
            {
                let _ = t;
                return Err(
                    invalid("inconsistent batched L0 tree or folded row dimensions").into(),
                );
            }
        }
        for (salts, g) in tail_salts.iter().zip(&geom.tail_geoms) {
            if salts.len() != 1usize << g.tree_depth {
                return Err(invalid("inconsistent batched tail salt count").into());
            }
        }

        // 1. Pre-absorption of ALL T tiles' roots, geometries, contexts, weights, and values.
        let stmt_digest = statement_digest(self);
        tr.absorb_digest(b"batched-l0-statement", &stmt_digest)
            .map_err(VerifyError::from)?;

        // 2. Column-reduction sumcheck (T > 1) -> shared eq(r_col) + multilinear r_tile fold.
        let mut column_rounds = Vec::new();
        let mut tile_evals = Vec::new();
        let mut r_col = Vec::new();
        let mut r_tile = Vec::new();
        let (mut data, eq_tile, running_weights_0, value_0) = if t_count == 1 {
            (
                folded_rows[0].to_vec(),
                vec![F::ONE],
                self.tiles[0].running_weights.to_dense(),
                self.tiles[0].value,
            )
        } else {
            tr.begin_typed_claim_batch::<F>(t_count)
                .map_err(VerifyError::from)?;
            for tile in self.tiles {
                tr.absorb_virtual_claim(b"batched-tile-v", tile.value)
                    .map_err(VerifyError::from)?;
            }
            let mut alphas = Vec::with_capacity(t_count);
            alphas.push(F::ONE);
            alphas.push(
                tr.squeeze_batch_rlc_challenge::<F>(b"batched-tile-alpha")
                    .map_err(VerifyError::from)?,
            );
            for _ in 2..t_count {
                alphas.push(
                    tr.squeeze_ext::<F>(ChallengePhase::Rlc, b"batched-tile-alpha")
                        .map_err(VerifyError::from)?,
                );
            }
            let mut running = self
                .tiles
                .iter()
                .zip(&alphas)
                .fold(F::ZERO, |s, (tile, &a)| s + a * tile.value);
            let mut states: Vec<TileColState<F>> = folded_rows
                .iter()
                .zip(self.tiles)
                .map(|(&u, tile)| TileColState::new(u, tile.running_weights))
                .collect();
            column_rounds.reserve(geom.m_0 as usize);
            r_col.reserve(geom.m_0 as usize);
            let mut rbuf = Vec::with_capacity(3 * F::WIRE_BYTES);
            for round_idx in 0..geom.m_0 as usize {
                let poly = if cfg!(miri) || t_count <= 2 || (col_len >> round_idx) < 4096 {
                    states
                        .iter()
                        .zip(&alphas)
                        .fold([F::ZERO; 3], |mut acc, (st, &a)| {
                            let p = st.round_poly(a);
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                            acc
                        })
                } else {
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = states
                            .iter()
                            .zip(&alphas)
                            .map(|(st, &a)| scope.spawn(move || st.round_poly(a)))
                            .collect();
                        let mut acc = [F::ZERO; 3];
                        for h in handles {
                            let p = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                        }
                        acc
                    })
                };
                if poly[0] + poly[1] != running {
                    return Err(
                        VerifyError::SumcheckRoundConsistencyFailed { round: round_idx }.into(),
                    );
                }
                rbuf.clear();
                for &v in &poly {
                    v.write_le_bytes(&mut rbuf);
                }
                tr.absorb_bytes(b"batched-col-sc-round", &rbuf)
                    .map_err(VerifyError::from)?;
                let r_j: F = tr
                    .squeeze_ext(ChallengePhase::Sumcheck, b"batched-col-sc-chal")
                    .map_err(VerifyError::from)?;
                running = algebra::eval_round(poly, r_j);
                column_rounds.push(poly);
                r_col.push(r_j);
                if cfg!(miri) || t_count <= 2 || (col_len >> round_idx) < 4096 {
                    for st in &mut states {
                        st.fold(r_j);
                    }
                } else {
                    std::thread::scope(|scope| {
                        for st in &mut states {
                            scope.spawn(move || st.fold(r_j));
                        }
                    });
                }
            }
            tile_evals = states.iter().map(TileColState::final_u).collect();
            let check_final = self
                .tiles
                .iter()
                .zip(&alphas)
                .zip(&tile_evals)
                .fold(F::ZERO, |s, ((tile, &a), &e)| {
                    s + a * e * tile.running_weights.eval_at_point(&r_col)
                });
            if check_final != running {
                return Err(VerifyError::SumcheckRoundConsistencyFailed {
                    round: geom.m_0 as usize,
                }
                .into());
            }
            // Absorb ALL e_0..e_{T-1} strictly BEFORE squeezing r_tile!
            let evals_digest = hash_scalars(b"OBORO-BATCHED-L0-EVALS-V1", &tile_evals);
            tr.absorb_digest(b"batched-tile-evals", &evals_digest)
                .map_err(VerifyError::from)?;
            let tile_bits = t_count.next_power_of_two().ilog2() as usize;
            r_tile.reserve(tile_bits);
            for _ in 0..tile_bits {
                r_tile.push(
                    tr.squeeze_ext::<F>(ChallengePhase::Rlc, b"batched-tile-r-tile")
                        .map_err(VerifyError::from)?,
                );
            }
            let eq_tile = algebra::row_equality(&r_tile)[..t_count].to_vec();
            let value_0 = tile_evals
                .iter()
                .zip(&eq_tile)
                .fold(F::ZERO, |s, (&e, &w)| s + e * w);
            // Fold u* = sum_t eq_tile[t] * folded_rows[t] in parallel across column blocks.
            let mut u_star = vec![F::ZERO; col_len];
            let workers = if cfg!(miri) || col_len < 4096 {
                1
            } else {
                std::thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .min(16)
            };
            if workers <= 1 {
                for (&f_row, &wt) in folded_rows.iter().zip(&eq_tile) {
                    for (dst, &src) in u_star.iter_mut().zip(f_row) {
                        *dst += wt * src;
                    }
                }
            } else {
                let chunk = col_len.div_ceil(workers);
                let eq_ref = &eq_tile;
                std::thread::scope(|scope| {
                    for (ci, dst_chunk) in u_star.chunks_mut(chunk).enumerate() {
                        let c0 = ci * chunk;
                        let c1 = c0 + dst_chunk.len();
                        scope.spawn(move || {
                            for (&f_row, &wt) in folded_rows.iter().zip(eq_ref) {
                                for (dst, &src) in dst_chunk.iter_mut().zip(&f_row[c0..c1]) {
                                    *dst += wt * src;
                                }
                            }
                        });
                    }
                });
            }
            let running_weights_0 = algebra::row_equality(&r_col);
            (u_star, eq_tile, running_weights_0, value_0)
        };

        // 3. Commit ONE shared Level-1 matrix from u*, absorb root_1, squeeze shared Q_0.
        let mut salts_iter = tail_salts.into_iter();
        let l1 = &self.tail_levels[0];
        let g1 = geom.tail_geoms[0];
        let l1_width = 1usize << l1.log_cols;
        let l1_columns = encode(u32::from(g1.tree_depth), l1_width, &data)?;
        if l1_columns.len() != 1usize << g1.tree_depth
            || l1_columns
                .iter()
                .any(|c| c.len() != g1.active_rows as usize)
        {
            return Err(invalid("batched L1 encoder returned incorrect dimensions").into());
        }
        let l1_tree = SaltedMerkleTree512::build(
            g1.source_id,
            &l1_columns,
            salts_iter.next().expect("checked tail_salts len"),
        )
        .map_err(VerifyError::from)?;
        let l0_successor_root = l1_tree.root();
        let l0_barrier =
            l0_barrier_digest(&stmt_digest, &l0_successor_root, value_0, &r_col, &r_tile);
        tr.absorb_pcs_level_root(0, b"batched-l0-successor", &l0_barrier)
            .map_err(VerifyError::from)?;
        let draws_0 = tr
            .squeeze_query_indices(0, b"batched-l0-symbols", 1usize << geom.depth_0, geom.q_0)
            .map_err(VerifyError::from)?;

        let mut l0_openings = Vec::with_capacity(t_count);
        let mut y_star: Vec<F> = Vec::new();
        let mut l0_indices: Vec<usize> = Vec::new();
        for (t, ((tile, &tree), &g0)) in self
            .tiles
            .iter()
            .zip(l0_trees)
            .zip(&geom.l0_geoms)
            .enumerate()
        {
            let (plan, _) = g0.layout(&draws_0, &limits, None)?;
            let indices = plan.indices().to_vec();
            let selected = select_tile(t, &indices)?;
            if selected.len() != indices.len() {
                return Err(invalid("batched L0 source returned incorrect column count").into());
            }
            let opening = tree
                .open_q44_columns(plan, g0.cap_depth, |rank, _| &selected[rank])
                .map_err(VerifyError::from)?;
            if t == 0 {
                l0_indices = indices;
                y_star = vec![F::ZERO; opening.opened_columns.len()];
            }
            let wt = eq_tile[t];
            for (dst, col) in y_star.iter_mut().zip(&opening.opened_columns) {
                *dst += wt * fold_l0_column(self.source_kind, tile.row_weights, col)?;
            }
            l0_openings.push(opening);
        }

        // 4. L0 -> L1 interlevel reduction.
        let (mut sc_tr, betas_0) = tr
            .begin_pcs_interlevel(0, &y_star, l1.log_rows)
            .map_err(VerifyError::from)?;
        let mut running = y_star
            .iter()
            .zip(&betas_0)
            .fold(value_0, |s, (&v, &b)| s + v * b);
        let mut weights =
            algebra::batched_weights(geom.depth_0, &running_weights_0, &l0_indices, &betas_0)?;
        let mut point_1 = Vec::with_capacity(l1.log_rows as usize);
        let mut l0_rounds = Vec::with_capacity(l1.log_rows as usize);
        for j in 0..l1.log_rows as usize {
            let poly = algebra::row_round(&data, &weights, l1_width);
            if poly[0] + poly[1] != running {
                return Err(VerifyError::SumcheckRoundConsistencyFailed { round: j }.into());
            }
            let r = sc_tr.round(poly).map_err(VerifyError::from)?;
            running = algebra::eval_round(poly, r);
            point_1.push(r);
            l0_rounds.push(poly);
            algebra::fold_rows(&mut data, l1_width, r);
            algebra::fold_rows(&mut weights, l1_width, r);
        }
        sc_tr.finish().map_err(VerifyError::from)?;

        let mut state = RunningClaim {
            root: l0_successor_root,
            rows: Cow::Owned(algebra::row_equality(&point_1)),
            weights: Cow::Owned(weights),
            value: running,
        };
        let mut cur_tree = l1_tree;
        let mut cur_cols = l1_columns;

        // 5. Shared tail reductions L1 -> L2 -> ... -> L_k.
        let mut tail_reductions = Vec::with_capacity(self.tail_levels.len() - 1);
        for i in 0..self.tail_levels.len() - 1 {
            let pred = &self.tail_levels[i];
            let succ = &self.tail_levels[i + 1];
            let g_pred = geom.tail_geoms[i];
            let g_succ = geom.tail_geoms[i + 1];
            let succ_width = 1usize << succ.log_cols;
            let next_cols = encode(u32::from(g_succ.tree_depth), succ_width, &data)?;
            if next_cols.len() != 1usize << g_succ.tree_depth
                || next_cols
                    .iter()
                    .any(|c| c.len() != g_succ.active_rows as usize)
            {
                return Err(invalid("batched tail encoder returned incorrect dimensions").into());
            }
            let next_tree = SaltedMerkleTree512::build(
                g_succ.source_id,
                &next_cols,
                salts_iter.next().expect("checked tail_salts len"),
            )
            .map_err(VerifyError::from)?;
            let next_root = next_tree.root();
            let barrier = tail_barrier_digest(&stmt_digest, pred.level, &state, &next_root);
            tr.absorb_pcs_level_root(pred.level, b"batched-tail-successor", &barrier)
                .map_err(VerifyError::from)?;
            let draws = tr
                .squeeze_query_indices(
                    pred.level,
                    b"batched-tail-symbols",
                    1usize << g_pred.tree_depth,
                    pred.q_queries,
                )
                .map_err(VerifyError::from)?;
            let (plan, _) = g_pred.layout(&draws, &limits, None)?;
            let indices = plan.indices().to_vec();
            let opening = cur_tree
                .open_q44_columns(plan, g_pred.cap_depth, |_, idx| &cur_cols[idx])
                .map_err(VerifyError::from)?;
            let symbols = state.symbols(SourceKind::Extension, &opening)?;
            let (mut sc_tr, betas) = tr
                .begin_pcs_interlevel(pred.level, &symbols, succ.log_rows)
                .map_err(VerifyError::from)?;
            let mut running = symbols
                .iter()
                .zip(&betas)
                .fold(state.value, |s, (&v, &b)| s + v * b);
            let mut w = algebra::batched_weights(
                u32::from(g_pred.tree_depth),
                &state.weights,
                &indices,
                &betas,
            )?;
            let mut pt = Vec::with_capacity(succ.log_rows as usize);
            let mut rounds = Vec::with_capacity(succ.log_rows as usize);
            for j in 0..succ.log_rows as usize {
                let poly = algebra::row_round(&data, &w, succ_width);
                if poly[0] + poly[1] != running {
                    return Err(VerifyError::SumcheckRoundConsistencyFailed { round: j }.into());
                }
                let r = sc_tr.round(poly).map_err(VerifyError::from)?;
                running = algebra::eval_round(poly, r);
                pt.push(r);
                rounds.push(poly);
                algebra::fold_rows(&mut data, succ_width, r);
                algebra::fold_rows(&mut w, succ_width, r);
            }
            sc_tr.finish().map_err(VerifyError::from)?;
            state.root = next_root;
            state.rows = Cow::Owned(algebra::row_equality(&pt));
            state.weights = Cow::Owned(w);
            state.value = running;
            tail_reductions.push(PublicReduction {
                successor_root: next_root,
                predecessor_opening: opening,
                rounds,
            });
            cur_tree = next_tree;
            cur_cols = next_cols;
        }

        // 6. Terminal opening on final tail tree.
        let last_idx = self.tail_levels.len() - 1;
        let terminal_opening = state
            .terminal(&self.tail_levels[last_idx], self.tail_source_ids[last_idx])
            .open(tr, &data, &cur_tree, &cur_cols)?;

        Ok(BatchedL0RecursiveProof {
            column_rounds,
            tile_evals,
            l0_successor_root,
            l0_openings,
            l0_rounds,
            tail_reductions,
            terminal: data,
            terminal_opening,
        })
    }

    /// Verifies a typed [`BatchedL0RecursiveProof`] fail-closed.
    pub fn verify(
        &self,
        tr: &mut Transcript512,
        proof: &BatchedL0RecursiveProof<F>,
    ) -> Result<(), VerifyError> {
        let limits = WireLimits::default();
        let bytes = proof.encode_compact(self, &limits)?;
        self.verify_encoded_compact(tr, &bytes, &limits)
    }

    /// Verifies a compact lossless batched recursive body (`g(1)`-omitted 31-bit packed rounds
    /// and terminal scalars, zero-header 31-bit Q44 openings with L0 zero-row omission, and
    /// parallel L0 Q44 authentication across tiles).
    pub fn verify_encoded_compact(
        &self,
        tr: &mut Transcript512,
        bytes: &[u8],
        limits: &WireLimits,
    ) -> Result<(), VerifyError> {
        check_size(bytes.len() as u64, limits)?;
        let geom = self.check_transcript_and_geometry(tr, limits)?;
        let mut cur = WireCursor::new(bytes);
        let t_count = self.tiles.len();

        // 1. Pre-absorption of ALL T tiles' statements strictly BEFORE any batching challenge.
        let stmt_digest = statement_digest(self);
        tr.absorb_digest(b"batched-l0-statement", &stmt_digest)?;

        // 2. Column-reduction sumcheck (T > 1) -> shared eq(r_col) + r_tile.
        let mut r_col = Vec::new();
        let mut r_tile = Vec::new();
        let (eq_tile, running_weights_0, value_0) = if t_count == 1 {
            (
                vec![F::ONE],
                self.tiles[0].running_weights.to_dense(),
                self.tiles[0].value,
            )
        } else {
            tr.begin_typed_claim_batch::<F>(t_count)?;
            for tile in self.tiles {
                tr.absorb_virtual_claim(b"batched-tile-v", tile.value)?;
            }
            let mut alphas = Vec::with_capacity(t_count);
            alphas.push(F::ONE);
            alphas.push(tr.squeeze_batch_rlc_challenge::<F>(b"batched-tile-alpha")?);
            for _ in 2..t_count {
                alphas.push(tr.squeeze_ext::<F>(ChallengePhase::Rlc, b"batched-tile-alpha")?);
            }
            let mut running = self
                .tiles
                .iter()
                .zip(&alphas)
                .fold(F::ZERO, |s, (tile, &a)| s + a * tile.value);
            r_col.reserve(geom.m_0 as usize);
            let mut rbuf = Vec::with_capacity(3 * F::WIRE_BYTES);
            for _ in 0..geom.m_0 as usize {
                let poly = unpack_compact_quad::<F>(&mut cur, running)?;
                rbuf.clear();
                for &v in &poly {
                    v.write_le_bytes(&mut rbuf);
                }
                tr.absorb_bytes(b"batched-col-sc-round", &rbuf)?;
                let r_j: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"batched-col-sc-chal")?;
                running = algebra::eval_round(poly, r_j);
                r_col.push(r_j);
            }
            let mut tile_evals = Vec::with_capacity(t_count);
            for _ in 0..t_count {
                tile_evals.push(unpack_ext_31::<F>(&mut cur)?);
            }
            let check_final = self
                .tiles
                .iter()
                .zip(&alphas)
                .zip(&tile_evals)
                .fold(F::ZERO, |s, ((tile, &a), &e)| {
                    s + a * e * tile.running_weights.eval_at_point(&r_col)
                });
            if check_final != running {
                return Err(VerifyError::SumcheckRoundConsistencyFailed {
                    round: geom.m_0 as usize,
                });
            }
            let evals_digest = hash_scalars(b"OBORO-BATCHED-L0-EVALS-V1", &tile_evals);
            tr.absorb_digest(b"batched-tile-evals", &evals_digest)?;
            let tile_bits = t_count.next_power_of_two().ilog2() as usize;
            r_tile.reserve(tile_bits);
            for _ in 0..tile_bits {
                r_tile.push(tr.squeeze_ext::<F>(ChallengePhase::Rlc, b"batched-tile-r-tile")?);
            }
            let eq_tile = algebra::row_equality(&r_tile)[..t_count].to_vec();
            let value_0 = tile_evals
                .iter()
                .zip(&eq_tile)
                .fold(F::ZERO, |s, (&e, &w)| s + e * w);
            (eq_tile, algebra::row_equality(&r_col), value_0)
        };

        // 3. Shared L0 barrier (NC-0630) + parallel compact Q44 verification across all T tiles.
        let l0_successor_root = cur.read_digest512()?;
        let l0_barrier =
            l0_barrier_digest(&stmt_digest, &l0_successor_root, value_0, &r_col, &r_tile);
        tr.absorb_pcs_level_root(0, b"batched-l0-successor", &l0_barrier)?;
        let draws_0 =
            tr.squeeze_query_indices(0, b"batched-l0-symbols", 1usize << geom.depth_0, geom.q_0)?;

        // Pre-slice every tile's compact Q44 segment cleanly in wire order.
        let first_cap = geom.l0_geoms[0].cap_depth;
        let shared_plan = Q44VerificationPlan::new(geom.depth_0 as u8, first_cap, &draws_0)?;
        let all_same_cap = geom.l0_geoms.iter().all(|g| g.cap_depth == first_cap);
        let mut tile_slices: Vec<&[u8]> = Vec::with_capacity(t_count);
        let mut extra_plans: Vec<Option<Q44VerificationPlan>> = Vec::with_capacity(t_count);
        for (tile, &g0) in self.tiles.iter().zip(&geom.l0_geoms) {
            let transmitted = match tile.l0_layout {
                Some(layout) => layout.validate(g0.active_rows)?,
                None => g0.active_rows as usize,
            };
            let (seg_bytes, custom_plan) = if all_same_cap || g0.cap_depth == first_cap {
                let n = g0.compact_bytes_for_plan(
                    &shared_plan,
                    transmitted,
                    limits,
                    Some(cur.remaining()),
                )?;
                (n, None)
            } else {
                let p = Q44VerificationPlan::new(g0.tree_depth, g0.cap_depth, &draws_0)?;
                let n =
                    g0.compact_bytes_for_plan(&p, transmitted, limits, Some(cur.remaining()))?;
                (n, Some(p))
            };
            tile_slices.push(cur.read_exact(seg_bytes)?);
            extra_plans.push(custom_plan);
        }

        let source_kind = self.source_kind;
        let verify_one_l0 = |t: usize| -> Result<Vec<F>, VerifyError> {
            let tile = &self.tiles[t];
            let g0 = geom.l0_geoms[t];
            let plan = extra_plans[t].as_ref().unwrap_or(&shared_plan);
            let bundle = Q44OpeningBundle::decode_slice_with_plan_compact(
                tile_slices[t],
                g0,
                plan,
                tile.l0_layout,
                limits,
            )?;
            let mut scratch = Q44VerificationScratch::default();
            plan.verify_segment(&bundle, g0, &tile.root, limits, &mut scratch)?;
            bundle
                .opened_columns
                .iter()
                .map(|col| fold_l0_column(source_kind, tile.row_weights, col))
                .collect()
        };

        let per_tile_symbols: Vec<Vec<F>> = if cfg!(miri) || t_count <= 1 {
            (0..t_count)
                .map(verify_one_l0)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let workers = std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min(t_count);
            let chunk = t_count.div_ceil(workers);
            let chunks: Vec<Result<Vec<Vec<F>>, VerifyError>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|w| {
                        let start = w * chunk;
                        let end = (start + chunk).min(t_count);
                        let f = &verify_one_l0;
                        scope.spawn(move || (start..end).map(f).collect::<Result<Vec<_>, _>>())
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect()
            });
            let mut all = Vec::with_capacity(t_count);
            for part in chunks {
                all.extend(part?);
            }
            all
        };

        let q_uniq = shared_plan.indices().len();
        let mut y_star = vec![F::ZERO; q_uniq];
        for (syms, &wt) in per_tile_symbols.iter().zip(&eq_tile) {
            for (dst, &s) in y_star.iter_mut().zip(syms) {
                *dst += wt * s;
            }
        }

        // 4. L0 -> L1 interlevel verification.
        let l1 = &self.tail_levels[0];
        let (mut sc_tr, betas_0) = tr.begin_pcs_interlevel(0, &y_star, l1.log_rows)?;
        let mut running = y_star
            .iter()
            .zip(&betas_0)
            .fold(value_0, |s, (&v, &b)| s + v * b);
        let mut point_1 = Vec::with_capacity(l1.log_rows as usize);
        for _ in 0..l1.log_rows as usize {
            let poly = unpack_compact_quad::<F>(&mut cur, running)?;
            let r = sc_tr.round(poly)?;
            running = algebra::eval_round(poly, r);
            point_1.push(r);
        }
        sc_tr.finish()?;
        let weights_1 = algebra::reduced_weights(
            geom.depth_0,
            &running_weights_0,
            shared_plan.indices(),
            &betas_0,
            &point_1,
        )?;
        let mut state = RunningClaim {
            root: l0_successor_root,
            rows: Cow::Owned(algebra::row_equality(&point_1)),
            weights: Cow::Owned(weights_1),
            value: running,
        };

        // 5. Shared tail L1 -> L2 -> ... -> L_k verification.
        let mut scratch = Q44VerificationScratch::default();
        for i in 0..self.tail_levels.len() - 1 {
            let pred = &self.tail_levels[i];
            let succ = &self.tail_levels[i + 1];
            let g_pred = geom.tail_geoms[i];
            let next_root = cur.read_digest512()?;
            let barrier = tail_barrier_digest(&stmt_digest, pred.level, &state, &next_root);
            tr.absorb_pcs_level_root(pred.level, b"batched-tail-successor", &barrier)?;
            let draws = tr.squeeze_query_indices(
                pred.level,
                b"batched-tail-symbols",
                1usize << g_pred.tree_depth,
                pred.q_queries,
            )?;
            let (opening, plan) =
                Q44OpeningBundle::decode_planned_compact(&mut cur, g_pred, &draws, None, limits)?;
            plan.verify_segment(&opening, g_pred, &state.root, limits, &mut scratch)?;
            let symbols = state.symbols(SourceKind::Extension, &opening)?;
            let (mut sc_tr, betas) =
                tr.begin_pcs_interlevel(pred.level, &symbols, succ.log_rows)?;
            let mut running = symbols
                .iter()
                .zip(&betas)
                .fold(state.value, |s, (&v, &b)| s + v * b);
            let mut pt = Vec::with_capacity(succ.log_rows as usize);
            for _ in 0..succ.log_rows as usize {
                let poly = unpack_compact_quad::<F>(&mut cur, running)?;
                let r = sc_tr.round(poly)?;
                running = algebra::eval_round(poly, r);
                pt.push(r);
            }
            sc_tr.finish()?;
            let w = algebra::reduced_weights(
                u32::from(g_pred.tree_depth),
                &state.weights,
                plan.indices(),
                &betas,
                &pt,
            )?;
            state.root = next_root;
            state.rows = Cow::Owned(algebra::row_equality(&pt));
            state.weights = Cow::Owned(w);
            state.value = running;
        }

        // 6. Terminal check on final tail tree (31-bit packed coefficients + compact Q44).
        let last_idx = self.tail_levels.len() - 1;
        let last = &self.tail_levels[last_idx];
        let term_len = 1usize << last.log_cols;
        let mut terminal = Vec::with_capacity(term_len);
        for _ in 0..term_len {
            terminal.push(unpack_ext_31::<F>(&mut cur)?);
        }
        state
            .terminal(last, self.tail_source_ids[last_idx])
            .verify_with_opening(tr, &terminal, limits, |g, draws| {
                let (bundle, plan) =
                    Q44OpeningBundle::decode_planned_compact(&mut cur, g, draws, None, limits)?;
                Ok((Cow::Owned(bundle), plan))
            })?;
        cur.ensure_empty(None)?;
        Ok(())
    }
}

impl<F: ExtensionField> BatchedL0RecursiveProof<F> {
    /// Appends the canonical compact lossless encoding (`g(1)`-omitted 31-bit packed rounds &
    /// terminal scalars, zero-header 31-bit Q44 openings with L0 zero-row omission) into `out`.
    pub fn encode_compact_into(
        &self,
        claim: &BatchedL0RecursiveClaim<'_, F>,
        limits: &WireLimits,
        out: &mut Vec<u8>,
    ) -> Result<(), VerifyError> {
        let geom = validate_batched_geometries(claim, limits)?;
        let t_count = claim.tiles.len();
        let last = claim.tail_levels.last().expect("nonempty tail");
        let expected_col_rounds = if t_count > 1 { geom.m_0 as usize } else { 0 };
        let expected_evals = if t_count > 1 { t_count } else { 0 };
        if self.column_rounds.len() != expected_col_rounds
            || self.tile_evals.len() != expected_evals
            || self.l0_openings.len() != t_count
            || self.l0_rounds.len() != claim.tail_levels[0].log_rows as usize
            || self.tail_reductions.len() != claim.tail_levels.len() - 1
            || self.terminal.len() != 1usize << last.log_cols
        {
            return Err(invalid(
                "batched recursive proof dimensions differ from claim",
            ));
        }

        let packed_f = packed_ext_wire_bytes::<F>() as u64;
        let mut total_bytes: u64 = (expected_col_rounds as u64 * 2 + expected_evals as u64)
            * packed_f
            + 64
            + self.l0_rounds.len() as u64 * 2 * packed_f
            + self.terminal.len() as u64 * packed_f;

        for ((opening, tile), &g0) in self.l0_openings.iter().zip(claim.tiles).zip(&geom.l0_geoms) {
            if Q44SegmentGeometry::from_bundle(opening) != g0 {
                return Err(invalid("batched L0 opening metadata differs from claim"));
            }
            total_bytes = total_bytes
                .saturating_add(opening.compact_structural_bytes(tile.l0_layout, limits)? as u64);
        }
        for (i, r) in self.tail_reductions.iter().enumerate() {
            if r.rounds.len() != claim.tail_levels[i + 1].log_rows as usize {
                return Err(invalid("batched tail round count differs from schedule"));
            }
            if Q44SegmentGeometry::from_bundle(&r.predecessor_opening) != geom.tail_geoms[i] {
                return Err(invalid(
                    "batched tail opening metadata differs from schedule",
                ));
            }
            total_bytes = total_bytes
                .saturating_add(64)
                .saturating_add(r.rounds.len() as u64 * 2 * packed_f)
                .saturating_add(
                    r.predecessor_opening
                        .compact_structural_bytes(None, limits)? as u64,
                );
        }
        let last_g = *geom.tail_geoms.last().expect("nonempty tail");
        if Q44SegmentGeometry::from_bundle(&self.terminal_opening) != last_g {
            return Err(invalid(
                "batched terminal opening metadata differs from schedule",
            ));
        }
        total_bytes = total_bytes.saturating_add(
            self.terminal_opening
                .compact_structural_bytes(None, limits)? as u64,
        );
        let needed = check_size(total_bytes, limits)?;

        let start = out.len();
        out.reserve(needed);
        for &round in &self.column_rounds {
            pack_compact_quad(round, round[0] + round[1], out)?;
        }
        for &e in &self.tile_evals {
            pack_ext_31(e, out);
        }
        out.extend_from_slice(&self.l0_successor_root);
        for (opening, tile) in self.l0_openings.iter().zip(claim.tiles) {
            opening.write_segment_compact(tile.l0_layout, out);
        }
        for &round in &self.l0_rounds {
            pack_compact_quad(round, round[0] + round[1], out)?;
        }
        for r in &self.tail_reductions {
            out.extend_from_slice(&r.successor_root);
            r.predecessor_opening.write_segment_compact(None, out);
            for &round in &r.rounds {
                pack_compact_quad(round, round[0] + round[1], out)?;
            }
        }
        for &v in &self.terminal {
            pack_ext_31(v, out);
        }
        self.terminal_opening.write_segment_compact(None, out);
        debug_assert_eq!(out.len() - start, needed);
        Ok(())
    }

    /// Encodes into a fresh canonical compact byte buffer.
    pub fn encode_compact(
        &self,
        claim: &BatchedL0RecursiveClaim<'_, F>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, VerifyError> {
        let mut out = Vec::new();
        self.encode_compact_into(claim, limits, &mut out)?;
        Ok(out)
    }
}

/// Expose internal helper for `BatchedL0RecursiveClaim` unit tests.
#[cfg(test)]
pub(crate) fn encode_m31_rows_for_test<F: ExtensionField>(
    log_domain: u32,
    width: usize,
    data: &[F],
) -> Result<Vec<Vec<M31>>, VerifyError> {
    let mut cols = encode_rows(log_domain, width, data)?;
    for col in &mut cols {
        *col = col.chunks_exact(F::DEGREE).map(|limbs| limbs[0]).collect();
    }
    Ok(cols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::udr::{optimal_q44_cap_depth, optimal_recursive_tail_schedule, PcsQuerySchedule};
    use oboro_core::{ArithmeticProfile, Ext12M31, Ext16M31, ObroHeader};

    fn profile<F: ExtensionField>() -> ArithmeticProfile {
        if F::DEGREE == 12 {
            ArithmeticProfile::ExactCqis12M31WorldB
        } else {
            ArithmeticProfile::ExactCqis16M31Td
        }
    }

    fn make_tile_m31<F: ExtensionField>(
        seed: u32,
        log_rows: u32,
        m_0: u32,
        b_0: u32,
        source_id: u32,
        layout: Option<CompactL0Layout>,
    ) -> (Vec<F>, SaltedMerkleTree512, Vec<Vec<M31>>) {
        let rows = 1usize << log_rows;
        let cols = 1usize << m_0;
        let mut data = vec![F::ZERO; rows * cols];
        for r in 0..rows {
            let occupied = match layout {
                None => true,
                Some(l) => {
                    (r / l.high_stride) < l.logical_digits && (r % l.high_stride) < l.occupied_high
                }
            };
            if occupied {
                for c in 0..cols {
                    let v = ((seed as usize * 31 + r * 17 + c * 7 + 3) % 97) as i64 - 48;
                    data[r * cols + c] = F::from_i64(v);
                }
            }
        }
        let encoded = encode_m31_rows_for_test(m_0 + b_0, cols, &data).unwrap();
        let salts = vec![[seed as u8; 64]; encoded.len()];
        let tree = SaltedMerkleTree512::build(source_id, &encoded, salts).unwrap();
        (data, tree, encoded)
    }

    fn run_batched_roundtrip<F: ExtensionField>(
        t_count: usize,
        l0_mode: L0CodewordMode,
        use_rank1: bool,
    ) {
        let m_0 = 4u32;
        let b_0 = 2u32;
        let q_0 =
            PcsQuerySchedule::policy3_queries_for_mode(1 << m_0, 1 << (m_0 + b_0), 372, l0_mode)
                .unwrap();
        let tail_levels = optimal_recursive_tail_schedule::<F>(m_0, 2, 368).unwrap();
        let tail_ids: Vec<u32> = (100..100 + tail_levels.len() as u32).collect();
        let col_len = 1usize << m_0;

        let mut trees = Vec::new();
        let mut col_tables = Vec::new();
        let mut row_weights_list = Vec::new();
        let mut folded_list = Vec::new();
        let mut dense_ws = Vec::new();
        let mut rank1_outers = Vec::new();
        let mut rank1_inners = Vec::new();
        let mut values = Vec::new();
        let mut l0_specs = Vec::new();
        let mut layouts = Vec::new();

        for t in 0..t_count {
            let log_rows = if t % 2 == 0 { 2u32 } else { 3u32 };
            let layout = if log_rows == 3 {
                Some(CompactL0Layout {
                    logical_digits: 3,
                    high_stride: 2,
                    occupied_high: 1,
                })
            } else {
                None
            };
            let (data, tree, cols) =
                make_tile_m31::<F>((t + 1) as u32, log_rows, m_0, b_0, 10 + t as u32, layout);
            let rw: Vec<F> = (0..(1usize << log_rows))
                .map(|r| F::from_i64((t as i64 + 1) * 5 + r as i64 + 1))
                .collect();
            let mut folded = vec![F::ZERO; col_len];
            for (r, &w) in rw.iter().enumerate() {
                for c in 0..col_len {
                    folded[c] += data[r * col_len + c] * w;
                }
            }
            let outer: Vec<F> = (0..4)
                .map(|h| F::from_i64((t as i64 + 2) * (h as i64 + 1) - 3))
                .collect();
            let inner: Vec<F> = (0..4)
                .map(|l| F::from_i64((t as i64 + 1) * 7 + l as i64 * 3 + 1))
                .collect();
            let mut dense = vec![F::ZERO; col_len];
            F::outer_product_into(&outer, &inner, &mut dense);
            let val = F::dot(&folded, &dense);
            l0_specs.push(LigeritoLevelSpec {
                level: 0,
                log_rows,
                log_cols: m_0,
                blowup_bits: b_0,
                q_queries: q_0,
                cap_depth: optimal_q44_cap_depth(m_0 + b_0),
            });
            trees.push(tree);
            col_tables.push(cols);
            row_weights_list.push(rw);
            folded_list.push(folded);
            dense_ws.push(dense);
            rank1_outers.push(outer);
            rank1_inners.push(inner);
            values.push(val);
            layouts.push(layout);
        }

        let tiles: Vec<BatchedL0TileClaim<'_, F>> = (0..t_count)
            .map(|t| BatchedL0TileClaim {
                source_id: 10 + t as u32,
                level0: l0_specs[t].clone(),
                root: trees[t].root(),
                context_digest: [(t + 0x20) as u8; 64],
                row_weights: &row_weights_list[t],
                running_weights: if use_rank1 {
                    RunningWeights::Rank1 {
                        outer: &rank1_outers[t],
                        inner: &rank1_inners[t],
                    }
                } else {
                    RunningWeights::Dense(&dense_ws[t])
                },
                value: values[t],
                l0_layout: layouts[t],
            })
            .collect();

        let claim = BatchedL0RecursiveClaim {
            l0_mode,
            source_kind: SourceKind::M31,
            tiles: &tiles,
            tail_levels: &tail_levels,
            tail_source_ids: &tail_ids,
        };
        let init_tr = || {
            let mut tr = Transcript512::new(b"batched-l0-test");
            tr.absorb_wire_header(
                &ObroHeader::new(
                    profile::<F>(),
                    RegimeFlags::from_bits_checked(0).unwrap(),
                    0,
                )
                .encode(),
            )
            .unwrap();
            for tree in &trees {
                tr.absorb_phase1_root(b"tile", &tree.root()).unwrap();
            }
            tr
        };
        let folded_refs: Vec<&[F]> = folded_list.iter().map(Vec::as_slice).collect();
        let tree_refs: Vec<&SaltedMerkleTree512> = trees.iter().collect();
        let col_refs: Vec<&[Vec<M31>]> = col_tables.iter().map(Vec::as_slice).collect();
        let tail_salts: Vec<Vec<[u8; 64]>> = tail_levels
            .iter()
            .enumerate()
            .map(|(i, l)| vec![[(i + 7) as u8; 64]; 1usize << (l.log_cols + l.blowup_bits)])
            .collect();

        let mut p_tr = init_tr();
        let proof = claim
            .open_with_encoder(
                &mut p_tr,
                &folded_refs,
                &tree_refs,
                &col_refs,
                tail_salts,
                encode_rows,
            )
            .unwrap();
        let limits = WireLimits::default();
        let bytes = proof.encode_compact(&claim, &limits).unwrap();
        let mut v_tr = init_tr();
        claim
            .verify_encoded_compact(&mut v_tr, &bytes, &limits)
            .unwrap();

        // Cross-mode replay must fail closed!
        let flipped_mode = match l0_mode {
            L0CodewordMode::Uncertified => L0CodewordMode::RegisteredExactCodeword,
            L0CodewordMode::RegisteredExactCodeword => L0CodewordMode::Uncertified,
        };
        let flipped_claim = BatchedL0RecursiveClaim {
            l0_mode: flipped_mode,
            ..claim
        };
        assert!(flipped_claim
            .verify_encoded_compact(&mut init_tr(), &bytes, &limits)
            .is_err());

        // Flipping any byte of the encoded proof rejects fail-closed.
        for pos in [0, bytes.len() / 2, bytes.len() - 1] {
            let mut tampered = bytes.clone();
            tampered[pos] ^= 1;
            assert!(
                claim
                    .verify_encoded_compact(&mut init_tr(), &tampered, &limits)
                    .is_err(),
                "accepted mutation at offset {pos}"
            );
        }
    }

    #[test]
    fn batched_l0_roundtrips_for_single_and_multi_tile_in_both_fields_and_modes() {
        run_batched_roundtrip::<Ext16M31>(1, L0CodewordMode::RegisteredExactCodeword, true);
        run_batched_roundtrip::<Ext16M31>(4, L0CodewordMode::RegisteredExactCodeword, true);
        run_batched_roundtrip::<Ext16M31>(4, L0CodewordMode::Uncertified, false);
        run_batched_roundtrip::<Ext12M31>(3, L0CodewordMode::RegisteredExactCodeword, true);
    }

    #[test]
    fn rank1_and_dense_running_weights_produce_identical_column_sumcheck_rounds() {
        type F = Ext16M31;
        let u: Vec<F> = (0..16).map(|i| F::from_i64(i * 3 - 7)).collect();
        let outer: Vec<F> = (0..4).map(|h| F::from_i64(h * 5 + 1)).collect();
        let inner: Vec<F> = (0..4).map(|l| F::from_i64(l * 11 - 2)).collect();
        let mut dense = vec![F::ZERO; 16];
        F::outer_product_into(&outer, &inner, &mut dense);
        let alpha = F::from_i64(13);

        let mut st_r1 = TileColState::new(
            &u,
            RunningWeights::Rank1 {
                outer: &outer,
                inner: &inner,
            },
        );
        let mut st_dn = TileColState::new(&u, RunningWeights::Dense(&dense));
        let chals = [
            F::from_i64(2),
            F::from_i64(5),
            F::from_i64(9),
            F::from_i64(17),
        ];
        for &r in &chals {
            assert_eq!(st_r1.round_poly(alpha), st_dn.round_poly(alpha));
            st_r1.fold(r);
            st_dn.fold(r);
        }
        assert_eq!(st_r1.final_u(), st_dn.final_u());
        assert_eq!(
            RunningWeights::Rank1 {
                outer: &outer,
                inner: &inner
            }
            .eval_at_point(&chals),
            RunningWeights::Dense(&dense).eval_at_point(&chals)
        );
    }
}
