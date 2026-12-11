//! RFC-0015 Stage B v3: Single-Scalar (`p_rs`-Only) Pushforward Committed-Output BF16 Rounding.
//!
//! Collapses Stage B's `4` `Ext16M31` pushforward scalars per active `(grid_id, bf16_word)` key
//! `(p_r, p_rs, p_ts, p_lut)` down to **ONE** scalar `p_rs[k] = sum_{x < live, key(x)=k} eq(r_idx, x) * eq(s*, x)`
//! (`4.00x` pushforward field-element reduction, zero soundness relaxation):
//!
//! 1. **Eliminates `p_r`**: Moves `H_L(x) = MLE(i -> [i < live] * eq(r_idx, i) * L_z(i))` directly
//!    inside the unified degree-3 sumcheck `G_v3(x)` (starting claim `V_W`, not `V_W - V_L`),
//!    so `H_L(s*) = sum_k p_rs[k] * L_z(k)`.
//! 2. **Eliminates `p_ts`**: Unifies `tau = r_idx` (`W_wit` and registered weights/activations are
//!    committed strictly before `(r_idx, z)`, and `rho` is squeezed strictly after `V_W`), so
//!    `eq(tau, x) * eq(s*, x) == eq(r_idx, x) * eq(s*, x)` identically.
//! 3. **Eliminates `p_lut`**: Commits `g_top = (m_top - 1) - d_top` as one additional `M31` column
//!    in `W_wit` (right before `y_words`, keeping `y_col_index = committed_column_count() - 1`),
//!    range-checks `g_top` directly in `range_16`, and enforces
//!    `rho^5 * (eq(r_idx, x) * (g_top(x) + d_top(x)) - H_mtopm1(x)) = 0` inside `G_v3(x)`, where
//!    `|g_top + d_top - (m_top - 1)| <= 131,070 << HALF_M31` (`Z`-faithful) and
//!    `H_mtopm1(s*) = sum_k p_rs[k] * (m_top(k) - 1)`.
//! 4. **Padded-row isolation (`lambda_pad`)**: Absorbs `pushforward_root` strictly before squeezing
//!    `(lambda_pad, alpha_cell)` so padded rows `idx in live_rows..padded_rows` carry an independent
//!    challenge `lambda_pad` checked against `(lambda_pad * padded_wt) / alpha_cell` at `key = 0`.

use crate::IrError;
use oboro_core::{
    check_integer_span, ChallengePhase, Ext16M31 as F, ExtensionField, Sha512, Transcript512, M31,
};
use std::collections::BTreeMap;

use super::cell::{
    bf16_rounding_cell, cc_workers, invalid, CarryCollapseWitness, CarryRegime, CellBoundaryMode,
    MAX_M_TOP, RANGE14_TABLE_LEN, RANGE16_TABLE_LEN,
};
use super::stage_b::{
    absorb_stage_b_claims_and_squeeze_rlcs, eval_prefix_eq2, eval_prefix_eq3,
    prove_weighted_fraction_tree, StageBGridSchedule, StageBOpeningClaim, StageBWitness,
};
use super::sumcheck::{
    absorb_rounding_geometry, build_eq_table_lsb, carry_bias_constant, decode_sparse_mu,
    encode_sparse_mu, eq_bit, eval_committed_cols_with_eq, eval_cubic, eval_eq_point,
    eval_range14_leaf_mle, eval_table_fraction_sum, expand_eq_lsb_from_hi, hash_mu_stack,
    interp023, interp023_m31, powers, prove_fraction_tree_padded, reject_table_pole,
    run_multipoint_fold_sumcheck, scalars_bytes, scale_pair_parallel, FoldPoint, FractionPair,
    RangeLookupGkrProof,
};

/// Worst-case integer magnitude of `g_top + d_top - (m_top - 1)` over enforced `range_16` bounds:
/// `g_top, d_top in [0, 65_535]`, `m_top - 1 in [0, MAX_M_TOP - 1]`.
pub const G_TOP_RELATION_MAX_SPAN: i128 = 2 * 65_535;

/// One sparse single-scalar pushforward entry for Stage B v3 (`4 -> 1` collapse):
/// `key = (grid_id << 16) | bf16_word` (strictly finite BF16 word, strictly ascending keys)
/// and `p_rs = sum_{x < live, key(x) == key} eq(r_idx, x) * eq(s*, x)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageBCompactPushforwardEntry {
    pub key: u32,
    pub p_rs: F,
}

/// Stage B v3 witness committing `g_top = (m_top - 1) - d_top` right before `y_words` so
/// `y_col_index == committed_column_count() - 1` stays compatible with downstream `OBRL`/`OBRU`/`OBRP`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBCompactWitness {
    pub inner: CarryCollapseWitness,
    /// Committed `g_top[i] = (m_top[i] - 1) - d_top[i]` in `[0, 65_535]` (`0` on padded rows).
    pub g_top: Vec<M31>,
    /// Committed finite BF16 words (`0..65_536` in `M31`, `0` on padded rows).
    pub y_words: Vec<M31>,
    /// Public per-row grid ID (`0..unique_grids.len()`, `0` on padded rows).
    pub grid_ids: Vec<u8>,
    /// Combined `range_16` multiplicity histogram covering `q_lo`, `d_top`, `g_top`, `y_words`,
    /// and power-of-two column padding.
    pub mu_16: Vec<M31>,
}

impl StageBCompactWitness {
    /// Builds a Stage B v3 witness from an honest `CarryCollapseWitness`, served finite BF16 words,
    /// and the public `StageBGridSchedule`.
    pub fn new(
        inner: CarryCollapseWitness,
        served_words: &[u16],
        schedule: &StageBGridSchedule,
    ) -> Result<Self, IrError> {
        check_integer_span(G_TOP_RELATION_MAX_SPAN)
            .map_err(|_| invalid("Stage B v3 g_top span exceeds HALF_M31"))?;
        schedule.validate()?;
        if served_words.len() != inner.live_rows || schedule.live_rows()? != inner.live_rows {
            return Err(invalid(
                "Stage B v3 witness served_words or schedule length mismatch",
            ));
        }
        let mut y_words = vec![M31::ZERO; inner.padded_rows];
        for (dst, &w) in y_words.iter_mut().zip(served_words) {
            if (w & 0x7F80) == 0x7F80 {
                return Err(invalid(
                    "non-finite BF16 word rejected in Stage B v3 witness",
                ));
            }
            *dst = M31::new(u32::from(w));
        }
        let mut g_top = Vec::with_capacity(inner.padded_rows);
        for (cell, &dt) in inner.cells.iter().zip(&inner.d_top) {
            if cell.m_top == 0 || cell.m_top > MAX_M_TOP || dt.value() >= cell.m_top {
                return Err(invalid("Stage B v3 g_top underflow or invalid m_top"));
            }
            g_top.push(M31::new(cell.m_top - 1 - dt.value()));
        }
        let grid_ids = schedule.expand_grid_ids(inner.padded_rows)?;
        let mu_16 = StageBWitness::build_mu_16(&inner, &y_words)?;
        Ok(Self {
            inner,
            g_top,
            y_words,
            grid_ids,
            mu_16,
        })
    }

    /// Builds the power-of-two padded `range_16` query vector containing `q_lo`, `d_top`,
    /// committed `g_top`, and committed `y_words`.
    pub fn build_range16_queries(&self) -> Result<Vec<M31>, IrError> {
        let num_carries = self.inner.num_carries();
        let sb_cols = num_carries + 3;
        let sb_pow2 = sb_cols.next_power_of_two();
        let total = sb_pow2
            .checked_mul(self.inner.padded_rows)
            .ok_or_else(|| invalid("Stage B v3 range_16 query vector overflow"))?;
        if total > super::cell::MAX_LOOKUP_PARTITION_SIZE {
            return Err(invalid(
                "Stage B v3 range_16 lookup partition exceeds 2^27 cap",
            ));
        }
        let mut queries = vec![M31::ZERO; total];
        let mut offset = 0usize;
        for col in &self.inner.q_lo {
            queries[offset..offset + self.inner.padded_rows].copy_from_slice(col);
            offset += self.inner.padded_rows;
        }
        queries[offset..offset + self.inner.padded_rows].copy_from_slice(&self.inner.d_top);
        offset += self.inner.padded_rows;
        queries[offset..offset + self.inner.padded_rows].copy_from_slice(&self.g_top);
        offset += self.inner.padded_rows;
        queries[offset..offset + self.inner.padded_rows].copy_from_slice(&self.y_words);
        Ok(queries)
    }

    /// Total committed `M31` columns in `W_wit` (`inner.committed_column_count() + 2`).
    pub fn committed_column_count(&self) -> usize {
        self.inner.committed_column_count() + 2
    }

    /// Zero-based index of committed `g_top` inside `W_wit`.
    pub fn g_top_col_index(&self) -> usize {
        self.inner.committed_column_count()
    }

    /// Zero-based index of committed `y_words` inside `W_wit` (always the last column).
    pub fn y_col_index(&self) -> usize {
        self.inner.committed_column_count() + 1
    }

    /// All committed `M31` witness columns in canonical order: `[inner_cols..., g_top, y_words]`.
    pub fn committed_columns(&self) -> Vec<&[M31]> {
        let mut cols = self.inner.committed_columns();
        cols.push(&self.g_top);
        cols.push(&self.y_words);
        cols
    }
}

/// One `g(1)`-omitted binary fraction-tree GKR layer (`[g(0), g(2), g(3)]` per cubic round).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactGkrLayerProof {
    pub rounds: Vec<[F; 3]>,
    pub children: [FractionPair; 2],
}

/// Complete `g(1)`-omitted binary fraction-tree GKR proof (bit-identical `Transcript512` replay).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactGkrProof {
    pub root: FractionPair,
    pub layers: Vec<CompactGkrLayerProof>,
}

impl CompactGkrProof {
    pub fn from_full(full: &RangeLookupGkrProof) -> Self {
        Self {
            root: full.root,
            layers: full
                .layers
                .iter()
                .map(|l| CompactGkrLayerProof {
                    rounds: l.rounds.iter().map(|r| [r[0], r[2], r[3]]).collect(),
                    children: l.children,
                })
                .collect(),
        }
    }
}

/// Verifies a `g(1)`-omitted binary fraction-tree GKR proof against `table_sum` with bit-identical
/// `Transcript512` replay to `verify_fraction_tree`.
fn verify_compact_fraction_tree(
    tr: &mut Transcript512,
    label: &[u8],
    query_len: usize,
    table_sum: F,
    proof: &CompactGkrProof,
) -> Result<(Vec<F>, FractionPair), IrError> {
    if query_len == 0 || !query_len.is_power_of_two() {
        return Err(invalid("fraction tree query length must be a power of two"));
    }
    let depth = query_len.ilog2() as usize;
    if proof.layers.len() != depth {
        return Err(invalid("fraction tree depth mismatch"));
    }
    if proof.root.den == F::ZERO || proof.root.num != table_sum * proof.root.den {
        return Err(IrError::InvalidLookup {
            reason: "range lookup fraction root disagrees with multiplicity histogram",
        });
    }
    tr.absorb_bytes(label, &scalars_bytes([proof.root.num, proof.root.den]))?;

    let mut point_lsb: Vec<F> = Vec::with_capacity(depth);
    let mut parent = proof.root;

    for (d, layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len() != d {
            return Err(invalid("fraction GKR layer round count mismatch"));
        }
        let next_point = if d == 0 {
            if layer.children[0].join(layer.children[1]) != parent {
                return Err(invalid("fraction tree root join mismatch"));
            }
            Vec::new()
        } else {
            tr.absorb_bytes(
                b"rfc0015-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
            let mut claim = parent.combine(eta);
            let mut eq_acc = F::ONE;
            let mut next_pt = Vec::with_capacity(d);
            for (&target, &cmsg) in point_lsb.iter().zip(&layer.rounds) {
                let msg = [cmsg[0], claim - cmsg[0], cmsg[1], cmsg[2]];
                tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                claim = eval_cubic(msg, r);
                eq_acc *= eq_bit(target, r);
                next_pt.push(r);
            }
            let expected = eq_acc * layer.children[0].join(layer.children[1]).combine(eta);
            if claim != expected {
                return Err(invalid("fraction GKR terminal gate mismatch"));
            }
            next_pt
        };

        tr.absorb_bytes(
            b"rfc0015-gkr-children",
            &scalars_bytes([
                layer.children[0].num,
                layer.children[0].den,
                layer.children[1].num,
                layer.children[1].den,
            ]),
        )?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-branch")?;
        let mut next_full = Vec::with_capacity(d + 1);
        next_full.push(branch);
        next_full.extend_from_slice(&next_point);
        point_lsb = next_full;
        parent = layer.children[0].mix(layer.children[1], branch);
    }

    Ok((point_lsb, parent))
}

/// Complete Stage B v3 single-scalar-pushforward committed BF16 rounding proof (with `g(1)`-omitted
/// unified, GKR, and multi-point fold rounds).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBCompactRoundingProof {
    pub live_rows: usize,
    pub k_width: usize,
    pub regime: CarryRegime,
    pub carry_depth: usize,
    pub u_limbs: usize,
    pub wit_root: [u8; 64],
    pub mu_stack_root: [u8; 64],
    pub pushforward_root: [u8; 64],
    pub mu_16_sparse: Vec<(u16, u32)>,
    pub mu_14_sparse: Vec<(u16, u32)>,
    pub pushforwards: Vec<StageBCompactPushforwardEntry>,
    /// `g(1)`-omitted cubic rounds `[g(0), g(2), g(3)]`.
    pub unified_rounds: Vec<[F; 3]>,
    pub col_evals_at_s: Vec<F>,
    pub range16_gkr: CompactGkrProof,
    pub col_evals_at_lut16: Vec<F>,
    pub cell_lut_gkr: CompactGkrProof,
    pub col_evals_at_cell: Vec<F>,
    pub range14_gkr: Option<CompactGkrProof>,
    pub col_evals_at_lut14: Vec<F>,
    /// `g(1)`-omitted quadratic rounds `[g(0), g(2)]`.
    pub fold_rounds: Vec<[F; 2]>,
}

/// Oracle evaluations reconstructed solely from single-scalar `p_rs[k]` pushforwards at `s*`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CompactCellMleEvals {
    h_l: F,
    eq_live: F,
    h_dtop: F,
    h_aux: F,
    h_co: F,
    h_cc: F,
    h_oo: F,
    h_ge_u: Vec<F>,
    h_lt_u: Vec<F>,
    h_mtopm1: F,
}

/// Canonical SHA-512 digest binding unique `(e0, s_p)` grids and all sparse Stage B v3
/// single-scalar `p_rs` pushforward entries strictly before squeezing `(lambda_pad, alpha_cell)`.
pub fn hash_stage_b_compact_pushforwards(
    unique_grids: &[(i32, usize)],
    entries: &[StageBCompactPushforwardEntry],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-rfc0015-stage-b-pushforward-v3");
    h.update(&(unique_grids.len() as u32).to_le_bytes());
    for &(e0, s_p) in unique_grids {
        h.update(&e0.to_le_bytes());
        h.update(&(s_p as u32).to_le_bytes());
    }
    h.update(&(entries.len() as u32).to_le_bytes());
    let mut buf = Vec::with_capacity(4096);
    for e in entries {
        if buf.len() + 4 + F::WIRE_BYTES > 4096 {
            h.update(&buf);
            buf.clear();
        }
        buf.extend_from_slice(&e.key.to_le_bytes());
        e.p_rs.write_le_bytes(&mut buf);
    }
    if !buf.is_empty() {
        h.update(&buf);
    }
    h.finalize()
}

/// Validates strictly ascending finite keys in `entries` and reconstructs all 10 oracle
/// evaluations at `(r_idx, s_star, z)` exclusively from `p_rs` + `padded_wt`.
#[allow(clippy::too_many_arguments)]
fn eval_compact_cell_mles_from_pushforwards(
    entries: &[StageBCompactPushforwardEntry],
    unique_grids: &[(i32, usize)],
    k_width: usize,
    u_limbs: usize,
    carry_depth: usize,
    z: F,
    padded_wt: F,
) -> Result<CompactCellMleEvals, IrError> {
    if entries.is_empty() {
        return Err(invalid("empty Stage B v3 pushforward table"));
    }
    let mut prev_key: Option<u32> = None;
    for e in entries {
        if prev_key.is_some_and(|p| e.key <= p) {
            return Err(invalid(
                "Stage B v3 pushforward keys not strictly ascending",
            ));
        }
        prev_key = Some(e.key);
        let grid_id = (e.key >> 16) as usize;
        let word = (e.key & 0xFFFF) as u16;
        if grid_id >= unique_grids.len() || (word & 0x7F80) == 0x7F80 {
            return Err(IrError::InvalidLookup {
                reason: "non-finite BF16 or out-of-range grid key in Stage B v3 pushforward",
            });
        }
    }

    struct Acc {
        bucket_l: Vec<F>,
        bucket_dtop: Vec<F>,
        bucket_aux: Vec<F>,
        bucket_utop: Vec<F>,
        eq_live: F,
        h_co: F,
        h_cc: F,
        h_oo: F,
        h_mtopm1: F,
    }
    let eval_chunk = |slice: &[StageBCompactPushforwardEntry]| -> Result<Acc, IrError> {
        let mut acc = Acc {
            bucket_l: vec![F::ZERO; carry_depth],
            bucket_dtop: vec![F::ZERO; u_limbs + 1],
            bucket_aux: vec![F::ZERO; u_limbs + 1],
            bucket_utop: vec![F::ZERO; u_limbs + 1],
            eq_live: F::ZERO,
            h_co: F::ZERO,
            h_cc: F::ZERO,
            h_oo: F::ZERO,
            h_mtopm1: F::ZERO,
        };
        for e in slice {
            let grid_id = (e.key >> 16) as usize;
            let word = (e.key & 0xFFFF) as u16;
            let (e0, s_p) = unique_grids[grid_id];
            let cell = bf16_rounding_cell(word, e0, k_width, s_p)?;
            if cell.u_top > u_limbs
                || cell.m_top == 0
                || cell.m_top > MAX_M_TOP
                || cell.l_max_index() >= carry_depth
                || 2 * cell.u_top >= carry_depth
            {
                return Err(invalid(
                    "Stage B v3 BF16 cell exceeds declared carry or residual depth",
                ));
            }
            let p = e.p_rs;
            acc.eq_live += p;
            acc.bucket_dtop[cell.u_top] += p;
            acc.bucket_utop[cell.u_top] += p;
            if cell.m_top > 1 {
                acc.h_mtopm1 += p.scale_m31(M31::new(cell.m_top - 1));
            }
            for off in 0..3 {
                let digit = cell.l_digits[off];
                if digit != 0 {
                    acc.bucket_l[cell.l_start + off] +=
                        p.scale_m31(M31::from_i64(i64::from(digit)));
                }
            }
            match cell.mode {
                CellBoundaryMode::ClosedClosed => {
                    acc.h_cc += p;
                    acc.bucket_aux[cell.u_top] += p.scale_m31(M31::new(cell.m_top));
                }
                CellBoundaryMode::OpenOpen => {
                    acc.h_oo += p;
                }
                CellBoundaryMode::ClosedOpen => {
                    acc.h_co += p;
                }
            }
        }
        Ok(acc)
    };

    let workers = cc_workers(entries.len(), 512);
    let Acc {
        bucket_l,
        bucket_dtop,
        bucket_aux,
        mut bucket_utop,
        eq_live,
        mut h_co,
        h_cc,
        h_oo,
        h_mtopm1,
    } = if workers <= 1 {
        eval_chunk(entries)?
    } else {
        let chunk = entries.len().div_ceil(workers);
        let parts: Vec<Acc> = std::thread::scope(|scope| {
            let handles: Vec<_> = entries
                .chunks(chunk)
                .map(|c| scope.spawn(move || eval_chunk(c)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut merged = Acc {
            bucket_l: vec![F::ZERO; carry_depth],
            bucket_dtop: vec![F::ZERO; u_limbs + 1],
            bucket_aux: vec![F::ZERO; u_limbs + 1],
            bucket_utop: vec![F::ZERO; u_limbs + 1],
            eq_live: F::ZERO,
            h_co: F::ZERO,
            h_cc: F::ZERO,
            h_oo: F::ZERO,
            h_mtopm1: F::ZERO,
        };
        for p in parts {
            for (d, s) in merged.bucket_l.iter_mut().zip(p.bucket_l) {
                *d += s;
            }
            for (d, s) in merged.bucket_dtop.iter_mut().zip(p.bucket_dtop) {
                *d += s;
            }
            for (d, s) in merged.bucket_aux.iter_mut().zip(p.bucket_aux) {
                *d += s;
            }
            for (d, s) in merged.bucket_utop.iter_mut().zip(p.bucket_utop) {
                *d += s;
            }
            merged.eq_live += p.eq_live;
            merged.h_co += p.h_co;
            merged.h_cc += p.h_cc;
            merged.h_oo += p.h_oo;
            merged.h_mtopm1 += p.h_mtopm1;
        }
        merged
    };

    // Padded rows (`live_rows..padded_rows`): CO, u_top = 0, m_top = 1 (m_top - 1 = 0).
    h_co += padded_wt;
    bucket_utop[0] += padded_wt;

    let z_pows = powers(z, carry_depth);
    let h_l = bucket_l
        .iter()
        .zip(&z_pows)
        .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);

    let z2_pows = powers(z * z, u_limbs + 1);
    let h_dtop = bucket_dtop
        .iter()
        .zip(&z2_pows)
        .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);
    let h_aux = bucket_aux
        .iter()
        .zip(&z2_pows)
        .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);

    let mut h_ge_u = vec![F::ZERO; u_limbs];
    let mut h_lt_u = vec![F::ZERO; u_limbs];
    let mut prefix = F::ZERO;
    let total_wt: F = bucket_utop.iter().copied().fold(F::ZERO, |a, b| a + b);
    for u in 0..u_limbs {
        prefix += bucket_utop[u];
        h_ge_u[u] = prefix;
        h_lt_u[u] = total_wt - prefix;
    }

    Ok(CompactCellMleEvals {
        h_l,
        eq_live,
        h_dtop,
        h_aux,
        h_co,
        h_cc,
        h_oo,
        h_ge_u,
        h_lt_u,
        h_mtopm1,
    })
}

/// Evaluates `sum_e e.p_rs / (alpha - e.key)` via Montgomery batch inversion, failing closed on any
/// table pole `0..table_len`.
fn eval_compact_pushforward_fraction_sum(
    alpha: F,
    entries: &[StageBCompactPushforwardEntry],
    table_len: usize,
) -> Result<F, IrError> {
    reject_table_pole(alpha, table_len)?;
    if entries.is_empty() {
        return Ok(F::ZERO);
    }
    let eval_chunk = |slice: &[StageBCompactPushforwardEntry]| -> Result<F, IrError> {
        let denoms: Vec<F> = slice
            .iter()
            .map(|e| alpha - F::from_m31(M31::new(e.key)))
            .collect();
        let mut prefixes = Vec::with_capacity(denoms.len());
        let mut acc = F::ONE;
        for &d in &denoms {
            prefixes.push(acc);
            acc *= d;
        }
        let mut inv_all = acc.inv().ok_or(IrError::InvalidLookup {
            reason: "Stage B v3 cell lookup challenge hit a table pole",
        })?;
        let n = slice.len();
        let mut invs = vec![F::ZERO; n];
        for i in (0..n).rev() {
            invs[i] = inv_all * prefixes[i];
            inv_all *= denoms[i];
        }
        let nums: Vec<F> = slice.iter().map(|e| e.p_rs).collect();
        Ok(F::dot(&nums, &invs))
    };
    let workers = cc_workers(entries.len(), 512);
    if workers <= 1 {
        return eval_chunk(entries);
    }
    let chunk = entries.len().div_ceil(workers);
    let partials: Vec<F> = std::thread::scope(|scope| {
        let handles: Vec<_> = entries
            .chunks(chunk)
            .map(|c| scope.spawn(move || eval_chunk(c)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(partials.into_iter().fold(F::ZERO, |a, b| a + b))
}

#[inline]
fn fold_ext_lsb_in_place(table: &mut Vec<F>, r: F) {
    let half = table.len() / 2;
    F::fold_interleaved_pairs_in_place(table, r);
    table.truncate(half);
}

/// Evaluates `G_v3(s*)` from claimed committed column MLEs (`[inner..., g_top, y_words]`) and
/// single-scalar `p_rs`-reconstructed oracle evals.
#[allow(clippy::too_many_arguments)]
fn evaluate_unified_terminal_v3(
    regime: CarryRegime,
    u_limbs: usize,
    num_carries: usize,
    z: F,
    r_idx: &[F],
    s_star: &[F],
    rho: F,
    col_evals: &[F],
    oracle: &CompactCellMleEvals,
) -> Result<F, IrError> {
    let inner_cols = u_limbs
        + 2
        + match regime {
            CarryRegime::Narrow16 => num_carries,
            CarryRegime::Wide23 => 2 * num_carries,
        };
    if col_evals.len() != inner_cols + 2 {
        return Err(invalid(
            "Stage B v3 column evaluation count differs from witness geometry",
        ));
    }
    let d_u = &col_evals[..u_limbs];
    let d_top = col_evals[u_limbs];
    let aux = col_evals[u_limbs + 1];
    let q_lo = &col_evals[u_limbs + 2..u_limbs + 2 + num_carries];
    let q_hi = if regime == CarryRegime::Wide23 {
        &col_evals[u_limbs + 2 + num_carries..inner_cols]
    } else {
        &[]
    };
    let g_top = col_evals[inner_cols];

    let z2_pows = powers(z * z, u_limbs);
    let z_pows = powers(z, num_carries);
    let d_part = d_u
        .iter()
        .zip(&z2_pows)
        .fold(F::ZERO, |acc, (&d, &zp)| acc + d * zp);
    let mut q_part = q_lo
        .iter()
        .zip(&z_pows)
        .fold(F::ZERO, |acc, (&q, &zp)| acc + q * zp);
    if regime == CarryRegime::Wide23 {
        let hi_sum = q_hi
            .iter()
            .zip(&z_pows)
            .fold(F::ZERO, |acc, (&qh, &zp)| acc + qh * zp);
        q_part += hi_sum.scale_m31(M31::new(65_536));
    }
    let w_lin =
        d_part + (F::from_i64(128) - z) * q_part - carry_bias_constant(regime, z, num_carries);

    let rho2 = rho * rho;
    let rho3 = rho2 * rho;
    let rho4 = rho3 * rho;
    let rho5 = rho4 * rho;

    let eq_rs = eval_eq_point(r_idx, s_star);
    let sum_ge = oracle
        .h_ge_u
        .iter()
        .zip(d_u)
        .fold(F::ZERO, |acc, (&h, &d)| acc + h * d);
    let sum_lt = oracle
        .h_lt_u
        .iter()
        .zip(d_u)
        .fold(F::ZERO, |acc, (&h, &d)| acc + h * d);

    Ok(oracle.h_l
        + oracle.eq_live * w_lin
        + oracle.h_dtop * d_top
        + oracle.h_aux * aux
        + rho * sum_ge
        + rho2 * oracle.h_co * aux
        + rho3 * oracle.h_cc * aux * (aux - F::ONE)
        + rho4 * (aux * (eq_rs * d_top + sum_lt) - oracle.h_oo)
        + rho5 * (eq_rs * (g_top + d_top) - oracle.h_mtopm1))
}

struct UnifiedV3Result {
    eq_r: Vec<F>,
    unified_rounds: Vec<[F; 4]>,
    s_star: Vec<F>,
    terminal_claim: F,
}

/// Unified degree-3 Stage B v3 rounding sumcheck:
/// - Starting claim `V_W` (with `H_L(x)` folded inside `G_v3`),
/// - Unified `tau = r_idx`,
/// - `rho^5 * (eq(r_idx, x) * (g_top + d_top) - H_mtopm1(x))` committed `g_top` relation,
/// - Zero full-size table materialization before Round 0 and zero `Ext16 * Ext16` muls inside
///   the Round-0 sweep, followed by shared `(vr10, vr01)` half-size table construction.
fn run_unified_rounding_sumcheck_v3(
    transcript: &mut Transcript512,
    witness: &StageBCompactWitness,
    r_idx: &[F],
    z: F,
    v_w: F,
    rho: F,
) -> Result<UnifiedV3Result, IrError> {
    let inner = &witness.inner;
    let padded = inner.padded_rows;
    let n = padded.ilog2() as usize;
    let num_carries = inner.num_carries();
    let u_limbs = inner.u_limbs;
    let live_rows = inner.live_rows;

    if n == 0 {
        return Ok(UnifiedV3Result {
            eq_r: vec![F::ONE],
            unified_rounds: Vec::new(),
            s_star: Vec::new(),
            terminal_claim: v_w,
        });
    }

    let z_pows = powers(z, inner.carry_depth);
    let z2_pows = powers(z * z, u_limbs + 1);
    let factor_128_z = F::from_i64(128) - z;
    let fz_pows: Vec<F> = z_pows[..num_carries]
        .iter()
        .map(|&zp| factor_128_z * zp)
        .collect();
    let fz_hi_pows: Vec<F> = if inner.regime == CarryRegime::Wide23 {
        fz_pows
            .iter()
            .map(|&fzp| fzp.scale_m31(M31::new(65_536)))
            .collect()
    } else {
        Vec::new()
    };
    let k_bias = carry_bias_constant(inner.regime, z, num_carries);

    let rho2 = rho * rho;
    let rho3 = rho2 * rho;
    let rho4 = rho3 * rho;
    let rho5 = rho4 * rho;

    let half = padded / 2;
    let r0_c = F::ONE - r_idx[0];
    let r1_c = r_idx[0];
    let e_r1 = build_eq_table_lsb(&r_idx[1..]);

    let num_w_cols = u_limbs
        + if inner.regime == CarryRegime::Wide23 {
            2 * num_carries
        } else {
            num_carries
        };
    let live_pairs = live_rows / 2;

    struct R0V3Acc {
        bucket_l_ev: Vec<F>,
        bucket_l_od: Vec<F>,
        mtop_ev: F,
        mtop_od: F,
        hoo_ev: F,
        hoo_od: F,
        sum_er: F,
        col_ev: Vec<F>,
        col_od: Vec<F>,
        bd_ev: Vec<[F; 3]>,
        bd_od: Vec<[F; 3]>,
        ge_ev: [F; 3],
        ge_od: [F; 3],
        co_ev: [F; 3],
        co_od: [F; 3],
        cc_ev: [F; 3],
        cc_od: [F; 3],
        oo_ev: [F; 3],
        oo_od: [F; 3],
        gtop_ev: F,
        gtop_od: F,
    }

    let eval_r0_chunk = |j_start: usize, j_end: usize| -> R0V3Acc {
        let mut a = R0V3Acc {
            bucket_l_ev: vec![F::ZERO; inner.carry_depth],
            bucket_l_od: vec![F::ZERO; inner.carry_depth],
            mtop_ev: F::ZERO,
            mtop_od: F::ZERO,
            hoo_ev: F::ZERO,
            hoo_od: F::ZERO,
            sum_er: F::ZERO,
            col_ev: vec![F::ZERO; num_w_cols],
            col_od: vec![F::ZERO; num_w_cols],
            bd_ev: vec![[F::ZERO; 3]; u_limbs + 1],
            bd_od: vec![[F::ZERO; 3]; u_limbs + 1],
            ge_ev: [F::ZERO; 3],
            ge_od: [F::ZERO; 3],
            co_ev: [F::ZERO; 3],
            co_od: [F::ZERO; 3],
            cc_ev: [F::ZERO; 3],
            cc_od: [F::ZERO; 3],
            oo_ev: [F::ZERO; 3],
            oo_od: [F::ZERO; 3],
            gtop_ev: F::ZERO,
            gtop_od: F::ZERO,
        };
        let mut du_buf = [[M31::ZERO; 3]; super::cell::MAX_CARRY_DEPTH / 2 + 1];

        for (j, &er) in e_r1.iter().enumerate().take(j_end).skip(j_start) {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let c0 = &inner.cells[i0];
            let c1 = &inner.cells[i1];
            let u0 = c0.u_top;
            let u1 = c1.u_top;

            let gd0 = witness.g_top[i0] + inner.d_top[i0];
            let gd1 = witness.g_top[i1] + inner.d_top[i1];
            if gd0 != M31::ZERO {
                a.gtop_ev += er.scale_m31(gd0);
            }
            if gd1 != M31::ZERO {
                a.gtop_od += er.scale_m31(gd1);
            }

            let dt = interp023_m31(inner.d_top[i0], inner.d_top[i1]);
            let ax = interp023_m31(inner.aux[i0], inner.aux[i1]);
            let mut any_du = false;
            for u in 0..u_limbs {
                let d0 = inner.d_limbs[u][i0];
                let d1 = inner.d_limbs[u][i1];
                if d0 != M31::ZERO || d1 != M31::ZERO {
                    any_du = true;
                    du_buf[u] = interp023_m31(d0, d1);
                } else {
                    du_buf[u] = [M31::ZERO; 3];
                }
            }

            if any_du {
                for t in 0..3 {
                    let mut s_ge0 = M31::ZERO;
                    for du_u in &du_buf[u0..u_limbs] {
                        s_ge0 += du_u[t];
                    }
                    if s_ge0 != M31::ZERO {
                        a.ge_ev[t] += er.scale_m31(s_ge0);
                    }
                    if t > 0 {
                        let mut s_ge1 = M31::ZERO;
                        for du_u in &du_buf[u1..u_limbs] {
                            s_ge1 += du_u[t];
                        }
                        if s_ge1 != M31::ZERO {
                            a.ge_od[t] += er.scale_m31(s_ge1);
                        }
                    }
                }
            }

            let live0 = i0 < live_rows;
            let live1 = i1 < live_rows;
            let co0 = !live0 || c0.mode == CellBoundaryMode::ClosedOpen;
            let co1 = !live1 || c1.mode == CellBoundaryMode::ClosedOpen;
            let cc0 = live0 && c0.mode == CellBoundaryMode::ClosedClosed;
            let cc1 = live1 && c1.mode == CellBoundaryMode::ClosedClosed;

            if ax[0] != M31::ZERO || ax[1] != M31::ZERO || ax[2] != M31::ZERO {
                for t in 0..3 {
                    let axt = ax[t];
                    if axt == M31::ZERO {
                        continue;
                    }
                    if co0 {
                        a.co_ev[t] += er.scale_m31(axt);
                    }
                    if t > 0 && co1 {
                        a.co_od[t] += er.scale_m31(axt);
                    }
                    let ax_m1 = axt - M31::ONE;
                    if ax_m1 != M31::ZERO && (cc0 || (t > 0 && cc1)) {
                        let ax_sq = axt * ax_m1;
                        if cc0 {
                            a.cc_ev[t] += er.scale_m31(ax_sq);
                        }
                        if t > 0 && cc1 {
                            a.cc_od[t] += er.scale_m31(ax_sq);
                        }
                    }
                    let mut lt0 = dt[t];
                    if any_du {
                        for du_u in &du_buf[..u0.min(u_limbs)] {
                            lt0 += du_u[t];
                        }
                    }
                    if lt0 != M31::ZERO {
                        a.oo_ev[t] += er.scale_m31(axt * lt0);
                    }
                    if t > 0 {
                        let mut lt1 = dt[t];
                        if any_du {
                            for du_u in &du_buf[..u1.min(u_limbs)] {
                                lt1 += du_u[t];
                            }
                        }
                        if lt1 != M31::ZERO {
                            a.oo_od[t] += er.scale_m31(axt * lt1);
                        }
                    }
                }
            }

            if j < live_pairs {
                a.sum_er += er;
                for off in 0..3 {
                    let d0 = c0.l_digits[off];
                    if d0 != 0 {
                        a.bucket_l_ev[c0.l_start + off] +=
                            er.scale_m31(M31::from_i64(i64::from(d0)));
                    }
                    let d1 = c1.l_digits[off];
                    if d1 != 0 {
                        a.bucket_l_od[c1.l_start + off] +=
                            er.scale_m31(M31::from_i64(i64::from(d1)));
                    }
                }
                if c0.m_top > 1 {
                    a.mtop_ev += er.scale_m31(M31::new(c0.m_top - 1));
                }
                if c1.m_top > 1 {
                    a.mtop_od += er.scale_m31(M31::new(c1.m_top - 1));
                }
                if c0.mode == CellBoundaryMode::OpenOpen {
                    a.hoo_ev += er;
                }
                if c1.mode == CellBoundaryMode::OpenOpen {
                    a.hoo_od += er;
                }
                let mut col_i = 0usize;
                for col in inner.d_limbs.iter().take(u_limbs) {
                    let v0 = col[i0];
                    let v1 = col[i1];
                    if v0 != M31::ZERO {
                        a.col_ev[col_i] += er.scale_m31(v0);
                    }
                    if v1 != M31::ZERO {
                        a.col_od[col_i] += er.scale_m31(v1);
                    }
                    col_i += 1;
                }
                for col in inner.q_lo.iter().take(num_carries) {
                    let v0 = col[i0];
                    let v1 = col[i1];
                    if v0 != M31::ZERO {
                        a.col_ev[col_i] += er.scale_m31(v0);
                    }
                    if v1 != M31::ZERO {
                        a.col_od[col_i] += er.scale_m31(v1);
                    }
                    col_i += 1;
                }
                if inner.regime == CarryRegime::Wide23 {
                    for col in inner.q_hi.iter().take(num_carries) {
                        let v0 = col[i0];
                        let v1 = col[i1];
                        if v0 != M31::ZERO {
                            a.col_ev[col_i] += er.scale_m31(v0);
                        }
                        if v1 != M31::ZERO {
                            a.col_od[col_i] += er.scale_m31(v1);
                        }
                        col_i += 1;
                    }
                }
                let m0 = if cc0 { M31::new(c0.m_top) } else { M31::ZERO };
                let m1 = if cc1 { M31::new(c1.m_top) } else { M31::ZERO };
                for t in 0..3 {
                    let s0 = dt[t] + ax[t] * m0;
                    if s0 != M31::ZERO {
                        a.bd_ev[u0][t] += er.scale_m31(s0);
                    }
                    if t > 0 {
                        let s1 = dt[t] + ax[t] * m1;
                        if s1 != M31::ZERO {
                            a.bd_od[u1][t] += er.scale_m31(s1);
                        }
                    }
                }
            }
        }
        a
    };

    let r0_workers = cc_workers(half, 1_024);
    let r0_acc = if r0_workers <= 1 {
        eval_r0_chunk(0, half)
    } else {
        let per = half.div_ceil(r0_workers);
        let parts: Vec<R0V3Acc> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut j0 = 0usize;
            while j0 < half {
                let j1 = (j0 + per).min(half);
                handles.push(scope.spawn(move || eval_r0_chunk(j0, j1)));
                j0 = j1;
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut iter = parts.into_iter();
        let mut merged = iter.next().expect("nonempty");
        for p in iter {
            for (d, s) in merged.bucket_l_ev.iter_mut().zip(p.bucket_l_ev) {
                *d += s;
            }
            for (d, s) in merged.bucket_l_od.iter_mut().zip(p.bucket_l_od) {
                *d += s;
            }
            merged.mtop_ev += p.mtop_ev;
            merged.mtop_od += p.mtop_od;
            merged.hoo_ev += p.hoo_ev;
            merged.hoo_od += p.hoo_od;
            merged.sum_er += p.sum_er;
            for (d, s) in merged.col_ev.iter_mut().zip(p.col_ev) {
                *d += s;
            }
            for (d, s) in merged.col_od.iter_mut().zip(p.col_od) {
                *d += s;
            }
            for (d, s) in merged.bd_ev.iter_mut().zip(p.bd_ev) {
                for t in 0..3 {
                    d[t] += s[t];
                }
            }
            for (d, s) in merged.bd_od.iter_mut().zip(p.bd_od) {
                for t in 0..3 {
                    d[t] += s[t];
                }
            }
            for t in 0..3 {
                merged.ge_ev[t] += p.ge_ev[t];
                merged.ge_od[t] += p.ge_od[t];
                merged.co_ev[t] += p.co_ev[t];
                merged.co_od[t] += p.co_od[t];
                merged.cc_ev[t] += p.cc_ev[t];
                merged.cc_od[t] += p.cc_od[t];
                merged.oo_ev[t] += p.oo_ev[t];
                merged.oo_od[t] += p.oo_od[t];
            }
            merged.gtop_ev += p.gtop_ev;
            merged.gtop_od += p.gtop_od;
        }
        merged
    };

    let mut acc_base = [F::ZERO; 3];
    let mut w_ev = F::ZERO;
    let mut w_od = F::ZERO;
    {
        let mut ci = 0usize;
        for &zp in z2_pows.iter().take(u_limbs) {
            w_ev += zp * r0_acc.col_ev[ci];
            w_od += zp * r0_acc.col_od[ci];
            ci += 1;
        }
        for &fzp in fz_pows.iter().take(num_carries) {
            w_ev += fzp * r0_acc.col_ev[ci];
            w_od += fzp * r0_acc.col_od[ci];
            ci += 1;
        }
        if inner.regime == CarryRegime::Wide23 {
            for &fzph in fz_hi_pows.iter().take(num_carries) {
                w_ev += fzph * r0_acc.col_ev[ci];
                w_od += fzph * r0_acc.col_od[ci];
                ci += 1;
            }
        }
    }
    let kb_er = k_bias * r0_acc.sum_er;
    let two_r1 = r1_c + r1_c;
    let three_r1 = two_r1 + r1_c;
    let two_r0 = r0_c + r0_c;
    acc_base[0] = r0_c * (w_ev - kb_er);
    acc_base[1] = (two_r1 - r0_c) * (w_od + w_od - w_ev - kb_er);
    acc_base[2] = (three_r1 - two_r0) * (w_od + w_od + w_od - w_ev - w_ev - kb_er);

    for u in 0..=u_limbs {
        let z2u = z2_pows[u];
        acc_base[0] += r0_c * (z2u * r0_acc.bd_ev[u][0]);
        acc_base[1] += two_r1 * (z2u * r0_acc.bd_od[u][1]) - r0_c * (z2u * r0_acc.bd_ev[u][1]);
        acc_base[2] += three_r1 * (z2u * r0_acc.bd_od[u][2]) - two_r0 * (z2u * r0_acc.bd_ev[u][2]);
    }

    let hl_ev = r0_acc
        .bucket_l_ev
        .iter()
        .zip(&z_pows)
        .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);
    let hl_od = r0_acc
        .bucket_l_od
        .iter()
        .zip(&z_pows)
        .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);
    let hcst_ev = hl_ev - rho5 * r0_acc.mtop_ev - rho4 * r0_acc.hoo_ev;
    let hcst_od = hl_od - rho5 * r0_acc.mtop_od - rho4 * r0_acc.hoo_od;
    acc_base[0] += r0_c * hcst_ev;
    acc_base[1] += two_r1 * hcst_od - r0_c * hcst_ev;
    acc_base[2] += three_r1 * hcst_od - two_r0 * hcst_ev;

    if live_rows % 2 == 1 {
        let j = live_pairs;
        let i0 = 2 * j;
        let i1 = i0 + 1;
        let eqr0 = r0_c * e_r1[j];
        let c0 = &inner.cells[i0];
        let eval_wlin = |idx: usize| -> F {
            let mut lin = -k_bias;
            for u in 0..u_limbs {
                let v = inner.d_limbs[u][idx];
                if v != M31::ZERO {
                    lin += z2_pows[u].scale_m31(v);
                }
            }
            for s in 0..num_carries {
                let v = inner.q_lo[s][idx];
                if v != M31::ZERO {
                    lin += fz_pows[s].scale_m31(v);
                }
            }
            if inner.regime == CarryRegime::Wide23 {
                for s in 0..num_carries {
                    let v = inner.q_hi[s][idx];
                    if v != M31::ZERO {
                        lin += fz_hi_pows[s].scale_m31(v);
                    }
                }
            }
            lin
        };
        let eql = interp023(eqr0, F::ZERO);
        let wl = interp023(eval_wlin(i0), eval_wlin(i1));
        let hd0 = if c0.u_top == 0 {
            eqr0
        } else {
            eqr0 * z2_pows[c0.u_top]
        };
        let hdt = interp023(hd0, F::ZERO);
        let hax0 = if c0.mode == CellBoundaryMode::ClosedClosed {
            hd0.scale_m31(M31::new(c0.m_top))
        } else {
            F::ZERO
        };
        let hax = interp023(hax0, F::ZERO);
        let mut inner_c = F::ZERO;
        for off in 0..3 {
            let d0 = c0.l_digits[off];
            if d0 != 0 {
                inner_c += z_pows[c0.l_start + off].scale_m31(M31::from_i64(i64::from(d0)));
            }
        }
        if c0.m_top > 1 {
            inner_c -= rho5.scale_m31(M31::new(c0.m_top - 1));
        }
        if c0.mode == CellBoundaryMode::OpenOpen {
            inner_c -= rho4;
        }
        let hcst = interp023(eqr0 * inner_c, F::ZERO);
        let dt = interp023_m31(inner.d_top[i0], inner.d_top[i1]);
        let ax = interp023_m31(inner.aux[i0], inner.aux[i1]);
        for t in 0..3 {
            acc_base[t] += eql[t] * wl[t] + hcst[t];
            if dt[t] != M31::ZERO {
                acc_base[t] += hdt[t].scale_m31(dt[t]);
            }
            if ax[t] != M31::ZERO {
                acc_base[t] += hax[t].scale_m31(ax[t]);
            }
        }
    }

    let combine_r = |ev: [F; 3], od: [F; 3]| -> [F; 3] {
        [
            r0_c * ev[0],
            two_r1 * od[1] - r0_c * ev[1],
            three_r1 * od[2] - two_r0 * ev[2],
        ]
    };
    let acc_ge = combine_r(r0_acc.ge_ev, r0_acc.ge_od);
    let acc_co = combine_r(r0_acc.co_ev, r0_acc.co_od);
    let acc_cc = combine_r(r0_acc.cc_ev, r0_acc.cc_od);
    let acc_oo = combine_r(r0_acc.oo_ev, r0_acc.oo_od);
    let acc_gtop = [
        r0_c * r0_acc.gtop_ev,
        (two_r1 - r0_c) * (r0_acc.gtop_od + r0_acc.gtop_od - r0_acc.gtop_ev),
        (three_r1 - two_r0)
            * (r0_acc.gtop_od + r0_acc.gtop_od + r0_acc.gtop_od - r0_acc.gtop_ev - r0_acc.gtop_ev),
    ];

    let mut claim = v_w;
    let mut unified_rounds = Vec::with_capacity(n);
    let mut s_star = Vec::with_capacity(n);

    let combine0 = |t: usize| {
        acc_base[t]
            + rho * acc_ge[t]
            + rho2 * acc_co[t]
            + rho3 * acc_cc[t]
            + rho4 * acc_oo[t]
            + rho5 * acc_gtop[t]
    };
    let m0 = combine0(0);
    let msg0 = [m0, claim - m0, combine0(1), combine0(2)];
    transcript.absorb_bytes(b"rfc0015-unified-cubic-v3", &scalars_bytes(msg0))?;
    let r0: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord-v3")?;
    claim = eval_cubic(msg0, r0);
    unified_rounds.push(msg0);
    s_star.push(r0);

    let eq_r = expand_eq_lsb_from_hi(&e_r1, r1_c);
    if n == 1 {
        return Ok(UnifiedV3Result {
            eq_r,
            unified_rounds,
            s_star,
            terminal_claim: claim,
        });
    }

    // Build half-size Round-1 tables directly in parallel sharing ONE `(vr10, vr01)` pair.
    // Algebraic table merges (exact over all remaining rounds 1..n):
    //   - `h_aux` absorbs `+ rho2 * h_co` (both multiply `aux_tbl`).
    //   - `h_dtop` absorbs `+ rho5 * eq_r_fold` (both multiply `d_top_tbl`).
    //   - When `all_live` (`live_rows == padded`), `eq_live == eq_r_fold` identically, so
    //     `w_lin` absorbs `+ rho5 * g_top` and both `eq_live` and `g_top_tbl` are elided!
    let all_live = live_rows == inner.padded_rows;
    let one_m_r0 = F::ONE - r0;
    let (vr10, vr01) = scale_pair_parallel(&e_r1, r0_c * one_m_r0, r1_c * r0);
    let r0_z2: Vec<F> = z2_pows[..u_limbs].iter().map(|&p| r0 * p).collect();
    let r0_fz: Vec<F> = fz_pows.iter().map(|&p| r0 * p).collect();
    let r0_fz_hi: Vec<F> = fz_hi_pows.iter().map(|&p| r0 * p).collect();
    let r0_rho5 = r0 * rho5;

    let mut eq_live = if all_live {
        Vec::new()
    } else {
        vec![F::ZERO; half]
    };
    let mut w_lin = vec![F::ZERO; half];
    let mut h_dtop = vec![F::ZERO; half];
    let mut h_aux = vec![F::ZERO; half];
    let mut h_cc = vec![F::ZERO; half];
    let mut h_const = vec![F::ZERO; half];
    let mut eq_r_fold = vec![F::ZERO; half];
    let mut h_ge_u = vec![vec![F::ZERO; half]; u_limbs];
    let mut h_lt_u = vec![vec![F::ZERO; half]; u_limbs];
    let mut d_top_tbl = vec![F::ZERO; half];
    let mut aux_tbl = vec![F::ZERO; half];
    let mut g_top_tbl = if all_live {
        Vec::new()
    } else {
        vec![F::ZERO; half]
    };
    let mut d_u_tbl = vec![vec![F::ZERO; half]; u_limbs];

    let fill_folded_chunk = |j_start: usize,
                             mut eq_live_c: &mut [F],
                             w_lin_c: &mut [F],
                             h_dtop_c: &mut [F],
                             h_aux_c: &mut [F],
                             h_cc_c: &mut [F],
                             h_const_c: &mut [F],
                             eq_rf_c: &mut [F],
                             d_top_c: &mut [F],
                             aux_c: &mut [F],
                             mut gtop_c: &mut [F]| {
        const BLK: usize = 64;
        let len_c = w_lin_c.len();
        let mut h_co_buf = [F::ZERO; BLK];
        let mut mul_lhs = [F::ZERO; 2 * BLK];
        let mut mul_rhs = [F::ZERO; 2 * BLK];
        let mut mul_out = [F::ZERO; 2 * BLK];
        let mut hc_lhs = [F::ZERO; 2 * BLK];
        let mut hc_rhs = [F::ZERO; 2 * BLK];
        let mut hc_out = [F::ZERO; 2 * BLK];
        let mut off0 = 0usize;
        while off0 < len_c {
            let m = BLK.min(len_c - off0);
            for b in 0..m {
                let off = off0 + b;
                let j = j_start + off;
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let c0 = &inner.cells[i0];
                let c1 = &inner.cells[i1];
                let live0 = i0 < live_rows;
                let live1 = i1 < live_rows;

                let dt0 = inner.d_top[i0];
                let dt1 = inner.d_top[i1];
                d_top_c[off] = F::from_m31(dt0) + r0.scale_m31(dt1 - dt0);
                let ax0 = inner.aux[i0];
                let ax1 = inner.aux[i1];
                aux_c[off] = F::from_m31(ax0) + r0.scale_m31(ax1 - ax0);

                let g0 = witness.g_top[i0];
                let g1 = witness.g_top[i1];
                let mut lin = -k_bias;
                if all_live {
                    lin += rho5.scale_m31(g0) + r0_rho5.scale_m31(g1 - g0);
                } else {
                    gtop_c[off] = F::from_m31(g0) + r0.scale_m31(g1 - g0);
                }
                for u in 0..u_limbs {
                    let a = inner.d_limbs[u][i0];
                    let d = inner.d_limbs[u][i1] - a;
                    if a != M31::ZERO {
                        lin += z2_pows[u].scale_m31(a);
                    }
                    if d != M31::ZERO {
                        lin += r0_z2[u].scale_m31(d);
                    }
                }
                for s in 0..num_carries {
                    let a = inner.q_lo[s][i0];
                    let d = inner.q_lo[s][i1] - a;
                    if a != M31::ZERO {
                        lin += fz_pows[s].scale_m31(a);
                    }
                    if d != M31::ZERO {
                        lin += r0_fz[s].scale_m31(d);
                    }
                }
                if inner.regime == CarryRegime::Wide23 {
                    for s in 0..num_carries {
                        let a = inner.q_hi[s][i0];
                        let d = inner.q_hi[s][i1] - a;
                        if a != M31::ZERO {
                            lin += fz_hi_pows[s].scale_m31(a);
                        }
                        if d != M31::ZERO {
                            lin += r0_fz_hi[s].scale_m31(d);
                        }
                    }
                }
                w_lin_c[off] = lin;

                let a_r = vr10[j];
                let b_r = vr01[j];
                let eqrf = a_r + b_r;
                eq_rf_c[off] = eqrf;
                if !all_live {
                    let mut eql = F::ZERO;
                    if live0 {
                        eql += a_r;
                    }
                    if live1 {
                        eql += b_r;
                    }
                    eq_live_c[off] = eql;
                }

                let cc0 = live0 && c0.mode == CellBoundaryMode::ClosedClosed;
                let cc1 = live1 && c1.mode == CellBoundaryMode::ClosedClosed;
                let mut hco = F::ZERO;
                if !live0 || c0.mode == CellBoundaryMode::ClosedOpen {
                    hco += a_r;
                }
                if !live1 || c1.mode == CellBoundaryMode::ClosedOpen {
                    hco += b_r;
                }
                h_co_buf[b] = hco;
                let mut hcc = F::ZERO;
                if cc0 {
                    hcc += a_r;
                }
                if cc1 {
                    hcc += b_r;
                }
                h_cc_c[off] = hcc;

                // Queue 2-lane `hd0 = a_r * z2[u0]` and `hd1 = b_r * z2[u1]` for 8-wide SoA mul.
                mul_lhs[2 * b] = if live0 { a_r } else { F::ZERO };
                mul_rhs[2 * b] = if live0 { z2_pows[c0.u_top] } else { F::ZERO };
                mul_lhs[2 * b + 1] = if live1 { b_r } else { F::ZERO };
                mul_rhs[2 * b + 1] = if live1 { z2_pows[c1.u_top] } else { F::ZERO };

                // Queue `c_in0` and `c_in1` for 8-wide SoA `a_r * c_in0 + b_r * c_in1`.
                let mut c_in0 = F::ZERO;
                if live0 {
                    for off_l in 0..3 {
                        let digit = c0.l_digits[off_l];
                        if digit != 0 {
                            c_in0 += z_pows[c0.l_start + off_l]
                                .scale_m31(M31::from_i64(i64::from(digit)));
                        }
                    }
                    if c0.m_top > 1 {
                        c_in0 -= rho5.scale_m31(M31::new(c0.m_top - 1));
                    }
                    if c0.mode == CellBoundaryMode::OpenOpen {
                        c_in0 -= rho4;
                    }
                }
                let mut c_in1 = F::ZERO;
                if live1 {
                    for off_l in 0..3 {
                        let digit = c1.l_digits[off_l];
                        if digit != 0 {
                            c_in1 += z_pows[c1.l_start + off_l]
                                .scale_m31(M31::from_i64(i64::from(digit)));
                        }
                    }
                    if c1.m_top > 1 {
                        c_in1 -= rho5.scale_m31(M31::new(c1.m_top - 1));
                    }
                    if c1.mode == CellBoundaryMode::OpenOpen {
                        c_in1 -= rho4;
                    }
                }
                hc_lhs[2 * b] = a_r;
                hc_rhs[2 * b] = c_in0;
                hc_lhs[2 * b + 1] = b_r;
                hc_rhs[2 * b + 1] = c_in1;
            }
            // 8-wide SoA Toom-4 multiplies for `hd0/hd1` and `h_const`!
            F::mul_slices_into(&mul_lhs[..2 * m], &mul_rhs[..2 * m], &mut mul_out[..2 * m]);
            F::mul_slices_into(&hc_lhs[..2 * m], &hc_rhs[..2 * m], &mut hc_out[..2 * m]);
            for b in 0..m {
                let off = off0 + b;
                let j = j_start + off;
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let c0 = &inner.cells[i0];
                let c1 = &inner.cells[i1];
                let hd0 = mul_out[2 * b];
                let hd1 = mul_out[2 * b + 1];
                h_dtop_c[off] = hd0 + hd1;
                let mut ha = F::ZERO;
                if i0 < live_rows && c0.mode == CellBoundaryMode::ClosedClosed {
                    ha += hd0.scale_m31(M31::new(c0.m_top));
                }
                if i1 < live_rows && c1.mode == CellBoundaryMode::ClosedClosed {
                    ha += hd1.scale_m31(M31::new(c1.m_top));
                }
                h_aux_c[off] = ha;
                h_const_c[off] = hc_out[2 * b] + hc_out[2 * b + 1];
            }
            // Fold `+ rho2 * h_co` into `h_aux_c` and `+ rho5 * eq_r_fold` into `h_dtop_c`.
            F::add_scaled_slice(&mut h_aux_c[off0..off0 + m], &h_co_buf[..m], rho2);
            F::add_scaled_slice(
                &mut h_dtop_c[off0..off0 + m],
                &eq_rf_c[off0..off0 + m],
                rho5,
            );
            off0 += m;
        }
        let _ = (&mut eq_live_c, &mut gtop_c);
    };

    let fill_workers = cc_workers(half, 1_024);
    if fill_workers <= 1 {
        fill_folded_chunk(
            0,
            &mut eq_live,
            &mut w_lin,
            &mut h_dtop,
            &mut h_aux,
            &mut h_cc,
            &mut h_const,
            &mut eq_r_fold,
            &mut d_top_tbl,
            &mut aux_tbl,
            &mut g_top_tbl,
        );
        for u in 0..u_limbs {
            let src = &inner.d_limbs[u];
            for j in 0..half {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                d_u_tbl[u][j] = F::from_m31(src[i0]) + r0.scale_m31(src[i1] - src[i0]);
                if u >= inner.cells[i0].u_top {
                    h_ge_u[u][j] += vr10[j];
                } else {
                    h_lt_u[u][j] += vr10[j];
                }
                if u >= inner.cells[i1].u_top {
                    h_ge_u[u][j] += vr01[j];
                } else {
                    h_lt_u[u][j] += vr01[j];
                }
            }
        }
    } else {
        let per = half.div_ceil(fill_workers);
        let vr10_ref = &vr10;
        let vr01_ref = &vr01;
        std::thread::scope(|scope| {
            let mut j0 = 0usize;
            let mut eql_rem = eq_live.as_mut_slice();
            let mut gtop_rem = g_top_tbl.as_mut_slice();
            for (((((((c_wl, c_hdt), c_hax), c_hcc), c_hcst), c_eqrf), c_dt), c_ax) in w_lin
                .chunks_mut(per)
                .zip(h_dtop.chunks_mut(per))
                .zip(h_aux.chunks_mut(per))
                .zip(h_cc.chunks_mut(per))
                .zip(h_const.chunks_mut(per))
                .zip(eq_r_fold.chunks_mut(per))
                .zip(d_top_tbl.chunks_mut(per))
                .zip(aux_tbl.chunks_mut(per))
            {
                let clen = c_wl.len();
                let (c_eql, rest_eql) = if all_live {
                    (&mut [][..], eql_rem)
                } else {
                    eql_rem.split_at_mut(clen)
                };
                eql_rem = rest_eql;
                let (c_gtop, rest_gtop) = if all_live {
                    (&mut [][..], gtop_rem)
                } else {
                    gtop_rem.split_at_mut(clen)
                };
                gtop_rem = rest_gtop;
                let start = j0;
                j0 += clen;
                let f = &fill_folded_chunk;
                scope.spawn(move || {
                    f(
                        start, c_eql, c_wl, c_hdt, c_hax, c_hcc, c_hcst, c_eqrf, c_dt, c_ax, c_gtop,
                    )
                });
            }
            for (u, ((ge_u, lt_u), du_t)) in h_ge_u
                .iter_mut()
                .zip(h_lt_u.iter_mut())
                .zip(d_u_tbl.iter_mut())
                .enumerate()
            {
                let src = &inner.d_limbs[u];
                scope.spawn(move || {
                    for j in 0..half {
                        let i0 = 2 * j;
                        let i1 = i0 + 1;
                        du_t[j] = F::from_m31(src[i0]) + r0.scale_m31(src[i1] - src[i0]);
                        if u >= inner.cells[i0].u_top {
                            ge_u[j] += vr10_ref[j];
                        } else {
                            lt_u[j] += vr10_ref[j];
                        }
                        if u >= inner.cells[i1].u_top {
                            ge_u[j] += vr01_ref[j];
                        } else {
                            lt_u[j] += vr01_ref[j];
                        }
                    }
                });
            }
        });
    }

    for _round_idx in 1..n {
        let half = w_lin.len() / 2;
        let workers = cc_workers(half, 512);

        let eval_rn_range = |j_start: usize, j_end: usize| -> [[F; 3]; 4] {
            let range = 2 * j_start..2 * j_end;
            let mut acc_base = if all_live {
                F::cubic_pair_dot3(&eq_r_fold[range.clone()], &w_lin[range.clone()])
            } else {
                let a = F::cubic_pair_dot3(&eq_live[range.clone()], &w_lin[range.clone()]);
                let g = F::cubic_pair_dot3(&eq_r_fold[range.clone()], &g_top_tbl[range.clone()]);
                [a[0] + rho5 * g[0], a[1] + rho5 * g[1], a[2] + rho5 * g[2]]
            };
            let b_dt = F::cubic_pair_dot3(&h_dtop[range.clone()], &d_top_tbl[range.clone()]);
            let b_ax = F::cubic_pair_dot3(&h_aux[range.clone()], &aux_tbl[range.clone()]);
            for t in 0..3 {
                acc_base[t] += b_dt[t] + b_ax[t];
            }
            for j in j_start..j_end {
                let hc = interp023(h_const[2 * j], h_const[2 * j + 1]);
                for t in 0..3 {
                    acc_base[t] += hc[t];
                }
            }
            let mut acc_ge = [F::ZERO; 3];
            for u in 0..u_limbs {
                let g = F::cubic_pair_dot3(&h_ge_u[u][range.clone()], &d_u_tbl[u][range.clone()]);
                for t in 0..3 {
                    acc_ge[t] += g[t];
                }
            }
            let hlt_slices: Vec<&[F]> = h_lt_u.iter().map(|v| &v[range.clone()]).collect();
            let du_slices: Vec<&[F]> = d_u_tbl.iter().map(|v| &v[range.clone()]).collect();
            let (acc_cc, acc_oo) = F::unified_cubic_cc_oo_sum(
                &h_cc[range.clone()],
                &[],
                &eq_r_fold[range.clone()],
                &d_top_tbl[range.clone()],
                &aux_tbl[range],
                &hlt_slices,
                &du_slices,
            );
            [acc_base, acc_ge, acc_cc, acc_oo]
        };

        let [acc_base, acc_ge, acc_cc, acc_oo] = if workers <= 1 {
            eval_rn_range(0, half)
        } else {
            let per = half.div_ceil(workers);
            let parts: Vec<[[F; 3]; 4]> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut j0 = 0usize;
                while j0 < half {
                    let j1 = (j0 + per).min(half);
                    let f = &eval_rn_range;
                    handles.push(scope.spawn(move || f(j0, j1)));
                    j0 = j1;
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect()
            });
            let mut merged = [[F::ZERO; 3]; 4];
            for p in parts {
                for k in 0..4 {
                    for t in 0..3 {
                        merged[k][t] += p[k][t];
                    }
                }
            }
            merged
        };

        let combine =
            |t: usize| acc_base[t] + rho * acc_ge[t] + rho3 * acc_cc[t] + rho4 * acc_oo[t];
        let m0 = combine(0);
        let msg = [m0, claim - m0, combine(1), combine(2)];
        transcript.absorb_bytes(b"rfc0015-unified-cubic-v3", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord-v3")?;
        claim = eval_cubic(msg, r);
        unified_rounds.push(msg);
        s_star.push(r);

        if !cfg!(miri) && half >= 512 {
            std::thread::scope(|scope| {
                if !all_live {
                    scope.spawn(|| fold_ext_lsb_in_place(&mut eq_live, r));
                    scope.spawn(|| fold_ext_lsb_in_place(&mut g_top_tbl, r));
                }
                scope.spawn(|| fold_ext_lsb_in_place(&mut w_lin, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_dtop, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_aux, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_cc, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_const, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut eq_r_fold, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut d_top_tbl, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut aux_tbl, r));
                for tbl in &mut h_ge_u {
                    scope.spawn(move || fold_ext_lsb_in_place(tbl, r));
                }
                for tbl in &mut h_lt_u {
                    scope.spawn(move || fold_ext_lsb_in_place(tbl, r));
                }
                for tbl in &mut d_u_tbl {
                    scope.spawn(move || fold_ext_lsb_in_place(tbl, r));
                }
            });
        } else {
            if !all_live {
                fold_ext_lsb_in_place(&mut eq_live, r);
                fold_ext_lsb_in_place(&mut g_top_tbl, r);
            }
            fold_ext_lsb_in_place(&mut w_lin, r);
            fold_ext_lsb_in_place(&mut h_dtop, r);
            fold_ext_lsb_in_place(&mut h_aux, r);
            fold_ext_lsb_in_place(&mut h_cc, r);
            fold_ext_lsb_in_place(&mut h_const, r);
            fold_ext_lsb_in_place(&mut eq_r_fold, r);
            fold_ext_lsb_in_place(&mut d_top_tbl, r);
            fold_ext_lsb_in_place(&mut aux_tbl, r);
            for tbl in &mut h_ge_u {
                fold_ext_lsb_in_place(tbl, r);
            }
            for tbl in &mut h_lt_u {
                fold_ext_lsb_in_place(tbl, r);
            }
            for tbl in &mut d_u_tbl {
                fold_ext_lsb_in_place(tbl, r);
            }
        }
    }

    Ok(UnifiedV3Result {
        eq_r,
        unified_rounds,
        s_star,
        terminal_claim: claim,
    })
}

fn eval_range16_leaf_mle_v3(
    u_limbs: usize,
    num_carries: usize,
    g_top_col_index: usize,
    y_col_index: usize,
    r_col: &[F],
    col_evals: &[F],
) -> F {
    let eq_col = build_eq_table_lsb(r_col);
    let q_lo = &col_evals[u_limbs + 2..u_limbs + 2 + num_carries];
    let d_top = col_evals[u_limbs];
    let g_top = col_evals[g_top_col_index];
    let y_word = col_evals[y_col_index];

    let mut acc = F::ZERO;
    for (c, &q) in q_lo.iter().enumerate() {
        acc += eq_col[c] * q;
    }
    acc += eq_col[num_carries] * d_top;
    acc += eq_col[num_carries + 1] * g_top;
    acc += eq_col[num_carries + 2] * y_word;
    acc
}

/// Proves the RFC-0015 Stage B v3 single-scalar (`p_rs`-only) committed-output BF16 rounding
/// argument over a statement-bound linear `Transcript512` (zero `OBRY`, zero `OBPC`, `4x` smaller
/// pushforwards).
pub fn prove_stage_b_compact_rounding(
    transcript: &mut Transcript512,
    witness: &StageBCompactWitness,
    schedule: &StageBGridSchedule,
    wit_root: [u8; 64],
    compute_v_w: impl FnOnce(&[F], F) -> Result<F, IrError>,
) -> Result<(F, StageBCompactRoundingProof, StageBOpeningClaim), IrError> {
    transcript.require_field::<F>()?;
    check_integer_span(G_TOP_RELATION_MAX_SPAN)
        .map_err(|_| invalid("Stage B v3 g_top span exceeds HALF_M31"))?;
    schedule.validate()?;
    let inner = &witness.inner;
    inner.regime.check_span(inner.k_width)?;
    if schedule.live_rows()? != inner.live_rows
        || witness.g_top.len() != inner.padded_rows
        || witness.y_words.len() != inner.padded_rows
        || witness.grid_ids.len() != inner.padded_rows
    {
        return Err(invalid("Stage B v3 witness and schedule geometry mismatch"));
    }
    let n = inner.padded_rows.ilog2() as usize;
    let num_carries = inner.num_carries();

    // 1–2. Domain tag, geometry, wit_root (committing g_top & y_words), and mu_stack_root.
    transcript.absorb_bytes(
        b"rfc0015-stage-b-protocol",
        b"OBORO-rfc0015-stage-b-v3-prs-only",
    )?;
    absorb_rounding_geometry(
        transcript,
        inner.live_rows,
        inner.k_width,
        inner.regime,
        inner.carry_depth,
        inner.u_limbs,
    )?;
    transcript.absorb_phase1_root(b"rounding-witness-root", &wit_root)?;
    let mu_stack_root = hash_mu_stack(&witness.mu_16, &inner.mu_14);
    transcript.begin_lookup_phase(&mu_stack_root, 0)?;

    // 3. Lookup challenges (C4 Zero-PoW, explicit pole rejection).
    let alpha_16: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-16")?;
    reject_table_pole(alpha_16, RANGE16_TABLE_LEN)?;
    let alpha_14: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-14")?;
    reject_table_pole(alpha_14, RANGE14_TABLE_LEN)?;

    // 4. Squeeze (r_idx, z), compute & absorb V_W, then squeeze rho (unified tau = r_idx!).
    let mut r_idx = Vec::with_capacity(n);
    for _ in 0..n {
        r_idx.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-row-coord")?);
    }
    let z: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-digit-point")?;
    let v_w = compute_v_w(&r_idx, z)?;
    transcript.absorb_bytes(b"rfc0015-weight-claim-vw", &scalars_bytes([v_w]))?;
    let rho: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")?;

    // 5. Unified degree-3 rounding sumcheck (starting claim V_W, H_L inside, tau = r_idx, rho^5 g_top).
    let unified = run_unified_rounding_sumcheck_v3(transcript, witness, &r_idx, z, v_w, rho)?;
    let eq_r = unified.eq_r;
    let unified_rounds = unified.unified_rounds;
    let s_star = unified.s_star;

    let committed_cols = witness.committed_columns();
    let eq_s = build_eq_table_lsb(&s_star);
    let col_evals_at_s = eval_committed_cols_with_eq(&committed_cols, &eq_s);

    // 6. range_16 GKR (including committed g_top and y_words) -> r_lut_16_row.
    let q16 = witness.build_range16_queries()?;
    let live16 = (num_carries + 3) * inner.padded_rows;
    let (range16_gkr, r_lut_16) =
        prove_fraction_tree_padded(transcript, b"rfc0015-range16-root", &q16, live16, alpha_16)?;
    let r_lut_16_row = &r_lut_16[..n];
    let eq_16 = build_eq_table_lsb(r_lut_16_row);
    let col_evals_at_lut16 = eval_committed_cols_with_eq(&committed_cols, &eq_16);

    // 7. Build single-scalar (`p_rs`-only) pushforwards over active finite keys and absorb
    //    `pushforward_root` strictly BEFORE squeezing `(lambda_pad, alpha_cell)`.
    let pf_workers = cc_workers(inner.padded_rows, 2_048);
    let mut keys_m31 = vec![M31::ZERO; inner.padded_rows];
    let mut eq_rs_prod = vec![F::ZERO; inner.padded_rows];
    let pushforwards: Vec<StageBCompactPushforwardEntry> = if pf_workers <= 1 {
        F::mul_slices_into(&eq_r, &eq_s, &mut eq_rs_prod);
        let mut map: BTreeMap<u32, F> = BTreeMap::new();
        for idx in 0..inner.padded_rows {
            let gid = u32::from(witness.grid_ids[idx]);
            let key_m31 = witness.y_words[idx] + M31::new(gid << 16);
            keys_m31[idx] = key_m31;
            if idx < inner.live_rows {
                *map.entry(key_m31.value()).or_insert(F::ZERO) += eq_rs_prod[idx];
            }
        }
        map.into_iter()
            .map(|(key, p_rs)| StageBCompactPushforwardEntry { key, p_rs })
            .collect()
    } else {
        let chunk = inner.padded_rows.div_ceil(pf_workers);
        let live_rows = inner.live_rows;
        let eq_r_ref = &eq_r;
        let eq_s_ref = &eq_s;
        let gids_ref = &witness.grid_ids;
        let y_ref = &witness.y_words;
        let local_maps: Vec<BTreeMap<u32, F>> = std::thread::scope(|scope| {
            let handles: Vec<_> = keys_m31
                .chunks_mut(chunk)
                .zip(eq_rs_prod.chunks_mut(chunk))
                .enumerate()
                .map(|(ci, (kc, rsc))| {
                    let start = ci * chunk;
                    let end = start + kc.len();
                    scope.spawn(move || {
                        F::mul_slices_into(&eq_r_ref[start..end], &eq_s_ref[start..end], rsc);
                        let live_len = live_rows.saturating_sub(start).min(kc.len());
                        let mut map: BTreeMap<u32, F> = BTreeMap::new();
                        for local in 0..kc.len() {
                            let idx = start + local;
                            let gid = u32::from(gids_ref[idx]);
                            let key_m31 = y_ref[idx] + M31::new(gid << 16);
                            kc[local] = key_m31;
                            if local < live_len {
                                *map.entry(key_m31.value()).or_insert(F::ZERO) += rsc[local];
                            }
                        }
                        map
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut merged: BTreeMap<u32, F> = BTreeMap::new();
        for m in local_maps {
            for (k, v) in m {
                *merged.entry(k).or_insert(F::ZERO) += v;
            }
        }
        merged
            .into_iter()
            .map(|(key, p_rs)| StageBCompactPushforwardEntry { key, p_rs })
            .collect()
    };

    let pushforward_root = hash_stage_b_compact_pushforwards(&schedule.unique_grids, &pushforwards);
    transcript.absorb_digest(b"rfc0015-stage-b-v3-pushforward-root", &pushforward_root)?;

    let lambda_pad: F = transcript.squeeze_lookup_challenge(b"rfc0015-sb-v3-lambda-pad")?;
    let alpha_cell: F = transcript.squeeze_lookup_challenge(b"rfc0015-sb-v3-alpha-cell")?;
    let cell_table_len = schedule.unique_grids.len() * RANGE16_TABLE_LEN;
    reject_table_pole(alpha_cell, cell_table_len)?;

    // Build w_comb: eq_rs on live rows, lambda_pad * eq_rs on padded rows.
    let mut w_comb = vec![F::ZERO; inner.padded_rows];
    let live = inner.live_rows;
    w_comb[..live].copy_from_slice(&eq_rs_prod[..live]);
    if live < inner.padded_rows {
        F::add_scaled_slice(&mut w_comb[live..], &eq_rs_prod[live..], lambda_pad);
    }

    // 8. Weighted LogUp-Star GKR binding single-scalar p_rs pushforwards to committed y_words.
    let (cell_lut_gkr, r_cell) = prove_weighted_fraction_tree(
        transcript,
        b"rfc0015-sb-v3-cell-lut-root",
        &w_comb,
        &keys_m31,
        alpha_cell,
    )?;
    let eq_cell = build_eq_table_lsb(&r_cell);
    let col_evals_at_cell = eval_committed_cols_with_eq(&committed_cols, &eq_cell);

    // Self-check terminal unified identity against p_rs-reconstructed oracle.
    let padded_wt = eval_eq_point(&r_idx, &s_star) - eval_prefix_eq2(live, &r_idx, &s_star);
    let oracle_evals = eval_compact_cell_mles_from_pushforwards(
        &pushforwards,
        &schedule.unique_grids,
        inner.k_width,
        inner.u_limbs,
        inner.carry_depth,
        z,
        padded_wt,
    )?;
    let terminal_g = evaluate_unified_terminal_v3(
        inner.regime,
        inner.u_limbs,
        num_carries,
        z,
        &r_idx,
        &s_star,
        rho,
        &col_evals_at_s,
        &oracle_evals,
    )?;
    if terminal_g != unified.terminal_claim {
        return Err(invalid(
            "Stage B v3 unified rounding sumcheck terminal evaluation mismatch",
        ));
    }

    // 9. Optional range_14 GKR proof.
    let q14 = inner.build_range14_queries()?;
    let (range14_gkr, r_lut_14_row, eq_14, col_evals_at_lut14) = if q14.is_empty() {
        (None, None, None, Vec::new())
    } else {
        let live14 = inner.range14_column_count() * inner.padded_rows;
        let (proof14, r_lut_14) = prove_fraction_tree_padded(
            transcript,
            b"rfc0015-range14-root",
            &q14,
            live14,
            alpha_14,
        )?;
        let row_pt = r_lut_14[..n].to_vec();
        let eq14 = build_eq_table_lsb(&row_pt);
        let evals14 = eval_committed_cols_with_eq(&committed_cols, &eq14);
        (Some(proof14), Some(row_pt), Some(eq14), evals14)
    };

    // 10. Absorb ALL column evaluations in one typed claim batch before squeezing fold RLCs.
    let (eta_col, eta_16, eta_cell, eta_14) = absorb_stage_b_claims_and_squeeze_rlcs(
        transcript,
        &col_evals_at_s,
        &col_evals_at_lut16,
        &col_evals_at_cell,
        &col_evals_at_lut14,
    )?;

    // 11. Multi-point evaluation folding sumcheck -> single witness PCS point r_pcs.
    let mut fold_points = vec![
        FoldPoint {
            weight: F::ONE,
            point: &s_star,
            eq_table: &eq_s,
            col_evals: &col_evals_at_s,
        },
        FoldPoint {
            weight: eta_16,
            point: r_lut_16_row,
            eq_table: &eq_16,
            col_evals: &col_evals_at_lut16,
        },
        FoldPoint {
            weight: eta_cell,
            point: &r_cell,
            eq_table: &eq_cell,
            col_evals: &col_evals_at_cell,
        },
    ];
    if let (Some(e14), Some(p14), Some(t14)) = (eta_14, r_lut_14_row.as_deref(), eq_14.as_deref()) {
        fold_points.push(FoldPoint {
            weight: e14,
            point: p14,
            eq_table: t14,
            col_evals: &col_evals_at_lut14,
        });
    }
    let (fold_rounds, r_pcs, w_at_r_pcs) =
        run_multipoint_fold_sumcheck(transcript, &committed_cols, eta_col, &fold_points, n)?;

    let proof = StageBCompactRoundingProof {
        live_rows: inner.live_rows,
        k_width: inner.k_width,
        regime: inner.regime,
        carry_depth: inner.carry_depth,
        u_limbs: inner.u_limbs,
        wit_root,
        mu_stack_root,
        pushforward_root,
        mu_16_sparse: encode_sparse_mu(&witness.mu_16),
        mu_14_sparse: encode_sparse_mu(&inner.mu_14),
        pushforwards,
        unified_rounds: unified_rounds
            .into_iter()
            .map(|r| [r[0], r[2], r[3]])
            .collect(),
        col_evals_at_s,
        range16_gkr: CompactGkrProof::from_full(&range16_gkr),
        col_evals_at_lut16,
        cell_lut_gkr: CompactGkrProof::from_full(&cell_lut_gkr),
        col_evals_at_cell,
        range14_gkr: range14_gkr.as_ref().map(CompactGkrProof::from_full),
        col_evals_at_lut14,
        fold_rounds: fold_rounds.into_iter().map(|r| [r[0], r[2]]).collect(),
    };

    let opening_claim = StageBOpeningClaim {
        wit_root,
        pushforward_root,
        y_col_index: witness.y_col_index(),
        r_idx,
        z,
        r_pcs,
        eta_col,
        value: w_at_r_pcs,
    };

    Ok((v_w, proof, opening_claim))
}

/// Verifies a Stage B v3 single-scalar (`p_rs`-only) committed-output BF16 rounding proof without
/// reading any `OBRY` served outputs or `OBPC` diagonals.
pub fn verify_stage_b_compact_rounding(
    transcript: &mut Transcript512,
    proof: &StageBCompactRoundingProof,
    schedule: &StageBGridSchedule,
    v_w: F,
) -> Result<StageBOpeningClaim, IrError> {
    transcript.require_field::<F>()?;
    check_integer_span(G_TOP_RELATION_MAX_SPAN)
        .map_err(|_| invalid("Stage B v3 g_top span exceeds HALF_M31"))?;
    schedule.validate()?;
    proof.regime.check_span(proof.k_width)?;
    if proof.live_rows == 0
        || proof.carry_depth < 2
        || proof.carry_depth > super::cell::MAX_CARRY_DEPTH
        || schedule.live_rows()? != proof.live_rows
    {
        return Err(invalid("invalid Stage B v3 proof geometry"));
    }
    let padded_rows = proof.live_rows.next_power_of_two();
    let n = padded_rows.ilog2() as usize;
    let num_carries = proof.carry_depth - 1;
    let inner_cols = proof.u_limbs
        + 2
        + match proof.regime {
            CarryRegime::Narrow16 => num_carries,
            CarryRegime::Wide23 => 2 * num_carries,
        };
    let g_top_col_index = inner_cols;
    let y_col_index = inner_cols + 1;
    let expected_cols = inner_cols + 2;

    if proof.unified_rounds.len() != n
        || proof.fold_rounds.len() != n
        || proof.col_evals_at_s.len() != expected_cols
        || proof.col_evals_at_lut16.len() != expected_cols
        || proof.col_evals_at_cell.len() != expected_cols
    {
        return Err(invalid(
            "Stage B v3 proof round or column evaluation count mismatch",
        ));
    }

    let r16_cols = (num_carries + 3).next_power_of_two();
    let r16_len = r16_cols
        .checked_mul(padded_rows)
        .ok_or_else(|| invalid("Stage B v3 range_16 query count overflow"))?;
    let r14_raw_cols = proof.u_limbs
        + if proof.regime == CarryRegime::Wide23 {
            2 * num_carries
        } else {
            0
        };
    let r14_len = if r14_raw_cols == 0 {
        0usize
    } else {
        let p2 = r14_raw_cols.next_power_of_two();
        p2.checked_mul(padded_rows)
            .ok_or_else(|| invalid("Stage B v3 range_14 query count overflow"))?
    };
    if r16_len > super::cell::MAX_LOOKUP_PARTITION_SIZE
        || r14_len > super::cell::MAX_LOOKUP_PARTITION_SIZE
    {
        return Err(invalid("Stage B v3 lookup partition exceeds 2^27 cap"));
    }
    if (r14_len == 0) != proof.range14_gkr.is_none() {
        return Err(invalid(
            "unexpected presence or absence of Stage B v3 range_14 GKR proof",
        ));
    }
    if (r14_len == 0 && !proof.col_evals_at_lut14.is_empty())
        || (r14_len > 0 && proof.col_evals_at_lut14.len() != expected_cols)
    {
        return Err(invalid(
            "Stage B v3 range_14 column evaluation count mismatch",
        ));
    }

    let mu_16 = decode_sparse_mu(&proof.mu_16_sparse, RANGE16_TABLE_LEN, r16_len)?;
    let mu_14 = decode_sparse_mu(&proof.mu_14_sparse, RANGE14_TABLE_LEN, r14_len)?;
    let expected_mu_root = hash_mu_stack(&mu_16, &mu_14);
    if expected_mu_root != proof.mu_stack_root {
        return Err(IrError::InvalidLookup {
            reason: "Stage B v3 mu_stack_root disagrees with sparse multiplicity histograms",
        });
    }
    let expected_pf_root =
        hash_stage_b_compact_pushforwards(&schedule.unique_grids, &proof.pushforwards);
    if expected_pf_root != proof.pushforward_root {
        return Err(IrError::InvalidLookup {
            reason: "Stage B v3 pushforward_root disagrees with committed pushforward entries",
        });
    }

    // 1–2. Replay domain tag, geometry, wit_root, and mu_stack_root.
    transcript.absorb_bytes(
        b"rfc0015-stage-b-protocol",
        b"OBORO-rfc0015-stage-b-v3-prs-only",
    )?;
    absorb_rounding_geometry(
        transcript,
        proof.live_rows,
        proof.k_width,
        proof.regime,
        proof.carry_depth,
        proof.u_limbs,
    )?;
    transcript.absorb_phase1_root(b"rounding-witness-root", &proof.wit_root)?;
    transcript.begin_lookup_phase(&proof.mu_stack_root, 0)?;

    // 3. Replay lookup challenges.
    let alpha_16: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-16")?;
    reject_table_pole(alpha_16, RANGE16_TABLE_LEN)?;
    let alpha_14: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-14")?;
    reject_table_pole(alpha_14, RANGE14_TABLE_LEN)?;

    // 4. Replay (r_idx, z), absorb V_W, squeeze rho (unified tau = r_idx!).
    let mut r_idx = Vec::with_capacity(n);
    for _ in 0..n {
        r_idx.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-row-coord")?);
    }
    let z: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-digit-point")?;
    transcript.absorb_bytes(b"rfc0015-weight-claim-vw", &scalars_bytes([v_w]))?;
    let rho: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")?;

    // 5. Replay unified degree-3 sumcheck starting directly at claim = V_W!
    let mut claim = v_w;
    let mut s_star = Vec::with_capacity(n);
    for &cmsg in &proof.unified_rounds {
        let msg = [cmsg[0], claim - cmsg[0], cmsg[1], cmsg[2]];
        transcript.absorb_bytes(b"rfc0015-unified-cubic-v3", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord-v3")?;
        claim = eval_cubic(msg, r);
        s_star.push(r);
    }

    // 6. Verify range_16 GKR (g_top evaluated directly from committed column, ZERO p_lut!).
    let table16_sum = eval_table_fraction_sum(alpha_16, &proof.mu_16_sparse, RANGE16_TABLE_LEN)?;
    let (r_lut_16, leaf_16) = verify_compact_fraction_tree(
        transcript,
        b"rfc0015-range16-root",
        r16_len,
        table16_sum,
        &proof.range16_gkr,
    )?;
    let r_lut_16_row = &r_lut_16[..n];
    let r_lut_16_col = &r_lut_16[n..];
    let q16_leaf_val = eval_range16_leaf_mle_v3(
        proof.u_limbs,
        num_carries,
        g_top_col_index,
        y_col_index,
        r_lut_16_col,
        &proof.col_evals_at_lut16,
    );
    if leaf_16.num != F::ONE || leaf_16.den != alpha_16 - q16_leaf_val {
        return Err(IrError::InvalidLookup {
            reason: "Stage B v3 range_16 GKR leaf disagrees with committed witness columns",
        });
    }

    // 7. Absorb pushforward_root strictly BEFORE squeezing (lambda_pad, alpha_cell).
    transcript.absorb_digest(
        b"rfc0015-stage-b-v3-pushforward-root",
        &proof.pushforward_root,
    )?;
    let lambda_pad: F = transcript.squeeze_lookup_challenge(b"rfc0015-sb-v3-lambda-pad")?;
    let alpha_cell: F = transcript.squeeze_lookup_challenge(b"rfc0015-sb-v3-alpha-cell")?;
    let cell_table_len = schedule.unique_grids.len() * RANGE16_TABLE_LEN;
    reject_table_pole(alpha_cell, cell_table_len)?;

    let padded_wt =
        eval_eq_point(&r_idx, &s_star) - eval_prefix_eq2(proof.live_rows, &r_idx, &s_star);
    let alpha_cell_inv = alpha_cell.inv().ok_or(IrError::InvalidLookup {
        reason: "Stage B v3 cell lookup challenge hit zero pole",
    })?;
    let cell_table_sum =
        eval_compact_pushforward_fraction_sum(alpha_cell, &proof.pushforwards, cell_table_len)?
            + (lambda_pad * padded_wt) * alpha_cell_inv;

    // 8. Verify weighted cell_lut GKR and authenticate single-scalar p_rs pushforwards.
    let (r_cell, leaf_cell) = verify_compact_fraction_tree(
        transcript,
        b"rfc0015-sb-v3-cell-lut-root",
        padded_rows,
        cell_table_sum,
        &proof.cell_lut_gkr,
    )?;
    let eq_rs_live_at_cell = eval_prefix_eq3(proof.live_rows, &r_idx, &s_star, &r_cell);
    let eq_rs_all_at_cell = eval_prefix_eq3(padded_rows, &r_idx, &s_star, &r_cell);
    let expected_w_cell =
        eq_rs_live_at_cell + lambda_pad * (eq_rs_all_at_cell - eq_rs_live_at_cell);
    let grid_id_at_cell = schedule.eval_grid_id_mle(&r_cell)?;
    let key_at_cell =
        proof.col_evals_at_cell[y_col_index] + grid_id_at_cell.scale_m31(M31::new(65_536));
    if leaf_cell.num != expected_w_cell || leaf_cell.den != alpha_cell - key_at_cell {
        return Err(IrError::InvalidLookup {
            reason: "Stage B v3 cell_lut GKR leaf disagrees with committed y_words or p_rs weights",
        });
    }

    // Reconstruct all 10 oracle evaluations solely from p_rs and verify G_v3(s*) == claim!
    let oracle_evals = eval_compact_cell_mles_from_pushforwards(
        &proof.pushforwards,
        &schedule.unique_grids,
        proof.k_width,
        proof.u_limbs,
        proof.carry_depth,
        z,
        padded_wt,
    )?;
    let terminal_g = evaluate_unified_terminal_v3(
        proof.regime,
        proof.u_limbs,
        num_carries,
        z,
        &r_idx,
        &s_star,
        rho,
        &proof.col_evals_at_s,
        &oracle_evals,
    )?;
    if terminal_g != claim {
        return Err(invalid(
            "Stage B v3 unified rounding sumcheck terminal evaluation mismatch",
        ));
    }

    // 9. Optional range_14 GKR verification.
    let r_lut_14_row = if let Some(gkr14) = &proof.range14_gkr {
        let table14_sum =
            eval_table_fraction_sum(alpha_14, &proof.mu_14_sparse, RANGE14_TABLE_LEN)?;
        let (r_lut_14, leaf_14) = verify_compact_fraction_tree(
            transcript,
            b"rfc0015-range14-root",
            r14_len,
            table14_sum,
            gkr14,
        )?;
        let row_pt = r_lut_14[..n].to_vec();
        let col_pt = &r_lut_14[n..];
        let q14_leaf_val = eval_range14_leaf_mle(
            proof.regime,
            proof.u_limbs,
            num_carries,
            col_pt,
            &proof.col_evals_at_lut14[..inner_cols],
        );
        if leaf_14.num != F::ONE || leaf_14.den != alpha_14 - q14_leaf_val {
            return Err(IrError::InvalidLookup {
                reason: "Stage B v3 range_14 GKR leaf disagrees with committed witness columns",
            });
        }
        Some(row_pt)
    } else {
        None
    };

    // 10. Absorb all claimed column evaluations before squeezing fold RLCs.
    let (eta_col, eta_16, eta_cell, eta_14) = absorb_stage_b_claims_and_squeeze_rlcs(
        transcript,
        &proof.col_evals_at_s,
        &proof.col_evals_at_lut16,
        &proof.col_evals_at_cell,
        &proof.col_evals_at_lut14,
    )?;

    // 11. Replay multi-point folding sumcheck -> single witness PCS opening claim.
    let col_pows = powers(eta_col, expected_cols);
    let batch_at = |evals: &[F]| -> F {
        evals
            .iter()
            .zip(&col_pows)
            .fold(F::ZERO, |acc, (&v, &p)| acc + v * p)
    };
    let mut fold_claim = batch_at(&proof.col_evals_at_s)
        + eta_16 * batch_at(&proof.col_evals_at_lut16)
        + eta_cell * batch_at(&proof.col_evals_at_cell);
    if let Some(e14) = eta_14 {
        fold_claim += e14 * batch_at(&proof.col_evals_at_lut14);
    }

    let mut r_pcs = Vec::with_capacity(n);
    for &cmsg in &proof.fold_rounds {
        let msg = [cmsg[0], fold_claim - cmsg[0], cmsg[1]];
        transcript.absorb_bytes(b"rfc0015-fold-quad", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-fold-coord")?;
        fold_claim = super::sumcheck::eval_quad(msg, r);
        r_pcs.push(r);
    }

    let mut eq_comb = eval_eq_point(&s_star, &r_pcs)
        + eta_16 * eval_eq_point(r_lut_16_row, &r_pcs)
        + eta_cell * eval_eq_point(&r_cell, &r_pcs);
    if let (Some(e14), Some(p14)) = (eta_14, r_lut_14_row.as_deref()) {
        eq_comb += e14 * eval_eq_point(p14, &r_pcs);
    }
    let eq_inv = eq_comb.inv().ok_or_else(|| {
        invalid("Stage B v3 multi-point fold weight vanished at witness opening point")
    })?;
    let value = fold_claim * eq_inv;

    Ok(StageBOpeningClaim {
        wit_root: proof.wit_root,
        pushforward_root: proof.pushforward_root,
        y_col_index,
        r_idx,
        z,
        r_pcs,
        eta_col,
        value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_fp::accumulator::ExactDot;
    use crate::native_fp::carry_collapse::{build_carry_collapse_witness, eval_mle_m31_lsb};
    use oboro_core::{ArithmeticProfile, ObroHeader, RegimeFlags};

    fn fresh_v3_tr() -> Transcript512 {
        let mut tr = Transcript512::new(b"OBORO-succinct-bf16-stage-b-v3-test");
        let flags = RegimeFlags::from_bits_checked(0).unwrap();
        let hdr = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
        tr.absorb_wire_header(&hdr).unwrap();
        tr.absorb_phase1_root(b"registered-digit-codeword", &[0x5A; 64])
            .unwrap();
        tr
    }

    #[test]
    fn stage_b_v3_single_scalar_prs_roundtrips_ragged_multigrid_and_wide23() {
        let row_bits = 2u32;
        let positions = 13usize; // live_rows = 52 (non-power-of-two -> padded_rows = 64)
        let live_rows = positions * (1usize << row_bits);
        let k = 64usize;
        let mut pos_grids = Vec::with_capacity(positions);
        let mut diags = Vec::with_capacity(live_rows);
        let mut e0s = Vec::with_capacity(live_rows);
        let mut words = Vec::with_capacity(live_rows);
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for p in 0..positions {
            let (e0, width) = if p % 3 == 0 {
                (-14, 3)
            } else if p % 3 == 1 {
                (-11, 4)
            } else {
                (-8, 2)
            };
            pos_grids.push((e0, width));
            for _ in 0..(1usize << row_bits) {
                let mut row = Vec::with_capacity(width);
                let mut exact = ExactDot::default();
                for s in 0..width {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let raw = ((state >> 48) as i32 % 401) - 200;
                    row.push(raw);
                    exact.add(i128::from(raw), e0 + 7 * (s as i32)).unwrap();
                }
                words.push(exact.round_bf16().unwrap());
                diags.push(row);
                e0s.push(e0);
            }
        }
        let sched = StageBGridSchedule::from_position_grids(&pos_grids, row_bits).unwrap();
        assert_eq!(sched.unique_grids.len(), 3);

        for force_wide23 in [false, true] {
            let inner =
                build_carry_collapse_witness(&diags, &e0s, k, &words, force_wide23).unwrap();
            let sb = StageBCompactWitness::new(inner, &words, &sched).unwrap();
            assert_eq!(sb.y_col_index(), sb.committed_column_count() - 1);

            let mut p_tr = fresh_v3_tr();
            let (v_w, proof, p_open) =
                prove_stage_b_compact_rounding(&mut p_tr, &sb, &sched, [0x77; 64], |r_idx, z| {
                    let eq = build_eq_table_lsb(r_idx);
                    let max_s = diags.iter().map(Vec::len).max().unwrap_or(0);
                    let zp = powers(z, max_s);
                    Ok(diags.iter().enumerate().fold(F::ZERO, |acc, (i, row)| {
                        let poly = row.iter().zip(&zp).fold(F::ZERO, |s, (&c, &p)| {
                            s + p.scale_m31(M31::from_i64(i64::from(c)))
                        });
                        acc + eq[i] * poly
                    }))
                })
                .unwrap();

            let mut v_tr = fresh_v3_tr();
            let v_open = verify_stage_b_compact_rounding(&mut v_tr, &proof, &sched, v_w).unwrap();
            assert_eq!(p_open, v_open);

            // Check opened witness evaluation matches committed columns directly:
            let cols = sb.committed_columns();
            let cp = powers(v_open.eta_col, cols.len());
            let expected = cols.iter().zip(&cp).fold(F::ZERO, |acc, (col, &p)| {
                acc + p * eval_mle_m31_lsb(col, &v_open.r_pcs)
            });
            assert_eq!(expected, v_open.value);
        }
    }

    #[test]
    fn stage_b_v3_singleton_n_zero_and_exact_pow2_roundtrip() {
        for (positions, row_bits) in [(1usize, 0u32), (8usize, 1u32)] {
            let live_rows = positions * (1usize << row_bits);
            let diags = vec![vec![12, -3, 7]; live_rows];
            let e0s = vec![-12; live_rows];
            let mut exact = ExactDot::default();
            for (s, &c) in diags[0].iter().enumerate() {
                exact.add(i128::from(c), -12 + 7 * (s as i32)).unwrap();
            }
            let y = exact.round_bf16().unwrap();
            let words = vec![y; live_rows];
            let pos_grids = vec![(-12, 3); positions];
            let sched = StageBGridSchedule::from_position_grids(&pos_grids, row_bits).unwrap();
            let inner = build_carry_collapse_witness(&diags, &e0s, 16, &words, false).unwrap();
            let sb = StageBCompactWitness::new(inner, &words, &sched).unwrap();
            let mut p_tr = fresh_v3_tr();
            let (v_w, proof, p_open) =
                prove_stage_b_compact_rounding(&mut p_tr, &sb, &sched, [0x22; 64], |r_idx, z| {
                    let eq = build_eq_table_lsb(r_idx);
                    let zp = powers(z, 3);
                    Ok(diags.iter().enumerate().fold(F::ZERO, |acc, (i, row)| {
                        let poly = row.iter().zip(&zp).fold(F::ZERO, |s, (&c, &p)| {
                            s + p.scale_m31(M31::from_i64(i64::from(c)))
                        });
                        acc + eq[i] * poly
                    }))
                })
                .unwrap();
            let mut v_tr = fresh_v3_tr();
            let v_open = verify_stage_b_compact_rounding(&mut v_tr, &proof, &sched, v_w).unwrap();
            assert_eq!(p_open, v_open);
        }
    }
}
