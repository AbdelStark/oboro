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
    eval_range14_leaf_mle, eval_table_fraction_sum, fold_ext_lsb, hash_mu_stack, interp023,
    interp023_m31, powers, prove_fraction_tree, reject_table_pole, run_multipoint_fold_sumcheck,
    scalars_bytes, FoldPoint, FractionPair, RangeLookupGkrProof,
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

#[inline]
fn fold_m31_lsb_slice(src: &[M31], r: F) -> Vec<F> {
    let half = src.len() / 2;
    let mut out = Vec::with_capacity(half);
    for p in src.chunks_exact(2) {
        out.push(F::from_m31(p[0]) + r.scale_m31(p[1] - p[0]));
    }
    out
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
/// - Merges the three linear terms `H_L - rho^4 * H_oo - rho^5 * H_mtopm1` into one table.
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

    let eq_r = build_eq_table_lsb(r_idx);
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

    struct SetupChunk {
        eq_live: Vec<F>,
        h_dtop: Vec<F>,
        h_aux: Vec<F>,
        h_co: Vec<F>,
        h_cc: Vec<F>,
        h_const: Vec<F>,
        h_ge_u: Vec<Vec<F>>,
        h_lt_u: Vec<Vec<F>>,
        w_lin: Vec<F>,
    }

    let build_setup_chunk = |start: usize, len: usize| -> SetupChunk {
        let mut eq_live = vec![F::ZERO; len];
        let mut h_dtop = vec![F::ZERO; len];
        let mut h_aux = vec![F::ZERO; len];
        let mut h_co = vec![F::ZERO; len];
        let mut h_cc = vec![F::ZERO; len];
        let mut h_const = vec![F::ZERO; len];
        let mut h_ge_u = vec![vec![F::ZERO; len]; u_limbs];
        let mut h_lt_u = vec![vec![F::ZERO; len]; u_limbs];
        let mut w_lin = vec![F::ZERO; len];

        for local in 0..len {
            let idx = start + local;
            let cell = &inner.cells[idx];
            let eqr = eq_r[idx];
            for u in 0..u_limbs {
                if u >= cell.u_top {
                    h_ge_u[u][local] = eqr;
                } else {
                    h_lt_u[u][local] = eqr;
                }
            }
            let mut lin = -k_bias;
            for u in 0..u_limbs {
                let d_val = inner.d_limbs[u][idx];
                if d_val != M31::ZERO {
                    lin += z2_pows[u].scale_m31(d_val);
                }
            }
            for s in 0..num_carries {
                let q_val = inner.q_lo[s][idx];
                if q_val != M31::ZERO {
                    lin += fz_pows[s].scale_m31(q_val);
                }
            }
            if inner.regime == CarryRegime::Wide23 {
                for s in 0..num_carries {
                    let qh = inner.q_hi[s][idx];
                    if qh != M31::ZERO {
                        lin += fz_hi_pows[s].scale_m31(qh);
                    }
                }
            }
            w_lin[local] = lin;

            if idx < inner.live_rows {
                eq_live[local] = eqr;
                let hd = if cell.u_top == 0 {
                    eqr
                } else {
                    eqr * z2_pows[cell.u_top]
                };
                h_dtop[local] = hd;

                // Fold L_z(idx) * eqr directly into h_const!
                let mut l_poly = F::ZERO;
                for off in 0..3 {
                    let digit = cell.l_digits[off];
                    if digit != 0 {
                        l_poly +=
                            z_pows[cell.l_start + off].scale_m31(M31::from_i64(i64::from(digit)));
                    }
                }
                let mut c_val = eqr * l_poly;
                if cell.m_top > 1 {
                    c_val -= (rho5 * eqr).scale_m31(M31::new(cell.m_top - 1));
                }
                match cell.mode {
                    CellBoundaryMode::ClosedClosed => {
                        h_cc[local] = eqr;
                        h_aux[local] = hd.scale_m31(M31::new(cell.m_top));
                    }
                    CellBoundaryMode::OpenOpen => {
                        c_val -= rho4 * eqr;
                    }
                    CellBoundaryMode::ClosedOpen => {
                        h_co[local] = eqr;
                    }
                }
                h_const[local] = c_val;
            } else {
                h_co[local] = eqr;
            }
        }
        SetupChunk {
            eq_live,
            h_dtop,
            h_aux,
            h_co,
            h_cc,
            h_const,
            h_ge_u,
            h_lt_u,
            w_lin,
        }
    };

    let setup_workers = cc_workers(padded, 1_024);
    let (
        mut eq_live,
        mut h_dtop,
        mut h_aux,
        mut h_co,
        mut h_cc,
        mut h_const,
        mut h_ge_u,
        mut h_lt_u,
        mut w_lin,
    ) = if setup_workers <= 1 {
        let c = build_setup_chunk(0, padded);
        (
            c.eq_live, c.h_dtop, c.h_aux, c.h_co, c.h_cc, c.h_const, c.h_ge_u, c.h_lt_u, c.w_lin,
        )
    } else {
        let chunk = padded.div_ceil(setup_workers);
        let parts: Vec<SetupChunk> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut start = 0usize;
            while start < padded {
                let len = chunk.min(padded - start);
                handles.push(scope.spawn(move || build_setup_chunk(start, len)));
                start += len;
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut eq_live = Vec::with_capacity(padded);
        let mut h_dtop = Vec::with_capacity(padded);
        let mut h_aux = Vec::with_capacity(padded);
        let mut h_co = Vec::with_capacity(padded);
        let mut h_cc = Vec::with_capacity(padded);
        let mut h_const = Vec::with_capacity(padded);
        let mut h_ge_u = vec![Vec::with_capacity(padded); u_limbs];
        let mut h_lt_u = vec![Vec::with_capacity(padded); u_limbs];
        let mut w_lin = Vec::with_capacity(padded);
        for p in parts {
            eq_live.extend(p.eq_live);
            h_dtop.extend(p.h_dtop);
            h_aux.extend(p.h_aux);
            h_co.extend(p.h_co);
            h_cc.extend(p.h_cc);
            h_const.extend(p.h_const);
            for (dst, src) in h_ge_u.iter_mut().zip(p.h_ge_u) {
                dst.extend(src);
            }
            for (dst, src) in h_lt_u.iter_mut().zip(p.h_lt_u) {
                dst.extend(src);
            }
            w_lin.extend(p.w_lin);
        }
        (
            eq_live, h_dtop, h_aux, h_co, h_cc, h_const, h_ge_u, h_lt_u, w_lin,
        )
    };

    let mut eq_r_fold = eq_r.clone();
    let mut d_u_tbl: Vec<Vec<F>> = Vec::new();
    let mut d_top_tbl: Vec<F> = Vec::new();
    let mut aux_tbl: Vec<F> = Vec::new();
    let mut g_plus_d_tbl: Vec<F> = Vec::new();

    let mut claim = v_w;
    let mut unified_rounds = Vec::with_capacity(n);
    let mut s_star = Vec::with_capacity(n);

    for round_idx in 0..n {
        let half = eq_live.len() / 2;
        let workers = cc_workers(half, 512);

        let eval_r0_range = |j_start: usize, j_end: usize| -> [[F; 3]; 6] {
            let range = 2 * j_start..2 * j_end;
            let mut acc_base = F::cubic_pair_dot3(&eq_live[range.clone()], &w_lin[range]);
            let mut acc_ge = [F::ZERO; 3];
            let mut acc_co = [F::ZERO; 3];
            let mut acc_cc = [F::ZERO; 3];
            let mut acc_oo = [F::ZERO; 3];
            let mut acc_gtop = [F::ZERO; 3];
            for j in j_start..j_end {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let hdt = interp023(h_dtop[i0], h_dtop[i1]);
                let dt = interp023_m31(inner.d_top[i0], inner.d_top[i1]);
                let hax = interp023(h_aux[i0], h_aux[i1]);
                let ax = interp023_m31(inner.aux[i0], inner.aux[i1]);
                let hco = interp023(h_co[i0], h_co[i1]);
                let hcc = interp023(h_cc[i0], h_cc[i1]);
                let hcst = interp023(h_const[i0], h_const[i1]);
                let eqf = interp023(eq_r_fold[i0], eq_r_fold[i1]);
                let gd0 = witness.g_top[i0] + inner.d_top[i0];
                let gd1 = witness.g_top[i1] + inner.d_top[i1];
                let gd = interp023_m31(gd0, gd1);

                let mut sum_lt = [F::ZERO; 3];
                for u in 0..u_limbs {
                    let du0 = inner.d_limbs[u][i0];
                    let du1 = inner.d_limbs[u][i1];
                    if du0 == M31::ZERO && du1 == M31::ZERO {
                        continue;
                    }
                    let du = interp023_m31(du0, du1);
                    let hge = interp023(h_ge_u[u][i0], h_ge_u[u][i1]);
                    let hlt = interp023(h_lt_u[u][i0], h_lt_u[u][i1]);
                    for t in 0..3 {
                        if du[t] != M31::ZERO {
                            acc_ge[t] += hge[t].scale_m31(du[t]);
                            sum_lt[t] += hlt[t].scale_m31(du[t]);
                        }
                    }
                }
                for t in 0..3 {
                    acc_base[t] += hcst[t];
                    if dt[t] != M31::ZERO {
                        acc_base[t] += hdt[t].scale_m31(dt[t]);
                    }
                    if ax[t] != M31::ZERO {
                        acc_base[t] += hax[t].scale_m31(ax[t]);
                        acc_co[t] += hco[t].scale_m31(ax[t]);
                        let ax_m1 = ax[t] - M31::ONE;
                        if ax_m1 != M31::ZERO {
                            acc_cc[t] += hcc[t].scale_m31(ax[t] * ax_m1);
                        }
                        let mut inner_oo = sum_lt[t];
                        if dt[t] != M31::ZERO {
                            inner_oo += eqf[t].scale_m31(dt[t]);
                        }
                        acc_oo[t] += inner_oo.scale_m31(ax[t]);
                    }
                    if gd[t] != M31::ZERO {
                        acc_gtop[t] += eqf[t].scale_m31(gd[t]);
                    }
                }
            }
            [acc_base, acc_ge, acc_co, acc_cc, acc_oo, acc_gtop]
        };

        let eval_rn_range = |j_start: usize, j_end: usize| -> [[F; 3]; 6] {
            let range = 2 * j_start..2 * j_end;
            let mut acc_base = F::cubic_pair_dot3(&eq_live[range.clone()], &w_lin[range.clone()]);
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
            let acc_co = F::cubic_pair_dot3(&h_co[range.clone()], &aux_tbl[range.clone()]);
            let acc_gtop =
                F::cubic_pair_dot3(&eq_r_fold[range.clone()], &g_plus_d_tbl[range.clone()]);
            let hlt_slices: Vec<&[F]> = h_lt_u.iter().map(|v| &v[range.clone()]).collect();
            let du_slices: Vec<&[F]> = d_u_tbl.iter().map(|v| &v[range.clone()]).collect();
            let zero_oo = vec![F::ZERO; 2 * (j_end - j_start)];
            let (acc_cc, acc_oo) = F::unified_cubic_cc_oo_sum(
                &h_cc[range.clone()],
                &zero_oo,
                &eq_r_fold[range.clone()],
                &d_top_tbl[range.clone()],
                &aux_tbl[range],
                &hlt_slices,
                &du_slices,
            );
            [acc_base, acc_ge, acc_co, acc_cc, acc_oo, acc_gtop]
        };

        let [acc_base, acc_ge, acc_co, acc_cc, acc_oo, acc_gtop] = if workers <= 1 {
            if round_idx == 0 {
                eval_r0_range(0, half)
            } else {
                eval_rn_range(0, half)
            }
        } else {
            let per = half.div_ceil(workers);
            let parts: Vec<[[F; 3]; 6]> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut j0 = 0usize;
                while j0 < half {
                    let j1 = (j0 + per).min(half);
                    if round_idx == 0 {
                        let f = &eval_r0_range;
                        handles.push(scope.spawn(move || f(j0, j1)));
                    } else {
                        let f = &eval_rn_range;
                        handles.push(scope.spawn(move || f(j0, j1)));
                    }
                    j0 = j1;
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect()
            });
            let mut merged = [[F::ZERO; 3]; 6];
            for p in parts {
                for k in 0..6 {
                    for t in 0..3 {
                        merged[k][t] += p[k][t];
                    }
                }
            }
            merged
        };

        let combine = |t: usize| {
            acc_base[t]
                + rho * acc_ge[t]
                + rho2 * acc_co[t]
                + rho3 * acc_cc[t]
                + rho4 * acc_oo[t]
                + rho5 * acc_gtop[t]
        };
        let m0 = combine(0);
        let msg = [m0, claim - m0, combine(1), combine(2)];
        transcript.absorb_bytes(b"rfc0015-unified-cubic-v3", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord-v3")?;
        claim = eval_cubic(msg, r);
        unified_rounds.push(msg);
        s_star.push(r);

        if round_idx == 0 {
            d_u_tbl = inner
                .d_limbs
                .iter()
                .map(|col| fold_m31_lsb_slice(col, r))
                .collect();
            d_top_tbl = fold_m31_lsb_slice(&inner.d_top, r);
            aux_tbl = fold_m31_lsb_slice(&inner.aux, r);
            let g_plus_d_m31: Vec<M31> = witness
                .g_top
                .iter()
                .zip(&inner.d_top)
                .map(|(&g, &d)| g + d)
                .collect();
            g_plus_d_tbl = fold_m31_lsb_slice(&g_plus_d_m31, r);
        } else {
            for tbl in &mut d_u_tbl {
                fold_ext_lsb(tbl, r);
            }
            fold_ext_lsb(&mut d_top_tbl, r);
            fold_ext_lsb(&mut aux_tbl, r);
            fold_ext_lsb(&mut g_plus_d_tbl, r);
        }

        if !cfg!(miri) && half >= 512 {
            std::thread::scope(|scope| {
                scope.spawn(|| fold_ext_lsb_in_place(&mut eq_live, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut w_lin, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_dtop, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_aux, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_co, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_cc, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_const, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut eq_r_fold, r));
                for tbl in &mut h_ge_u {
                    scope.spawn(move || fold_ext_lsb_in_place(tbl, r));
                }
                for tbl in &mut h_lt_u {
                    scope.spawn(move || fold_ext_lsb_in_place(tbl, r));
                }
            });
        } else {
            fold_ext_lsb_in_place(&mut eq_live, r);
            fold_ext_lsb_in_place(&mut w_lin, r);
            fold_ext_lsb_in_place(&mut h_dtop, r);
            fold_ext_lsb_in_place(&mut h_aux, r);
            fold_ext_lsb_in_place(&mut h_co, r);
            fold_ext_lsb_in_place(&mut h_cc, r);
            fold_ext_lsb_in_place(&mut h_const, r);
            fold_ext_lsb_in_place(&mut eq_r_fold, r);
            for tbl in &mut h_ge_u {
                fold_ext_lsb_in_place(tbl, r);
            }
            for tbl in &mut h_lt_u {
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
    let (range16_gkr, r_lut_16) =
        prove_fraction_tree(transcript, b"rfc0015-range16-root", &q16, alpha_16)?;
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
        let (proof14, r_lut_14) =
            prove_fraction_tree(transcript, b"rfc0015-range14-root", &q14, alpha_14)?;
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
