//! RFC-0015 Stage B: Committed-Output Succinct BF16 Single-Rounding Argument (`OBRB` v1).
//!
//! Eliminates per-output `OBRY` served-output transmission for hidden layers by committing the
//! rounded BF16 words `y_word[0..live_rows]` inside the same `W_wit` Circle-Ligerito matrix and
//! authenticating all 10 `CellMleEvals` via one batched weighted `LogUp-Star` binary fraction-tree
//! GKR proof over the finite BF16 cell table (`<= 65,280` finite words per unique `(e0, s_p)` grid).
//!
//! - Zero `OBRY` bytes and zero `OBPC` bytes required by the verifier.
//! - Verifier work for cell-MLE reconstruction is `O(|active_words| <= 65,280 * G)` — independent of
//!   row count `N` (up to `2^27` per lookup partition).
//! - Non-finite BF16 words (`NaN`, `±Inf`) and out-of-range `M31` words in committed `y_word` are
//!   rejected fail-closed with soundness `<= (N + |T|) / |Ext16M31| <= 2^-468`.

use crate::IrError;
use oboro_core::{ChallengePhase, Ext16M31 as F, ExtensionField, Sha512, Transcript512, M31};
use std::collections::BTreeMap;

use super::cell::{
    bf16_rounding_cell, cc_workers, invalid, CarryCollapseWitness, CarryRegime, CellBoundaryMode,
    MAX_CARRY_DEPTH, MAX_LOOKUP_PARTITION_SIZE, RANGE14_TABLE_LEN, RANGE16_TABLE_LEN,
};
use super::sumcheck::{
    absorb_rounding_geometry, build_eq_table_lsb, build_fraction_tree_levels, decode_sparse_mu,
    encode_sparse_mu, eval_committed_cols_with_eq, eval_cubic, eval_eq_point, eval_quad,
    eval_range14_leaf_mle, eval_range16_leaf_mle, eval_table_fraction_sum,
    evaluate_unified_terminal, hash_mu_stack, powers, prove_fraction_tree, reject_table_pole,
    run_gkr_internal_layer, run_gkr_state_rounds, run_multipoint_fold_sumcheck,
    run_unified_rounding_sumcheck, scalars_bytes, verify_fraction_tree, CellMleEvals, FoldPoint,
    FractionLayerProof, FractionPair, RangeLookupGkrProof,
};

/// Maximum distinct `(e0, s_p)` grids permitted in a single Stage B committed rounding batch
/// (`16 * 65,536 = 1,048,576 << M31_PRIME`).
pub const MAX_STAGE_B_UNIQUE_GRIDS: usize = 16;

/// Public per-position grid schedule mapping each position `p` to one of `<= 16` unique
/// `(e0, s_p)` pairs. Every output `o in 0..R*` at position `p` shares `grid_id_per_position[p]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBGridSchedule {
    pub unique_grids: Vec<(i32, usize)>,
    pub grid_id_per_position: Vec<u8>,
    pub row_bits: u32,
}

impl StageBGridSchedule {
    /// Builds a canonical schedule from per-position `(e0, s_p)` pairs and `row_bits = log2(R*)`.
    pub fn from_position_grids(pos_grids: &[(i32, usize)], row_bits: u32) -> Result<Self, IrError> {
        if pos_grids.is_empty() || row_bits > 24 {
            return Err(invalid("invalid Stage B grid schedule dimensions"));
        }
        let mut unique_grids: Vec<(i32, usize)> = Vec::new();
        let mut grid_id_per_position = Vec::with_capacity(pos_grids.len());
        for &g in pos_grids {
            if let Some(id) = unique_grids.iter().position(|&u| u == g) {
                grid_id_per_position.push(id as u8);
            } else {
                if unique_grids.len() >= MAX_STAGE_B_UNIQUE_GRIDS {
                    return Err(invalid(
                        "Stage B batch exceeds MAX_STAGE_B_UNIQUE_GRIDS (16)",
                    ));
                }
                let id = unique_grids.len() as u8;
                unique_grids.push(g);
                grid_id_per_position.push(id);
            }
        }
        Ok(Self {
            unique_grids,
            grid_id_per_position,
            row_bits,
        })
    }

    /// Number of live rows (`positions * 2^{row_bits}`).
    pub fn live_rows(&self) -> Result<usize, IrError> {
        let r_pow2 = 1usize
            .checked_shl(self.row_bits)
            .ok_or_else(|| invalid("Stage B row_bits shift overflow"))?;
        self.grid_id_per_position
            .len()
            .checked_mul(r_pow2)
            .ok_or_else(|| invalid("Stage B live_rows overflow"))
    }

    /// Validates internal invariants before prover or verifier execution.
    pub fn validate(&self) -> Result<(), IrError> {
        if self.unique_grids.is_empty()
            || self.unique_grids.len() > MAX_STAGE_B_UNIQUE_GRIDS
            || self.grid_id_per_position.is_empty()
            || self.row_bits > 24
        {
            return Err(invalid("invalid Stage B grid schedule"));
        }
        for &gid in &self.grid_id_per_position {
            if usize::from(gid) >= self.unique_grids.len() {
                return Err(invalid("Stage B grid_id exceeds unique_grids length"));
            }
        }
        Ok(())
    }

    /// Expands per-position grid IDs to a `padded_rows`-length vector (`0` on padding rows).
    pub fn expand_grid_ids(&self, padded_rows: usize) -> Result<Vec<u8>, IrError> {
        let r_pow2 = 1usize << self.row_bits;
        let live = self.live_rows()?;
        if live > padded_rows {
            return Err(invalid("Stage B live_rows exceeds padded_rows"));
        }
        let mut out = vec![0u8; padded_rows];
        for (p, &gid) in self.grid_id_per_position.iter().enumerate() {
            let start = p * r_pow2;
            out[start..start + r_pow2].fill(gid);
        }
        Ok(out)
    }

    /// Evaluates `MLE(grid_id)(r_cell)` in `O(P)` field operations using the factorization
    /// `sum_{o < R*} eq(r_cell[..row_bits], o) == 1`.
    pub fn eval_grid_id_mle(&self, r_cell: &[F]) -> Result<F, IrError> {
        let rb = self.row_bits as usize;
        if r_cell.len() < rb {
            return Err(invalid("Stage B r_cell shorter than row_bits"));
        }
        if self.unique_grids.len() <= 1 {
            return Ok(F::ZERO);
        }
        let pos_eq = build_eq_table_lsb(&r_cell[rb..]);
        if self.grid_id_per_position.len() > pos_eq.len() {
            return Err(invalid(
                "Stage B position count exceeds r_cell position cube",
            ));
        }
        let mut acc = F::ZERO;
        for (&gid, &eq_p) in self.grid_id_per_position.iter().zip(&pos_eq) {
            if gid != 0 {
                acc += eq_p.scale_m31(M31::new(u32::from(gid)));
            }
        }
        Ok(acc)
    }
}

/// One sparse weighted pushforward entry for Stage B committed-output cell lookup:
/// `key = (grid_id << 16) | bf16_word` (strictly finite BF16 word, strictly ascending keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageBPushforwardEntry {
    pub key: u32,
    pub p_r: F,
    pub p_rs: F,
    pub p_ts: F,
    pub p_lut: F,
}

/// Stage B witness pairing a carry-collapse witness with the committed rounded BF16 words
/// (`y_words` stored as the final committed `M31` column in `W_wit` and range-checked in
/// `range_16` to prevent cross-grid `M31` wrap when `unique_grids.len() > 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBWitness {
    pub inner: CarryCollapseWitness,
    /// Committed finite BF16 words (`0..65_536` in `M31`, `0` on padding rows `live..padded`).
    pub y_words: Vec<M31>,
    /// Public per-row grid ID (`0..unique_grids.len()`, `0` on padding rows).
    pub grid_ids: Vec<u8>,
    /// Combined `range_16` multiplicity histogram covering `q_lo`, `d_top`, `g_top`, `y_words`,
    /// and power-of-two column padding.
    pub mu_16: Vec<M31>,
}

impl StageBWitness {
    /// Builds a Stage B witness from an honest `CarryCollapseWitness`, served finite BF16 words,
    /// and the public `StageBGridSchedule`.
    pub fn new(
        inner: CarryCollapseWitness,
        served_words: &[u16],
        schedule: &StageBGridSchedule,
    ) -> Result<Self, IrError> {
        schedule.validate()?;
        if served_words.len() != inner.live_rows || schedule.live_rows()? != inner.live_rows {
            return Err(invalid(
                "Stage B witness served_words or schedule length mismatch",
            ));
        }
        let mut y_words = vec![M31::ZERO; inner.padded_rows];
        for (dst, &w) in y_words.iter_mut().zip(served_words) {
            if (w & 0x7F80) == 0x7F80 {
                return Err(invalid("non-finite BF16 word rejected in Stage B witness"));
            }
            *dst = M31::new(u32::from(w));
        }
        let grid_ids = schedule.expand_grid_ids(inner.padded_rows)?;
        let mu_16 = Self::build_mu_16(&inner, &y_words)?;
        Ok(Self {
            inner,
            y_words,
            grid_ids,
            mu_16,
        })
    }

    /// Recomputes `range_16` multiplicities covering `inner`'s `q_lo`, `d_top`, `g_top`, plus
    /// `y_words` and power-of-two column padding.
    pub fn build_mu_16(inner: &CarryCollapseWitness, y_words: &[M31]) -> Result<Vec<M31>, IrError> {
        let num_carries = inner.num_carries();
        let inner_cols = num_carries + 2;
        let sb_cols = num_carries + 3;
        let inner_pow2 = inner_cols.next_power_of_two();
        let sb_pow2 = sb_cols.next_power_of_two();
        let q16_len = sb_pow2
            .checked_mul(inner.padded_rows)
            .ok_or_else(|| invalid("Stage B range_16 query count overflow"))?;
        if q16_len > MAX_LOOKUP_PARTITION_SIZE {
            return Err(invalid(
                "Stage B range_16 lookup partition exceeds 2^27 cap",
            ));
        }
        let mut mu_16 = inner.mu_16.clone();
        let old_pad = ((inner_pow2 - inner_cols) * inner.padded_rows) as u32;
        let new_pad = ((sb_pow2 - sb_cols) * inner.padded_rows) as u32;
        let adjusted_zero = mu_16[0]
            .value()
            .checked_sub(old_pad)
            .and_then(|v| v.checked_add(new_pad))
            .ok_or_else(|| invalid("Stage B mu_16 padding adjustment overflow"))?;
        mu_16[0] = M31::new(adjusted_zero);
        for &w in y_words {
            let v = w.value() as usize;
            if v >= RANGE16_TABLE_LEN {
                return Err(invalid("Stage B y_word exceeds range_16 table bound"));
            }
            mu_16[v] += M31::ONE;
        }
        Ok(mu_16)
    }

    /// Builds the power-of-two padded `range_16` query vector containing `q_lo`, `d_top`,
    /// `g_top = (m_top - 1) - d_top`, and `y_words` (blocking cross-grid `M31` wrap).
    pub fn build_range16_queries(&self) -> Result<Vec<M31>, IrError> {
        let num_carries = self.inner.num_carries();
        let sb_cols = num_carries + 3;
        let sb_pow2 = sb_cols.next_power_of_two();
        let total = sb_pow2
            .checked_mul(self.inner.padded_rows)
            .ok_or_else(|| invalid("Stage B range_16 query vector overflow"))?;
        if total > MAX_LOOKUP_PARTITION_SIZE {
            return Err(invalid(
                "Stage B range_16 lookup partition exceeds 2^27 cap",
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
        for (dst, (cell, &dt)) in queries[offset..offset + self.inner.padded_rows]
            .iter_mut()
            .zip(self.inner.cells.iter().zip(&self.inner.d_top))
        {
            *dst = M31::new(cell.m_top - 1) - dt;
        }
        offset += self.inner.padded_rows;
        queries[offset..offset + self.inner.padded_rows].copy_from_slice(&self.y_words);
        Ok(queries)
    }

    /// Total committed `M31` columns in `W_wit` (`inner.committed_column_count() + 1`).
    pub fn committed_column_count(&self) -> usize {
        self.inner.committed_column_count() + 1
    }

    /// Zero-based index of the committed `y_words` column inside `W_wit`.
    pub fn y_col_index(&self) -> usize {
        self.inner.committed_column_count()
    }

    /// All committed `M31` witness columns in canonical order: `[inner_cols..., y_words]`.
    pub fn committed_columns(&self) -> Vec<&[M31]> {
        let mut cols = self.inner.committed_columns();
        cols.push(&self.y_words);
        cols
    }
}

/// Complete Stage B committed-output succinct BF16 rounding proof (zero `OBRY` bytes needed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBCommittedRoundingProof {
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
    pub pushforwards: Vec<StageBPushforwardEntry>,
    pub unified_rounds: Vec<[F; 4]>,
    pub col_evals_at_s: Vec<F>,
    pub range16_gkr: RangeLookupGkrProof,
    pub col_evals_at_lut16: Vec<F>,
    pub cell_lut_gkr: RangeLookupGkrProof,
    pub col_evals_at_cell: Vec<F>,
    pub range14_gkr: Option<RangeLookupGkrProof>,
    pub col_evals_at_lut14: Vec<F>,
    pub fold_rounds: Vec<[F; 3]>,
}

/// Terminal Stage B witness opening claim handed off to Circle-Ligerito, including `wit_root`
/// and `y_col_index` so downstream layer sumchecks can bind directly to committed `y_words`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBOpeningClaim {
    pub wit_root: [u8; 64],
    pub pushforward_root: [u8; 64],
    pub y_col_index: usize,
    pub r_idx: Vec<F>,
    pub z: F,
    pub r_pcs: Vec<F>,
    pub eta_col: F,
    pub value: F,
}

/// Exact `O(n)` prefix sum `sum_{idx < live} prod_{k < n} f_{bit(idx, k)}[k]`.
fn eval_prefix_prod(live: usize, f0: &[F], f1: &[F]) -> F {
    let n = f0.len();
    debug_assert_eq!(n, f1.len());
    if live == 0 {
        return F::ZERO;
    }
    if n == 0 {
        return F::ONE;
    }
    let full = 1usize << n;
    if live >= full {
        return f0
            .iter()
            .zip(f1)
            .fold(F::ONE, |acc, (&a, &b)| acc * (a + b));
    }
    let mut low_prod = Vec::with_capacity(n + 1);
    low_prod.push(F::ONE);
    let mut acc = F::ONE;
    for k in 0..n {
        acc *= f0[k] + f1[k];
        low_prod.push(acc);
    }
    let mut total = F::ZERO;
    let mut high_prod = F::ONE;
    for k in (0..n).rev() {
        if ((live >> k) & 1) == 1 {
            total += high_prod * f0[k] * low_prod[k];
            high_prod *= f1[k];
        } else {
            high_prod *= f0[k];
        }
    }
    total
}

/// Exact `O(n)` multilinear prefix evaluation `sum_{idx < live} eq(a, idx) * eq(c, idx)`.
pub fn eval_prefix_eq2(live: usize, a: &[F], c: &[F]) -> F {
    assert_eq!(a.len(), c.len());
    let f0: Vec<F> = a
        .iter()
        .zip(c)
        .map(|(&x, &y)| (F::ONE - x) * (F::ONE - y))
        .collect();
    let f1: Vec<F> = a.iter().zip(c).map(|(&x, &y)| x * y).collect();
    eval_prefix_prod(live, &f0, &f1)
}

/// Exact `O(n)` multilinear prefix evaluation `sum_{idx < live} eq(a, idx) * eq(b, idx) * eq(c, idx)`.
pub fn eval_prefix_eq3(live: usize, a: &[F], b: &[F], c: &[F]) -> F {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    let f0: Vec<F> = a
        .iter()
        .zip(b)
        .zip(c)
        .map(|((&x, &y), &z)| (F::ONE - x) * (F::ONE - y) * (F::ONE - z))
        .collect();
    let f1: Vec<F> = a
        .iter()
        .zip(b)
        .zip(c)
        .map(|((&x, &y), &z)| x * y * z)
        .collect();
    eval_prefix_prod(live, &f0, &f1)
}

/// Canonical SHA-512 digest binding unique `(e0, s_p)` grids and all sparse Stage B pushforward
/// entries strictly before squeezing `(lambda_w, alpha_cell)`.
pub fn hash_stage_b_pushforwards(
    unique_grids: &[(i32, usize)],
    entries: &[StageBPushforwardEntry],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-rfc0015-stage-b-pushforward-v1");
    h.update(&(unique_grids.len() as u32).to_le_bytes());
    for &(e0, s_p) in unique_grids {
        h.update(&e0.to_le_bytes());
        h.update(&(s_p as u32).to_le_bytes());
    }
    h.update(&(entries.len() as u32).to_le_bytes());
    let mut buf = Vec::with_capacity(4096);
    for e in entries {
        if buf.len() + 4 + 4 * F::WIRE_BYTES > 4096 {
            h.update(&buf);
            buf.clear();
        }
        buf.extend_from_slice(&e.key.to_le_bytes());
        e.p_r.write_le_bytes(&mut buf);
        e.p_rs.write_le_bytes(&mut buf);
        e.p_ts.write_le_bytes(&mut buf);
        e.p_lut.write_le_bytes(&mut buf);
    }
    if !buf.is_empty() {
        h.update(&buf);
    }
    h.finalize()
}

/// Validates strictly ascending finite keys in `entries` and reconstructs all 10 `CellMleEvals`
/// directly from the committed pushforwards in `O(|entries|)` — zero `OBRY` bytes needed.
#[allow(clippy::too_many_arguments)]
fn eval_cell_mles_from_pushforwards(
    entries: &[StageBPushforwardEntry],
    unique_grids: &[(i32, usize)],
    k_width: usize,
    u_limbs: usize,
    carry_depth: usize,
    live_rows: usize,
    z: F,
    tau: &[F],
    s_star: &[F],
) -> Result<CellMleEvals, IrError> {
    if entries.is_empty() {
        return Err(invalid("empty Stage B pushforward table"));
    }
    // Fail-closed key ordering & finite-word validation before parallel cell decoding.
    let mut prev_key: Option<u32> = None;
    for e in entries {
        if prev_key.is_some_and(|p| e.key <= p) {
            return Err(invalid("Stage B pushforward keys not strictly ascending"));
        }
        prev_key = Some(e.key);
        let grid_id = (e.key >> 16) as usize;
        let word = (e.key & 0xFFFF) as u16;
        if grid_id >= unique_grids.len() || (word & 0x7F80) == 0x7F80 {
            return Err(IrError::InvalidLookup {
                reason: "non-finite BF16 or out-of-range grid key in Stage B pushforward",
            });
        }
    }

    struct PfBucketAcc {
        bucket_l: Vec<F>,
        bucket_dtop: Vec<F>,
        bucket_aux: Vec<F>,
        bucket_utop: Vec<F>,
        eq_live: F,
        h_co: F,
        h_cc: F,
        h_oo: F,
        m_top_minus_one_at_lut16: F,
    }
    let eval_chunk = |slice: &[StageBPushforwardEntry]| -> Result<PfBucketAcc, IrError> {
        let mut acc = PfBucketAcc {
            bucket_l: vec![F::ZERO; carry_depth],
            bucket_dtop: vec![F::ZERO; u_limbs + 1],
            bucket_aux: vec![F::ZERO; u_limbs + 1],
            bucket_utop: vec![F::ZERO; u_limbs + 1],
            eq_live: F::ZERO,
            h_co: F::ZERO,
            h_cc: F::ZERO,
            h_oo: F::ZERO,
            m_top_minus_one_at_lut16: F::ZERO,
        };
        for e in slice {
            let grid_id = (e.key >> 16) as usize;
            let word = (e.key & 0xFFFF) as u16;
            let (e0, s_p) = unique_grids[grid_id];
            let cell = bf16_rounding_cell(word, e0, k_width, s_p)?;
            if cell.u_top > u_limbs
                || cell.m_top == 0
                || cell.l_max_index() >= carry_depth
                || 2 * cell.u_top >= carry_depth
            {
                return Err(invalid(
                    "Stage B BF16 cell exceeds declared carry or residual depth",
                ));
            }
            acc.eq_live += e.p_rs;
            acc.bucket_dtop[cell.u_top] += e.p_rs;
            acc.bucket_utop[cell.u_top] += e.p_ts;
            if cell.m_top > 1 {
                acc.m_top_minus_one_at_lut16 += e.p_lut.scale_m31(M31::new(cell.m_top - 1));
            }
            for off in 0..3 {
                let digit = cell.l_digits[off];
                if digit != 0 {
                    acc.bucket_l[cell.l_start + off] +=
                        e.p_r.scale_m31(M31::from_i64(i64::from(digit)));
                }
            }
            match cell.mode {
                CellBoundaryMode::ClosedClosed => {
                    acc.h_cc += e.p_ts;
                    acc.bucket_aux[cell.u_top] += e.p_rs.scale_m31(M31::new(cell.m_top));
                }
                CellBoundaryMode::OpenOpen => {
                    acc.h_oo += e.p_ts;
                }
                CellBoundaryMode::ClosedOpen => {
                    acc.h_co += e.p_ts;
                }
            }
        }
        Ok(acc)
    };

    let workers = cc_workers(entries.len(), 512);
    let PfBucketAcc {
        bucket_l,
        bucket_dtop,
        bucket_aux,
        mut bucket_utop,
        eq_live,
        mut h_co,
        h_cc,
        h_oo,
        m_top_minus_one_at_lut16,
    } = if workers <= 1 {
        eval_chunk(entries)?
    } else {
        let chunk = entries.len().div_ceil(workers);
        let parts: Vec<PfBucketAcc> = std::thread::scope(|scope| {
            let handles: Vec<_> = entries
                .chunks(chunk)
                .map(|c| scope.spawn(move || eval_chunk(c)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut merged = PfBucketAcc {
            bucket_l: vec![F::ZERO; carry_depth],
            bucket_dtop: vec![F::ZERO; u_limbs + 1],
            bucket_aux: vec![F::ZERO; u_limbs + 1],
            bucket_utop: vec![F::ZERO; u_limbs + 1],
            eq_live: F::ZERO,
            h_co: F::ZERO,
            h_cc: F::ZERO,
            h_oo: F::ZERO,
            m_top_minus_one_at_lut16: F::ZERO,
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
            merged.m_top_minus_one_at_lut16 += p.m_top_minus_one_at_lut16;
        }
        merged
    };

    // Add padded-row contribution (idx in live_rows..padded_rows: CO, u_top = 0, m_top = 1).
    let padded_wt = eval_eq_point(tau, s_star) - eval_prefix_eq2(live_rows, tau, s_star);
    h_co += padded_wt;
    bucket_utop[0] += padded_wt;

    let z_pows = powers(z, carry_depth);
    let v_l = bucket_l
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

    Ok(CellMleEvals {
        v_l,
        eq_live,
        h_dtop,
        h_aux,
        h_co,
        h_cc,
        h_oo,
        h_ge_u,
        h_lt_u,
        m_top_minus_one_at_lut16,
    })
}

/// Evaluates `sum_e (e.p_r + l*e.p_rs + l^2*e.p_ts + l^3*e.p_lut) / (alpha - e.key)` via
/// Montgomery batch inversion, failing closed on any table pole `0..table_len`.
fn eval_pushforward_fraction_sum(
    alpha: F,
    lambda_w: F,
    entries: &[StageBPushforwardEntry],
    table_len: usize,
) -> Result<F, IrError> {
    reject_table_pole(alpha, table_len)?;
    if entries.is_empty() {
        return Ok(F::ZERO);
    }
    let l2 = lambda_w * lambda_w;
    let l3 = l2 * lambda_w;
    let eval_chunk = |slice: &[StageBPushforwardEntry]| -> Result<F, IrError> {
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
            reason: "Stage B cell lookup challenge hit a table pole",
        })?;
        // Compute inverse denominators and batch numerator linear combinations via 8-wide SoA.
        let n = slice.len();
        let mut invs = vec![F::ZERO; n];
        for i in (0..n).rev() {
            invs[i] = inv_all * prefixes[i];
            inv_all *= denoms[i];
        }
        let mut total = F::ZERO;
        let mut nums = [F::ZERO; 64];
        let mut tmp = [F::ZERO; 64];
        let mut off = 0usize;
        while off < n {
            let m = 64.min(n - off);
            for i in 0..m {
                nums[i] = slice[off + i].p_r;
                tmp[i] = slice[off + i].p_rs;
            }
            F::add_scaled_slice(&mut nums[..m], &tmp[..m], lambda_w);
            for i in 0..m {
                tmp[i] = slice[off + i].p_ts;
            }
            F::add_scaled_slice(&mut nums[..m], &tmp[..m], l2);
            for i in 0..m {
                tmp[i] = slice[off + i].p_lut;
            }
            F::add_scaled_slice(&mut nums[..m], &tmp[..m], l3);
            total += F::dot(&nums[..m], &invs[off..off + m]);
            off += m;
        }
        Ok(total)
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

/// Proves a weighted binary fraction-tree GKR reduction over `(w[i], alpha - key[i])`.
///
/// Builds level `depth - 1` directly from `(weights, keys)` without materializing a `len`-element
/// leaf `Vec<FractionPair>` and initializes the bottom GKR layer directly with zero `Ext16*Ext16`
/// muls per leaf.
pub(super) fn prove_weighted_fraction_tree(
    tr: &mut Transcript512,
    label: &[u8],
    weights: &[F],
    keys: &[M31],
    alpha: F,
) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
    let len = weights.len();
    if len == 0 || len != keys.len() || !len.is_power_of_two() {
        return Err(invalid(
            "weighted fraction tree length must be a matching power of two",
        ));
    }
    let depth = len.ilog2() as usize;
    if depth == 0 {
        let root = FractionPair {
            num: weights[0],
            den: alpha - F::from_m31(keys[0]),
        };
        tr.absorb_bytes(label, &scalars_bytes([root.num, root.den]))?;
        return Ok((
            RangeLookupGkrProof {
                root,
                layers: Vec::new(),
            },
            Vec::new(),
        ));
    }

    // Build level_above_leaves directly:
    //   num = (w0 + w1)*alpha - w0*k1 - w1*k0
    //   den = alpha^2 - alpha*(k0 + k1) + k0*k1
    // Only ONE hoisted 8-wide SoA `alpha` scaling per pair (vs 3 scalar Ext16*Ext16 muls).
    let alpha_sq = alpha * alpha;
    let leaf_pairs = len / 2;
    let fill_above = |dst_c: &mut [(F, F)], w_c: &[F], k_c: &[M31]| {
        let mut sums = [F::ZERO; 64];
        let mut nums = [F::ZERO; 64];
        let mut off = 0usize;
        while off < dst_c.len() {
            let m = 64.min(dst_c.len() - off);
            for i in 0..m {
                let p = 2 * (off + i);
                let w0 = w_c[p];
                let w1 = w_c[p + 1];
                let k0 = k_c[p];
                let k1 = k_c[p + 1];
                sums[i] = w0 + w1;
                nums[i] = -(w0.scale_m31(k1) + w1.scale_m31(k0));
            }
            F::add_scaled_slice(&mut nums[..m], &sums[..m], alpha);
            for i in 0..m {
                let p = 2 * (off + i);
                let k0 = k_c[p];
                let k1 = k_c[p + 1];
                let den = alpha_sq - alpha.scale_m31(k0 + k1) + F::from_m31(k0 * k1);
                dst_c[off + i] = (nums[i], den);
            }
            off += m;
        }
    };
    let mut level_above_leaves = vec![(F::ZERO, F::ZERO); leaf_pairs];
    let leaf_workers = cc_workers(leaf_pairs, 2_048);
    if leaf_workers <= 1 {
        fill_above(&mut level_above_leaves, weights, keys);
    } else {
        let per = leaf_pairs.div_ceil(leaf_workers);
        std::thread::scope(|scope| {
            for ((dst_c, w_c), k_c) in level_above_leaves
                .chunks_mut(per)
                .zip(weights.chunks(2 * per))
                .zip(keys.chunks(2 * per))
            {
                scope.spawn(move || fill_above(dst_c, w_c, k_c));
            }
        });
    }

    let levels = build_fraction_tree_levels(level_above_leaves);
    let root = FractionPair {
        num: levels[0][0].0,
        den: levels[0][0].1,
    };
    tr.absorb_bytes(label, &scalars_bytes([root.num, root.den]))?;

    let mut point_lsb: Vec<F> = Vec::with_capacity(depth);
    let mut layers = Vec::with_capacity(depth);
    let mut parent = root;

    for d in 0..depth {
        let (rounds, end_children, next_point) = if d == 0 {
            let pair = if depth == 1 {
                [
                    FractionPair {
                        num: weights[0],
                        den: alpha - F::from_m31(keys[0]),
                    },
                    FractionPair {
                        num: weights[1],
                        den: alpha - F::from_m31(keys[1]),
                    },
                ]
            } else {
                [
                    FractionPair {
                        num: levels[1][0].0,
                        den: levels[1][0].1,
                    },
                    FractionPair {
                        num: levels[1][1].0,
                        den: levels[1][1].1,
                    },
                ]
            };
            if pair[0].join(pair[1]) != parent {
                return Err(invalid("weighted fraction tree root join mismatch"));
            }
            (Vec::new(), pair, Vec::new())
        } else if d + 1 == depth {
            // Bottom leaf layer directly from (weights, keys): rc = w1 + eta*alpha - eta*k1
            // uses ZERO Ext16*Ext16 muls during state initialization.
            tr.absorb_bytes(
                b"rfc0015-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
            let eta_alpha = eta * alpha;
            let mut state = vec![[F::ZERO; 4]; leaf_pairs];
            if leaf_workers <= 1 {
                for (dst, (w2, k2)) in state
                    .iter_mut()
                    .zip(weights.chunks_exact(2).zip(keys.chunks_exact(2)))
                {
                    let d0 = alpha - F::from_m31(k2[0]);
                    let d1 = alpha - F::from_m31(k2[1]);
                    let rc = w2[1] + eta_alpha - eta.scale_m31(k2[1]);
                    *dst = [w2[0], d0, d1, rc];
                }
            } else {
                let per = leaf_pairs.div_ceil(leaf_workers);
                std::thread::scope(|scope| {
                    for ((dst_c, w_c), k_c) in state
                        .chunks_mut(per)
                        .zip(weights.chunks(2 * per))
                        .zip(keys.chunks(2 * per))
                    {
                        scope.spawn(move || {
                            for (dst, (w2, k2)) in dst_c
                                .iter_mut()
                                .zip(w_c.chunks_exact(2).zip(k_c.chunks_exact(2)))
                            {
                                let d0 = alpha - F::from_m31(k2[0]);
                                let d1 = alpha - F::from_m31(k2[1]);
                                let rc = w2[1] + eta_alpha - eta.scale_m31(k2[1]);
                                *dst = [w2[0], d0, d1, rc];
                            }
                        });
                    }
                });
            }
            run_gkr_state_rounds(tr, parent, eta, &point_lsb, d, state)?
        } else {
            run_gkr_internal_layer(tr, parent, &point_lsb, d, &levels[d + 1])?
        };

        tr.absorb_bytes(
            b"rfc0015-gkr-children",
            &scalars_bytes([
                end_children[0].num,
                end_children[0].den,
                end_children[1].num,
                end_children[1].den,
            ]),
        )?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-branch")?;
        let mut next_full = Vec::with_capacity(d + 1);
        next_full.push(branch);
        next_full.extend_from_slice(&next_point);
        point_lsb = next_full;
        parent = end_children[0].mix(end_children[1], branch);
        layers.push(FractionLayerProof {
            rounds,
            children: end_children,
        });
    }

    Ok((RangeLookupGkrProof { root, layers }, point_lsb))
}

pub(super) fn absorb_stage_b_claims_and_squeeze_rlcs(
    tr: &mut Transcript512,
    at_s: &[F],
    at_lut16: &[F],
    at_cell: &[F],
    at_lut14: &[F],
) -> Result<(F, F, F, Option<F>), IrError> {
    let total = at_s.len() + at_lut16.len() + at_cell.len() + at_lut14.len();
    tr.begin_typed_claim_batch::<F>(total)?;
    for &v in at_s {
        tr.absorb_virtual_claim(b"rfc0015-sb-col-at-s", v)?;
    }
    for &v in at_lut16 {
        tr.absorb_virtual_claim(b"rfc0015-sb-col-at-lut16", v)?;
    }
    for &v in at_cell {
        tr.absorb_virtual_claim(b"rfc0015-sb-col-at-cell", v)?;
    }
    for &v in at_lut14 {
        tr.absorb_virtual_claim(b"rfc0015-sb-col-at-lut14", v)?;
    }
    let eta_col: F = tr.squeeze_batch_rlc_challenge(b"rfc0015-sb-col-rlc")?;
    let eta_16: F = tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0015-sb-point-16-rlc")?;
    let eta_cell: F = tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0015-sb-point-cell-rlc")?;
    let eta_14 = if at_lut14.is_empty() {
        None
    } else {
        Some(tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0015-sb-point-14-rlc")?)
    };
    Ok((eta_col, eta_16, eta_cell, eta_14))
}

/// Proves the RFC-0015 Stage B committed-output BF16 rounding argument over a statement-bound
/// linear `Transcript512` (requiring ZERO `OBRY` bytes on disk).
pub fn prove_stage_b_committed_rounding(
    transcript: &mut Transcript512,
    witness: &StageBWitness,
    schedule: &StageBGridSchedule,
    wit_root: [u8; 64],
    compute_v_w: impl FnOnce(&[F], F) -> Result<F, IrError>,
) -> Result<(F, StageBCommittedRoundingProof, StageBOpeningClaim), IrError> {
    transcript.require_field::<F>()?;
    schedule.validate()?;
    let inner = &witness.inner;
    inner.regime.check_span(inner.k_width)?;
    if schedule.live_rows()? != inner.live_rows
        || witness.y_words.len() != inner.padded_rows
        || witness.grid_ids.len() != inner.padded_rows
    {
        return Err(invalid("Stage B witness and schedule geometry mismatch"));
    }
    let n = inner.padded_rows.ilog2() as usize;
    let num_carries = inner.num_carries();

    // 1–2. Absorb geometry, wit_root (committing y_words + carries/residuals), and mu_stack_root.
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

    // 3. Squeeze lookup challenges (Zero-PoW C4, explicit pole rejection).
    let alpha_16: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-16")?;
    reject_table_pole(alpha_16, RANGE16_TABLE_LEN)?;
    let alpha_14: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-14")?;
    reject_table_pole(alpha_14, RANGE14_TABLE_LEN)?;

    // 4. Squeeze (r_idx, z), compute & absorb V_W, then squeeze (tau, rho).
    let mut r_idx = Vec::with_capacity(n);
    for _ in 0..n {
        r_idx.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-row-coord")?);
    }
    let z: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-digit-point")?;
    let v_w = compute_v_w(&r_idx, z)?;
    transcript.absorb_bytes(b"rfc0015-weight-claim-vw", &scalars_bytes([v_w]))?;

    let mut tau = Vec::with_capacity(n);
    for _ in 0..n {
        tau.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-tau-coord")?);
    }
    let rho: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")?;

    // 5. Unified degree-3 rounding sumcheck over n variables.
    let unified =
        run_unified_rounding_sumcheck(transcript, inner, &r_idx, z, v_w, &tau, rho, true)?;
    let eq_r = unified.eq_r;
    let eq_tau_orig = unified.eq_tau_orig;
    let unified_rounds = unified.unified_rounds;
    let s_star = unified.s_star;

    let committed_cols = witness.committed_columns();
    let eq_s = build_eq_table_lsb(&s_star);
    let col_evals_at_s = eval_committed_cols_with_eq(&committed_cols, &eq_s);

    // 6. range_16 binary fraction-tree GKR (including y_words in [0, 65_535]) -> r_lut_16_row.
    let q16 = witness.build_range16_queries()?;
    let (range16_gkr, r_lut_16) =
        prove_fraction_tree(transcript, b"rfc0015-range16-root", &q16, alpha_16)?;
    let r_lut_16_row = &r_lut_16[..n];
    let eq_16 = build_eq_table_lsb(r_lut_16_row);
    let col_evals_at_lut16 = eval_committed_cols_with_eq(&committed_cols, &eq_16);

    // 7. Build sparse Stage B weighted pushforwards over active finite (grid_id, y_word) keys
    // and absorb pushforward_root strictly BEFORE squeezing (lambda_w, alpha_cell).
    let pf_workers = cc_workers(inner.padded_rows, 2_048);
    let mut keys_m31 = vec![M31::ZERO; inner.padded_rows];
    let mut eq_rs_prod = vec![F::ZERO; inner.padded_rows];
    let mut eq_ts_prod = vec![F::ZERO; inner.padded_rows];
    let pushforwards: Vec<StageBPushforwardEntry> = if pf_workers <= 1 {
        F::mul_slices_into(&eq_tau_orig, &eq_s, &mut eq_ts_prod);
        F::mul_slices_into(
            &eq_r[..inner.live_rows],
            &eq_s[..inner.live_rows],
            &mut eq_rs_prod[..inner.live_rows],
        );
        let mut map: BTreeMap<u32, [F; 4]> = BTreeMap::new();
        for idx in 0..inner.padded_rows {
            let gid = u32::from(witness.grid_ids[idx]);
            let key_m31 = witness.y_words[idx] + M31::new(gid << 16);
            keys_m31[idx] = key_m31;
            if idx < inner.live_rows {
                let entry = map.entry(key_m31.value()).or_insert([F::ZERO; 4]);
                entry[0] += eq_r[idx];
                entry[1] += eq_rs_prod[idx];
                entry[2] += eq_ts_prod[idx];
                entry[3] += eq_16[idx];
            }
        }
        map.into_iter()
            .map(|(key, [p_r, p_rs, p_ts, p_lut])| StageBPushforwardEntry {
                key,
                p_r,
                p_rs,
                p_ts,
                p_lut,
            })
            .collect()
    } else {
        let chunk = inner.padded_rows.div_ceil(pf_workers);
        let live_rows = inner.live_rows;
        let eq_r_ref = &eq_r;
        let eq_tau_ref = &eq_tau_orig;
        let eq_s_ref = &eq_s;
        let eq_16_ref = &eq_16;
        let gids_ref = &witness.grid_ids;
        let y_ref = &witness.y_words;
        let local_maps: Vec<BTreeMap<u32, [F; 4]>> = std::thread::scope(|scope| {
            let handles: Vec<_> = keys_m31
                .chunks_mut(chunk)
                .zip(eq_rs_prod.chunks_mut(chunk))
                .zip(eq_ts_prod.chunks_mut(chunk))
                .enumerate()
                .map(|(ci, ((kc, rsc), tsc))| {
                    let start = ci * chunk;
                    let end = start + kc.len();
                    scope.spawn(move || {
                        F::mul_slices_into(&eq_tau_ref[start..end], &eq_s_ref[start..end], tsc);
                        let live_len = live_rows.saturating_sub(start).min(kc.len());
                        if live_len > 0 {
                            F::mul_slices_into(
                                &eq_r_ref[start..start + live_len],
                                &eq_s_ref[start..start + live_len],
                                &mut rsc[..live_len],
                            );
                        }
                        let mut map: BTreeMap<u32, [F; 4]> = BTreeMap::new();
                        for local in 0..kc.len() {
                            let idx = start + local;
                            let gid = u32::from(gids_ref[idx]);
                            let key_m31 = y_ref[idx] + M31::new(gid << 16);
                            kc[local] = key_m31;
                            if local < live_len {
                                let entry = map.entry(key_m31.value()).or_insert([F::ZERO; 4]);
                                entry[0] += eq_r_ref[idx];
                                entry[1] += rsc[local];
                                entry[2] += tsc[local];
                                entry[3] += eq_16_ref[idx];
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
        let mut merged: BTreeMap<u32, [F; 4]> = BTreeMap::new();
        for m in local_maps {
            for (k, v) in m {
                let e = merged.entry(k).or_insert([F::ZERO; 4]);
                e[0] += v[0];
                e[1] += v[1];
                e[2] += v[2];
                e[3] += v[3];
            }
        }
        merged
            .into_iter()
            .map(|(key, [p_r, p_rs, p_ts, p_lut])| StageBPushforwardEntry {
                key,
                p_r,
                p_rs,
                p_ts,
                p_lut,
            })
            .collect()
    };
    let pushforward_root = hash_stage_b_pushforwards(&schedule.unique_grids, &pushforwards);
    transcript.absorb_digest(b"rfc0015-stage-b-pushforward-root", &pushforward_root)?;

    let lambda_w: F = transcript.squeeze_lookup_challenge(b"rfc0015-sb-lambda-w")?;
    let alpha_cell: F = transcript.squeeze_lookup_challenge(b"rfc0015-sb-alpha-cell")?;
    let cell_table_len = schedule.unique_grids.len() * RANGE16_TABLE_LEN;
    reject_table_pole(alpha_cell, cell_table_len)?;

    let l2 = lambda_w * lambda_w;
    let l3 = l2 * lambda_w;
    let l4 = l3 * lambda_w;
    let mut w_comb = vec![F::ZERO; inner.padded_rows];
    // Reuse precomputed eq_rs_prod and eq_ts_prod with hoisted 8-wide SoA scaling.
    if pf_workers <= 1 {
        let live = inner.live_rows;
        w_comb[..live].copy_from_slice(&eq_r[..live]);
        F::add_scaled_slice(&mut w_comb[..live], &eq_rs_prod[..live], lambda_w);
        F::add_scaled_slice(&mut w_comb[..live], &eq_ts_prod[..live], l2);
        F::add_scaled_slice(&mut w_comb[..live], &eq_16[..live], l3);
        if live < inner.padded_rows {
            F::add_scaled_slice(&mut w_comb[live..], &eq_ts_prod[live..], l4);
        }
    } else {
        let chunk = inner.padded_rows.div_ceil(pf_workers);
        let live_rows = inner.live_rows;
        let eq_r_ref = &eq_r;
        let eq_rs_ref = &eq_rs_prod;
        let eq_ts_ref = &eq_ts_prod;
        let eq_16_ref = &eq_16;
        std::thread::scope(|scope| {
            for (ci, wc) in w_comb.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let end = start + wc.len();
                scope.spawn(move || {
                    let live_len = live_rows.saturating_sub(start).min(wc.len());
                    if live_len > 0 {
                        let live_end = start + live_len;
                        wc[..live_len].copy_from_slice(&eq_r_ref[start..live_end]);
                        F::add_scaled_slice(
                            &mut wc[..live_len],
                            &eq_rs_ref[start..live_end],
                            lambda_w,
                        );
                        F::add_scaled_slice(&mut wc[..live_len], &eq_ts_ref[start..live_end], l2);
                        F::add_scaled_slice(&mut wc[..live_len], &eq_16_ref[start..live_end], l3);
                    }
                    if live_len < wc.len() {
                        F::add_scaled_slice(
                            &mut wc[live_len..],
                            &eq_ts_ref[start + live_len..end],
                            l4,
                        );
                    }
                });
            }
        });
    }

    // 8. Weighted LogUp-Star GKR tree (depth n) binding pushforwards to committed y_words.
    let (cell_lut_gkr, r_cell) = prove_weighted_fraction_tree(
        transcript,
        b"rfc0015-sb-cell-lut-root",
        &w_comb,
        &keys_m31,
        alpha_cell,
    )?;
    let eq_cell = build_eq_table_lsb(&r_cell);
    let col_evals_at_cell = eval_committed_cols_with_eq(&committed_cols, &eq_cell);

    // Terminal unified check against the already-folded prover tables.
    let inner_cols = inner.committed_column_count();
    let terminal_g = evaluate_unified_terminal(
        inner.regime,
        inner.u_limbs,
        num_carries,
        z,
        &tau,
        &s_star,
        rho,
        &col_evals_at_s[..inner_cols],
        &unified.folded_oracle,
    )?;
    if terminal_g != unified.terminal_claim {
        return Err(invalid(
            "Stage B unified rounding sumcheck terminal evaluation mismatch",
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

    let proof = StageBCommittedRoundingProof {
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
        unified_rounds,
        col_evals_at_s,
        range16_gkr,
        col_evals_at_lut16,
        cell_lut_gkr,
        col_evals_at_cell,
        range14_gkr,
        col_evals_at_lut14,
        fold_rounds,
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

/// Verifies a Stage B committed-output BF16 single-rounding proof WITHOUT reading any `OBRY`
/// served outputs or `OBPC` diagonals, authenticating that the committed `y_words` column
/// inside `wit_root` satisfies exact IEEE-754 single rounding for every `(p, o)`.
pub fn verify_stage_b_committed_rounding(
    transcript: &mut Transcript512,
    proof: &StageBCommittedRoundingProof,
    schedule: &StageBGridSchedule,
    v_w: F,
) -> Result<StageBOpeningClaim, IrError> {
    transcript.require_field::<F>()?;
    schedule.validate()?;
    proof.regime.check_span(proof.k_width)?;
    if proof.live_rows == 0
        || proof.carry_depth < 2
        || proof.carry_depth > MAX_CARRY_DEPTH
        || proof.u_limbs > (proof.carry_depth - 1) / 2
    {
        return Err(invalid("invalid Stage B rounding proof geometry"));
    }
    if schedule.live_rows()? != proof.live_rows {
        return Err(invalid(
            "Stage B proof live_rows disagrees with grid schedule",
        ));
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
    let expected_cols = inner_cols + 1; // +1 committed y_words column
    if proof.unified_rounds.len() != n
        || proof.fold_rounds.len() != n
        || proof.col_evals_at_s.len() != expected_cols
        || proof.col_evals_at_lut16.len() != expected_cols
        || proof.col_evals_at_cell.len() != expected_cols
    {
        return Err(invalid("Stage B proof vector length mismatch"));
    }

    let r16_cols = num_carries + 3;
    let q16_len = r16_cols
        .next_power_of_two()
        .checked_mul(padded_rows)
        .ok_or_else(|| invalid("range_16 query count overflow"))?;
    let r14_cols = match proof.regime {
        CarryRegime::Narrow16 => proof.u_limbs,
        CarryRegime::Wide23 => proof.u_limbs + 2 * num_carries,
    };
    let q14_len = if r14_cols == 0 {
        0
    } else {
        r14_cols
            .next_power_of_two()
            .checked_mul(padded_rows)
            .ok_or_else(|| invalid("range_14 query count overflow"))?
    };
    if q16_len > MAX_LOOKUP_PARTITION_SIZE || q14_len > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("Stage B lookup partition exceeds 2^27 cap"));
    }
    if (q14_len == 0) != proof.range14_gkr.is_none() {
        return Err(invalid(
            "unexpected presence or absence of range_14 GKR proof",
        ));
    }
    if (q14_len == 0 && !proof.col_evals_at_lut14.is_empty())
        || (q14_len > 0 && proof.col_evals_at_lut14.len() != expected_cols)
    {
        return Err(invalid("Stage B range_14 column evaluation count mismatch"));
    }

    // Authenticate multiplicity histograms & pushforward root before challenges.
    let mu_16 = decode_sparse_mu(&proof.mu_16_sparse, RANGE16_TABLE_LEN, q16_len)?;
    let mu_14 = decode_sparse_mu(&proof.mu_14_sparse, RANGE14_TABLE_LEN, q14_len)?;
    if hash_mu_stack(&mu_16, &mu_14) != proof.mu_stack_root {
        return Err(IrError::InvalidLookup {
            reason: "Stage B multiplicity digest disagrees with mu_stack_root",
        });
    }
    let expected_pf_root = hash_stage_b_pushforwards(&schedule.unique_grids, &proof.pushforwards);
    if expected_pf_root != proof.pushforward_root {
        return Err(IrError::InvalidLookup {
            reason: "Stage B pushforward digest disagrees with pushforward_root",
        });
    }

    // 1–2. Absorb geometry, wit_root, and mu_stack_root strictly before any challenge.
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

    // 3. Squeeze lookup challenges and compute range table sums (fail-closed on poles).
    let alpha_16: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-16")?;
    let table_sum_16 = eval_table_fraction_sum(alpha_16, &proof.mu_16_sparse, RANGE16_TABLE_LEN)?;
    let alpha_14: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-14")?;
    let table_sum_14 = eval_table_fraction_sum(alpha_14, &proof.mu_14_sparse, RANGE14_TABLE_LEN)?;

    // 4. Squeeze (r_idx, z), absorb V_W, squeeze (tau, rho).
    let mut r_idx = Vec::with_capacity(n);
    for _ in 0..n {
        r_idx.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-row-coord")?);
    }
    let z: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-digit-point")?;
    transcript.absorb_bytes(b"rfc0015-weight-claim-vw", &scalars_bytes([v_w]))?;
    let mut tau = Vec::with_capacity(n);
    for _ in 0..n {
        tau.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-tau-coord")?);
    }
    let rho: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")?;

    // 5. Replay unified degree-3 sumcheck rounds.
    let mut s_star = Vec::with_capacity(n);
    let mut running_claim = F::ZERO;
    let mut round0_sum = F::ZERO;
    for (round_idx, &msg) in proof.unified_rounds.iter().enumerate() {
        if round_idx == 0 {
            round0_sum = msg[0] + msg[1];
        } else if msg[0] + msg[1] != running_claim {
            return Err(invalid(
                "Stage B unified rounding sumcheck round consistency failed",
            ));
        }
        transcript.absorb_bytes(b"rfc0015-unified-cubic", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord")?;
        running_claim = eval_cubic(msg, r);
        s_star.push(r);
    }

    // 6. Verify range_16 GKR tree -> r_lut_16_row.
    let (r_lut_16, leaf16) = verify_fraction_tree(
        transcript,
        b"rfc0015-range16-root",
        q16_len,
        table_sum_16,
        &proof.range16_gkr,
    )?;
    let (r_lut_16_row, r_lut_16_col) = r_lut_16.split_at(n);

    // 7. Absorb pushforward_root strictly BEFORE squeezing (lambda_w, alpha_cell).
    transcript.absorb_digest(b"rfc0015-stage-b-pushforward-root", &proof.pushforward_root)?;
    let lambda_w: F = transcript.squeeze_lookup_challenge(b"rfc0015-sb-lambda-w")?;
    let alpha_cell: F = transcript.squeeze_lookup_challenge(b"rfc0015-sb-alpha-cell")?;
    let cell_table_len = schedule.unique_grids.len() * RANGE16_TABLE_LEN;
    let l2 = lambda_w * lambda_w;
    let l3 = l2 * lambda_w;
    let l4 = l3 * lambda_w;
    let padded_wt = eval_eq_point(&tau, &s_star) - eval_prefix_eq2(proof.live_rows, &tau, &s_star);
    let mut cell_table_sum =
        eval_pushforward_fraction_sum(alpha_cell, lambda_w, &proof.pushforwards, cell_table_len)?;
    if padded_wt != F::ZERO {
        let inv_alpha = alpha_cell.inv().ok_or(IrError::InvalidLookup {
            reason: "Stage B cell lookup challenge hit key 0 pole",
        })?;
        cell_table_sum += l4 * padded_wt * inv_alpha;
    }

    // 8. Verify weighted cell_lut GKR tree (depth n) binding pushforwards to committed y_words.
    let (r_cell, leaf_cell) = verify_fraction_tree(
        transcript,
        b"rfc0015-sb-cell-lut-root",
        padded_rows,
        cell_table_sum,
        &proof.cell_lut_gkr,
    )?;
    let padded_w_at_rcell = eval_prefix_eq3(padded_rows, &tau, &s_star, &r_cell)
        - eval_prefix_eq3(proof.live_rows, &tau, &s_star, &r_cell);
    let expected_w_comb = eval_prefix_eq2(proof.live_rows, &r_idx, &r_cell)
        + lambda_w * eval_prefix_eq3(proof.live_rows, &r_idx, &s_star, &r_cell)
        + l2 * eval_prefix_eq3(proof.live_rows, &tau, &s_star, &r_cell)
        + l3 * eval_prefix_eq2(proof.live_rows, r_lut_16_row, &r_cell)
        + l4 * padded_w_at_rcell;
    let y_word_mle = proof.col_evals_at_cell[inner_cols];
    let grid_id_mle = schedule.eval_grid_id_mle(&r_cell)?;
    let expected_key_mle = y_word_mle + grid_id_mle.scale_m31(M31::new(65_536));
    if leaf_cell.num != expected_w_comb || leaf_cell.den != alpha_cell - expected_key_mle {
        return Err(IrError::InvalidLookup {
            reason: "Stage B cell_lut GKR leaf differs from committed y_word MLE",
        });
    }

    // Reconstruct ALL 10 CellMleEvals strictly from the authenticated pushforwards (O(|active_words|)).
    let oracle_evals = eval_cell_mles_from_pushforwards(
        &proof.pushforwards,
        &schedule.unique_grids,
        proof.k_width,
        proof.u_limbs,
        proof.carry_depth,
        proof.live_rows,
        z,
        &tau,
        &s_star,
    )?;
    let expected_initial = v_w - oracle_evals.v_l;
    if n == 0 {
        running_claim = expected_initial;
    } else if round0_sum != expected_initial {
        return Err(invalid(
            "Stage B unified sumcheck initial claim differs from V_W - V_L",
        ));
    }
    let expected_terminal = evaluate_unified_terminal(
        proof.regime,
        proof.u_limbs,
        num_carries,
        z,
        &tau,
        &s_star,
        rho,
        &proof.col_evals_at_s[..inner_cols],
        &oracle_evals,
    )?;
    if running_claim != expected_terminal {
        return Err(invalid("Stage B unified sumcheck terminal identity failed"));
    }

    // Verify range_16 leaf MLE (q_lo, d_top, virtual g_top = (M_top - 1) - d_top, and y_words).
    let col_eq_16 = build_eq_table_lsb(r_lut_16_col);
    let q16_mle = eval_range16_leaf_mle(
        proof.u_limbs,
        num_carries,
        r_lut_16_col,
        &proof.col_evals_at_lut16[..inner_cols],
        oracle_evals.m_top_minus_one_at_lut16,
    ) + col_eq_16[num_carries + 2] * proof.col_evals_at_lut16[inner_cols];
    if leaf16.num != F::ONE || leaf16.den != alpha_16 - q16_mle {
        return Err(IrError::InvalidLookup {
            reason: "Stage B range_16 GKR leaf MLE differs from witness column claims",
        });
    }

    // 9. Verify optional range_14 GKR tree.
    let r_lut_14_row = if let Some(ref gkr14) = proof.range14_gkr {
        let (r_lut_14, leaf14) = verify_fraction_tree(
            transcript,
            b"rfc0015-range14-root",
            q14_len,
            table_sum_14,
            gkr14,
        )?;
        let (row_pt, col_pt) = r_lut_14.split_at(n);
        let q14_mle = eval_range14_leaf_mle(
            proof.regime,
            proof.u_limbs,
            num_carries,
            col_pt,
            &proof.col_evals_at_lut14[..inner_cols],
        );
        if leaf14.num != F::ONE || leaf14.den != alpha_14 - q14_mle {
            return Err(IrError::InvalidLookup {
                reason: "Stage B range_14 GKR leaf MLE differs from witness column claims",
            });
        }
        Some(row_pt.to_vec())
    } else {
        None
    };

    // 10. Absorb ALL column evaluations before squeezing fold RLCs, then replay fold sumcheck.
    let (eta_col, eta_16, eta_cell, eta_14) = absorb_stage_b_claims_and_squeeze_rlcs(
        transcript,
        &proof.col_evals_at_s,
        &proof.col_evals_at_lut16,
        &proof.col_evals_at_cell,
        &proof.col_evals_at_lut14,
    )?;

    let col_pows = powers(eta_col, expected_cols);
    let v_s = F::dot(&proof.col_evals_at_s, &col_pows);
    let v_16 = F::dot(&proof.col_evals_at_lut16, &col_pows);
    let v_cell = F::dot(&proof.col_evals_at_cell, &col_pows);
    let mut fold_claim = v_s + eta_16 * v_16 + eta_cell * v_cell;
    if let Some(e14) = eta_14 {
        fold_claim += e14 * F::dot(&proof.col_evals_at_lut14, &col_pows);
    }

    let mut r_pcs = Vec::with_capacity(n);
    for &msg in &proof.fold_rounds {
        if msg[0] + msg[1] != fold_claim {
            return Err(invalid(
                "Stage B multi-point fold sumcheck round consistency failed",
            ));
        }
        transcript.absorb_bytes(b"rfc0015-fold-quad", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-fold-coord")?;
        fold_claim = eval_quad(msg, r);
        r_pcs.push(r);
    }

    let mut denom = eval_eq_point(&s_star, &r_pcs)
        + eta_16 * eval_eq_point(r_lut_16_row, &r_pcs)
        + eta_cell * eval_eq_point(&r_cell, &r_pcs);
    if let (Some(e14), Some(p14)) = (eta_14, r_lut_14_row.as_deref()) {
        denom += e14 * eval_eq_point(p14, &r_pcs);
    }
    let inv_denom = denom
        .inv()
        .ok_or_else(|| invalid("Stage B multi-point folding denominator vanished"))?;
    let w_at_r_pcs = fold_claim * inv_denom;

    Ok(StageBOpeningClaim {
        wit_root: proof.wit_root,
        pushforward_root: proof.pushforward_root,
        y_col_index: inner_cols,
        r_idx,
        z,
        r_pcs,
        eta_col,
        value: w_at_r_pcs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_fp::carry_collapse::build_carry_collapse_witness;

    #[test]
    fn grid_id_mle_matches_bruteforce_on_ragged_multi_grid() {
        let sched = StageBGridSchedule::from_position_grids(
            &[(-10, 2), (-5, 3), (-10, 2), (0, 4), (-5, 3)],
            2,
        )
        .unwrap();
        assert_eq!(sched.unique_grids.len(), 3);
        assert_eq!(sched.live_rows().unwrap(), 20);
        let padded = 32usize;
        let expanded = sched.expand_grid_ids(padded).unwrap();
        let r: Vec<F> = (0..5)
            .map(|i| {
                let mut limbs = [M31::ZERO; 16];
                for (c, dst) in limbs.iter_mut().enumerate() {
                    *dst = M31::new(17 + (i as u32) * 53 + (c as u32) * 11);
                }
                F::from_m31_limbs(limbs)
            })
            .collect();
        let eq = build_eq_table_lsb(&r);
        let brute: F = expanded.iter().zip(&eq).fold(F::ZERO, |acc, (&g, &e)| {
            acc + e.scale_m31(M31::new(u32::from(g)))
        });
        assert_eq!(sched.eval_grid_id_mle(&r).unwrap(), brute);
    }

    #[test]
    fn stage_b_mu16_matches_range16_queries_across_pow2_boundary() {
        // Construct a wide dynamic range witness so num_carries reaches 14 (inner_cols=16 -> sb_cols=17 -> 32).
        let diags = vec![vec![0i32; 15], vec![0i32; 15]];
        let e0s = vec![-120, -120];
        let served = vec![0x0000u16, 0x0000];
        let inner = build_carry_collapse_witness(&diags, &e0s, 4, &served, true).unwrap();
        assert!(inner.num_carries() >= 14);
        let sched = StageBGridSchedule::from_position_grids(&[(-120, 15), (-120, 15)], 0).unwrap();
        let sb = StageBWitness::new(inner, &served, &sched).unwrap();
        let q16 = sb.build_range16_queries().unwrap();
        let mut hist = vec![0u32; RANGE16_TABLE_LEN];
        for &v in &q16 {
            hist[v.value() as usize] += 1;
        }
        for (a, &b) in hist.iter().zip(&sb.mu_16) {
            assert_eq!(*a, b.value());
        }
    }
}
