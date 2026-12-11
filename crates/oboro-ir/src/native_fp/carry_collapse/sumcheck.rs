//! Unified degree-3 rounding sumcheck, `Q49-1r` binary fraction-tree GKR LogUp,
//! and multi-point evaluation folding over `Ext16M31` (RFC-0015 §3).

use crate::IrError;
use oboro_core::{
    ChallengePhase, Ext16M31 as F, ExtensionField, Sha512, Transcript512, INV3_M31, M31,
};
use std::sync::{Barrier, Mutex, RwLock};

use super::cell::{
    cc_workers, invalid, Bf16RoundingCell, CarryCollapseWitness, CarryRegime, CellBoundaryMode,
    MAX_LOOKUP_PARTITION_SIZE, RANGE14_TABLE_LEN, RANGE16_TABLE_LEN,
};

/// Evaluated public or committed BF16 rounding-cell MLEs returned by [`RoundingOutputOracle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellMleEvals {
    /// `V_L(r_idx, z) = sum_{idx < live} eq(r_idx, idx) * sum_s l[idx, s] * z^s`.
    pub v_l: F,
    /// `eq_live(r_idx, s_star) = sum_{idx < live} eq(r_idx, idx) * eq(s_star, idx)`.
    pub eq_live: F,
    /// `H_dtop(s_star) = sum_{idx < live} eq(r_idx, idx) * eq(s_star, idx) * z^{2 * u_top[idx]}`.
    pub h_dtop: F,
    /// `H_aux(s_star) = sum_{idx: live & CC} eq(r_idx, idx) * eq(s_star, idx) * M_top[idx] * z^{2 * u_top[idx]}`.
    pub h_aux: F,
    /// `H_co(s_star) = sum_{idx: CO or padded} eq(tau, idx) * eq(s_star, idx)`.
    pub h_co: F,
    /// `H_cc(s_star) = sum_{idx: live & CC} eq(tau, idx) * eq(s_star, idx)`.
    pub h_cc: F,
    /// `H_oo(s_star) = sum_{idx: live & OO} eq(tau, idx) * eq(s_star, idx)`.
    pub h_oo: F,
    /// `H_{>=u}(s_star)` for `u in 0..u_limbs`.
    pub h_ge_u: Vec<F>,
    /// `H_{<u}(s_star)` for `u in 0..u_limbs`.
    pub h_lt_u: Vec<F>,
    /// `sum_idx eq(r_lut_16_row, idx) * (M_top[idx] - 1)` for virtual `g_top = M_top - 1 - d_top`.
    pub m_top_minus_one_at_lut16: F,
}

/// Stage A / Stage B boundary oracle supplying `V_L` and BF16 cell-parameter MLEs.
///
/// Stage A instantiates this with [`PublicServedOutputOracle`] over clear served BF16 outputs
/// (`O(1)` bucket-accumulated ops per output); Stage B instantiates it with committed `Y`
/// and the `65,280`-entry `bf16_cell_lut` without changing the Carry-Collapse core.
pub trait RoundingOutputOracle {
    fn padded_rows(&self) -> usize;
    fn u_limbs(&self) -> usize;
    fn evaluate_cell_mles(
        &self,
        r_idx: &[F],
        z: F,
        tau: &[F],
        s_star: &[F],
        r_lut_16_row: &[F],
    ) -> Result<CellMleEvals, IrError>;
}

/// Stage A clear-output oracle using `O(1)`-per-output bucket accumulation.
#[derive(Clone, Debug)]
pub struct PublicServedOutputOracle {
    live_rows: usize,
    padded_rows: usize,
    u_limbs: usize,
    carry_depth: usize,
    cells: Vec<Bf16RoundingCell>,
}

impl PublicServedOutputOracle {
    /// Builds a Stage A oracle from verified [`Bf16RoundingCell`] descriptors.
    pub fn from_cells(
        live_rows: usize,
        u_limbs: usize,
        carry_depth: usize,
        mut cells: Vec<Bf16RoundingCell>,
    ) -> Result<Self, IrError> {
        if live_rows == 0 || cells.len() < live_rows || carry_depth < 2 {
            return Err(invalid("invalid Stage A rounding oracle geometry"));
        }
        let padded_rows = live_rows.next_power_of_two();
        cells.truncate(live_rows);
        for cell in &cells {
            if cell.u_top > u_limbs
                || cell.m_top == 0
                || cell.l_max_index() >= carry_depth
                || 2 * cell.u_top >= carry_depth
            {
                return Err(invalid(
                    "BF16 cell exceeds declared carry or residual depth",
                ));
            }
        }
        cells.resize(padded_rows, Bf16RoundingCell::padded());
        Ok(Self {
            live_rows,
            padded_rows,
            u_limbs,
            carry_depth,
            cells,
        })
    }

    /// Builds a Stage A oracle directly from clear served BF16 words and per-row grids.
    pub fn from_served_words(
        served_words: &[u16],
        e0_per_row: &[i32],
        k_width: usize,
        s_p_per_row: &[usize],
        u_limbs: usize,
        carry_depth: usize,
    ) -> Result<Self, IrError> {
        let live_rows = served_words.len();
        if live_rows == 0 || e0_per_row.len() != live_rows || s_p_per_row.len() != live_rows {
            return Err(invalid("served word and grid count mismatch"));
        }
        // Deterministic direct-mapped cache keyed by (word, e0, s_p) avoids redundant
        // 640-bit cell resolutions across repeated BF16 outputs within a tile/position.
        let resolve_slice = |words_c: &[u16],
                             e0_c: &[i32],
                             sp_c: &[usize]|
         -> Result<Vec<Bf16RoundingCell>, IrError> {
            let mut cache: Vec<Option<(u16, i32, usize, Bf16RoundingCell)>> = vec![None; 2048];
            let mut out = Vec::with_capacity(words_c.len());
            for ((&word, &e0), &s_p) in words_c.iter().zip(e0_c).zip(sp_c) {
                let slot = ((word as usize)
                    ^ ((e0 as u32 as usize).wrapping_mul(31))
                    ^ (s_p.wrapping_mul(131)))
                    & 2047;
                if let Some((cw, ce0, csp, cell)) = cache[slot] {
                    if cw == word && ce0 == e0 && csp == s_p {
                        out.push(cell);
                        continue;
                    }
                }
                let cell = super::cell::bf16_rounding_cell(word, e0, k_width, s_p)?;
                cache[slot] = Some((word, e0, s_p, cell));
                out.push(cell);
            }
            Ok(out)
        };
        let workers = cc_workers(live_rows, 2_048);
        let cells = if workers <= 1 {
            resolve_slice(served_words, e0_per_row, s_p_per_row)?
        } else {
            let chunk = live_rows.div_ceil(workers);
            let parts: Vec<Vec<Bf16RoundingCell>> = std::thread::scope(|scope| {
                let handles: Vec<_> = served_words
                    .chunks(chunk)
                    .zip(e0_per_row.chunks(chunk))
                    .zip(s_p_per_row.chunks(chunk))
                    .map(|((wc, ec), sc)| scope.spawn(move || resolve_slice(wc, ec, sc)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect::<Result<Vec<_>, _>>()
            })?;
            let mut all = Vec::with_capacity(live_rows);
            for p in parts {
                all.extend(p);
            }
            all
        };
        Self::from_cells(live_rows, u_limbs, carry_depth, cells)
    }

    pub fn cells(&self) -> &[Bf16RoundingCell] {
        &self.cells
    }
}

impl RoundingOutputOracle for PublicServedOutputOracle {
    fn padded_rows(&self) -> usize {
        self.padded_rows
    }

    fn u_limbs(&self) -> usize {
        self.u_limbs
    }

    fn evaluate_cell_mles(
        &self,
        r_idx: &[F],
        z: F,
        tau: &[F],
        s_star: &[F],
        r_lut_16_row: &[F],
    ) -> Result<CellMleEvals, IrError> {
        let n = self.padded_rows.ilog2() as usize;
        if r_idx.len() != n || tau.len() != n || s_star.len() != n || r_lut_16_row.len() != n {
            return Err(invalid("oracle evaluation point dimension mismatch"));
        }
        let (eq_r, eq_tau, eq_s, eq_lut) = if !cfg!(miri) && self.padded_rows >= 2_048 {
            std::thread::scope(|scope| {
                let h_r = scope.spawn(|| build_eq_table_lsb(r_idx));
                let h_tau = scope.spawn(|| build_eq_table_lsb(tau));
                let h_s = scope.spawn(|| build_eq_table_lsb(s_star));
                let eq_lut = build_eq_table_lsb(r_lut_16_row);
                (
                    h_r.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                    h_tau
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e)),
                    h_s.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                    eq_lut,
                )
            })
        } else {
            (
                build_eq_table_lsb(r_idx),
                build_eq_table_lsb(tau),
                build_eq_table_lsb(s_star),
                build_eq_table_lsb(r_lut_16_row),
            )
        };

        struct BucketAcc {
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
        let carry_depth = self.carry_depth;
        let u_limbs = self.u_limbs;
        let live_rows = self.live_rows;
        let eval_range = |start: usize,
                          cells_c: &[Bf16RoundingCell],
                          eq_r_c: &[F],
                          eq_tau_c: &[F],
                          eq_s_c: &[F],
                          eq_lut_c: &[F]|
         -> BucketAcc {
            let mut acc = BucketAcc {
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
            let mut wt_buf = [F::ZERO; 64];
            let mut wr_buf = [F::ZERO; 64];
            let mut base = 0usize;
            while base < cells_c.len() {
                let m = 64.min(cells_c.len() - base);
                F::mul_slices_into(
                    &eq_tau_c[base..base + m],
                    &eq_s_c[base..base + m],
                    &mut wt_buf[..m],
                );
                let live_m = live_rows.saturating_sub(start + base).min(m);
                if live_m > 0 {
                    F::mul_slices_into(
                        &eq_r_c[base..base + live_m],
                        &eq_s_c[base..base + live_m],
                        &mut wr_buf[..live_m],
                    );
                }
                for off_i in 0..m {
                    let local_i = base + off_i;
                    let cell = &cells_c[local_i];
                    let wt = wt_buf[off_i];
                    acc.bucket_utop[cell.u_top] += wt;
                    if cell.m_top > 1 {
                        acc.m_top_minus_one_at_lut16 +=
                            eq_lut_c[local_i].scale_m31(M31::new(cell.m_top - 1));
                    }
                    if off_i < live_m {
                        let wr = wr_buf[off_i];
                        acc.eq_live += wr;
                        acc.bucket_dtop[cell.u_top] += wr;
                        for off in 0..3 {
                            let digit = cell.l_digits[off];
                            if digit != 0 {
                                acc.bucket_l[cell.l_start + off] +=
                                    eq_r_c[local_i].scale_m31(M31::from_i64(i64::from(digit)));
                            }
                        }
                        match cell.mode {
                            CellBoundaryMode::ClosedClosed => {
                                acc.h_cc += wt;
                                acc.bucket_aux[cell.u_top] += wr.scale_m31(M31::new(cell.m_top));
                            }
                            CellBoundaryMode::OpenOpen => {
                                acc.h_oo += wt;
                            }
                            CellBoundaryMode::ClosedOpen => {
                                acc.h_co += wt;
                            }
                        }
                    } else {
                        acc.h_co += wt;
                    }
                }
                base += m;
            }
            acc
        };

        let workers = cc_workers(self.padded_rows, 2_048);
        let BucketAcc {
            bucket_l,
            bucket_dtop,
            bucket_aux,
            bucket_utop,
            eq_live,
            h_co,
            h_cc,
            h_oo,
            m_top_minus_one_at_lut16,
        } = if workers <= 1 {
            eval_range(0, &self.cells, &eq_r, &eq_tau, &eq_s, &eq_lut)
        } else {
            let chunk = self.padded_rows.div_ceil(workers);
            let parts: Vec<BucketAcc> = std::thread::scope(|scope| {
                let handles: Vec<_> = self
                    .cells
                    .chunks(chunk)
                    .zip(eq_r.chunks(chunk))
                    .zip(eq_tau.chunks(chunk))
                    .zip(eq_s.chunks(chunk))
                    .zip(eq_lut.chunks(chunk))
                    .enumerate()
                    .map(|(ci, ((((cc, rc), tc), sc), lc))| {
                        let start = ci * chunk;
                        scope.spawn(move || eval_range(start, cc, rc, tc, sc, lc))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect()
            });
            let mut merged = BucketAcc {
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

        let z_pows = powers(z, self.carry_depth);
        let v_l = bucket_l
            .iter()
            .zip(&z_pows)
            .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);

        let z2 = z * z;
        let z2_pows = powers(z2, self.u_limbs + 1);
        let h_dtop = bucket_dtop
            .iter()
            .zip(&z2_pows)
            .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);
        let h_aux = bucket_aux
            .iter()
            .zip(&z2_pows)
            .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);

        // Prefix/suffix sums over u_top buckets:
        // h_ge_u[u] = sum_{v <= u} bucket_utop[v]  (rows with u >= u_top)
        // h_lt_u[u] = sum_{v >  u} bucket_utop[v]  (rows with u <  u_top)
        let mut h_ge_u = vec![F::ZERO; self.u_limbs];
        let mut h_lt_u = vec![F::ZERO; self.u_limbs];
        let mut prefix = F::ZERO;
        let total_wt: F = bucket_utop.iter().copied().fold(F::ZERO, |a, b| a + b);
        for u in 0..self.u_limbs {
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
}

/// Binary fraction node `(numerator, denominator)` for `Q49-1r` GKR LogUp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FractionPair {
    pub num: F,
    pub den: F,
}

impl FractionPair {
    #[inline]
    pub(super) fn join(self, right: Self) -> Self {
        Self {
            num: self.num * right.den + right.num * self.den,
            den: self.den * right.den,
        }
    }

    #[inline]
    pub(super) fn mix(self, right: Self, r: F) -> Self {
        Self {
            num: self.num + (right.num - self.num) * r,
            den: self.den + (right.den - self.den) * r,
        }
    }

    #[inline]
    pub(super) fn combine(self, eta: F) -> F {
        self.num + eta * self.den
    }
}

/// One GKR layer proof for a binary fraction tree: cubic rounds + two child endpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FractionLayerProof {
    pub rounds: Vec<[F; 4]>,
    pub children: [FractionPair; 2],
}

/// Complete binary fraction-tree proof for one range table (`range_16` or `range_14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RangeLookupGkrProof {
    pub root: FractionPair,
    pub layers: Vec<FractionLayerProof>,
}

/// Succinct BF16 single-rounding proof (RFC-0015 §3–§4, excluding the outer PCS opening body).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuccinctRoundingProof {
    pub live_rows: usize,
    pub k_width: usize,
    pub regime: CarryRegime,
    pub carry_depth: usize,
    pub u_limbs: usize,
    pub wit_root: [u8; 64],
    pub mu_stack_root: [u8; 64],
    /// Nonzero `(value, count)` sparse entries of `mu_16` (strictly ascending value `< 65_536`).
    pub mu_16_sparse: Vec<(u16, u32)>,
    /// Nonzero `(value, count)` sparse entries of `mu_14` (strictly ascending value `< 16_384`).
    pub mu_14_sparse: Vec<(u16, u32)>,
    /// Cubic sumcheck rounds `[g(0), g(1), g(2), g(3)]` of the unified rounding sumcheck.
    pub unified_rounds: Vec<[F; 4]>,
    /// Claimed MLE evaluations of all committed columns at `s_star`.
    pub col_evals_at_s: Vec<F>,
    /// `range_16` binary fraction-tree GKR proof.
    pub range16_gkr: RangeLookupGkrProof,
    /// Claimed MLE evaluations of all committed columns at `r_lut_16_row`.
    pub col_evals_at_lut16: Vec<F>,
    /// Optional `range_14` GKR proof (`Some` iff `range14_column_count > 0`).
    pub range14_gkr: Option<RangeLookupGkrProof>,
    /// Claimed MLE evaluations of all committed columns at `r_lut_14_row` (empty if `range14_gkr` is `None`).
    pub col_evals_at_lut14: Vec<F>,
    /// Quadratic sumcheck rounds `[g(0), g(1), g(2)]` folding `(s_star, r_lut_16, r_lut_14) -> r_pcs`.
    pub fold_rounds: Vec<[F; 3]>,
}

/// Terminal rank-1 witness opening claim handed off to Circle-Ligerito (`PublicRecursiveClaim<F>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuccinctRoundingOpeningClaim {
    /// Multilinear weight-opening coordinates `(r_idx, z)` squeezed from the linear transcript.
    pub r_idx: Vec<F>,
    pub z: F,
    /// Single witness PCS opening point `r_pcs` (`n` LSB-first coordinates).
    pub r_pcs: Vec<F>,
    /// Random column combiner `eta_col` (`W_batched = sum_c eta_col^c * W_c`).
    pub eta_col: F,
    /// Expected multilinear evaluation `W_batched(r_pcs)`.
    pub value: F,
}

/// Canonical SHA-512 commitment to both multiplicity histograms (`Q49-1r` pre-commit barrier).
pub fn hash_mu_stack(mu_16: &[M31], mu_14: &[M31]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-RFC0015-mu-stack-v1");
    let mut buf = [0u8; 4096];
    let mut feed_slice = |slice: &[M31]| {
        h.update(&(slice.len() as u64).to_le_bytes());
        for chunk in slice.chunks(1024) {
            let bytes = chunk.len() * 4;
            for (dst, &c) in buf[..bytes].chunks_exact_mut(4).zip(chunk) {
                dst.copy_from_slice(&c.value().to_le_bytes());
            }
            h.update(&buf[..bytes]);
        }
    };
    feed_slice(mu_16);
    feed_slice(mu_14);
    h.finalize()
}

pub(super) fn encode_sparse_mu(mu: &[M31]) -> Vec<(u16, u32)> {
    mu.iter()
        .enumerate()
        .filter_map(|(i, &c)| (c.value() != 0).then_some((i as u16, c.value())))
        .collect()
}

pub(super) fn decode_sparse_mu(
    sparse: &[(u16, u32)],
    table_len: usize,
    expected_total: usize,
) -> Result<Vec<M31>, IrError> {
    if expected_total > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("lookup partition exceeds 2^27 anti-wrap cap"));
    }
    let mut out = vec![M31::ZERO; table_len];
    let mut prev: Option<u16> = None;
    let mut total = 0u64;
    for &(val, count) in sparse {
        if usize::from(val) >= table_len
            || count == 0
            || count >= oboro_core::M31_PRIME
            || prev.is_some_and(|p| val <= p)
        {
            return Err(invalid(
                "noncanonical or out-of-range sparse multiplicity entry",
            ));
        }
        prev = Some(val);
        out[usize::from(val)] = M31::new(count);
        total = total
            .checked_add(u64::from(count))
            .ok_or_else(|| invalid("multiplicity sum overflow"))?;
    }
    if total != expected_total as u64 {
        return Err(invalid(
            "multiplicity histogram total differs from query count",
        ));
    }
    Ok(out)
}

/// Checks `alpha` is outside `{0, 1, ..., table_len - 1}` (never resamples).
pub fn reject_table_pole(alpha: F, table_len: usize) -> Result<(), IrError> {
    let limbs = alpha.to_m31_limbs();
    if limbs[1..].iter().all(|&l| l == M31::ZERO) && (limbs[0].value() as usize) < table_len {
        return Err(IrError::InvalidLookup {
            reason: "lookup challenge hit a range-table pole",
        });
    }
    Ok(())
}

/// Computes `sum_{v: count > 0} count / (alpha - v)` using Montgomery batch inversion.
pub(super) fn eval_table_fraction_sum(
    alpha: F,
    sparse: &[(u16, u32)],
    table_len: usize,
) -> Result<F, IrError> {
    reject_table_pole(alpha, table_len)?;
    if sparse.is_empty() {
        return Ok(F::ZERO);
    }
    let batch_chunk = |slice: &[(u16, u32)]| -> Result<F, IrError> {
        let denoms: Vec<F> = slice
            .iter()
            .map(|&(v, _)| alpha - F::from_m31(M31::new(u32::from(v))))
            .collect();
        let mut prefixes = Vec::with_capacity(denoms.len());
        let mut acc = F::ONE;
        for &d in &denoms {
            prefixes.push(acc);
            acc *= d;
        }
        let mut inv_all = acc.inv().ok_or(IrError::InvalidLookup {
            reason: "lookup challenge hit a range-table pole",
        })?;
        let mut total = F::ZERO;
        for ((&(_, count), &d), &pref) in slice.iter().zip(&denoms).zip(&prefixes).rev() {
            let inv_d = inv_all * pref;
            inv_all *= d;
            total += inv_d.scale_m31(M31::new(count));
        }
        Ok(total)
    };
    let workers = cc_workers(sparse.len(), 512);
    if workers <= 1 {
        return batch_chunk(sparse);
    }
    let chunk = sparse.len().div_ceil(workers);
    let partials: Vec<F> = std::thread::scope(|scope| {
        let handles: Vec<_> = sparse
            .chunks(chunk)
            .map(|c| scope.spawn(move || batch_chunk(c)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(partials.into_iter().fold(F::ZERO, |a, b| a + b))
}

/// Builds LSB-first multilinear equality table: `out[idx] = eq(point_lsb, idx)`.
pub fn build_eq_table_lsb(point_lsb: &[F]) -> Vec<F> {
    let mut table = Vec::with_capacity(1usize << point_lsb.len());
    table.push(F::ONE);
    for &r in point_lsb {
        let len = table.len();
        table.resize(2 * len, F::ZERO);
        let (lo, hi) = table.split_at_mut(len);
        let workers = cc_workers(len, 16_384);
        if workers <= 1 {
            F::expand_eq_layer(lo, hi, r);
        } else {
            let chunk = len.div_ceil(workers);
            std::thread::scope(|scope| {
                for (lo_c, hi_c) in lo.chunks_mut(chunk).zip(hi.chunks_mut(chunk)) {
                    scope.spawn(move || F::expand_eq_layer(lo_c, hi_c, r));
                }
            });
        }
    }
    table
}

/// Evaluates `eq(a, b)` in `O(n)` field multiplications.
pub fn eval_eq_point(a: &[F], b: &[F]) -> F {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(F::ONE, |acc, (&x, &y)| {
        acc * (x * y + (F::ONE - x) * (F::ONE - y))
    })
}

/// Evaluates the multilinear extension of an `M31` vector at `point_lsb`.
pub fn eval_mle_m31_lsb(values: &[M31], point_lsb: &[F]) -> F {
    assert_eq!(values.len(), 1usize << point_lsb.len());
    let eq = build_eq_table_lsb(point_lsb);
    F::scale_dot_m31(&eq, values)
}

/// Powers `[1, base, base^2, ..., base^{count - 1}]`.
pub fn powers(base: F, count: usize) -> Vec<F> {
    core::iter::successors(Some(F::ONE), |&prev| Some(prev * base))
        .take(count)
        .collect()
}

#[inline]
pub(super) fn eval_quad([y0, y1, y2]: [F; 3], x: F) -> F {
    let d1 = y1 - y0;
    let d2 = y2 - y1 - d1;
    let choose2 = (x * (x - F::ONE)).halve();
    y0 + x * d1 + choose2 * d2
}

#[inline]
pub(super) fn eval_cubic([y0, y1, y2, y3]: [F; 4], x: F) -> F {
    let d1 = y1 - y0;
    let d2 = (y2 - y1) - d1;
    let d3 = (y3 - y2) - (y2 - y1) - d2;
    let choose2 = (x * (x - F::ONE)).halve();
    let inv3 = M31::new(INV3_M31);
    y0 + x * d1 + choose2 * (d2 + ((x - F::from_i64(2)) * d3).scale_m31(inv3))
}

#[inline]
pub(super) fn eq_bit(a: F, b: F) -> F {
    a * b + (F::ONE - a) * (F::ONE - b)
}

pub(super) fn scalars_bytes(values: impl IntoIterator<Item = F>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for v in values {
        v.write_le_bytes(&mut bytes);
    }
    bytes
}

pub(super) fn fold_ext_lsb(table: &mut Vec<F>, r: F) {
    let half = table.len() / 2;
    let workers = cc_workers(half, 4_096);
    if workers <= 1 {
        F::fold_interleaved_pairs_in_place(table, r);
        table.truncate(half);
        return;
    }
    let mut next = vec![F::ZERO; half];
    let chunk = half.div_ceil(workers);
    let src_ref = table.as_slice();
    std::thread::scope(|scope| {
        for (dst_c, src_c) in next.chunks_mut(chunk).zip(src_ref.chunks(2 * chunk)) {
            scope.spawn(move || F::fold_interleaved_pairs_into(src_c, dst_c, r));
        }
    });
    *table = next;
}

#[inline]
pub(super) fn interp023(a: F, b: F) -> [F; 3] {
    let d = b - a;
    let t2 = b + d;
    [a, t2, t2 + d]
}

#[inline]
pub(super) fn interp023_m31(a: M31, b: M31) -> [M31; 3] {
    let d = b - a;
    let t2 = b + d;
    [a, t2, t2 + d]
}

/// Evaluates all committed `M31` columns at a shared `eq` table in parallel.
pub(super) fn eval_committed_cols_with_eq(cols: &[&[M31]], eq: &[F]) -> Vec<F> {
    if cfg!(miri) || cols.len() < 2 || eq.len() < 1_024 {
        return cols.iter().map(|col| F::scale_dot_m31(eq, col)).collect();
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(16)
        .min(cols.len());
    if workers <= 1 {
        return cols.iter().map(|col| F::scale_dot_m31(eq, col)).collect();
    }
    let per = cols.len().div_ceil(workers);
    let chunks: Vec<Vec<F>> = std::thread::scope(|scope| {
        let handles: Vec<_> = cols
            .chunks(per)
            .map(|c_slice| {
                scope.spawn(move || {
                    c_slice
                        .iter()
                        .map(|col| F::scale_dot_m31(eq, col))
                        .collect::<Vec<F>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    chunks.into_iter().flatten().collect()
}

/// Computes `K_bias(z) = (128 - z) * bias * sum_{s=0}^{num_carries - 1} z^s`.
pub(super) fn carry_bias_constant(regime: CarryRegime, z: F, num_carries: usize) -> F {
    let z_sum = powers(z, num_carries)
        .into_iter()
        .fold(F::ZERO, |acc, p| acc + p);
    let factor = F::from_i64(128) - z;
    factor * z_sum * F::from_i64(i64::from(regime.abs_max()))
}

/// Evaluates the terminal unified sumcheck identity `G(s*)` from claimed column MLEs and oracle evals.
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_unified_terminal(
    regime: CarryRegime,
    u_limbs: usize,
    num_carries: usize,
    z: F,
    tau: &[F],
    s_star: &[F],
    rho: F,
    col_evals: &[F],
    oracle_evals: &CellMleEvals,
) -> Result<F, IrError> {
    let expected_cols = u_limbs
        + 2
        + match regime {
            CarryRegime::Narrow16 => num_carries,
            CarryRegime::Wide23 => 2 * num_carries,
        };
    if col_evals.len() != expected_cols {
        return Err(invalid(
            "column evaluation count differs from witness geometry",
        ));
    }
    let d_u = &col_evals[..u_limbs];
    let d_top = col_evals[u_limbs];
    let aux = col_evals[u_limbs + 1];
    let q_lo = &col_evals[u_limbs + 2..u_limbs + 2 + num_carries];
    let q_hi = if regime == CarryRegime::Wide23 {
        &col_evals[u_limbs + 2 + num_carries..]
    } else {
        &[]
    };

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

    let eq_tau_s = eval_eq_point(tau, s_star);
    let sum_ge = oracle_evals
        .h_ge_u
        .iter()
        .zip(d_u)
        .fold(F::ZERO, |acc, (&h, &d)| acc + h * d);
    let sum_lt = oracle_evals
        .h_lt_u
        .iter()
        .zip(d_u)
        .fold(F::ZERO, |acc, (&h, &d)| acc + h * d);

    Ok(oracle_evals.eq_live * w_lin
        + oracle_evals.h_dtop * d_top
        + oracle_evals.h_aux * aux
        + rho * sum_ge
        + rho2 * oracle_evals.h_co * aux
        + rho3 * oracle_evals.h_cc * aux * (aux - F::ONE)
        + rho4 * (aux * (eq_tau_s * d_top + sum_lt) - oracle_evals.h_oo))
}

pub(super) fn build_fraction_tree_levels(first_level: Vec<(F, F)>) -> Vec<Vec<(F, F)>> {
    let mut levels: Vec<Vec<(F, F)>> = Vec::new();
    levels.push(first_level);
    while levels.last().expect("nonempty").len() > 1 {
        let prev = levels.last().expect("nonempty");
        let pairs = prev.len() / 2;
        let workers = cc_workers(pairs, 1_024);
        let mut next = vec![(F::ZERO, F::ZERO); pairs];
        if workers <= 1 {
            F::fraction_join_pairs_into(prev, &mut next);
        } else {
            let pairs_per = pairs.div_ceil(workers);
            std::thread::scope(|scope| {
                for (dst_c, src_c) in next.chunks_mut(pairs_per).zip(prev.chunks(2 * pairs_per)) {
                    scope.spawn(move || F::fraction_join_pairs_into(src_c, dst_c));
                }
            });
        }
        levels.push(next);
    }
    // Reverse so levels[0] is root (len 1).
    levels.reverse();
    levels
}

pub(super) type GkrLayerOutcome = (Vec<[F; 4]>, [FractionPair; 2], Vec<F>);

pub(super) struct FoldPoint<'a> {
    pub weight: F,
    pub point: &'a [F],
    pub eq_table: &'a [F],
    pub col_evals: &'a [F],
}

pub(super) type MultipointFoldOutcome = (Vec<[F; 3]>, Vec<F>, F);

/// Builds/refills the Gruen suffix eq-table pyramid `[L_0, L_1, ..., L_max]` inside `pool`
/// where `L_m = eq(point_lsb[d - m .. d], ·)` has length `1 << m` (`m = 0..=max_level`).
/// Reuses already-allocated & faulted buffers across GKR layers and computes `eval64(r)` once
/// per level via `Ext16M31::expand_eq_interleaved_into`.
fn fill_eq_suffix_levels(point_lsb: &[F], max_level: usize, pool: &mut Vec<Vec<F>>) {
    let d = point_lsb.len();
    debug_assert!(max_level <= d);
    if pool.is_empty() {
        pool.push(vec![F::ONE]);
    } else {
        pool[0].resize(1, F::ONE);
        pool[0][0] = F::ONE;
    }
    while pool.len() <= max_level {
        pool.push(Vec::new());
    }
    for m in 0..max_level {
        let r = point_lsb[d - 1 - m];
        let (head, tail) = pool.split_at_mut(m + 1);
        let prev = &head[m];
        let next = &mut tail[0];
        let len = prev.len();
        next.resize(2 * len, F::ZERO);
        let workers = cc_workers(len, 16_384);
        if workers <= 1 {
            F::expand_eq_interleaved_into(prev, next, r);
        } else {
            let chunk = len.div_ceil(workers);
            std::thread::scope(|scope| {
                for (src_c, dst_c) in prev.chunks(chunk).zip(next.chunks_mut(2 * chunk)) {
                    scope.spawn(move || F::expand_eq_interleaved_into(src_c, dst_c, r));
                }
            });
        }
    }
}

type FractionTreeLevels = (Vec<Vec<(F, F)>>, Vec<(F, F)>);

fn build_fraction_tree_levels_padded(
    first_level: Vec<(F, F)>,
    mut logical_len: usize,
    mut live_cur: usize,
    mut pad_cur: (F, F),
) -> FractionTreeLevels {
    let mut levels: Vec<Vec<(F, F)>> = Vec::new();
    let mut pad_nodes: Vec<(F, F)> = Vec::new();
    levels.push(first_level);
    pad_nodes.push(pad_cur);
    while logical_len > 1 {
        let prev = levels.last().expect("nonempty");
        let pairs = logical_len / 2;
        let pad_next = (
            pad_cur.0 * pad_cur.1 + pad_cur.0 * pad_cur.1,
            pad_cur.1 * pad_cur.1,
        );
        let next = if live_cur < logical_len && live_cur % 2 == 0 && live_cur > 0 {
            let live_next = live_cur / 2;
            let compact = live_next % 4 == 0 && pairs >= 4;
            let mut next = vec![(F::ZERO, F::ZERO); if compact { live_next } else { pairs }];
            let workers = cc_workers(live_next, 4_096);
            if workers <= 1 {
                F::fraction_join_pairs_into(&prev[..live_cur], &mut next[..live_next]);
            } else {
                let pairs_per = live_next.div_ceil(workers);
                std::thread::scope(|scope| {
                    for (dst_c, src_c) in next[..live_next]
                        .chunks_mut(pairs_per)
                        .zip(prev[..live_cur].chunks(2 * pairs_per))
                    {
                        scope.spawn(move || F::fraction_join_pairs_into(src_c, dst_c));
                    }
                });
            }
            if !compact {
                next[live_next..pairs].fill(pad_next);
            }
            live_cur = live_next;
            next
        } else {
            debug_assert_eq!(prev.len(), logical_len);
            let mut next = vec![(F::ZERO, F::ZERO); pairs];
            let workers = cc_workers(pairs, 4_096);
            if workers <= 1 {
                F::fraction_join_pairs_into(prev, &mut next);
            } else {
                let pairs_per = pairs.div_ceil(workers);
                std::thread::scope(|scope| {
                    for (dst_c, src_c) in next.chunks_mut(pairs_per).zip(prev.chunks(2 * pairs_per))
                    {
                        scope.spawn(move || F::fraction_join_pairs_into(src_c, dst_c));
                    }
                });
            }
            live_cur = pairs;
            next
        };
        logical_len = pairs;
        pad_cur = pad_next;
        levels.push(next);
        pad_nodes.push(pad_cur);
    }
    levels.reverse();
    pad_nodes.reverse();
    (levels, pad_nodes)
}

#[inline]
fn sum_ext_slice(slice: &[F]) -> F {
    slice.iter().copied().fold(F::ZERO, |a, b| a + b)
}

#[inline]
fn gruen_cubic_msg(
    claim: F,
    scale: F,
    pk: F,
    q0: F,
    q_inf: F,
    fallback_q1: impl FnOnce() -> F,
) -> [F; 4] {
    let w0 = scale * (F::ONE - pk);
    let w1 = scale * pk;
    let s0 = w0 * q0;
    let s1 = claim - s0;
    let q1 = match w1.inv() {
        Some(inv_w1) => s1 * inv_w1,
        None => fallback_q1(),
    };
    let two_qinf = q_inf + q_inf;
    let six_qinf = two_qinf + two_qinf + two_qinf;
    let q2 = (q1 + q1) - q0 + two_qinf;
    let q3 = (q1 + q1 + q1) - (q0 + q0) + six_qinf;
    let dw = w1 - w0;
    let w2 = w1 + dw;
    let w3 = w2 + dw;
    [s0, s1, w2 * q2, w3 * q3]
}

#[derive(Clone, Copy)]
enum ScopedGkrCmd {
    Fold(F),
    FallbackQ1,
    Abort,
}

fn partition_gkr_shards(active: usize, block: usize, max_workers: usize) -> Vec<(usize, usize)> {
    debug_assert_eq!(active % block, 0);
    let total_blocks = active / block;
    let w = max_workers.min(total_blocks).max(1);
    let blocks_per = total_blocks.div_ceil(w);
    let mut shards = Vec::with_capacity(w);
    let mut b0 = 0usize;
    while b0 < total_blocks {
        let take = blocks_per.min(total_blocks - b0);
        shards.push((b0 * block, take * block));
        b0 += take;
    }
    shards
}

/// Sequential tail of GKR state rounds `start_round..d` (also handles final unpacking and
/// terminal gate check). Used directly for small layers and for the `<= 4096`-row suffix
/// after a persistent single-scope parallel prefix.
#[allow(clippy::too_many_arguments)]
fn run_gkr_state_rounds_seq(
    tr: &mut Transcript512,
    eta: F,
    point_lsb: &[F],
    eq_levels: &[Vec<F>],
    start_round: usize,
    mut claim: F,
    mut scale: F,
    mut layer_rounds: Vec<[F; 4]>,
    mut next_pt: Vec<F>,
    state: &mut Vec<[F; 4]>,
    scratch: &mut Vec<[F; 4]>,
    mut live_rows_cur: usize,
    pad_state: [F; 4],
) -> Result<GkrLayerOutcome, IrError> {
    let d = point_lsb.len();
    let pad_eval = pad_state[0] * pad_state[2] + pad_state[1] * pad_state[3];
    let mut cur_len = 1usize << (d - start_round);
    debug_assert!(live_rows_cur <= cur_len);

    for k in start_round..d {
        let half = cur_len / 2;
        let eq_cur = &eq_levels[d - 1 - k];
        if live_rows_cur < cur_len && (live_rows_cur % 2 != 0 || live_rows_cur == 0) {
            if state.len() < cur_len {
                state.resize(cur_len, pad_state);
            }
            state[live_rows_cur..cur_len].fill(pad_state);
            live_rows_cur = cur_len;
        }
        let active_half = live_rows_cur / 2;
        let active_state = &state[..live_rows_cur];
        let active_eq = &eq_cur[..active_half];
        let mut q0_inf = F::gkr_cubic_internal_gruen_0_inf(active_eq, active_state);
        let pad_eq_sum = if active_half < half {
            sum_ext_slice(&eq_cur[active_half..half])
        } else {
            F::ZERO
        };
        if active_half < half {
            q0_inf[0] += pad_eq_sum * pad_eval;
        }
        let msg = gruen_cubic_msg(claim, scale, point_lsb[k], q0_inf[0], q0_inf[1], || {
            let mut acc = active_eq.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                let s = active_state[2 * j + 1];
                acc + e * (s[0] * s[2] + s[1] * s[3])
            });
            if active_half < half {
                acc += pad_eq_sum * pad_eval;
            }
            acc
        });
        tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))?;
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
        claim = eval_cubic(msg, r);
        scale *= eq_bit(point_lsb[k], r);
        layer_rounds.push(msg);
        next_pt.push(r);
        if scratch.len() < active_half {
            scratch.resize(active_half, [F::ZERO; 4]);
        }
        F::fold_interleaved_array_into(active_state, &mut scratch[..active_half], r);
        core::mem::swap(state, scratch);
        cur_len = half;
        live_rows_cur = active_half;
    }
    let s = state[0];
    let end_pair = [
        FractionPair {
            num: s[0],
            den: s[1],
        },
        FractionPair {
            num: s[3] - eta * s[2],
            den: s[2],
        },
    ];
    if scale * end_pair[0].join(end_pair[1]).combine(eta) != claim {
        return Err(invalid("fraction GKR terminal gate mismatch"));
    }
    Ok((layer_rounds, end_pair, next_pt))
}

/// Runs a complete `[F; 4]` GKR layer (`Round 0` + fold into `state` + `Rounds 1..d`) using
/// AT MOST ONE persistent `std::thread::scope` across the entire layer (zero per-round thread
/// spawn/join overhead, L2-resident core-local state shards, fused `fold -> next q0_inf`).
#[allow(clippy::too_many_arguments)]
fn run_gkr_layer_with_r0<R0Eval, R0Fallback, R0Fold>(
    tr: &mut Transcript512,
    parent: FractionPair,
    eta: F,
    point_lsb: &[F],
    eq_levels: &[Vec<F>],
    active_half: usize,
    pad_r0_eval: F,
    pad_state: [F; 4],
    state: &mut Vec<[F; 4]>,
    scratch: &mut Vec<[F; 4]>,
    r0_eval: R0Eval,
    r0_fallback: R0Fallback,
    r0_fold: R0Fold,
) -> Result<GkrLayerOutcome, IrError>
where
    R0Eval: Fn(&[F], usize, usize) -> [F; 2] + Sync,
    R0Fallback: Fn(&[F], usize, usize) -> F + Sync,
    R0Fold: Fn(usize, usize, F, &mut [[F; 4]]) + Sync,
{
    let d = point_lsb.len();
    let half = 1usize << (d - 1);
    let eq0 = &eq_levels[d - 1];
    let pad_eval = pad_state[0] * pad_state[2] + pad_state[1] * pad_state[3];
    let mut claim = parent.combine(eta);
    let mut scale = F::ONE;
    let mut layer_rounds = Vec::with_capacity(d);
    let mut next_pt = Vec::with_capacity(d);

    let workers = cc_workers(active_half, 4_096);
    if workers <= 1 {
        let mut q0_inf = r0_eval(&eq0[..active_half], 0, active_half);
        let pad_eq0 = if active_half < half {
            sum_ext_slice(&eq0[active_half..half])
        } else {
            F::ZERO
        };
        if active_half < half {
            q0_inf[0] += pad_eq0 * pad_r0_eval;
        }
        let msg0 = gruen_cubic_msg(claim, scale, point_lsb[0], q0_inf[0], q0_inf[1], || {
            let mut sum = r0_fallback(&eq0[..active_half], 0, active_half);
            if active_half < half {
                sum += pad_eq0 * pad_r0_eval;
            }
            sum
        });
        tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg0))?;
        let r0: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
        claim = eval_cubic(msg0, r0);
        scale *= eq_bit(point_lsb[0], r0);
        layer_rounds.push(msg0);
        next_pt.push(r0);

        if state.len() < active_half {
            state.resize(active_half, [F::ZERO; 4]);
        }
        r0_fold(0, active_half, r0, &mut state[..active_half]);
        return run_gkr_state_rounds_seq(
            tr,
            eta,
            point_lsb,
            eq_levels,
            1,
            claim,
            scale,
            layer_rounds,
            next_pt,
            state,
            scratch,
            active_half,
            pad_state,
        );
    }

    let mut par_rounds = 0usize;
    let mut r_live = active_half;
    while 1 + par_rounds < d && r_live >= 4_096 && r_live % 2 == 0 {
        r_live /= 2;
        par_rounds += 1;
    }
    let block = 1usize << par_rounds;
    let shards = partition_gkr_shards(active_half, block, workers);
    let n_workers = shards.len();
    if state.len() < active_half {
        state.resize(active_half, [F::ZERO; 4]);
    }
    if par_rounds > 0 && scratch.len() < active_half / 2 {
        scratch.resize(active_half / 2, [F::ZERO; 4]);
    }

    let mut state_slices: Vec<&mut [[F; 4]]> = Vec::with_capacity(n_workers);
    let mut s_rem = &mut state[..active_half];
    for &(_, w_rows) in &shards {
        let (head, tail) = s_rem.split_at_mut(w_rows);
        state_slices.push(head);
        s_rem = tail;
    }
    let mut scratch_slices: Vec<&mut [[F; 4]]> = Vec::with_capacity(n_workers);
    let mut d_rem = if par_rounds > 0 {
        &mut scratch[..active_half / 2]
    } else {
        &mut [][..]
    };
    for &(_, w_rows) in &shards {
        if par_rounds > 0 {
            let (head, tail) = d_rem.split_at_mut(w_rows / 2);
            scratch_slices.push(head);
            d_rem = tail;
        } else {
            scratch_slices.push(&mut []);
        }
    }

    let partials: Vec<Mutex<[F; 2]>> = (0..n_workers).map(|_| Mutex::new([F::ZERO; 2])).collect();
    let fb_partials: Vec<Mutex<F>> = (0..n_workers).map(|_| Mutex::new(F::ZERO)).collect();
    let cmd_lock = RwLock::new(ScopedGkrCmd::Abort);
    let b_done = Barrier::new(n_workers);
    let b_cmd = Barrier::new(n_workers);

    let r0_eval_ref = &r0_eval;
    let r0_fb_ref = &r0_fallback;
    let r0_fold_ref = &r0_fold;
    let partials_ref = &partials;
    let fb_ref = &fb_partials;
    let cmd_ref = &cmd_lock;
    let b_done_ref = &b_done;
    let b_cmd_ref = &b_cmd;

    let mut st_iter = state_slices.into_iter();
    let mut sc_iter = scratch_slices.into_iter();
    let mut cur_s0 = st_iter.next().expect("worker 0 state shard");
    let mut cur_d0 = sc_iter.next().expect("worker 0 scratch shard");
    let (row_start0, w_rows0) = shards[0];

    let scope_res: Result<(), IrError> = std::thread::scope(|scope| {
        for (w, ((&(row_start, w_rows), mut cur_s), mut cur_d)) in
            shards[1..].iter().zip(st_iter).zip(sc_iter).enumerate()
        {
            let wid = w + 1;
            scope.spawn(move || {
                // Round 0
                let eq_sl0 = &eq0[row_start..row_start + w_rows];
                *partials_ref[wid].lock().expect("poisoned") =
                    r0_eval_ref(eq_sl0, row_start, w_rows);
                b_done_ref.wait();
                b_cmd_ref.wait();
                let r0 = match *cmd_ref.read().expect("poisoned") {
                    ScopedGkrCmd::Fold(r) => r,
                    ScopedGkrCmd::FallbackQ1 => {
                        *fb_ref[wid].lock().expect("poisoned") =
                            r0_fb_ref(eq_sl0, row_start, w_rows);
                        b_done_ref.wait();
                        b_cmd_ref.wait();
                        match *cmd_ref.read().expect("poisoned") {
                            ScopedGkrCmd::Fold(r) => r,
                            _ => return,
                        }
                    }
                    ScopedGkrCmd::Abort => return,
                };
                r0_fold_ref(row_start, w_rows, r0, cur_s);

                // Rounds 1 .. 1 + par_rounds (fused fold -> next q0_inf in core-local L2 cache)
                for step in 0..par_rounds {
                    let k = 1 + step;
                    let eq_len = w_rows >> (step + 1);
                    let eq_start = row_start >> (step + 1);
                    let eq_sl = &eq_levels[d - 1 - k][eq_start..eq_start + eq_len];
                    let active_s = &cur_s[..2 * eq_len];
                    *partials_ref[wid].lock().expect("poisoned") =
                        F::gkr_cubic_internal_gruen_0_inf(eq_sl, active_s);
                    b_done_ref.wait();
                    b_cmd_ref.wait();
                    let r = match *cmd_ref.read().expect("poisoned") {
                        ScopedGkrCmd::Fold(r) => r,
                        ScopedGkrCmd::FallbackQ1 => {
                            let fb = eq_sl.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                                let s = active_s[2 * j + 1];
                                acc + e * (s[0] * s[2] + s[1] * s[3])
                            });
                            *fb_ref[wid].lock().expect("poisoned") = fb;
                            b_done_ref.wait();
                            b_cmd_ref.wait();
                            match *cmd_ref.read().expect("poisoned") {
                                ScopedGkrCmd::Fold(r) => r,
                                _ => return,
                            }
                        }
                        ScopedGkrCmd::Abort => return,
                    };
                    F::fold_interleaved_array_into(active_s, &mut cur_d[..eq_len], r);
                    core::mem::swap(&mut cur_s, &mut cur_d);
                }
            });
        }

        // Main thread runs worker 0 AND orchestrates transcript updates between barriers.
        let mut finish_round = |k: usize,
                                mut q0_inf: [F; 2],
                                active_h: usize,
                                h: usize,
                                pad_e: F,
                                fb_local: &dyn Fn() -> F|
         -> Result<F, IrError> {
            for p in &partials_ref[1..] {
                let pv = *p.lock().expect("poisoned");
                q0_inf[0] += pv[0];
                q0_inf[1] += pv[1];
            }
            let eq_k = &eq_levels[d - 1 - k];
            let pad_eq_sum = if active_h < h {
                sum_ext_slice(&eq_k[active_h..h])
            } else {
                F::ZERO
            };
            if active_h < h {
                q0_inf[0] += pad_eq_sum * pad_e;
            }
            let msg = gruen_cubic_msg(claim, scale, point_lsb[k], q0_inf[0], q0_inf[1], || {
                *cmd_ref.write().expect("poisoned") = ScopedGkrCmd::FallbackQ1;
                b_cmd_ref.wait();
                let mut sum = fb_local();
                b_done_ref.wait();
                for fbp in &fb_ref[1..] {
                    sum += *fbp.lock().expect("poisoned");
                }
                if active_h < h {
                    sum += pad_eq_sum * pad_e;
                }
                sum
            });
            let r_res = tr
                .absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))
                .and_then(|()| tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord"));
            match r_res {
                Ok(r) => {
                    claim = eval_cubic(msg, r);
                    scale *= eq_bit(point_lsb[k], r);
                    layer_rounds.push(msg);
                    next_pt.push(r);
                    *cmd_ref.write().expect("poisoned") = ScopedGkrCmd::Fold(r);
                    b_cmd_ref.wait();
                    Ok(r)
                }
                Err(e) => {
                    *cmd_ref.write().expect("poisoned") = ScopedGkrCmd::Abort;
                    b_cmd_ref.wait();
                    Err(e.into())
                }
            }
        };

        // Round 0 on worker 0
        let eq_sl0 = &eq0[row_start0..row_start0 + w_rows0];
        let q0_local = r0_eval_ref(eq_sl0, row_start0, w_rows0);
        b_done_ref.wait();
        let r0 = finish_round(0, q0_local, active_half, half, pad_r0_eval, &|| {
            r0_fb_ref(eq_sl0, row_start0, w_rows0)
        })?;
        r0_fold_ref(row_start0, w_rows0, r0, cur_s0);

        // Rounds 1 .. 1 + par_rounds on worker 0
        for step in 0..par_rounds {
            let k = 1 + step;
            let eq_len = w_rows0 >> (step + 1);
            let eq_start = row_start0 >> (step + 1);
            let eq_sl = &eq_levels[d - 1 - k][eq_start..eq_start + eq_len];
            let active_s = &cur_s0[..2 * eq_len];
            let q_local = F::gkr_cubic_internal_gruen_0_inf(eq_sl, active_s);
            b_done_ref.wait();
            let h = half >> (step + 1);
            let active_h = active_half >> (step + 1);
            let r = finish_round(k, q_local, active_h, h, pad_eval, &|| {
                eq_sl.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                    let s = active_s[2 * j + 1];
                    acc + e * (s[0] * s[2] + s[1] * s[3])
                })
            })?;
            F::fold_interleaved_array_into(active_s, &mut cur_d0[..eq_len], r);
            core::mem::swap(&mut cur_s0, &mut cur_d0);
        }
        Ok(())
    });
    scope_res?;

    // Compact the `<= 4096` live rows left across shards into contiguous `state[..total_blocks]`.
    let total_blocks = active_half >> par_rounds;
    if par_rounds > 0 {
        let mut out_off = 0usize;
        if par_rounds % 2 == 1 {
            for &(row_start, w_rows) in &shards {
                let w_blocks = w_rows >> par_rounds;
                let src_start = row_start / 2;
                state[out_off..out_off + w_blocks]
                    .copy_from_slice(&scratch[src_start..src_start + w_blocks]);
                out_off += w_blocks;
            }
        } else {
            for &(row_start, w_rows) in &shards {
                let w_blocks = w_rows >> par_rounds;
                scratch[out_off..out_off + w_blocks]
                    .copy_from_slice(&state[row_start..row_start + w_blocks]);
                out_off += w_blocks;
            }
            core::mem::swap(state, scratch);
        }
    }

    run_gkr_state_rounds_seq(
        tr,
        eta,
        point_lsb,
        eq_levels,
        1 + par_rounds,
        claim,
        scale,
        layer_rounds,
        next_pt,
        state,
        scratch,
        total_blocks,
        pad_state,
    )
}

pub(super) fn run_gkr_state_rounds(
    tr: &mut Transcript512,
    parent: FractionPair,
    eta: F,
    point_lsb: &[F],
    d: usize,
    state: Vec<[F; 4]>,
) -> Result<GkrLayerOutcome, IrError> {
    let mut eq_pool = Vec::new();
    fill_eq_suffix_levels(point_lsb, d.saturating_sub(1), &mut eq_pool);
    let len = state.len();
    let half = len / 2;
    let mut next_state = vec![[F::ZERO; 4]; half];
    let mut scratch = vec![[F::ZERO; 4]; half / 2];
    run_gkr_layer_with_r0(
        tr,
        parent,
        eta,
        point_lsb,
        &eq_pool,
        half,
        F::ZERO,
        [F::ZERO; 4],
        &mut next_state,
        &mut scratch,
        |ec, row_start, w_rows| {
            F::gkr_cubic_internal_gruen_0_inf(ec, &state[2 * row_start..2 * (row_start + w_rows)])
        },
        |ec, row_start, w_rows| {
            let sc = &state[2 * row_start..2 * (row_start + w_rows)];
            ec.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                let s = sc[2 * j + 1];
                acc + e * (s[0] * s[2] + s[1] * s[3])
            })
        },
        |row_start, w_rows, r0, dst| {
            F::fold_interleaved_array_into(&state[2 * row_start..2 * (row_start + w_rows)], dst, r0)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_gkr_internal_layer_with_parent(
    tr: &mut Transcript512,
    parent: FractionPair,
    point_lsb: &[F],
    d: usize,
    parent_level: &[(F, F)],
    children_level: &[(F, F)],
    live_half: usize,
    pad_parent: (F, F),
    pad_child: (F, F),
    eq_pool: &mut Vec<Vec<F>>,
    state_pool: &mut Vec<[F; 4]>,
    scratch_pool: &mut Vec<[F; 4]>,
) -> Result<GkrLayerOutcome, IrError> {
    tr.absorb_bytes(
        b"rfc0015-gkr-parent",
        &scalars_bytes([parent.num, parent.den]),
    )?;
    let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
    fill_eq_suffix_levels(point_lsb, d - 1, eq_pool);
    let half = eq_pool[d - 1].len();
    let active_half = live_half.min(half);
    let pad_parent_eval = pad_parent.0 + eta * pad_parent.1;
    let pad_state = [
        pad_child.0,
        pad_child.1,
        pad_child.1,
        pad_child.0 + eta * pad_child.1,
    ];
    run_gkr_layer_with_r0(
        tr,
        parent,
        eta,
        point_lsb,
        eq_pool,
        active_half,
        pad_parent_eval,
        pad_state,
        state_pool,
        scratch_pool,
        |ec, row_start, w_rows| {
            F::gkr_internal_r0_gruen_0_inf(
                ec,
                &parent_level[2 * row_start..2 * (row_start + w_rows)],
                &children_level[4 * row_start..4 * (row_start + w_rows)],
                eta,
            )
        },
        |ec, row_start, w_rows| {
            let pc = &parent_level[2 * row_start..2 * (row_start + w_rows)];
            ec.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                let p = pc[2 * j + 1];
                acc + e * (p.0 + eta * p.1)
            })
        },
        |row_start, w_rows, r0, dst| {
            F::fold_children_to_gkr_state_into(
                &children_level[4 * row_start..4 * (row_start + w_rows)],
                dst,
                r0,
                eta,
            )
        },
    )
}

pub(super) fn run_gkr_internal_layer(
    tr: &mut Transcript512,
    parent: FractionPair,
    point_lsb: &[F],
    d: usize,
    children_level: &[(F, F)],
) -> Result<GkrLayerOutcome, IrError> {
    tr.absorb_bytes(
        b"rfc0015-gkr-parent",
        &scalars_bytes([parent.num, parent.den]),
    )?;
    let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
    let mut eq_pool = Vec::new();
    fill_eq_suffix_levels(point_lsb, d - 1, &mut eq_pool);
    let half = children_level.len() / 4;
    let mut state_pool = vec![[F::ZERO; 4]; half];
    let mut scratch_pool = vec![[F::ZERO; 4]; half / 2];
    run_gkr_layer_with_r0(
        tr,
        parent,
        eta,
        point_lsb,
        &eq_pool,
        half,
        F::ZERO,
        [F::ZERO; 4],
        &mut state_pool,
        &mut scratch_pool,
        |ec, row_start, w_rows| {
            F::gkr_children_r0_gruen_0_inf(
                ec,
                &children_level[4 * row_start..4 * (row_start + w_rows)],
                eta,
            )
        },
        |ec, row_start, w_rows| {
            let cc = &children_level[4 * row_start..4 * (row_start + w_rows)];
            ec.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                let l1 = cc[4 * j + 2];
                let r1 = cc[4 * j + 3];
                acc + e * (l1.0 * r1.1 + l1.1 * (r1.0 + eta * r1.1))
            })
        },
        |row_start, w_rows, r0, dst| {
            F::fold_children_to_gkr_state_into(
                &children_level[4 * row_start..4 * (row_start + w_rows)],
                dst,
                r0,
                eta,
            )
        },
    )
}

/// Proves a binary fraction-tree GKR reduction over `queries` (`(1, alpha - q)`).
///
/// Produces bit-exact identical proofs to the schoolbook implementation while eliminating
/// `Ext16 * Ext16` multiplications at the leaf level (`num == 1`, `alpha - q` in `M31`),
/// pre-folding `r_comb = r.num + eta * r.den`, and deriving `msg[1] = claim - msg[0]`.
pub(super) fn prove_fraction_tree(
    tr: &mut Transcript512,
    label: &[u8],
    queries: &[M31],
    alpha: F,
) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
    prove_fraction_tree_padded(tr, label, queries, queries.len(), alpha)
}

/// Proves a binary fraction-tree GKR reduction over `queries` where the trailing
/// public-geometry padding suffix `queries[live_len..]` is guaranteed `M31::ZERO`.
///
/// `live_len` MUST depend solely on public statement geometry (never private witness values)
/// to preserve `TV = 0` constant-time execution.
pub(super) fn prove_fraction_tree_padded(
    tr: &mut Transcript512,
    label: &[u8],
    queries: &[M31],
    live_len: usize,
    alpha: F,
) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
    let len = queries.len();
    if len == 0 || !len.is_power_of_two() {
        return Err(invalid("fraction tree query length must be a power of two"));
    }
    let depth = len.ilog2() as usize;
    if depth == 0 {
        let root = FractionPair {
            num: F::ONE,
            den: alpha - F::from_m31(queries[0]),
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
    let two_alpha = alpha + alpha;
    let alpha_sq = alpha * alpha;
    if depth == 1 {
        let s = queries[0] + queries[1];
        let p = queries[0] * queries[1];
        let root = FractionPair {
            num: two_alpha - F::from_m31(s),
            den: alpha_sq - alpha.scale_m31(s) + F::from_m31(p),
        };
        tr.absorb_bytes(label, &scalars_bytes([root.num, root.den]))?;
        let end_children = [
            FractionPair {
                num: F::ONE,
                den: alpha - F::from_m31(queries[0]),
            },
            FractionPair {
                num: F::ONE,
                den: alpha - F::from_m31(queries[1]),
            },
        ];
        if end_children[0].join(end_children[1]) != root {
            return Err(invalid("fraction tree root join mismatch"));
        }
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
        return Ok((
            RangeLookupGkrProof {
                root,
                layers: vec![FractionLayerProof {
                    rounds: Vec::new(),
                    children: end_children,
                }],
            },
            vec![branch],
        ));
    }

    let eff_live = if live_len < len && live_len % 8 == 0 && live_len > 0 {
        debug_assert!(queries[live_len..].iter().all(|&q| q == M31::ZERO));
        live_len
    } else {
        len
    };

    // Build level `depth - 2` (`len / 4` logical pairs) directly from 4-leaf `M31` quads
    // with ZERO `Ext16 * Ext16` multiplications and ONE Mersenne reduction per component:
    //   D_4(a,b,c,d) = a^4 - e1*a^3 + e2*a^2 - e3*a + e4
    //   N_4(a,b,c,d) = 4*a^3 - 3*e1*a^2 + 2*e2*a - e3
    let alpha_cu = alpha_sq * alpha;
    let alpha_q4 = alpha_sq * alpha_sq;
    let three_a2 = alpha_sq + alpha_sq + alpha_sq;
    let four_a3 = alpha_cu + alpha_cu + alpha_cu + alpha_cu;
    let neg_three_a2 = -three_a2;
    let neg_alpha_cu = -alpha_cu;
    let neg_alpha = -alpha;
    let num_quads = len / 4;
    let live_quads = eff_live / 4;
    let pad_quad = (four_a3, alpha_q4);
    let compact_quads = live_quads < num_quads && live_quads % 4 == 0 && num_quads >= 4;
    let alloc_quads = if compact_quads { live_quads } else { num_quads };
    let quad_workers = cc_workers(live_quads, 4_096);
    let fill_quads = |dst_c: &mut [(F, F)], q_c: &[M31]| {
        for (dst, q4) in dst_c.iter_mut().zip(q_c.chunks_exact(4)) {
            let s0 = q4[0] + q4[1];
            let p0 = q4[0] * q4[1];
            let s1 = q4[2] + q4[3];
            let p1 = q4[2] * q4[3];
            let e1 = s0 + s1;
            let e2 = p0 + p1 + s0 * s1;
            let e3 = p0 * s1 + p1 * s0;
            let e4 = p0 * p1;
            *dst = (
                F::lincomb_m31_2(four_a3, neg_three_a2, e1, two_alpha, e2, -e3),
                F::lincomb_m31_3(alpha_q4, neg_alpha_cu, e1, alpha_sq, e2, neg_alpha, e3, e4),
            );
        }
    };
    let mut level_quads = vec![(F::ZERO, F::ZERO); alloc_quads];
    if quad_workers <= 1 {
        fill_quads(&mut level_quads[..live_quads], &queries[..eff_live]);
    } else {
        let per = live_quads.div_ceil(quad_workers);
        std::thread::scope(|scope| {
            for (dst_c, q_c) in level_quads[..live_quads]
                .chunks_mut(per)
                .zip(queries[..eff_live].chunks(4 * per))
            {
                scope.spawn(move || fill_quads(dst_c, q_c));
            }
        });
    }
    if !compact_quads && live_quads < num_quads {
        level_quads[live_quads..num_quads].fill(pad_quad);
    }
    // `levels` has length `depth - 1`: levels[0] is root (len 1), levels[depth - 2] has logical len / 4.
    let (levels, pad_nodes) =
        build_fraction_tree_levels_padded(level_quads, num_quads, live_quads, pad_quad);
    let root = FractionPair {
        num: levels[0][0].0,
        den: levels[0][0].1,
    };
    tr.absorb_bytes(label, &scalars_bytes([root.num, root.den]))?;

    let mut point_lsb: Vec<F> = Vec::with_capacity(depth);
    let mut layers = Vec::with_capacity(depth);
    let mut parent = root;
    // Pre-allocate `state` and `scratch` pools ONCE to their maximum required sizes
    // (`eff_live / 8` and `eff_live / 16`) so zero reallocation/copying or repeated
    // multi-megabyte `mmap`/`munmap` cycles occur across layers `1..depth - 1`.
    let live_octs_max = eff_live / 8;
    let mut eq_pool: Vec<Vec<F>> = Vec::with_capacity(depth);
    let mut state_pool: Vec<[F; 4]> = vec![[F::ZERO; 4]; live_octs_max.max(4)];
    let mut scratch_pool: Vec<[F; 4]> = vec![[F::ZERO; 4]; (live_octs_max / 2).max(2)];

    for d in 0..depth {
        let (rounds, end_children, next_point) = if d == 0 {
            let pair = if depth == 2 {
                let s0 = queries[0] + queries[1];
                let p0 = queries[0] * queries[1];
                let s1 = queries[2] + queries[3];
                let p1 = queries[2] * queries[3];
                [
                    FractionPair {
                        num: two_alpha - F::from_m31(s0),
                        den: alpha_sq - alpha.scale_m31(s0) + F::from_m31(p0),
                    },
                    FractionPair {
                        num: two_alpha - F::from_m31(s1),
                        den: alpha_sq - alpha.scale_m31(s1) + F::from_m31(p1),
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
                return Err(invalid("fraction tree root join mismatch"));
            }
            (Vec::new(), pair, Vec::new())
        } else if d + 2 == depth {
            // Penultimate layer (`d == depth - 2`, virtual children at `len / 2`):
            // single persistent scope runs Round 0 (branchless 4-way lazy-`u64` Gruen `{0, ∞}`),
            // fused `lincomb_m31_{3,4}` fold into `state_pool`, and all parallel tail rounds!
            tr.absorb_bytes(
                b"rfc0015-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
            fill_eq_suffix_levels(&point_lsb, d - 1, &mut eq_pool);

            let c0 = four_a3 + eta * alpha_q4;
            let c1 = three_a2 + eta * alpha_cu;
            let c2 = two_alpha + eta * alpha_sq;
            let c3 = F::ONE + eta * alpha;
            let c4 = eta;
            let c_rc = c2;
            let live_octs = eff_live / 8;
            let pad_state = [two_alpha, alpha_sq, alpha_sq, c_rc];

            let eval_penult_r0 = |ec: &[F], row_start: usize, w_rows: usize| -> [F; 2] {
                let qc = &queries[8 * row_start..8 * (row_start + w_rows)];
                let mut acc_u = [[0u64; 16]; 8];
                let mut ec_chunks = ec.chunks_exact(4);
                let mut qc_chunks = qc.chunks_exact(32);
                for (e_sl, q32) in ec_chunks.by_ref().zip(qc_chunks.by_ref()) {
                    let eq4: &[F; 4] = e_sl.try_into().expect("chunk len 4");
                    let mut w = [[M31::ZERO; 4]; 7];
                    for k in 0..4 {
                        let q8 = &q32[8 * k..8 * k + 8];
                        let sl0 = q8[0] + q8[1];
                        let pl0 = q8[0] * q8[1];
                        let sr0 = q8[2] + q8[3];
                        let pr0 = q8[2] * q8[3];
                        w[0][k] = sl0 + sr0;
                        w[1][k] = pl0 + pr0 + sl0 * sr0;
                        w[2][k] = pl0 * sr0 + pr0 * sl0;
                        w[3][k] = pl0 * pr0;
                        let dsl = (q8[4] + q8[5]) - sl0;
                        let dpl = (q8[4] * q8[5]) - pl0;
                        let dsr = (q8[6] + q8[7]) - sr0;
                        let dpr = (q8[6] * q8[7]) - pr0;
                        w[4][k] = dsl * dsr;
                        w[5][k] = dsl * dpr + dsr * dpl;
                        w[6][k] = dpl * dpr;
                    }
                    F::add_ext16_quad(&mut acc_u[0], eq4);
                    for j in 0..7 {
                        F::add_scaled_m31_quad(&mut acc_u[j + 1], eq4, w[j]);
                    }
                }
                let mut acc: [F; 8] = core::array::from_fn(|k| F::finalize_lazy_u64(acc_u[k]));
                for (&eq_j, q8) in ec_chunks
                    .remainder()
                    .iter()
                    .zip(qc_chunks.remainder().chunks_exact(8))
                {
                    acc[0] += eq_j;
                    let sl0 = q8[0] + q8[1];
                    let pl0 = q8[0] * q8[1];
                    let sr0 = q8[2] + q8[3];
                    let pr0 = q8[2] * q8[3];
                    acc[1] += eq_j.scale_m31(sl0 + sr0);
                    acc[2] += eq_j.scale_m31(pl0 + pr0 + sl0 * sr0);
                    acc[3] += eq_j.scale_m31(pl0 * sr0 + pr0 * sl0);
                    acc[4] += eq_j.scale_m31(pl0 * pr0);
                    let dsl = (q8[4] + q8[5]) - sl0;
                    let dpl = (q8[4] * q8[5]) - pl0;
                    let dsr = (q8[6] + q8[7]) - sr0;
                    let dpr = (q8[6] * q8[7]) - pr0;
                    acc[5] += eq_j.scale_m31(dsl * dsr);
                    acc[6] += eq_j.scale_m31(dsl * dpr + dsr * dpl);
                    acc[7] += eq_j.scale_m31(dpl * dpr);
                }
                [
                    c0 * acc[0] - c1 * acc[1] + c2 * acc[2] - c3 * acc[3] + c4 * acc[4],
                    c2 * acc[5] - c3 * acc[6] + c4 * acc[7],
                ]
            };
            let eta_a = eta * alpha;
            let one_eta_a = F::ONE + eta_a;
            let neg_one_eta_a = -one_eta_a;
            let fill_penult_folded = |row_start: usize,
                                      w_rows: usize,
                                      r0: F,
                                      dst_c: &mut [[F; 4]]| {
                let qc = &queries[8 * row_start..8 * (row_start + w_rows)];
                let neg_a_r0 = -(alpha * r0);
                let eta_r0 = eta * r0;
                let neg_r0_eta_a_r0 = -(r0 + eta_a * r0);
                for (dst, q8) in dst_c.iter_mut().zip(qc.chunks_exact(8)) {
                    let sl0 = q8[0] + q8[1];
                    let pl0 = q8[0] * q8[1];
                    let sr0 = q8[2] + q8[3];
                    let pr0 = q8[2] * q8[3];
                    let ds_l = (q8[4] + q8[5]) - sl0;
                    let dp_l = (q8[4] * q8[5]) - pl0;
                    let ds_r = (q8[6] + q8[7]) - sr0;
                    let dp_r = (q8[6] * q8[7]) - pr0;
                    let ln = (two_alpha - F::from_m31(sl0)) - r0.scale_m31(ds_l);
                    let ld =
                        F::lincomb_m31_3(alpha_sq, neg_alpha, sl0, neg_a_r0, ds_l, r0, dp_l, pl0);
                    let rd =
                        F::lincomb_m31_3(alpha_sq, neg_alpha, sr0, neg_a_r0, ds_r, r0, dp_r, pr0);
                    let rc = F::lincomb_m31_4(
                        c_rc,
                        neg_one_eta_a,
                        sr0,
                        eta,
                        pr0,
                        neg_r0_eta_a_r0,
                        ds_r,
                        eta_r0,
                        dp_r,
                    );
                    *dst = [ln, ld, rd, rc];
                }
            };
            let lvl_d = &levels[d];
            run_gkr_layer_with_r0(
                tr,
                parent,
                eta,
                &point_lsb,
                &eq_pool,
                live_octs,
                c0,
                pad_state,
                &mut state_pool,
                &mut scratch_pool,
                eval_penult_r0,
                |ec, row_start, _w_rows| {
                    ec.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                        let p = lvl_d[2 * (row_start + j) + 1];
                        acc + e * (p.0 + eta * p.1)
                    })
                },
                fill_penult_folded,
            )?
        } else if d + 1 == depth {
            // Bottom (leaf) layer: every leaf has num == 1, den = alpha - q.
            // Uses ONE persistent `std::thread::scope` across Round 0, Round 1, `(r0, r1)` fold
            // into 2-column `[ld, rd]`, and all parallel Rounds `2..2+par_rounds`!
            tr.absorb_bytes(
                b"rfc0015-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
            fill_eq_suffix_levels(&point_lsb, d - 1, &mut eq_pool);
            let mut claim = parent.combine(eta);
            let mut scale = F::ONE;
            let mut layer_rounds = Vec::with_capacity(d);
            let mut next_pt = Vec::with_capacity(d);

            let c0 = two_alpha + eta * alpha_sq;
            let c1 = F::ONE + eta * alpha;
            let c2 = eta;
            let quads = len / 4;
            let octs = len / 8;
            let live_octs = eff_live / 8;
            let pad_leaf = [alpha, alpha];

            let eval_leaf_r0 = |ec: &[F], qc: &[M31]| -> [F; 2] {
                let mut acc_u = [[0u64; 16]; 4];
                let mut ec_chunks = ec.chunks_exact(4);
                let mut qc_chunks = qc.chunks_exact(16);
                for (e_sl, q16) in ec_chunks.by_ref().zip(qc_chunks.by_ref()) {
                    let eq4: &[F; 4] = e_sl.try_into().expect("chunk len 4");
                    let mut s0 = [M31::ZERO; 4];
                    let mut p0 = [M31::ZERO; 4];
                    let mut pinf = [M31::ZERO; 4];
                    for k in 0..4 {
                        let q4 = &q16[4 * k..4 * k + 4];
                        s0[k] = q4[0] + q4[1];
                        p0[k] = q4[0] * q4[1];
                        pinf[k] = (q4[2] - q4[0]) * (q4[3] - q4[1]);
                    }
                    F::add_ext16_quad(&mut acc_u[0], eq4);
                    F::add_scaled_m31_quad(&mut acc_u[1], eq4, s0);
                    F::add_scaled_m31_quad(&mut acc_u[2], eq4, p0);
                    F::add_scaled_m31_quad(&mut acc_u[3], eq4, pinf);
                }
                let mut acc: [F; 4] = core::array::from_fn(|k| F::finalize_lazy_u64(acc_u[k]));
                for (&eq_j, q4) in ec_chunks
                    .remainder()
                    .iter()
                    .zip(qc_chunks.remainder().chunks_exact(4))
                {
                    acc[0] += eq_j;
                    acc[1] += eq_j.scale_m31(q4[0] + q4[1]);
                    acc[2] += eq_j.scale_m31(q4[0] * q4[1]);
                    acc[3] += eq_j.scale_m31((q4[2] - q4[0]) * (q4[3] - q4[1]));
                }
                [c0 * acc[0] - c1 * acc[1] + c2 * acc[2], c2 * acc[3]]
            };

            let eval_leaf_r1 = |ec: &[F], qc: &[M31], r0: F| -> [F; 2] {
                let b1 = c1;
                let b2 = b1 * r0;
                let b3 = eta;
                let b4 = eta * r0;
                let b5 = b4 * r0;
                let mut acc_u = [[0u64; 16]; 9];
                let mut ec_chunks = ec.chunks_exact(4);
                let mut qc_chunks = qc.chunks_exact(32);
                for (e_sl, q32) in ec_chunks.by_ref().zip(qc_chunks.by_ref()) {
                    let eq4: &[F; 4] = e_sl.try_into().expect("chunk len 4");
                    let mut w = [[M31::ZERO; 4]; 8];
                    for k in 0..4 {
                        let q8 = &q32[8 * k..8 * k + 8];
                        let u0 = q8[0];
                        let v0 = q8[2] - u0;
                        let p0 = q8[1];
                        let w0 = q8[3] - p0;
                        w[0][k] = u0 + p0;
                        w[1][k] = v0 + w0;
                        w[2][k] = u0 * p0;
                        w[3][k] = u0 * w0 + v0 * p0;
                        w[4][k] = v0 * w0;
                        let du = q8[4] - u0;
                        let dv = (q8[6] - q8[4]) - v0;
                        let dp = q8[5] - p0;
                        let dw = (q8[7] - q8[5]) - w0;
                        w[5][k] = du * dp;
                        w[6][k] = du * dw + dv * dp;
                        w[7][k] = dv * dw;
                    }
                    F::add_ext16_quad(&mut acc_u[0], eq4);
                    for j in 0..8 {
                        F::add_scaled_m31_quad(&mut acc_u[j + 1], eq4, w[j]);
                    }
                }
                let mut a: [F; 9] = core::array::from_fn(|k| F::finalize_lazy_u64(acc_u[k]));
                for (&eq_j, q8) in ec_chunks
                    .remainder()
                    .iter()
                    .zip(qc_chunks.remainder().chunks_exact(8))
                {
                    a[0] += eq_j;
                    let u0 = q8[0];
                    let v0 = q8[2] - u0;
                    let p0 = q8[1];
                    let w0 = q8[3] - p0;
                    a[1] += eq_j.scale_m31(u0 + p0);
                    a[2] += eq_j.scale_m31(v0 + w0);
                    a[3] += eq_j.scale_m31(u0 * p0);
                    a[4] += eq_j.scale_m31(u0 * w0 + v0 * p0);
                    a[5] += eq_j.scale_m31(v0 * w0);
                    let du = q8[4] - u0;
                    let dv = (q8[6] - q8[4]) - v0;
                    let dp = q8[5] - p0;
                    let dw = (q8[7] - q8[5]) - w0;
                    a[6] += eq_j.scale_m31(du * dp);
                    a[7] += eq_j.scale_m31(du * dw + dv * dp);
                    a[8] += eq_j.scale_m31(dv * dw);
                }
                [
                    c0 * a[0] - b1 * a[1] - b2 * a[2] + b3 * a[3] + b4 * a[4] + b5 * a[5],
                    b3 * a[6] + b4 * a[7] + b5 * a[8],
                ]
            };

            let fill_leaf_r01 = |dst_c: &mut [[F; 2]], qc: &[M31], r0: F, r1: F| {
                let neg_r0 = -r0;
                let neg_r1 = -r1;
                let neg_r01 = -(r0 * r1);
                for (dst, q8) in dst_c.iter_mut().zip(qc.chunks_exact(8)) {
                    let u0 = q8[0];
                    let v0 = q8[2] - u0;
                    let du = q8[4] - u0;
                    let dv = (q8[6] - q8[4]) - v0;
                    let ld = F::lincomb_m31_3(alpha, neg_r0, v0, neg_r1, du, neg_r01, dv, -u0);

                    let p0 = q8[1];
                    let w0 = q8[3] - p0;
                    let dp = q8[5] - p0;
                    let dw = (q8[7] - q8[5]) - w0;
                    let rd = F::lincomb_m31_3(alpha, neg_r0, w0, neg_r1, dp, neg_r01, dw, -p0);
                    *dst = [ld, rd];
                }
            };

            if d == 1 {
                let eq0 = &eq_pool[0];
                let q0_inf = eval_leaf_r0(eq0, queries);
                let msg0 =
                    gruen_cubic_msg(claim, scale, point_lsb[0], q0_inf[0], q0_inf[1], || {
                        let s1 = queries[2] + queries[3];
                        let p1 = queries[2] * queries[3];
                        eq0[0] * (c0 - c1.scale_m31(s1) + c2.scale_m31(p1))
                    });
                tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg0))?;
                let r0: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                claim = eval_cubic(msg0, r0);
                scale *= eq_bit(point_lsb[0], r0);
                layer_rounds.push(msg0);
                next_pt.push(r0);
                let ld = (alpha - F::from_m31(queries[0])) - r0.scale_m31(queries[2] - queries[0]);
                let rd = (alpha - F::from_m31(queries[1])) - r0.scale_m31(queries[3] - queries[1]);
                let end_pair = [
                    FractionPair {
                        num: F::ONE,
                        den: ld,
                    },
                    FractionPair {
                        num: F::ONE,
                        den: rd,
                    },
                ];
                if scale * end_pair[0].join(end_pair[1]).combine(eta) != claim {
                    return Err(invalid("fraction GKR terminal gate mismatch"));
                }
                (layer_rounds, end_pair, next_pt)
            } else {
                // Drop `[F; 4]` pools before allocating `[F; 2]` leaf buffers to reduce peak RSS.
                state_pool = Vec::new();
                scratch_pool = Vec::new();
                let leaf_workers = cc_workers(live_octs, 4_096);
                let mut leaf_state = vec![[F::ZERO; 2]; live_octs];
                let mut leaf_scratch = vec![[F::ZERO; 2]; (live_octs / 2).max(1)];
                let mut start_seq_round = 2usize;
                let mut cur_len = octs;
                let mut live_rows_cur = live_octs;

                if leaf_workers <= 1 {
                    let eq0 = &eq_pool[d - 1];
                    let mut q0_0 = eval_leaf_r0(&eq0[..live_quads], &queries[..eff_live]);
                    let pad_eq0 = if live_quads < quads {
                        sum_ext_slice(&eq0[live_quads..quads])
                    } else {
                        F::ZERO
                    };
                    if live_quads < quads {
                        q0_0[0] += pad_eq0 * c0;
                    }
                    let msg0 =
                        gruen_cubic_msg(claim, scale, point_lsb[0], q0_0[0], q0_0[1], || {
                            let mut sum = eq0[..live_quads]
                                .iter()
                                .zip(queries[..eff_live].chunks_exact(4))
                                .fold(F::ZERO, |acc, (&eq_j, q4)| {
                                    let s1 = q4[2] + q4[3];
                                    let p1 = q4[2] * q4[3];
                                    acc + eq_j * (c0 - c1.scale_m31(s1) + c2.scale_m31(p1))
                                });
                            if live_quads < quads {
                                sum += pad_eq0 * c0;
                            }
                            sum
                        });
                    tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg0))?;
                    let r0: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                    claim = eval_cubic(msg0, r0);
                    scale *= eq_bit(point_lsb[0], r0);
                    layer_rounds.push(msg0);
                    next_pt.push(r0);

                    let eq1 = &eq_pool[d - 2];
                    let mut q0_1 = eval_leaf_r1(&eq1[..live_octs], &queries[..eff_live], r0);
                    let pad_eq1 = if live_octs < octs {
                        sum_ext_slice(&eq1[live_octs..octs])
                    } else {
                        F::ZERO
                    };
                    if live_octs < octs {
                        q0_1[0] += pad_eq1 * c0;
                    }
                    let msg1 =
                        gruen_cubic_msg(claim, scale, point_lsb[1], q0_1[0], q0_1[1], || {
                            let mut sum = eq1[..live_octs]
                                .iter()
                                .zip(queries[..eff_live].chunks_exact(8))
                                .fold(F::ZERO, |acc, (&eq_j, q8)| {
                                    let ld =
                                        (alpha - F::from_m31(q8[4])) - r0.scale_m31(q8[6] - q8[4]);
                                    let rd =
                                        (alpha - F::from_m31(q8[5])) - r0.scale_m31(q8[7] - q8[5]);
                                    acc + eq_j * (ld + rd + eta * ld * rd)
                                });
                            if live_octs < octs {
                                sum += pad_eq1 * c0;
                            }
                            sum
                        });
                    tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg1))?;
                    let r1: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                    claim = eval_cubic(msg1, r1);
                    scale *= eq_bit(point_lsb[1], r1);
                    layer_rounds.push(msg1);
                    next_pt.push(r1);
                    fill_leaf_r01(&mut leaf_state, &queries[..eff_live], r0, r1);
                } else {
                    let mut par_rounds = 0usize;
                    let mut r_live = live_octs;
                    while 2 + par_rounds < d && r_live >= 4_096 && r_live % 2 == 0 {
                        r_live /= 2;
                        par_rounds += 1;
                    }
                    let block = 1usize << par_rounds;
                    let shards = partition_gkr_shards(live_octs, block, leaf_workers);
                    let n_workers = shards.len();

                    let mut st_slices: Vec<&mut [[F; 2]]> = Vec::with_capacity(n_workers);
                    let mut s_rem = &mut leaf_state[..live_octs];
                    for &(_, w_octs) in &shards {
                        let (head, tail) = s_rem.split_at_mut(w_octs);
                        st_slices.push(head);
                        s_rem = tail;
                    }
                    let mut sc_slices: Vec<&mut [[F; 2]]> = Vec::with_capacity(n_workers);
                    let mut d_rem = if par_rounds > 0 {
                        &mut leaf_scratch[..live_octs / 2]
                    } else {
                        &mut [][..]
                    };
                    for &(_, w_octs) in &shards {
                        if par_rounds > 0 {
                            let (head, tail) = d_rem.split_at_mut(w_octs / 2);
                            sc_slices.push(head);
                            d_rem = tail;
                        } else {
                            sc_slices.push(&mut []);
                        }
                    }

                    let partials: Vec<Mutex<[F; 2]>> =
                        (0..n_workers).map(|_| Mutex::new([F::ZERO; 2])).collect();
                    let fb_partials: Vec<Mutex<F>> =
                        (0..n_workers).map(|_| Mutex::new(F::ZERO)).collect();
                    let cmd_lock = RwLock::new(ScopedGkrCmd::Abort);
                    let b_done = Barrier::new(n_workers);
                    let b_cmd = Barrier::new(n_workers);

                    let eq_pool_ref = &eq_pool;
                    let eval_r0_ref = &eval_leaf_r0;
                    let eval_r1_ref = &eval_leaf_r1;
                    let fill_r01_ref = &fill_leaf_r01;
                    let partials_ref = &partials;
                    let fb_ref = &fb_partials;
                    let cmd_ref = &cmd_lock;
                    let b_done_ref = &b_done;
                    let b_cmd_ref = &b_cmd;

                    let mut st_iter = st_slices.into_iter();
                    let mut sc_iter = sc_slices.into_iter();
                    let mut cur_s0 = st_iter.next().expect("worker 0 leaf state");
                    let mut cur_d0 = sc_iter.next().expect("worker 0 leaf scratch");
                    let (oct_start0, w_octs0) = shards[0];

                    let scope_res: Result<(), IrError> = std::thread::scope(|scope| {
                        for (w, ((&(oct_start, w_octs), mut cur_s), mut cur_d)) in
                            shards[1..].iter().zip(st_iter).zip(sc_iter).enumerate()
                        {
                            let wid = w + 1;
                            scope.spawn(move || {
                                let qc = &queries[8 * oct_start..8 * (oct_start + w_octs)];
                                let eq0_sl =
                                    &eq_pool_ref[d - 1][2 * oct_start..2 * (oct_start + w_octs)];
                                // Round 0
                                *partials_ref[wid].lock().expect("poisoned") =
                                    eval_r0_ref(eq0_sl, qc);
                                b_done_ref.wait();
                                b_cmd_ref.wait();
                                let r0 = match *cmd_ref.read().expect("poisoned") {
                                    ScopedGkrCmd::Fold(r) => r,
                                    ScopedGkrCmd::FallbackQ1 => {
                                        let fb = eq0_sl.iter().zip(qc.chunks_exact(4)).fold(
                                            F::ZERO,
                                            |acc, (&eq_j, q4)| {
                                                let s1 = q4[2] + q4[3];
                                                let p1 = q4[2] * q4[3];
                                                acc + eq_j
                                                    * (c0 - c1.scale_m31(s1) + c2.scale_m31(p1))
                                            },
                                        );
                                        *fb_ref[wid].lock().expect("poisoned") = fb;
                                        b_done_ref.wait();
                                        b_cmd_ref.wait();
                                        match *cmd_ref.read().expect("poisoned") {
                                            ScopedGkrCmd::Fold(r) => r,
                                            _ => return,
                                        }
                                    }
                                    ScopedGkrCmd::Abort => return,
                                };

                                // Round 1
                                let eq1_sl = &eq_pool_ref[d - 2][oct_start..oct_start + w_octs];
                                *partials_ref[wid].lock().expect("poisoned") =
                                    eval_r1_ref(eq1_sl, qc, r0);
                                b_done_ref.wait();
                                b_cmd_ref.wait();
                                let r1 = match *cmd_ref.read().expect("poisoned") {
                                    ScopedGkrCmd::Fold(r) => r,
                                    ScopedGkrCmd::FallbackQ1 => {
                                        let fb = eq1_sl.iter().zip(qc.chunks_exact(8)).fold(
                                            F::ZERO,
                                            |acc, (&eq_j, q8)| {
                                                let ld = (alpha - F::from_m31(q8[4]))
                                                    - r0.scale_m31(q8[6] - q8[4]);
                                                let rd = (alpha - F::from_m31(q8[5]))
                                                    - r0.scale_m31(q8[7] - q8[5]);
                                                acc + eq_j * (ld + rd + eta * ld * rd)
                                            },
                                        );
                                        *fb_ref[wid].lock().expect("poisoned") = fb;
                                        b_done_ref.wait();
                                        b_cmd_ref.wait();
                                        match *cmd_ref.read().expect("poisoned") {
                                            ScopedGkrCmd::Fold(r) => r,
                                            _ => return,
                                        }
                                    }
                                    ScopedGkrCmd::Abort => return,
                                };
                                fill_r01_ref(cur_s, qc, r0, r1);

                                // Rounds 2 .. 2 + par_rounds
                                for step in 0..par_rounds {
                                    let k = 2 + step;
                                    let eq_len = w_octs >> (step + 1);
                                    let eq_start = oct_start >> (step + 1);
                                    let eq_sl =
                                        &eq_pool_ref[d - 1 - k][eq_start..eq_start + eq_len];
                                    let active_s = &cur_s[..2 * eq_len];
                                    *partials_ref[wid].lock().expect("poisoned") =
                                        F::gkr_cubic_leaf_gruen_0_inf(eq_sl, active_s, eta);
                                    b_done_ref.wait();
                                    b_cmd_ref.wait();
                                    let r = match *cmd_ref.read().expect("poisoned") {
                                        ScopedGkrCmd::Fold(r) => r,
                                        ScopedGkrCmd::FallbackQ1 => {
                                            let fb = eq_sl.iter().enumerate().fold(
                                                F::ZERO,
                                                |acc, (j, &e)| {
                                                    let s = active_s[2 * j + 1];
                                                    acc + e * (s[0] + s[1] + eta * s[0] * s[1])
                                                },
                                            );
                                            *fb_ref[wid].lock().expect("poisoned") = fb;
                                            b_done_ref.wait();
                                            b_cmd_ref.wait();
                                            match *cmd_ref.read().expect("poisoned") {
                                                ScopedGkrCmd::Fold(r) => r,
                                                _ => return,
                                            }
                                        }
                                        ScopedGkrCmd::Abort => return,
                                    };
                                    F::fold_interleaved_array_into(
                                        active_s,
                                        &mut cur_d[..eq_len],
                                        r,
                                    );
                                    core::mem::swap(&mut cur_s, &mut cur_d);
                                }
                            });
                        }

                        let mut finish_round = |k: usize,
                                                mut q0_inf: [F; 2],
                                                active_h: usize,
                                                h: usize,
                                                fb_local: &dyn Fn() -> F|
                         -> Result<F, IrError> {
                            for p in &partials_ref[1..] {
                                let pv = *p.lock().expect("poisoned");
                                q0_inf[0] += pv[0];
                                q0_inf[1] += pv[1];
                            }
                            let eq_k = &eq_pool_ref[d - 1 - k];
                            let pad_eq_sum = if active_h < h {
                                sum_ext_slice(&eq_k[active_h..h])
                            } else {
                                F::ZERO
                            };
                            if active_h < h {
                                q0_inf[0] += pad_eq_sum * c0;
                            }
                            let msg = gruen_cubic_msg(
                                claim,
                                scale,
                                point_lsb[k],
                                q0_inf[0],
                                q0_inf[1],
                                || {
                                    *cmd_ref.write().expect("poisoned") = ScopedGkrCmd::FallbackQ1;
                                    b_cmd_ref.wait();
                                    let mut sum = fb_local();
                                    b_done_ref.wait();
                                    for fbp in &fb_ref[1..] {
                                        sum += *fbp.lock().expect("poisoned");
                                    }
                                    if active_h < h {
                                        sum += pad_eq_sum * c0;
                                    }
                                    sum
                                },
                            );
                            let r_res = tr
                                .absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))
                                .and_then(|()| {
                                    tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")
                                });
                            match r_res {
                                Ok(r) => {
                                    claim = eval_cubic(msg, r);
                                    scale *= eq_bit(point_lsb[k], r);
                                    layer_rounds.push(msg);
                                    next_pt.push(r);
                                    *cmd_ref.write().expect("poisoned") = ScopedGkrCmd::Fold(r);
                                    b_cmd_ref.wait();
                                    Ok(r)
                                }
                                Err(e) => {
                                    *cmd_ref.write().expect("poisoned") = ScopedGkrCmd::Abort;
                                    b_cmd_ref.wait();
                                    Err(e.into())
                                }
                            }
                        };

                        let qc0 = &queries[8 * oct_start0..8 * (oct_start0 + w_octs0)];
                        let eq0_sl0 =
                            &eq_pool_ref[d - 1][2 * oct_start0..2 * (oct_start0 + w_octs0)];
                        let q0_local = eval_r0_ref(eq0_sl0, qc0);
                        b_done_ref.wait();
                        let r0 = finish_round(0, q0_local, live_quads, quads, &|| {
                            eq0_sl0.iter().zip(qc0.chunks_exact(4)).fold(
                                F::ZERO,
                                |acc, (&eq_j, q4)| {
                                    let s1 = q4[2] + q4[3];
                                    let p1 = q4[2] * q4[3];
                                    acc + eq_j * (c0 - c1.scale_m31(s1) + c2.scale_m31(p1))
                                },
                            )
                        })?;

                        let eq1_sl0 = &eq_pool_ref[d - 2][oct_start0..oct_start0 + w_octs0];
                        let q1_local = eval_r1_ref(eq1_sl0, qc0, r0);
                        b_done_ref.wait();
                        let r1 = finish_round(1, q1_local, live_octs, octs, &|| {
                            eq1_sl0.iter().zip(qc0.chunks_exact(8)).fold(
                                F::ZERO,
                                |acc, (&eq_j, q8)| {
                                    let ld =
                                        (alpha - F::from_m31(q8[4])) - r0.scale_m31(q8[6] - q8[4]);
                                    let rd =
                                        (alpha - F::from_m31(q8[5])) - r0.scale_m31(q8[7] - q8[5]);
                                    acc + eq_j * (ld + rd + eta * ld * rd)
                                },
                            )
                        })?;
                        fill_r01_ref(cur_s0, qc0, r0, r1);

                        for step in 0..par_rounds {
                            let k = 2 + step;
                            let eq_len = w_octs0 >> (step + 1);
                            let eq_start = oct_start0 >> (step + 1);
                            let eq_sl = &eq_pool_ref[d - 1 - k][eq_start..eq_start + eq_len];
                            let active_s = &cur_s0[..2 * eq_len];
                            let q_local = F::gkr_cubic_leaf_gruen_0_inf(eq_sl, active_s, eta);
                            b_done_ref.wait();
                            let h = octs >> (step + 1);
                            let active_h = live_octs >> (step + 1);
                            let r = finish_round(k, q_local, active_h, h, &|| {
                                eq_sl.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                                    let s = active_s[2 * j + 1];
                                    acc + e * (s[0] + s[1] + eta * s[0] * s[1])
                                })
                            })?;
                            F::fold_interleaved_array_into(active_s, &mut cur_d0[..eq_len], r);
                            core::mem::swap(&mut cur_s0, &mut cur_d0);
                        }
                        Ok(())
                    });
                    scope_res?;

                    let total_blocks = live_octs >> par_rounds;
                    if par_rounds > 0 {
                        let mut out_off = 0usize;
                        if par_rounds % 2 == 1 {
                            for &(oct_start, w_octs) in &shards {
                                let w_blocks = w_octs >> par_rounds;
                                let src_start = oct_start / 2;
                                leaf_state[out_off..out_off + w_blocks].copy_from_slice(
                                    &leaf_scratch[src_start..src_start + w_blocks],
                                );
                                out_off += w_blocks;
                            }
                        } else {
                            for &(oct_start, w_octs) in &shards {
                                let w_blocks = w_octs >> par_rounds;
                                leaf_scratch[out_off..out_off + w_blocks]
                                    .copy_from_slice(&leaf_state[oct_start..oct_start + w_blocks]);
                                out_off += w_blocks;
                            }
                            core::mem::swap(&mut leaf_state, &mut leaf_scratch);
                        }
                    }
                    start_seq_round = 2 + par_rounds;
                    cur_len = octs >> par_rounds;
                    live_rows_cur = total_blocks;
                }

                // Sequential tail rounds `start_seq_round..d` (`<= 4096` live rows, zero spawns).
                for k in start_seq_round..d {
                    let half = cur_len / 2;
                    let eq_cur = &eq_pool[d - 1 - k];
                    if live_rows_cur < cur_len && (live_rows_cur % 2 != 0 || live_rows_cur == 0) {
                        if leaf_state.len() < cur_len {
                            leaf_state.resize(cur_len, pad_leaf);
                        }
                        leaf_state[live_rows_cur..cur_len].fill(pad_leaf);
                        live_rows_cur = cur_len;
                    }
                    let active_half = live_rows_cur / 2;
                    let active_state = &leaf_state[..live_rows_cur];
                    let active_eq = &eq_cur[..active_half];
                    let mut q0_inf = F::gkr_cubic_leaf_gruen_0_inf(active_eq, active_state, eta);
                    let pad_eq_sum = if active_half < half {
                        sum_ext_slice(&eq_cur[active_half..half])
                    } else {
                        F::ZERO
                    };
                    if active_half < half {
                        q0_inf[0] += pad_eq_sum * c0;
                    }
                    let msg =
                        gruen_cubic_msg(claim, scale, point_lsb[k], q0_inf[0], q0_inf[1], || {
                            let mut sum =
                                active_eq.iter().enumerate().fold(F::ZERO, |acc, (j, &e)| {
                                    let s = active_state[2 * j + 1];
                                    acc + e * (s[0] + s[1] + eta * s[0] * s[1])
                                });
                            if active_half < half {
                                sum += pad_eq_sum * c0;
                            }
                            sum
                        });
                    tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))?;
                    let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                    claim = eval_cubic(msg, r);
                    scale *= eq_bit(point_lsb[k], r);
                    layer_rounds.push(msg);
                    next_pt.push(r);
                    if leaf_scratch.len() < active_half {
                        leaf_scratch.resize(active_half, [F::ZERO; 2]);
                    }
                    F::fold_interleaved_array_into(
                        active_state,
                        &mut leaf_scratch[..active_half],
                        r,
                    );
                    core::mem::swap(&mut leaf_state, &mut leaf_scratch);
                    cur_len = half;
                    live_rows_cur = active_half;
                }
                let end_pair = [
                    FractionPair {
                        num: F::ONE,
                        den: leaf_state[0][0],
                    },
                    FractionPair {
                        num: F::ONE,
                        den: leaf_state[0][1],
                    },
                ];
                if scale * end_pair[0].join(end_pair[1]).combine(eta) != claim {
                    return Err(invalid("fraction GKR terminal gate mismatch"));
                }
                (layer_rounds, end_pair, next_pt)
            }
        } else {
            let group_leaves = 1usize << (depth - d + 1);
            let live_half = if eff_live < len && eff_live % group_leaves == 0 {
                eff_live / group_leaves
            } else {
                1usize << (d - 1)
            };
            run_gkr_internal_layer_with_parent(
                tr,
                parent,
                &point_lsb,
                d,
                &levels[d],
                &levels[d + 1],
                live_half,
                pad_nodes[d],
                pad_nodes[d + 1],
                &mut eq_pool,
                &mut state_pool,
                &mut scratch_pool,
            )?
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

/// Verifies a binary fraction-tree GKR proof against `table_sum` and returns
/// `(leaf_point_lsb, leaf_pair)` for leaf MLE verification.
pub(super) fn verify_fraction_tree(
    tr: &mut Transcript512,
    label: &[u8],
    query_len: usize,
    table_sum: F,
    proof: &RangeLookupGkrProof,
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
            for (&target, &msg) in point_lsb.iter().zip(&layer.rounds) {
                if msg[0] + msg[1] != claim {
                    return Err(invalid("fraction GKR cubic round sum mismatch"));
                }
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

pub(super) fn eval_range16_leaf_mle(
    u_limbs: usize,
    num_carries: usize,
    r_col: &[F],
    col_evals: &[F],
    m_top_minus_one_at_lut16: F,
) -> F {
    let eq_col = build_eq_table_lsb(r_col);
    let q_lo = &col_evals[u_limbs + 2..u_limbs + 2 + num_carries];
    let d_top = col_evals[u_limbs];
    let g_top = m_top_minus_one_at_lut16 - d_top;

    let mut acc = F::ZERO;
    for (c, &q) in q_lo.iter().enumerate() {
        acc += eq_col[c] * q;
    }
    acc += eq_col[num_carries] * d_top;
    acc += eq_col[num_carries + 1] * g_top;
    acc
}

pub(super) fn eval_range14_leaf_mle(
    regime: CarryRegime,
    u_limbs: usize,
    num_carries: usize,
    r_col: &[F],
    col_evals: &[F],
) -> F {
    let eq_col = build_eq_table_lsb(r_col);
    let d_u = &col_evals[..u_limbs];
    let mut acc = F::ZERO;
    for (u, &d) in d_u.iter().enumerate() {
        acc += eq_col[u] * d;
    }
    if regime == CarryRegime::Wide23 {
        let q_hi = &col_evals[u_limbs + 2 + num_carries..u_limbs + 2 + 2 * num_carries];
        let c127 = F::from_i64(127);
        for (s, &qh) in q_hi.iter().enumerate() {
            acc += eq_col[u_limbs + s] * qh;
            acc += eq_col[u_limbs + num_carries + s] * (c127 - qh);
        }
    }
    acc
}

pub(super) struct UnifiedSumcheckResult {
    pub eq_r: Vec<F>,
    pub eq_tau_orig: Vec<F>,
    pub unified_rounds: Vec<[F; 4]>,
    pub s_star: Vec<F>,
    pub folded_oracle: CellMleEvals,
    pub terminal_claim: F,
}

#[inline]
fn fold_ext_lsb_in_place(table: &mut Vec<F>, r: F) {
    let half = table.len() / 2;
    F::fold_interleaved_pairs_in_place(table, r);
    table.truncate(half);
}

pub(super) fn expand_eq_lsb_from_hi(e_hi: &[F], r0: F) -> Vec<F> {
    let half = e_hi.len();
    let mut out = vec![F::ZERO; 2 * half];
    let one_m_r0 = F::ONE - r0;
    let expand_chunk = |src: &[F], dst: &mut [F]| {
        let mut lo = [F::ZERO; 64];
        let mut hi = [F::ZERO; 64];
        let mut off = 0usize;
        while off < src.len() {
            let m = 64.min(src.len() - off);
            F::scale_slice_pair_into(&src[off..off + m], one_m_r0, r0, &mut lo[..m], &mut hi[..m]);
            for i in 0..m {
                dst[2 * (off + i)] = lo[i];
                dst[2 * (off + i) + 1] = hi[i];
            }
            off += m;
        }
    };
    let workers = cc_workers(half, 4_096);
    if workers <= 1 {
        expand_chunk(e_hi, &mut out);
    } else {
        let chunk = half.div_ceil(workers);
        std::thread::scope(|scope| {
            for (src_c, dst_c) in e_hi.chunks(chunk).zip(out.chunks_mut(2 * chunk)) {
                scope.spawn(move || expand_chunk(src_c, dst_c));
            }
        });
    }
    out
}

pub(super) fn scale_pair_parallel(src: &[F], s0: F, s1: F) -> (Vec<F>, Vec<F>) {
    let len = src.len();
    let mut d0 = vec![F::ZERO; len];
    let mut d1 = vec![F::ZERO; len];
    let workers = cc_workers(len, 4_096);
    if workers <= 1 {
        F::scale_slice_pair_into(src, s0, s1, &mut d0, &mut d1);
    } else {
        let chunk = len.div_ceil(workers);
        std::thread::scope(|scope| {
            for ((sc, c0), c1) in src
                .chunks(chunk)
                .zip(d0.chunks_mut(chunk))
                .zip(d1.chunks_mut(chunk))
            {
                scope.spawn(move || F::scale_slice_pair_into(sc, s0, s1, c0, c1));
            }
        });
    }
    (d0, d1)
}

/// Shared parallel unified degree-3 rounding sumcheck for Stage A and Stage B.
///
/// Runs Round 0 directly from half-size `E_r1 = eq(r_idx[1..])` and `E_tau1 = eq(tau[1..])`
/// with ZERO full-size table materialization and ZERO `Ext16 * Ext16` multiplications inside
/// the Round-0 sweep, then builds half-size Round-1 tables directly in parallel sharing a single
/// `(v10, v01)` pair per axis across all indicator tables.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_unified_rounding_sumcheck(
    transcript: &mut Transcript512,
    witness: &CarryCollapseWitness,
    r_idx: &[F],
    z: F,
    v_w: F,
    tau: &[F],
    rho: F,
    keep_eq_tau: bool,
) -> Result<UnifiedSumcheckResult, IrError> {
    let padded = witness.padded_rows;
    let n = padded.ilog2() as usize;
    let num_carries = witness.num_carries();
    let u_limbs = witness.u_limbs;
    let live_rows = witness.live_rows;

    let z_pows = powers(z, witness.carry_depth);
    let z2_pows = powers(z * z, u_limbs + 1);
    let factor_128_z = F::from_i64(128) - z;
    let fz_pows: Vec<F> = z_pows[..num_carries]
        .iter()
        .map(|&zp| factor_128_z * zp)
        .collect();
    let fz_hi_pows: Vec<F> = if witness.regime == CarryRegime::Wide23 {
        fz_pows
            .iter()
            .map(|&fzp| fzp.scale_m31(M31::new(65_536)))
            .collect()
    } else {
        Vec::new()
    };
    let k_bias = carry_bias_constant(witness.regime, z, num_carries);

    if n == 0 {
        let cell = &witness.cells[0];
        let mut bucket_l = vec![F::ZERO; witness.carry_depth];
        let mut h_ge_u = vec![F::ZERO; u_limbs];
        let mut h_lt_u = vec![F::ZERO; u_limbs];
        for u in 0..u_limbs {
            if u >= cell.u_top {
                h_ge_u[u] = F::ONE;
            } else {
                h_lt_u[u] = F::ONE;
            }
        }
        let (eq_live, h_dtop, h_aux, h_co, h_cc, h_oo) = if live_rows > 0 {
            let hd = z2_pows[cell.u_top];
            for off in 0..3 {
                let digit = cell.l_digits[off];
                if digit != 0 {
                    bucket_l[cell.l_start + off] += F::from_i64(i64::from(digit));
                }
            }
            match cell.mode {
                CellBoundaryMode::ClosedClosed => (
                    F::ONE,
                    hd,
                    hd.scale_m31(M31::new(cell.m_top)),
                    F::ZERO,
                    F::ONE,
                    F::ZERO,
                ),
                CellBoundaryMode::OpenOpen => (F::ONE, hd, F::ZERO, F::ZERO, F::ZERO, F::ONE),
                CellBoundaryMode::ClosedOpen => (F::ONE, hd, F::ZERO, F::ONE, F::ZERO, F::ZERO),
            }
        } else {
            (F::ZERO, F::ZERO, F::ZERO, F::ONE, F::ZERO, F::ZERO)
        };
        let v_l = bucket_l
            .iter()
            .zip(&z_pows)
            .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);
        return Ok(UnifiedSumcheckResult {
            eq_r: vec![F::ONE],
            eq_tau_orig: if keep_eq_tau {
                vec![F::ONE]
            } else {
                Vec::new()
            },
            unified_rounds: Vec::new(),
            s_star: Vec::new(),
            folded_oracle: CellMleEvals {
                v_l,
                eq_live,
                h_dtop,
                h_aux,
                h_co,
                h_cc,
                h_oo,
                h_ge_u,
                h_lt_u,
                m_top_minus_one_at_lut16: F::ZERO,
            },
            terminal_claim: v_w - v_l,
        });
    }

    let half = padded / 2;
    let r0_c = F::ONE - r_idx[0];
    let r1_c = r_idx[0];
    let t0_c = F::ONE - tau[0];
    let t1_c = tau[0];

    let (e_r1, e_tau1) = if !cfg!(miri) && half >= 2_048 {
        std::thread::scope(|scope| {
            let h_r = scope.spawn(|| build_eq_table_lsb(&r_idx[1..]));
            let t = build_eq_table_lsb(&tau[1..]);
            (
                h_r.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                t,
            )
        })
    } else {
        (
            build_eq_table_lsb(&r_idx[1..]),
            build_eq_table_lsb(&tau[1..]),
        )
    };

    let rho2 = rho * rho;
    let rho3 = rho2 * rho;
    let rho4 = rho3 * rho;

    // Round 0 directly from half-size `e_r1`, `e_tau1`, and base-field `M31` witness columns
    // (zero full-size table allocs and zero `Ext16 * Ext16` muls inside the sweep!).
    let num_w_cols = u_limbs
        + if witness.regime == CarryRegime::Wide23 {
            2 * num_carries
        } else {
            num_carries
        };
    let live_pairs = live_rows / 2;

    struct R0Acc {
        bucket_l_ev: Vec<F>,
        bucket_l_od: Vec<F>,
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
        hoo_ev: F,
        hoo_od: F,
    }

    let eval_r0_chunk = |j_start: usize, j_end: usize| -> R0Acc {
        let mut a = R0Acc {
            bucket_l_ev: vec![F::ZERO; witness.carry_depth],
            bucket_l_od: vec![F::ZERO; witness.carry_depth],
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
            hoo_ev: F::ZERO,
            hoo_od: F::ZERO,
        };
        let mut du_buf = [[M31::ZERO; 3]; super::cell::MAX_CARRY_DEPTH / 2 + 1];

        for j in j_start..j_end {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let c0 = &witness.cells[i0];
            let c1 = &witness.cells[i1];
            let u0 = c0.u_top;
            let u1 = c1.u_top;
            let et = e_tau1[j];

            let dt = interp023_m31(witness.d_top[i0], witness.d_top[i1]);
            let ax = interp023_m31(witness.aux[i0], witness.aux[i1]);
            let mut any_du = false;
            for u in 0..u_limbs {
                let d0 = witness.d_limbs[u][i0];
                let d1 = witness.d_limbs[u][i1];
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
                        a.ge_ev[t] += et.scale_m31(s_ge0);
                    }
                    if t > 0 {
                        let mut s_ge1 = M31::ZERO;
                        for du_u in &du_buf[u1..u_limbs] {
                            s_ge1 += du_u[t];
                        }
                        if s_ge1 != M31::ZERO {
                            a.ge_od[t] += et.scale_m31(s_ge1);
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
            if live0 && c0.mode == CellBoundaryMode::OpenOpen {
                a.hoo_ev += et;
            }
            if live1 && c1.mode == CellBoundaryMode::OpenOpen {
                a.hoo_od += et;
            }

            if ax[0] != M31::ZERO || ax[1] != M31::ZERO || ax[2] != M31::ZERO {
                for t in 0..3 {
                    let axt = ax[t];
                    if axt == M31::ZERO {
                        continue;
                    }
                    if co0 {
                        a.co_ev[t] += et.scale_m31(axt);
                    }
                    if t > 0 && co1 {
                        a.co_od[t] += et.scale_m31(axt);
                    }
                    let ax_m1 = axt - M31::ONE;
                    if ax_m1 != M31::ZERO && (cc0 || (t > 0 && cc1)) {
                        let ax_sq = axt * ax_m1;
                        if cc0 {
                            a.cc_ev[t] += et.scale_m31(ax_sq);
                        }
                        if t > 0 && cc1 {
                            a.cc_od[t] += et.scale_m31(ax_sq);
                        }
                    }
                    let mut lt0 = dt[t];
                    if any_du {
                        for du_u in &du_buf[..u0.min(u_limbs)] {
                            lt0 += du_u[t];
                        }
                    }
                    if lt0 != M31::ZERO {
                        a.oo_ev[t] += et.scale_m31(axt * lt0);
                    }
                    if t > 0 {
                        let mut lt1 = dt[t];
                        if any_du {
                            for du_u in &du_buf[..u1.min(u_limbs)] {
                                lt1 += du_u[t];
                            }
                        }
                        if lt1 != M31::ZERO {
                            a.oo_od[t] += et.scale_m31(axt * lt1);
                        }
                    }
                }
            }

            if j < live_pairs {
                let er = e_r1[j];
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
                let mut col_i = 0usize;
                for col in witness.d_limbs.iter().take(u_limbs) {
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
                for col in witness.q_lo.iter().take(num_carries) {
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
                if witness.regime == CarryRegime::Wide23 {
                    for col in witness.q_hi.iter().take(num_carries) {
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
    let mut r0_acc = if r0_workers <= 1 {
        eval_r0_chunk(0, half)
    } else {
        let per = half.div_ceil(r0_workers);
        let parts: Vec<R0Acc> = std::thread::scope(|scope| {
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
            merged.hoo_ev += p.hoo_ev;
            merged.hoo_od += p.hoo_od;
        }
        merged
    };

    // Combine `V_L` and `acc_base` (handling the at-most-one straddling pair if `live_rows` is odd).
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
        if witness.regime == CarryRegime::Wide23 {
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

    if live_rows % 2 == 1 {
        let j = live_pairs;
        let i0 = 2 * j;
        let i1 = i0 + 1;
        let eqr0 = r0_c * e_r1[j];
        let c0 = &witness.cells[i0];
        for off in 0..3 {
            let d0 = c0.l_digits[off];
            if d0 != 0 {
                r0_acc.bucket_l_ev[c0.l_start + off] +=
                    e_r1[j].scale_m31(M31::from_i64(i64::from(d0)));
            }
        }
        let eval_wlin = |idx: usize| -> F {
            let mut lin = -k_bias;
            for u in 0..u_limbs {
                let v = witness.d_limbs[u][idx];
                if v != M31::ZERO {
                    lin += z2_pows[u].scale_m31(v);
                }
            }
            for s in 0..num_carries {
                let v = witness.q_lo[s][idx];
                if v != M31::ZERO {
                    lin += fz_pows[s].scale_m31(v);
                }
            }
            if witness.regime == CarryRegime::Wide23 {
                for s in 0..num_carries {
                    let v = witness.q_hi[s][idx];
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
        let dt = interp023_m31(witness.d_top[i0], witness.d_top[i1]);
        let ax = interp023_m31(witness.aux[i0], witness.aux[i1]);
        for t in 0..3 {
            acc_base[t] += eql[t] * wl[t];
            if dt[t] != M31::ZERO {
                acc_base[t] += hdt[t].scale_m31(dt[t]);
            }
            if ax[t] != M31::ZERO {
                acc_base[t] += hax[t].scale_m31(ax[t]);
            }
        }
    }

    let v_l = r0_acc
        .bucket_l_ev
        .iter()
        .zip(&r0_acc.bucket_l_od)
        .zip(&z_pows)
        .fold(F::ZERO, |acc, ((&ev, &od), &zp)| {
            acc + (r0_c * ev + r1_c * od) * zp
        });

    let two_t1 = t1_c + t1_c;
    let three_t1 = two_t1 + t1_c;
    let two_t0 = t0_c + t0_c;
    let combine_tau = |ev: [F; 3], od: [F; 3]| -> [F; 3] {
        [
            t0_c * ev[0],
            two_t1 * od[1] - t0_c * ev[1],
            three_t1 * od[2] - two_t0 * ev[2],
        ]
    };
    let acc_ge = combine_tau(r0_acc.ge_ev, r0_acc.ge_od);
    let acc_co = combine_tau(r0_acc.co_ev, r0_acc.co_od);
    let acc_cc = combine_tau(r0_acc.cc_ev, r0_acc.cc_od);
    let acc_oo = combine_tau(
        [
            r0_acc.oo_ev[0] - r0_acc.hoo_ev,
            r0_acc.oo_ev[1] - r0_acc.hoo_ev,
            r0_acc.oo_ev[2] - r0_acc.hoo_ev,
        ],
        [
            F::ZERO,
            r0_acc.oo_od[1] - r0_acc.hoo_od,
            r0_acc.oo_od[2] - r0_acc.hoo_od,
        ],
    );

    let mut claim = v_w - v_l;
    let mut unified_rounds = Vec::with_capacity(n);
    let mut s_star = Vec::with_capacity(n);

    let combine0 = |t: usize| {
        acc_base[t] + rho * acc_ge[t] + rho2 * acc_co[t] + rho3 * acc_cc[t] + rho4 * acc_oo[t]
    };
    let m0 = combine0(0);
    let msg0 = [m0, claim - m0, combine0(1), combine0(2)];
    transcript.absorb_bytes(b"rfc0015-unified-cubic", &scalars_bytes(msg0))?;
    let r0: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord")?;
    claim = eval_cubic(msg0, r0);
    unified_rounds.push(msg0);
    s_star.push(r0);

    // Build half-size Round-1 tables directly in parallel (zero full-size allocation or memcpy),
    // sharing `(vr10, vr01)` and `(vt10, vt01)` across all indicator tables.
    let one_m_r0 = F::ONE - r0;
    let (vr10, vr01) = scale_pair_parallel(&e_r1, r0_c * one_m_r0, r1_c * r0);
    let (vt10, vt01) = scale_pair_parallel(&e_tau1, t0_c * one_m_r0, t1_c * r0);
    let eq_r = expand_eq_lsb_from_hi(&e_r1, r1_c);
    let eq_tau_saved = if keep_eq_tau {
        expand_eq_lsb_from_hi(&e_tau1, t1_c)
    } else {
        Vec::new()
    };

    let r0_z2: Vec<F> = z2_pows[..u_limbs].iter().map(|&p| r0 * p).collect();
    let r0_fz: Vec<F> = fz_pows.iter().map(|&p| r0 * p).collect();
    let r0_fz_hi: Vec<F> = fz_hi_pows.iter().map(|&p| r0 * p).collect();

    let mut eq_live = vec![F::ZERO; half];
    let mut w_lin = vec![F::ZERO; half];
    let mut h_dtop = vec![F::ZERO; half];
    let mut h_aux = vec![F::ZERO; half];
    let mut h_co = vec![F::ZERO; half];
    let mut h_cc = vec![F::ZERO; half];
    let mut h_oo = vec![F::ZERO; half];
    let mut eq_tau = vec![F::ZERO; half];
    let mut h_ge_u = vec![vec![F::ZERO; half]; u_limbs];
    let mut h_lt_u = vec![vec![F::ZERO; half]; u_limbs];
    let mut d_top_tbl = vec![F::ZERO; half];
    let mut aux_tbl = vec![F::ZERO; half];
    let mut d_u_tbl = vec![vec![F::ZERO; half]; u_limbs];

    let fill_folded_chunk = |j_start: usize,
                             eq_live_c: &mut [F],
                             w_lin_c: &mut [F],
                             h_dtop_c: &mut [F],
                             h_aux_c: &mut [F],
                             h_co_c: &mut [F],
                             h_cc_c: &mut [F],
                             h_oo_c: &mut [F],
                             eq_tau_c: &mut [F],
                             d_top_c: &mut [F],
                             aux_c: &mut [F]| {
        for off in 0..eq_live_c.len() {
            let j = j_start + off;
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let c0 = &witness.cells[i0];
            let c1 = &witness.cells[i1];
            let live0 = i0 < live_rows;
            let live1 = i1 < live_rows;

            // Fold M31 d_top and aux
            d_top_c[off] = F::from_m31(witness.d_top[i0])
                + r0.scale_m31(witness.d_top[i1] - witness.d_top[i0]);
            aux_c[off] =
                F::from_m31(witness.aux[i0]) + r0.scale_m31(witness.aux[i1] - witness.aux[i0]);

            // Fold w_lin with zero Ext16*Ext16 muls
            let mut lin = -k_bias;
            for u in 0..u_limbs {
                let a = witness.d_limbs[u][i0];
                let d = witness.d_limbs[u][i1] - a;
                if a != M31::ZERO {
                    lin += z2_pows[u].scale_m31(a);
                }
                if d != M31::ZERO {
                    lin += r0_z2[u].scale_m31(d);
                }
            }
            for s in 0..num_carries {
                let a = witness.q_lo[s][i0];
                let d = witness.q_lo[s][i1] - a;
                if a != M31::ZERO {
                    lin += fz_pows[s].scale_m31(a);
                }
                if d != M31::ZERO {
                    lin += r0_fz[s].scale_m31(d);
                }
            }
            if witness.regime == CarryRegime::Wide23 {
                for s in 0..num_carries {
                    let a = witness.q_hi[s][i0];
                    let d = witness.q_hi[s][i1] - a;
                    if a != M31::ZERO {
                        lin += fz_hi_pows[s].scale_m31(a);
                    }
                    if d != M31::ZERO {
                        lin += r0_fz_hi[s].scale_m31(d);
                    }
                }
            }
            w_lin_c[off] = lin;

            // Fold eq_live, h_dtop, h_aux from (vr10[j], vr01[j])
            let a_r = vr10[j];
            let b_r = vr01[j];
            let mut eql = F::ZERO;
            if live0 {
                eql += a_r;
            }
            if live1 {
                eql += b_r;
            }
            eq_live_c[off] = eql;

            let cc0 = live0 && c0.mode == CellBoundaryMode::ClosedClosed;
            let cc1 = live1 && c1.mode == CellBoundaryMode::ClosedClosed;
            if live0 && live1 && c0.u_top == c1.u_top && (!cc0 && !cc1) {
                h_dtop_c[off] = if c0.u_top == 0 {
                    eql
                } else {
                    eql * z2_pows[c0.u_top]
                };
            } else {
                let hd0 = if live0 {
                    if c0.u_top == 0 {
                        a_r
                    } else {
                        a_r * z2_pows[c0.u_top]
                    }
                } else {
                    F::ZERO
                };
                let hd1 = if live1 {
                    if c1.u_top == 0 {
                        b_r
                    } else {
                        b_r * z2_pows[c1.u_top]
                    }
                } else {
                    F::ZERO
                };
                h_dtop_c[off] = hd0 + hd1;
                let mut ha = F::ZERO;
                if cc0 {
                    ha += hd0.scale_m31(M31::new(c0.m_top));
                }
                if cc1 {
                    ha += hd1.scale_m31(M31::new(c1.m_top));
                }
                h_aux_c[off] = ha;
            }

            // Fold eq_tau, h_co, h_cc, h_oo from (vt10[j], vt01[j]) with zero muls
            let a_t = vt10[j];
            let b_t = vt01[j];
            eq_tau_c[off] = a_t + b_t;
            if !live0 || c0.mode == CellBoundaryMode::ClosedOpen {
                h_co_c[off] += a_t;
            }
            if !live1 || c1.mode == CellBoundaryMode::ClosedOpen {
                h_co_c[off] += b_t;
            }
            if cc0 {
                h_cc_c[off] += a_t;
            }
            if cc1 {
                h_cc_c[off] += b_t;
            }
            if live0 && c0.mode == CellBoundaryMode::OpenOpen {
                h_oo_c[off] += a_t;
            }
            if live1 && c1.mode == CellBoundaryMode::OpenOpen {
                h_oo_c[off] += b_t;
            }
        }
    };

    let fill_workers = cc_workers(half, 1_024);
    if fill_workers <= 1 {
        fill_folded_chunk(
            0,
            &mut eq_live,
            &mut w_lin,
            &mut h_dtop,
            &mut h_aux,
            &mut h_co,
            &mut h_cc,
            &mut h_oo,
            &mut eq_tau,
            &mut d_top_tbl,
            &mut aux_tbl,
        );
        for u in 0..u_limbs {
            let src = &witness.d_limbs[u];
            for j in 0..half {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                d_u_tbl[u][j] = F::from_m31(src[i0]) + r0.scale_m31(src[i1] - src[i0]);
                if u >= witness.cells[i0].u_top {
                    h_ge_u[u][j] += vt10[j];
                } else {
                    h_lt_u[u][j] += vt10[j];
                }
                if u >= witness.cells[i1].u_top {
                    h_ge_u[u][j] += vt01[j];
                } else {
                    h_lt_u[u][j] += vt01[j];
                }
            }
        }
    } else {
        let per = half.div_ceil(fill_workers);
        let vt10_ref = &vt10;
        let vt01_ref = &vt01;
        std::thread::scope(|scope| {
            let mut j0 = 0usize;
            for (
                ((((((((c_eql, c_wl), c_hdt), c_hax), c_hco), c_hcc), c_hoo), c_eqt), c_dt),
                c_ax,
            ) in eq_live
                .chunks_mut(per)
                .zip(w_lin.chunks_mut(per))
                .zip(h_dtop.chunks_mut(per))
                .zip(h_aux.chunks_mut(per))
                .zip(h_co.chunks_mut(per))
                .zip(h_cc.chunks_mut(per))
                .zip(h_oo.chunks_mut(per))
                .zip(eq_tau.chunks_mut(per))
                .zip(d_top_tbl.chunks_mut(per))
                .zip(aux_tbl.chunks_mut(per))
            {
                let start = j0;
                j0 += c_eql.len();
                let f = &fill_folded_chunk;
                scope.spawn(move || {
                    f(
                        start, c_eql, c_wl, c_hdt, c_hax, c_hco, c_hcc, c_hoo, c_eqt, c_dt, c_ax,
                    )
                });
            }
            for (u, ((ge_u, lt_u), du_t)) in h_ge_u
                .iter_mut()
                .zip(h_lt_u.iter_mut())
                .zip(d_u_tbl.iter_mut())
                .enumerate()
            {
                let src = &witness.d_limbs[u];
                scope.spawn(move || {
                    for j in 0..half {
                        let i0 = 2 * j;
                        let i1 = i0 + 1;
                        du_t[j] = F::from_m31(src[i0]) + r0.scale_m31(src[i1] - src[i0]);
                        if u >= witness.cells[i0].u_top {
                            ge_u[j] += vt10_ref[j];
                        } else {
                            lt_u[j] += vt10_ref[j];
                        }
                        if u >= witness.cells[i1].u_top {
                            ge_u[j] += vt01_ref[j];
                        } else {
                            lt_u[j] += vt01_ref[j];
                        }
                    }
                });
            }
        });
    }

    for _round_idx in 1..n {
        let half = eq_live.len() / 2;
        let workers = cc_workers(half, 512);

        let eval_rn_range = |j_start: usize, j_end: usize| -> [[F; 3]; 5] {
            let range = 2 * j_start..2 * j_end;
            let mut acc_base = F::cubic_pair_dot3(&eq_live[range.clone()], &w_lin[range.clone()]);
            let b_dt = F::cubic_pair_dot3(&h_dtop[range.clone()], &d_top_tbl[range.clone()]);
            let b_ax = F::cubic_pair_dot3(&h_aux[range.clone()], &aux_tbl[range.clone()]);
            for t in 0..3 {
                acc_base[t] += b_dt[t] + b_ax[t];
            }
            let mut acc_ge = [F::ZERO; 3];
            for u in 0..u_limbs {
                let g = F::cubic_pair_dot3(&h_ge_u[u][range.clone()], &d_u_tbl[u][range.clone()]);
                for t in 0..3 {
                    acc_ge[t] += g[t];
                }
            }
            let acc_co = F::cubic_pair_dot3(&h_co[range.clone()], &aux_tbl[range.clone()]);
            let hlt_slices: Vec<&[F]> = h_lt_u.iter().map(|v| &v[range.clone()]).collect();
            let du_slices: Vec<&[F]> = d_u_tbl.iter().map(|v| &v[range.clone()]).collect();
            let (acc_cc, acc_oo) = F::unified_cubic_cc_oo_sum(
                &h_cc[range.clone()],
                &h_oo[range.clone()],
                &eq_tau[range.clone()],
                &d_top_tbl[range.clone()],
                &aux_tbl[range],
                &hlt_slices,
                &du_slices,
            );
            [acc_base, acc_ge, acc_co, acc_cc, acc_oo]
        };

        let [acc_base, acc_ge, acc_co, acc_cc, acc_oo] = if workers <= 1 {
            eval_rn_range(0, half)
        } else {
            let per = half.div_ceil(workers);
            let parts: Vec<[[F; 3]; 5]> = std::thread::scope(|scope| {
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
            let mut merged = [[F::ZERO; 3]; 5];
            for p in parts {
                for k in 0..5 {
                    for t in 0..3 {
                        merged[k][t] += p[k][t];
                    }
                }
            }
            merged
        };

        let combine = |t: usize| {
            acc_base[t] + rho * acc_ge[t] + rho2 * acc_co[t] + rho3 * acc_cc[t] + rho4 * acc_oo[t]
        };
        let m0 = combine(0);
        let msg = [m0, claim - m0, combine(1), combine(2)];
        transcript.absorb_bytes(b"rfc0015-unified-cubic", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord")?;
        claim = eval_cubic(msg, r);
        unified_rounds.push(msg);
        s_star.push(r);

        // Fold all tables in parallel across tables (zero heap churn, zero contention).
        if !cfg!(miri) && half >= 512 {
            std::thread::scope(|scope| {
                scope.spawn(|| fold_ext_lsb_in_place(&mut eq_live, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut w_lin, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_dtop, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_aux, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_co, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_cc, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut h_oo, r));
                scope.spawn(|| fold_ext_lsb_in_place(&mut eq_tau, r));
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
            fold_ext_lsb_in_place(&mut eq_live, r);
            fold_ext_lsb_in_place(&mut w_lin, r);
            fold_ext_lsb_in_place(&mut h_dtop, r);
            fold_ext_lsb_in_place(&mut h_aux, r);
            fold_ext_lsb_in_place(&mut h_co, r);
            fold_ext_lsb_in_place(&mut h_cc, r);
            fold_ext_lsb_in_place(&mut h_oo, r);
            fold_ext_lsb_in_place(&mut eq_tau, r);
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

    let folded_oracle = CellMleEvals {
        v_l,
        eq_live: eq_live[0],
        h_dtop: h_dtop[0],
        h_aux: h_aux[0],
        h_co: h_co[0],
        h_cc: h_cc[0],
        h_oo: h_oo[0],
        h_ge_u: h_ge_u.iter().map(|v| v[0]).collect(),
        h_lt_u: h_lt_u.iter().map(|v| v[0]).collect(),
        m_top_minus_one_at_lut16: F::ZERO,
    };

    Ok(UnifiedSumcheckResult {
        eq_r,
        eq_tau_orig: eq_tau_saved,
        unified_rounds,
        s_star,
        folded_oracle,
        terminal_claim: claim,
    })
}

/// Shared parallel multi-point evaluation folding sumcheck (`(s*, r_lut_16, [r_cell], [r_lut_14]) -> r_pcs`).
pub(super) fn run_multipoint_fold_sumcheck(
    transcript: &mut Transcript512,
    committed_cols: &[&[M31]],
    eta_col: F,
    points: &[FoldPoint<'_>],
    n: usize,
) -> Result<MultipointFoldOutcome, IrError> {
    let padded_rows = 1usize << n;
    let col_pows = powers(eta_col, committed_cols.len());
    let mut w_batched = vec![F::ZERO; padded_rows];
    let mut eq_comb = vec![F::ZERO; padded_rows];

    let workers = cc_workers(padded_rows, 2_048);
    if workers <= 1 {
        for (col, &cp) in committed_cols.iter().zip(&col_pows) {
            for (dst, &v) in w_batched.iter_mut().zip(col.iter()) {
                if v != M31::ZERO {
                    *dst += cp.scale_m31(v);
                }
            }
        }
        for fp in points {
            if fp.weight == F::ONE {
                for (dst, &e) in eq_comb.iter_mut().zip(fp.eq_table) {
                    *dst += e;
                }
            } else {
                F::add_scaled_slice(&mut eq_comb, fp.eq_table, fp.weight);
            }
        }
    } else {
        let chunk = padded_rows.div_ceil(workers);
        let col_pows_ref = &col_pows;
        std::thread::scope(|scope| {
            for (ci, (wb_c, eq_c)) in w_batched
                .chunks_mut(chunk)
                .zip(eq_comb.chunks_mut(chunk))
                .enumerate()
            {
                let start = ci * chunk;
                let end = start + wb_c.len();
                scope.spawn(move || {
                    for (col, &cp) in committed_cols.iter().zip(col_pows_ref) {
                        for (dst, &v) in wb_c.iter_mut().zip(&col[start..end]) {
                            if v != M31::ZERO {
                                *dst += cp.scale_m31(v);
                            }
                        }
                    }
                    for fp in points {
                        let slice = &fp.eq_table[start..end];
                        if fp.weight == F::ONE {
                            for (dst, &e) in eq_c.iter_mut().zip(slice) {
                                *dst += e;
                            }
                        } else {
                            F::add_scaled_slice(eq_c, slice, fp.weight);
                        }
                    }
                });
            }
        });
    }

    let mut fold_claim = F::ZERO;
    for fp in points {
        let v = F::dot(fp.col_evals, &col_pows);
        fold_claim += if fp.weight == F::ONE {
            v
        } else {
            fp.weight * v
        };
    }

    let mut fold_rounds = Vec::with_capacity(n);
    let mut r_pcs = Vec::with_capacity(n);
    for _ in 0..n {
        let half = w_batched.len() / 2;
        let round_workers = cc_workers(half, 1_024);
        let m02 = if round_workers <= 1 {
            F::quad_round_interleaved_sum(&eq_comb, &w_batched)
        } else {
            let per = half.div_ceil(round_workers);
            let parts: Vec<[F; 2]> = std::thread::scope(|scope| {
                let handles: Vec<_> = eq_comb
                    .chunks(2 * per)
                    .zip(w_batched.chunks(2 * per))
                    .map(|(ec, wc)| scope.spawn(move || F::quad_round_interleaved_sum(ec, wc)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect()
            });
            let mut acc = [F::ZERO; 2];
            for p in parts {
                acc[0] += p[0];
                acc[1] += p[1];
            }
            acc
        };
        let msg = [m02[0], fold_claim - m02[0], m02[1]];
        transcript.absorb_bytes(b"rfc0015-fold-quad", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-fold-coord")?;
        fold_claim = eval_quad(msg, r);
        fold_rounds.push(msg);
        r_pcs.push(r);
        fold_ext_lsb(&mut eq_comb, r);
        fold_ext_lsb(&mut w_batched, r);
    }

    let mut denom = F::ZERO;
    for fp in points {
        let e = eval_eq_point(fp.point, &r_pcs);
        denom += if fp.weight == F::ONE {
            e
        } else {
            fp.weight * e
        };
    }
    let inv_denom = denom
        .inv()
        .ok_or_else(|| invalid("multi-point folding denominator vanished"))?;
    let w_at_r_pcs = fold_claim * inv_denom;
    if w_at_r_pcs != w_batched[0] {
        return Err(invalid("multi-point folding terminal mismatch"));
    }
    Ok((fold_rounds, r_pcs, w_at_r_pcs))
}

/// Proves the complete RFC-0015 succinct rounding argument over a statement-bound linear
/// `Transcript512` (which MUST already have absorbed the wire header and any Phase-1 weight
/// roots, context digests, and served-output digests before calling this function).
///
/// The caller supplies `wit_root` (committed over `witness.committed_columns()`), and a
/// closure `compute_v_w(r_idx, z)` returning the weight-side claim `V_W = sum_{p,o} eq(r_idx) C(z)`
/// once `(r_idx, z)` are squeezed after all Phase-1 and Phase-2 root barriers.
///
/// Leaves `transcript` in `IopAndMasking`, ready for the witness Circle-Ligerito opening.
pub fn prove_succinct_bf16_rounding(
    transcript: &mut Transcript512,
    witness: &CarryCollapseWitness,
    oracle: &dyn RoundingOutputOracle,
    wit_root: [u8; 64],
    compute_v_w: impl FnOnce(&[F], F) -> Result<F, IrError>,
) -> Result<(F, SuccinctRoundingProof, SuccinctRoundingOpeningClaim), IrError> {
    transcript.require_field::<F>()?;
    witness.regime.check_span(witness.k_width)?;
    if oracle.padded_rows() != witness.padded_rows || oracle.u_limbs() != witness.u_limbs {
        return Err(invalid("witness and oracle geometry mismatch"));
    }
    let n = witness.padded_rows.ilog2() as usize;
    let num_carries = witness.num_carries();

    // 1. Absorb rounding geometry and witness commitment root (Phase-1 barrier).
    absorb_rounding_geometry(
        transcript,
        witness.live_rows,
        witness.k_width,
        witness.regime,
        witness.carry_depth,
        witness.u_limbs,
    )?;
    transcript.absorb_phase1_root(b"rounding-witness-root", &wit_root)?;

    // 2. Pre-commit multiplicity stack strictly before ANY lookup or algebraic challenge (Q49-1r).
    let mu_stack_root = hash_mu_stack(&witness.mu_16, &witness.mu_14);
    transcript.begin_lookup_phase(&mu_stack_root, 0)?;

    // 3. Squeeze lookup challenges (Zero-PoW C4, reject poles without resampling).
    let alpha_16: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-16")?;
    reject_table_pole(alpha_16, RANGE16_TABLE_LEN)?;
    let alpha_14: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-14")?;
    reject_table_pole(alpha_14, RANGE14_TABLE_LEN)?;

    // 4. Squeeze carry-collapse challenges (r_idx, z).
    let mut r_idx = Vec::with_capacity(n);
    for _ in 0..n {
        r_idx.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-row-coord")?);
    }
    let z: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-digit-point")?;

    // 5. Compute and absorb V_W strictly BEFORE squeezing (tau, rho) and running sumchecks.
    let v_w = compute_v_w(&r_idx, z)?;
    transcript.absorb_bytes(b"rfc0015-weight-claim-vw", &scalars_bytes([v_w]))?;

    let mut tau = Vec::with_capacity(n);
    for _ in 0..n {
        tau.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-tau-coord")?);
    }
    let rho: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")?;

    // 6. Unified degree-3 rounding sumcheck over n variables.
    let unified =
        run_unified_rounding_sumcheck(transcript, witness, &r_idx, z, v_w, &tau, rho, false)?;
    let unified_rounds = unified.unified_rounds;
    let s_star = unified.s_star;

    let committed_cols = witness.committed_columns();
    let eq_s = build_eq_table_lsb(&s_star);
    let col_evals_at_s = eval_committed_cols_with_eq(&committed_cols, &eq_s);

    // 7. Binary fraction-tree GKR proofs for range_16 and optional range_14.
    let q16 = witness.build_range16_queries()?;
    let live16 = witness.range16_column_count() * witness.padded_rows;
    let (range16_gkr, r_lut_16) =
        prove_fraction_tree_padded(transcript, b"rfc0015-range16-root", &q16, live16, alpha_16)?;
    let r_lut_16_row = &r_lut_16[..n];
    let eq_16 = build_eq_table_lsb(r_lut_16_row);
    let col_evals_at_lut16 = eval_committed_cols_with_eq(&committed_cols, &eq_16);

    // Terminal unified check using the already-folded prover tables (zero extra O(N) sweep!).
    let terminal_g = evaluate_unified_terminal(
        witness.regime,
        witness.u_limbs,
        num_carries,
        z,
        &tau,
        &s_star,
        rho,
        &col_evals_at_s,
        &unified.folded_oracle,
    )?;
    if terminal_g != unified.terminal_claim {
        return Err(invalid(
            "unified rounding sumcheck terminal evaluation mismatch",
        ));
    }

    let q14 = witness.build_range14_queries()?;
    let (range14_gkr, r_lut_14_row, eq_14, col_evals_at_lut14) = if q14.is_empty() {
        (None, None, None, Vec::new())
    } else {
        let live14 = witness.range14_column_count() * witness.padded_rows;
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

    // 8. Absorb ALL column evaluations in one typed claim batch before squeezing RLCs (R2/MF-3).
    let (eta_col, eta_16, eta_14) = absorb_claims_and_squeeze_fold_rlcs(
        transcript,
        &col_evals_at_s,
        &col_evals_at_lut16,
        &col_evals_at_lut14,
    )?;

    // 9. Multi-point evaluation folding sumcheck -> single point r_pcs.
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

    let proof = SuccinctRoundingProof {
        live_rows: witness.live_rows,
        k_width: witness.k_width,
        regime: witness.regime,
        carry_depth: witness.carry_depth,
        u_limbs: witness.u_limbs,
        wit_root,
        mu_stack_root,
        mu_16_sparse: encode_sparse_mu(&witness.mu_16),
        mu_14_sparse: encode_sparse_mu(&witness.mu_14),
        unified_rounds,
        col_evals_at_s,
        range16_gkr,
        col_evals_at_lut16,
        range14_gkr,
        col_evals_at_lut14,
        fold_rounds,
    };

    let opening_claim = SuccinctRoundingOpeningClaim {
        r_idx,
        z,
        r_pcs,
        eta_col,
        value: w_at_r_pcs,
    };

    Ok((v_w, proof, opening_claim))
}

/// Verifies the complete RFC-0015 succinct rounding proof over a statement-bound linear
/// `Transcript512`, returning the terminal witness opening claim for Circle-Ligerito.
pub fn verify_succinct_bf16_rounding(
    transcript: &mut Transcript512,
    proof: &SuccinctRoundingProof,
    oracle: &dyn RoundingOutputOracle,
    v_w: F,
) -> Result<SuccinctRoundingOpeningClaim, IrError> {
    transcript.require_field::<F>()?;
    proof.regime.check_span(proof.k_width)?;
    if proof.live_rows == 0
        || proof.carry_depth < 2
        || proof.carry_depth > super::cell::MAX_CARRY_DEPTH
    {
        return Err(invalid("invalid succinct rounding proof geometry"));
    }
    let padded_rows = proof.live_rows.next_power_of_two();
    if oracle.padded_rows() != padded_rows || oracle.u_limbs() != proof.u_limbs {
        return Err(invalid("proof and oracle geometry mismatch"));
    }
    let n = padded_rows.ilog2() as usize;
    let num_carries = proof.carry_depth - 1;
    let expected_cols = proof.u_limbs
        + 2
        + match proof.regime {
            CarryRegime::Narrow16 => num_carries,
            CarryRegime::Wide23 => 2 * num_carries,
        };
    if proof.unified_rounds.len() != n
        || proof.fold_rounds.len() != n
        || proof.col_evals_at_s.len() != expected_cols
        || proof.col_evals_at_lut16.len() != expected_cols
    {
        return Err(invalid("succinct rounding proof vector length mismatch"));
    }

    let r16_cols = num_carries + 2;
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

    if (q14_len == 0) != proof.range14_gkr.is_none() {
        return Err(invalid(
            "unexpected presence or absence of range_14 GKR proof",
        ));
    }
    if (q14_len == 0 && !proof.col_evals_at_lut14.is_empty())
        || (q14_len > 0 && proof.col_evals_at_lut14.len() != expected_cols)
    {
        return Err(invalid("range_14 column evaluation count mismatch"));
    }

    // Reconstruct and authenticate committed multiplicity histograms before lookup challenges.
    let mu_16 = decode_sparse_mu(&proof.mu_16_sparse, RANGE16_TABLE_LEN, q16_len)?;
    let mu_14 = decode_sparse_mu(&proof.mu_14_sparse, RANGE14_TABLE_LEN, q14_len)?;
    if hash_mu_stack(&mu_16, &mu_14) != proof.mu_stack_root {
        return Err(IrError::InvalidLookup {
            reason: "multiplicity histogram digest disagrees with mu_stack_root",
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

    // 3. Squeeze lookup challenges and check table sums (fail-closed on poles).
    let alpha_16: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-16")?;
    let table_sum_16 = eval_table_fraction_sum(alpha_16, &proof.mu_16_sparse, RANGE16_TABLE_LEN)?;
    let alpha_14: F = transcript.squeeze_lookup_challenge(b"rfc0015-alpha-14")?;
    let table_sum_14 = eval_table_fraction_sum(alpha_14, &proof.mu_14_sparse, RANGE14_TABLE_LEN)?;

    // 4. Squeeze (r_idx, z), absorb V_W, then squeeze (tau, rho).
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

    // 5. Replay unified degree-3 sumcheck rounds (checking g(0)+g(1) after oracle gives V_L).
    // Note: round 0's g(0)+g(1) == v_w - v_l is checked once oracle returns v_l below;
    // every subsequent round's continuity is checked inline, and all round messages are bound.
    let mut s_star = Vec::with_capacity(n);
    let mut running_claim = F::ZERO;
    let mut round0_sum = F::ZERO;
    for (round_idx, &msg) in proof.unified_rounds.iter().enumerate() {
        if round_idx == 0 {
            round0_sum = msg[0] + msg[1];
        } else if msg[0] + msg[1] != running_claim {
            return Err(invalid(
                "unified rounding sumcheck round consistency failed",
            ));
        }
        transcript.absorb_bytes(b"rfc0015-unified-cubic", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord")?;
        running_claim = eval_cubic(msg, r);
        s_star.push(r);
    }

    // 6. Verify range_16 GKR tree and obtain r_lut_16_row.
    let (r_lut_16, leaf16) = verify_fraction_tree(
        transcript,
        b"rfc0015-range16-root",
        q16_len,
        table_sum_16,
        &proof.range16_gkr,
    )?;
    let (r_lut_16_row, r_lut_16_col) = r_lut_16.split_at(n);

    // 7. Single-pass oracle evaluation for V_L, all H_*(s*), and (M_top - 1)(r_lut_16_row).
    let oracle_evals = oracle.evaluate_cell_mles(&r_idx, z, &tau, &s_star, r_lut_16_row)?;
    let expected_initial = v_w - oracle_evals.v_l;
    if n == 0 {
        running_claim = expected_initial;
    } else if round0_sum != expected_initial {
        return Err(invalid(
            "unified rounding sumcheck initial claim differs from V_W - V_L",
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
        &proof.col_evals_at_s,
        &oracle_evals,
    )?;
    if running_claim != expected_terminal {
        return Err(invalid(
            "unified rounding sumcheck terminal identity failed",
        ));
    }

    // Verify range_16 leaf MLE: N_leaf == 1 and D_leaf == alpha_16 - Q_16(r_lut_16).
    let q16_mle = eval_range16_leaf_mle(
        proof.u_limbs,
        num_carries,
        r_lut_16_col,
        &proof.col_evals_at_lut16,
        oracle_evals.m_top_minus_one_at_lut16,
    );
    if leaf16.num != F::ONE || leaf16.den != alpha_16 - q16_mle {
        return Err(IrError::InvalidLookup {
            reason: "range_16 GKR leaf MLE differs from witness column claims",
        });
    }

    // 8. Verify optional range_14 GKR tree and leaf MLE.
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
            &proof.col_evals_at_lut14,
        );
        if leaf14.num != F::ONE || leaf14.den != alpha_14 - q14_mle {
            return Err(IrError::InvalidLookup {
                reason: "range_14 GKR leaf MLE differs from witness column claims",
            });
        }
        Some(row_pt.to_vec())
    } else {
        None
    };

    // 9. Absorb ALL column evaluations before squeezing folding RLCs, then replay folding sumcheck.
    let (eta_col, eta_16, eta_14) = absorb_claims_and_squeeze_fold_rlcs(
        transcript,
        &proof.col_evals_at_s,
        &proof.col_evals_at_lut16,
        &proof.col_evals_at_lut14,
    )?;

    let col_pows = powers(eta_col, expected_cols);
    let v_s = F::dot(&proof.col_evals_at_s, &col_pows);
    let v_16 = F::dot(&proof.col_evals_at_lut16, &col_pows);
    let mut fold_claim = v_s + eta_16 * v_16;
    if let Some(e14) = eta_14 {
        fold_claim += e14 * F::dot(&proof.col_evals_at_lut14, &col_pows);
    }

    let mut r_pcs = Vec::with_capacity(n);
    for &msg in &proof.fold_rounds {
        if msg[0] + msg[1] != fold_claim {
            return Err(invalid(
                "multi-point fold sumcheck round consistency failed",
            ));
        }
        transcript.absorb_bytes(b"rfc0015-fold-quad", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-fold-coord")?;
        fold_claim = eval_quad(msg, r);
        r_pcs.push(r);
    }

    let mut denom = eval_eq_point(&s_star, &r_pcs) + eta_16 * eval_eq_point(r_lut_16_row, &r_pcs);
    if let (Some(e14), Some(p14)) = (eta_14, r_lut_14_row.as_deref()) {
        denom += e14 * eval_eq_point(p14, &r_pcs);
    }
    let inv_denom = denom
        .inv()
        .ok_or_else(|| invalid("multi-point folding denominator vanished"))?;
    let w_at_r_pcs = fold_claim * inv_denom;

    Ok(SuccinctRoundingOpeningClaim {
        r_idx,
        z,
        r_pcs,
        eta_col,
        value: w_at_r_pcs,
    })
}

pub(super) fn absorb_rounding_geometry(
    tr: &mut Transcript512,
    live_rows: usize,
    k_width: usize,
    regime: CarryRegime,
    carry_depth: usize,
    u_limbs: usize,
) -> Result<(), IrError> {
    tr.absorb_u64(b"rfc0015-live-rows", live_rows as u64)?;
    tr.absorb_u64(b"rfc0015-k-width", k_width as u64)?;
    tr.absorb_bytes(b"rfc0015-carry-regime", &[regime as u8])?;
    tr.absorb_u64(b"rfc0015-carry-depth", carry_depth as u64)?;
    tr.absorb_u64(b"rfc0015-u-limbs", u_limbs as u64)?;
    Ok(())
}

fn absorb_claims_and_squeeze_fold_rlcs(
    tr: &mut Transcript512,
    at_s: &[F],
    at_lut16: &[F],
    at_lut14: &[F],
) -> Result<(F, F, Option<F>), IrError> {
    let total = at_s.len() + at_lut16.len() + at_lut14.len();
    tr.begin_typed_claim_batch::<F>(total)?;
    for &v in at_s {
        tr.absorb_virtual_claim(b"rfc0015-col-at-s", v)?;
    }
    for &v in at_lut16 {
        tr.absorb_virtual_claim(b"rfc0015-col-at-lut16", v)?;
    }
    for &v in at_lut14 {
        tr.absorb_virtual_claim(b"rfc0015-col-at-lut14", v)?;
    }
    let eta_col: F = tr.squeeze_batch_rlc_challenge(b"rfc0015-col-rlc")?;
    let eta_16: F = tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0015-point-16-rlc")?;
    let eta_14 = if at_lut14.is_empty() {
        None
    } else {
        Some(tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0015-point-14-rlc")?)
    };
    Ok((eta_col, eta_16, eta_14))
}
