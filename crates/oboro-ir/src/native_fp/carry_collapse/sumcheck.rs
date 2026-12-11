//! Unified degree-3 rounding sumcheck, `Q49-1r` binary fraction-tree GKR LogUp,
//! and multi-point evaluation folding over `Ext16M31` (RFC-0015 §3).

use crate::IrError;
use oboro_core::{
    ChallengePhase, Ext16M31 as F, ExtensionField, Sha512, Transcript512, INV3_M31, M31,
};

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
        let workers = cc_workers(len, 4_096);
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

pub(super) fn run_gkr_state_rounds(
    tr: &mut Transcript512,
    parent: FractionPair,
    eta: F,
    point_lsb: &[F],
    d: usize,
    mut state: Vec<[F; 4]>,
) -> Result<GkrLayerOutcome, IrError> {
    let mut eq_tbl = build_eq_table_lsb(point_lsb);
    let mut claim = parent.combine(eta);
    let mut layer_rounds = Vec::with_capacity(d);
    let mut next_pt = Vec::with_capacity(d);
    let mut scratch: Vec<[F; 4]> = Vec::with_capacity(state.len() / 2);

    for _ in 0..d {
        let half = state.len() / 2;
        let workers = cc_workers(half, 512);
        let m023 = if workers <= 1 {
            F::gkr_cubic_internal_sum(&eq_tbl, &state)
        } else {
            let pairs_per = half.div_ceil(workers);
            let partials: Vec<[F; 3]> = std::thread::scope(|scope| {
                let handles: Vec<_> = eq_tbl
                    .chunks(2 * pairs_per)
                    .zip(state.chunks(2 * pairs_per))
                    .map(|(ec, sc)| scope.spawn(move || F::gkr_cubic_internal_sum(ec, sc)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect()
            });
            let mut acc = [F::ZERO; 3];
            for p in partials {
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
            }
            acc
        };
        let msg = [m023[0], claim - m023[0], m023[1], m023[2]];
        tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))?;
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
        claim = eval_cubic(msg, r);
        layer_rounds.push(msg);
        next_pt.push(r);
        fold_ext_lsb(&mut eq_tbl, r);
        scratch.resize(half, [F::ZERO; 4]);
        let fold_workers = cc_workers(half, 1_024);
        if fold_workers <= 1 {
            F::fold_interleaved_array_into(&state, &mut scratch, r);
        } else {
            let per = half.div_ceil(fold_workers);
            let src_ref = state.as_slice();
            std::thread::scope(|scope| {
                for (dst_c, src_c) in scratch.chunks_mut(per).zip(src_ref.chunks(2 * per)) {
                    scope.spawn(move || F::fold_interleaved_array_into(src_c, dst_c, r));
                }
            });
        }
        core::mem::swap(&mut state, &mut scratch);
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
    if eq_tbl[0] * end_pair[0].join(end_pair[1]).combine(eta) != claim {
        return Err(invalid("fraction GKR terminal gate mismatch"));
    }
    Ok((layer_rounds, end_pair, next_pt))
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

    let fill_state_chunk = |dst_c: &mut [[F; 4]], src_c: &[(F, F)]| {
        let mut r_nums = [F::ZERO; 64];
        let mut r_dens = [F::ZERO; 64];
        let mut off = 0usize;
        while off < dst_c.len() {
            let m = 64.min(dst_c.len() - off);
            for i in 0..m {
                let c1 = src_c[2 * (off + i) + 1];
                r_nums[i] = c1.0;
                r_dens[i] = c1.1;
            }
            F::add_scaled_slice(&mut r_nums[..m], &r_dens[..m], eta);
            for i in 0..m {
                let c0 = src_c[2 * (off + i)];
                dst_c[off + i] = [c0.0, c0.1, r_dens[i], r_nums[i]];
            }
            off += m;
        }
    };

    let pairs = children_level.len() / 2;
    let mut state = vec![[F::ZERO; 4]; pairs];
    let init_workers = cc_workers(pairs, 2_048);
    if init_workers <= 1 {
        fill_state_chunk(&mut state, children_level);
    } else {
        let pairs_per = pairs.div_ceil(init_workers);
        std::thread::scope(|scope| {
            for (dst_c, src_c) in state
                .chunks_mut(pairs_per)
                .zip(children_level.chunks(2 * pairs_per))
            {
                scope.spawn(move || fill_state_chunk(dst_c, src_c));
            }
        });
    }
    run_gkr_state_rounds(tr, parent, eta, point_lsb, d, state)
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
    let len = queries.len();
    if len == 0 || !len.is_power_of_two() {
        return Err(invalid("fraction tree query length must be a power of two"));
    }
    let depth = len.ilog2() as usize;
    let two_alpha = alpha + alpha;
    let alpha_sq = alpha * alpha;

    // Build internal levels bottom-up directly from M31 leaves without materializing
    // a len-element Vec<(F, F)>:
    //   (1/(alpha-a)) + (1/(alpha-b)) = (2*alpha - (a+b)) / (alpha^2 - alpha*(a+b) + a*b).
    let leaf_pairs = len / 2;
    let leaf_workers = cc_workers(leaf_pairs, 4_096);
    let level_above_leaves: Vec<(F, F)> = if leaf_workers <= 1 {
        queries
            .chunks_exact(2)
            .map(|p| {
                let s = p[0] + p[1];
                let prod = p[0] * p[1];
                (
                    two_alpha - F::from_m31(s),
                    alpha_sq - alpha.scale_m31(s) + F::from_m31(prod),
                )
            })
            .collect()
    } else {
        let per = leaf_pairs.div_ceil(leaf_workers);
        let mut out = vec![(F::ZERO, F::ZERO); leaf_pairs];
        std::thread::scope(|scope| {
            for (dst_c, q_c) in out.chunks_mut(per).zip(queries.chunks(2 * per)) {
                scope.spawn(move || {
                    for (dst, p) in dst_c.iter_mut().zip(q_c.chunks_exact(2)) {
                        let s = p[0] + p[1];
                        let prod = p[0] * p[1];
                        *dst = (
                            two_alpha - F::from_m31(s),
                            alpha_sq - alpha.scale_m31(s) + F::from_m31(prod),
                        );
                    }
                });
            }
        });
        out
    };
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
                        num: F::ONE,
                        den: alpha - F::from_m31(queries[0]),
                    },
                    FractionPair {
                        num: F::ONE,
                        den: alpha - F::from_m31(queries[1]),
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
        } else if d + 1 == depth {
            // Bottom (leaf) layer: every leaf has num == 1, den = alpha - q.
            tr.absorb_bytes(
                b"rfc0015-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
            let mut eq_tbl = build_eq_table_lsb(&point_lsb);
            let mut claim = parent.combine(eta);
            let mut layer_rounds = Vec::with_capacity(d);
            let mut next_pt = Vec::with_capacity(d);

            // Round 0 directly over base-field M31 queries (zero Ext16*Ext16 muls inside loop!):
            //   joined.combine(eta) = c0 - c1*(ql + qr) + c2*(ql * qr)
            let c0 = two_alpha + eta * alpha_sq;
            let c1 = F::ONE + eta * alpha;
            let c2 = eta;
            let quads = len / 4;
            let r0_workers = cc_workers(quads, 2_048);
            let (acc0, acc1, acc2) = if r0_workers <= 1 {
                let mut a0 = [F::ZERO; 3];
                let mut a1 = [F::ZERO; 3];
                let mut a2 = [F::ZERO; 3];
                for (eq_pair, q4) in eq_tbl.chunks_exact(2).zip(queries.chunks_exact(4)) {
                    let eq_v = interp023(eq_pair[0], eq_pair[1]);
                    let ql = interp023_m31(q4[0], q4[2]);
                    let qr = interp023_m31(q4[1], q4[3]);
                    for t in 0..3 {
                        let s = ql[t] + qr[t];
                        let p = ql[t] * qr[t];
                        a0[t] += eq_v[t];
                        if s != M31::ZERO {
                            a1[t] += eq_v[t].scale_m31(s);
                        }
                        if p != M31::ZERO {
                            a2[t] += eq_v[t].scale_m31(p);
                        }
                    }
                }
                (a0, a1, a2)
            } else {
                let per = quads.div_ceil(r0_workers);
                let parts: Vec<([F; 3], [F; 3], [F; 3])> = std::thread::scope(|scope| {
                    let handles: Vec<_> = eq_tbl
                        .chunks(2 * per)
                        .zip(queries.chunks(4 * per))
                        .map(|(ec, qc)| {
                            scope.spawn(move || {
                                let mut a0 = [F::ZERO; 3];
                                let mut a1 = [F::ZERO; 3];
                                let mut a2 = [F::ZERO; 3];
                                for (eq_pair, q4) in ec.chunks_exact(2).zip(qc.chunks_exact(4)) {
                                    let eq_v = interp023(eq_pair[0], eq_pair[1]);
                                    let ql = interp023_m31(q4[0], q4[2]);
                                    let qr = interp023_m31(q4[1], q4[3]);
                                    for t in 0..3 {
                                        let s = ql[t] + qr[t];
                                        let p = ql[t] * qr[t];
                                        a0[t] += eq_v[t];
                                        if s != M31::ZERO {
                                            a1[t] += eq_v[t].scale_m31(s);
                                        }
                                        if p != M31::ZERO {
                                            a2[t] += eq_v[t].scale_m31(p);
                                        }
                                    }
                                }
                                (a0, a1, a2)
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                        .collect()
                });
                let mut a0 = [F::ZERO; 3];
                let mut a1 = [F::ZERO; 3];
                let mut a2 = [F::ZERO; 3];
                for (p0, p1, p2) in parts {
                    for t in 0..3 {
                        a0[t] += p0[t];
                        a1[t] += p1[t];
                        a2[t] += p2[t];
                    }
                }
                (a0, a1, a2)
            };
            let eval_at = |idx: usize| c0 * acc0[idx] - c1 * acc1[idx] + c2 * acc2[idx];
            let m0 = eval_at(0);
            let msg0 = [m0, claim - m0, eval_at(1), eval_at(2)];
            tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg0))?;
            let r0: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
            claim = eval_cubic(msg0, r0);
            layer_rounds.push(msg0);
            next_pt.push(r0);
            fold_ext_lsb(&mut eq_tbl, r0);

            // Fold M31 leaves once into [ld, rd, rc = 1 + eta * rd] (len = 2^{d-1}).
            // Precompute `one_plus_eta_alpha` and `eta * r0` so ZERO Ext16*Ext16 muls run per leaf!
            let one_plus_eta_alpha = F::ONE + eta * alpha;
            let eta_r0 = eta * r0;
            let mut leaf_state: Vec<[F; 3]> = if r0_workers <= 1 {
                queries
                    .chunks_exact(4)
                    .map(|q4| {
                        let ld = (alpha - F::from_m31(q4[0])) - r0.scale_m31(q4[2] - q4[0]);
                        let rd = (alpha - F::from_m31(q4[1])) - r0.scale_m31(q4[3] - q4[1]);
                        let rc = one_plus_eta_alpha
                            - eta.scale_m31(q4[1])
                            - eta_r0.scale_m31(q4[3] - q4[1]);
                        [ld, rd, rc]
                    })
                    .collect()
            } else {
                let per = quads.div_ceil(r0_workers);
                let mut buf = vec![[F::ZERO; 3]; quads];
                std::thread::scope(|scope| {
                    for (dst_c, q_c) in buf.chunks_mut(per).zip(queries.chunks(4 * per)) {
                        scope.spawn(move || {
                            for (dst, q4) in dst_c.iter_mut().zip(q_c.chunks_exact(4)) {
                                let ld = (alpha - F::from_m31(q4[0])) - r0.scale_m31(q4[2] - q4[0]);
                                let rd = (alpha - F::from_m31(q4[1])) - r0.scale_m31(q4[3] - q4[1]);
                                let rc = one_plus_eta_alpha
                                    - eta.scale_m31(q4[1])
                                    - eta_r0.scale_m31(q4[3] - q4[1]);
                                *dst = [ld, rd, rc];
                            }
                        });
                    }
                });
                buf
            };

            // Remaining rounds 1..d: joined.combine(eta) = rd + ld * rc via 8-wide SoA.
            let mut leaf_scratch: Vec<[F; 3]> = Vec::with_capacity(leaf_state.len() / 2);
            for _ in 1..d {
                let half = leaf_state.len() / 2;
                let workers = cc_workers(half, 512);
                let m023 = if workers <= 1 {
                    F::gkr_cubic_leaf_sum(&eq_tbl, &leaf_state)
                } else {
                    let per = half.div_ceil(workers);
                    let parts: Vec<[F; 3]> = std::thread::scope(|scope| {
                        let handles: Vec<_> = eq_tbl
                            .chunks(2 * per)
                            .zip(leaf_state.chunks(2 * per))
                            .map(|(ec, sc)| scope.spawn(move || F::gkr_cubic_leaf_sum(ec, sc)))
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                            .collect()
                    });
                    let mut acc = [F::ZERO; 3];
                    for p in parts {
                        acc[0] += p[0];
                        acc[1] += p[1];
                        acc[2] += p[2];
                    }
                    acc
                };
                let msg = [m023[0], claim - m023[0], m023[1], m023[2]];
                tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                claim = eval_cubic(msg, r);
                layer_rounds.push(msg);
                next_pt.push(r);
                fold_ext_lsb(&mut eq_tbl, r);
                leaf_scratch.resize(half, [F::ZERO; 3]);
                let fold_workers = cc_workers(half, 1_024);
                if fold_workers <= 1 {
                    F::fold_interleaved_array_into(&leaf_state, &mut leaf_scratch, r);
                } else {
                    let per = half.div_ceil(fold_workers);
                    let src_ref = leaf_state.as_slice();
                    std::thread::scope(|scope| {
                        for (dst_c, src_c) in
                            leaf_scratch.chunks_mut(per).zip(src_ref.chunks(2 * per))
                        {
                            scope.spawn(move || F::fold_interleaved_array_into(src_c, dst_c, r));
                        }
                    });
                }
                core::mem::swap(&mut leaf_state, &mut leaf_scratch);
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
            if eq_tbl[0] * end_pair[0].join(end_pair[1]).combine(eta) != claim {
                return Err(invalid("fraction GKR terminal gate mismatch"));
            }
            (layer_rounds, end_pair, next_pt)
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

#[inline]
fn fold_m31_lsb_slice(src: &[M31], r: F) -> Vec<F> {
    let half = src.len() / 2;
    let mut out = Vec::with_capacity(half);
    for p in src.chunks_exact(2) {
        out.push(F::from_m31(p[0]) + r.scale_m31(p[1] - p[0]));
    }
    out
}

/// Shared parallel unified degree-3 rounding sumcheck for Stage A and Stage B.
/// Pre-multiplies `(128 - z) * z^s` and bucket-accumulates `V_L` to eliminate all
/// per-row `Ext16 * Ext16` multiplications in `w_lin` and `V_L` setup.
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

    let (eq_r, eq_tau_orig) = if !cfg!(miri) && padded >= 2_048 {
        std::thread::scope(|scope| {
            let h_r = scope.spawn(|| build_eq_table_lsb(r_idx));
            let t = build_eq_table_lsb(tau);
            (
                h_r.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                t,
            )
        })
    } else {
        (build_eq_table_lsb(r_idx), build_eq_table_lsb(tau))
    };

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

    struct SetupChunk {
        eq_live: Vec<F>,
        h_dtop: Vec<F>,
        h_aux: Vec<F>,
        h_co: Vec<F>,
        h_cc: Vec<F>,
        h_oo: Vec<F>,
        h_ge_u: Vec<Vec<F>>,
        h_lt_u: Vec<Vec<F>>,
        w_lin: Vec<F>,
        bucket_l: Vec<F>,
    }

    let build_setup_chunk = |start: usize, len: usize| -> SetupChunk {
        let mut eq_live = vec![F::ZERO; len];
        let mut h_dtop = vec![F::ZERO; len];
        let mut h_aux = vec![F::ZERO; len];
        let mut h_co = vec![F::ZERO; len];
        let mut h_cc = vec![F::ZERO; len];
        let mut h_oo = vec![F::ZERO; len];
        let mut h_ge_u = vec![vec![F::ZERO; len]; u_limbs];
        let mut h_lt_u = vec![vec![F::ZERO; len]; u_limbs];
        let mut w_lin = vec![F::ZERO; len];
        let mut bucket_l = vec![F::ZERO; witness.carry_depth];

        for local in 0..len {
            let idx = start + local;
            let cell = &witness.cells[idx];
            let eqt = eq_tau_orig[idx];
            for u in 0..u_limbs {
                if u >= cell.u_top {
                    h_ge_u[u][local] = eqt;
                } else {
                    h_lt_u[u][local] = eqt;
                }
            }
            let mut lin = -k_bias;
            for u in 0..u_limbs {
                let d_val = witness.d_limbs[u][idx];
                if d_val != M31::ZERO {
                    lin += z2_pows[u].scale_m31(d_val);
                }
            }
            for s in 0..num_carries {
                let q_val = witness.q_lo[s][idx];
                if q_val != M31::ZERO {
                    lin += fz_pows[s].scale_m31(q_val);
                }
            }
            if witness.regime == CarryRegime::Wide23 {
                for s in 0..num_carries {
                    let qh = witness.q_hi[s][idx];
                    if qh != M31::ZERO {
                        lin += fz_hi_pows[s].scale_m31(qh);
                    }
                }
            }
            w_lin[local] = lin;

            if idx < witness.live_rows {
                let eqr = eq_r[idx];
                eq_live[local] = eqr;
                let hd = if cell.u_top == 0 {
                    eqr
                } else {
                    eqr * z2_pows[cell.u_top]
                };
                h_dtop[local] = hd;
                for off in 0..3 {
                    let digit = cell.l_digits[off];
                    if digit != 0 {
                        bucket_l[cell.l_start + off] +=
                            eqr.scale_m31(M31::from_i64(i64::from(digit)));
                    }
                }
                match cell.mode {
                    CellBoundaryMode::ClosedClosed => {
                        h_cc[local] = eqt;
                        h_aux[local] = hd.scale_m31(M31::new(cell.m_top));
                    }
                    CellBoundaryMode::OpenOpen => {
                        h_oo[local] = eqt;
                    }
                    CellBoundaryMode::ClosedOpen => {
                        h_co[local] = eqt;
                    }
                }
            } else {
                h_co[local] = eqt;
            }
        }
        SetupChunk {
            eq_live,
            h_dtop,
            h_aux,
            h_co,
            h_cc,
            h_oo,
            h_ge_u,
            h_lt_u,
            w_lin,
            bucket_l,
        }
    };

    let setup_workers = cc_workers(padded, 1_024);
    let (
        mut eq_live,
        mut h_dtop,
        mut h_aux,
        mut h_co,
        mut h_cc,
        mut h_oo,
        mut h_ge_u,
        mut h_lt_u,
        mut w_lin,
        bucket_l,
    ) = if setup_workers <= 1 {
        let c = build_setup_chunk(0, padded);
        (
            c.eq_live, c.h_dtop, c.h_aux, c.h_co, c.h_cc, c.h_oo, c.h_ge_u, c.h_lt_u, c.w_lin,
            c.bucket_l,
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
        let mut h_oo = Vec::with_capacity(padded);
        let mut h_ge_u = vec![Vec::with_capacity(padded); u_limbs];
        let mut h_lt_u = vec![Vec::with_capacity(padded); u_limbs];
        let mut w_lin = Vec::with_capacity(padded);
        let mut bucket_l = vec![F::ZERO; witness.carry_depth];
        for p in parts {
            eq_live.extend(p.eq_live);
            h_dtop.extend(p.h_dtop);
            h_aux.extend(p.h_aux);
            h_co.extend(p.h_co);
            h_cc.extend(p.h_cc);
            h_oo.extend(p.h_oo);
            for (dst, src) in h_ge_u.iter_mut().zip(p.h_ge_u) {
                dst.extend(src);
            }
            for (dst, src) in h_lt_u.iter_mut().zip(p.h_lt_u) {
                dst.extend(src);
            }
            w_lin.extend(p.w_lin);
            for (dst, src) in bucket_l.iter_mut().zip(p.bucket_l) {
                *dst += src;
            }
        }
        (
            eq_live, h_dtop, h_aux, h_co, h_cc, h_oo, h_ge_u, h_lt_u, w_lin, bucket_l,
        )
    };

    let v_l = bucket_l
        .iter()
        .zip(&z_pows)
        .fold(F::ZERO, |acc, (&b, &zp)| acc + b * zp);

    let (mut eq_tau, eq_tau_saved) = if keep_eq_tau {
        (eq_tau_orig.clone(), eq_tau_orig)
    } else {
        (eq_tau_orig, Vec::new())
    };
    let mut d_u_tbl: Vec<Vec<F>> = Vec::new();
    let mut d_top_tbl: Vec<F> = Vec::new();
    let mut aux_tbl: Vec<F> = Vec::new();

    let rho2 = rho * rho;
    let rho3 = rho2 * rho;
    let rho4 = rho3 * rho;

    let mut claim = v_w - v_l;
    let mut unified_rounds = Vec::with_capacity(n);
    let mut s_star = Vec::with_capacity(n);

    for round_idx in 0..n {
        let half = eq_live.len() / 2;
        let workers = cc_workers(half, 512);

        let eval_r0_range = |j_start: usize, j_end: usize| -> [[F; 3]; 5] {
            let range = 2 * j_start..2 * j_end;
            let mut acc_base = F::cubic_pair_dot3(&eq_live[range.clone()], &w_lin[range]);
            let mut acc_ge = [F::ZERO; 3];
            let mut acc_co = [F::ZERO; 3];
            let mut acc_cc = [F::ZERO; 3];
            let mut acc_oo = [F::ZERO; 3];
            for j in j_start..j_end {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let hdt = interp023(h_dtop[i0], h_dtop[i1]);
                let dt = interp023_m31(witness.d_top[i0], witness.d_top[i1]);
                let hax = interp023(h_aux[i0], h_aux[i1]);
                let ax = interp023_m31(witness.aux[i0], witness.aux[i1]);
                let hco = interp023(h_co[i0], h_co[i1]);
                let hcc = interp023(h_cc[i0], h_cc[i1]);
                let hoo = interp023(h_oo[i0], h_oo[i1]);
                let eqt = interp023(eq_tau[i0], eq_tau[i1]);

                let mut sum_lt = [F::ZERO; 3];
                for u in 0..u_limbs {
                    let du0 = witness.d_limbs[u][i0];
                    let du1 = witness.d_limbs[u][i1];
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
                        let mut inner = sum_lt[t];
                        if dt[t] != M31::ZERO {
                            inner += eqt[t].scale_m31(dt[t]);
                        }
                        acc_oo[t] += inner.scale_m31(ax[t]);
                    }
                    acc_oo[t] -= hoo[t];
                }
            }
            [acc_base, acc_ge, acc_co, acc_cc, acc_oo]
        };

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
            if round_idx == 0 {
                eval_r0_range(0, half)
            } else {
                eval_rn_range(0, half)
            }
        } else {
            let per = half.div_ceil(workers);
            let parts: Vec<[[F; 3]; 5]> = std::thread::scope(|scope| {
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
                for tbl in &mut h_ge_u {
                    scope.spawn(move || fold_ext_lsb_in_place(tbl, r));
                }
                for tbl in &mut h_lt_u {
                    scope.spawn(move || fold_ext_lsb_in_place(tbl, r));
                }
                if round_idx == 0 {
                    let h_dt = scope.spawn(|| fold_m31_lsb_slice(&witness.d_top, r));
                    let h_ax = scope.spawn(|| fold_m31_lsb_slice(&witness.aux, r));
                    let h_du: Vec<_> = witness
                        .d_limbs
                        .iter()
                        .map(|c| scope.spawn(move || fold_m31_lsb_slice(c, r)))
                        .collect();
                    d_top_tbl = h_dt.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                    aux_tbl = h_ax.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                    d_u_tbl = h_du
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                        .collect();
                } else {
                    scope.spawn(|| fold_ext_lsb_in_place(&mut d_top_tbl, r));
                    scope.spawn(|| fold_ext_lsb_in_place(&mut aux_tbl, r));
                    for tbl in &mut d_u_tbl {
                        scope.spawn(move || fold_ext_lsb_in_place(tbl, r));
                    }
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
            for tbl in &mut h_ge_u {
                fold_ext_lsb_in_place(tbl, r);
            }
            for tbl in &mut h_lt_u {
                fold_ext_lsb_in_place(tbl, r);
            }
            if round_idx == 0 {
                d_top_tbl = fold_m31_lsb_slice(&witness.d_top, r);
                aux_tbl = fold_m31_lsb_slice(&witness.aux, r);
                d_u_tbl = witness
                    .d_limbs
                    .iter()
                    .map(|c| fold_m31_lsb_slice(c, r))
                    .collect();
            } else {
                fold_ext_lsb_in_place(&mut d_top_tbl, r);
                fold_ext_lsb_in_place(&mut aux_tbl, r);
                for tbl in &mut d_u_tbl {
                    fold_ext_lsb_in_place(tbl, r);
                }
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
    let (range16_gkr, r_lut_16) =
        prove_fraction_tree(transcript, b"rfc0015-range16-root", &q16, alpha_16)?;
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
        let (proof14, r_lut_14) =
            prove_fraction_tree(transcript, b"rfc0015-range14-root", &q14, alpha_14)?;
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
