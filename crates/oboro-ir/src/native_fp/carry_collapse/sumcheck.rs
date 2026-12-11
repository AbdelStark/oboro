//! Unified degree-3 rounding sumcheck, `Q49-1r` binary fraction-tree GKR LogUp,
//! and multi-point evaluation folding over `Ext16M31` (RFC-0015 §3).

use crate::IrError;
use oboro_core::{
    ChallengePhase, Ext16M31 as F, ExtensionField, Sha512, Transcript512, INV3_M31, M31,
};

use super::cell::{
    invalid, Bf16RoundingCell, CarryCollapseWitness, CarryRegime, CellBoundaryMode,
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
        let mut cache: Vec<Option<(u16, i32, usize, Bf16RoundingCell)>> = vec![None; 1024];
        let mut cells = Vec::with_capacity(live_rows);
        for i in 0..live_rows {
            let word = served_words[i];
            let e0 = e0_per_row[i];
            let s_p = s_p_per_row[i];
            let slot = ((word as usize)
                ^ ((e0 as u32 as usize).wrapping_mul(31))
                ^ (s_p.wrapping_mul(131)))
                & 1023;
            if let Some((cw, ce0, csp, cell)) = cache[slot] {
                if cw == word && ce0 == e0 && csp == s_p {
                    cells.push(cell);
                    continue;
                }
            }
            let cell = super::cell::bf16_rounding_cell(word, e0, k_width, s_p)?;
            cache[slot] = Some((word, e0, s_p, cell));
            cells.push(cell);
        }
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
        let eq_r = build_eq_table_lsb(r_idx);
        let eq_tau = build_eq_table_lsb(tau);
        let eq_s = build_eq_table_lsb(s_star);
        let eq_lut = build_eq_table_lsb(r_lut_16_row);

        let mut bucket_l = vec![F::ZERO; self.carry_depth];
        let mut bucket_dtop = vec![F::ZERO; self.u_limbs + 1];
        let mut bucket_aux = vec![F::ZERO; self.u_limbs + 1];
        let mut bucket_utop = vec![F::ZERO; self.u_limbs + 1];
        let mut eq_live = F::ZERO;
        let mut h_co = F::ZERO;
        let mut h_cc = F::ZERO;
        let mut h_oo = F::ZERO;
        let mut m_top_minus_one_at_lut16 = F::ZERO;

        for idx in 0..self.padded_rows {
            let cell = &self.cells[idx];
            let wt = eq_tau[idx] * eq_s[idx];
            bucket_utop[cell.u_top] += wt;
            m_top_minus_one_at_lut16 += eq_lut[idx].scale_m31(M31::new(cell.m_top - 1));

            if idx < self.live_rows {
                let wr = eq_r[idx] * eq_s[idx];
                eq_live += wr;
                bucket_dtop[cell.u_top] += wr;
                for off in 0..3 {
                    let digit = cell.l_digits[off];
                    if digit != 0 {
                        bucket_l[cell.l_start + off] +=
                            eq_r[idx].scale_m31(M31::from_i64(i64::from(digit)));
                    }
                }
                match cell.mode {
                    CellBoundaryMode::ClosedClosed => {
                        h_cc += wt;
                        bucket_aux[cell.u_top] += wr.scale_m31(M31::new(cell.m_top));
                    }
                    CellBoundaryMode::OpenOpen => {
                        h_oo += wt;
                    }
                    CellBoundaryMode::ClosedOpen => {
                        h_co += wt;
                    }
                }
            } else {
                h_co += wt;
            }
        }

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
    h.update(&(mu_16.len() as u64).to_le_bytes());
    for &c in mu_16 {
        h.update(&c.value().to_le_bytes());
    }
    h.update(&(mu_14.len() as u64).to_le_bytes());
    for &c in mu_14 {
        h.update(&c.value().to_le_bytes());
    }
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
    let denoms: Vec<F> = sparse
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
    for ((&(_, count), &d), &pref) in sparse.iter().zip(&denoms).zip(&prefixes).rev() {
        let inv_d = inv_all * pref;
        inv_all *= d;
        total += inv_d.scale_m31(M31::new(count));
    }
    Ok(total)
}

/// Builds LSB-first multilinear equality table: `out[idx] = eq(point_lsb, idx)`.
pub fn build_eq_table_lsb(point_lsb: &[F]) -> Vec<F> {
    let mut table = vec![F::ONE];
    for &r in point_lsb {
        let len = table.len();
        table.resize(2 * len, F::ZERO);
        let (lo, hi) = table.split_at_mut(len);
        for (a, b) in lo.iter_mut().zip(hi) {
            *b = *a * r;
            *a -= *b;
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
    values
        .iter()
        .zip(&eq)
        .fold(F::ZERO, |acc, (&v, &w)| acc + w.scale_m31(v))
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
    for j in 0..half {
        let a = table[2 * j];
        let b = table[2 * j + 1];
        table[j] = a + (b - a) * r;
    }
    table.truncate(half);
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

#[inline]
pub(super) fn interp02(a: F, b: F) -> [F; 2] {
    [a, b + b - a]
}

/// Evaluates an `M31` vector against a precomputed `eq` table (`sum_i eq[i] * values[i]`).
pub(super) fn eval_mle_with_eq(values: &[M31], eq: &[F]) -> F {
    debug_assert_eq!(values.len(), eq.len());
    let mut acc = F::ZERO;
    for (&v, &w) in values.iter().zip(eq) {
        if v != M31::ZERO {
            acc += w.scale_m31(v);
        }
    }
    acc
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
    // a len-element Vec<FractionPair>:
    //   (1/(alpha-a)) + (1/(alpha-b)) = (2*alpha - (a+b)) / (alpha^2 - alpha*(a+b) + a*b).
    let mut levels: Vec<Vec<FractionPair>> = Vec::with_capacity(depth);
    let level_above_leaves: Vec<FractionPair> = queries
        .chunks_exact(2)
        .map(|p| {
            let s = p[0] + p[1];
            let prod = p[0] * p[1];
            FractionPair {
                num: two_alpha - F::from_m31(s),
                den: alpha_sq - alpha.scale_m31(s) + F::from_m31(prod),
            }
        })
        .collect();
    levels.push(level_above_leaves);
    while levels.last().expect("nonempty").len() > 1 {
        let prev = levels.last().expect("nonempty");
        let next: Vec<FractionPair> = prev
            .chunks_exact(2)
            .map(|pair| pair[0].join(pair[1]))
            .collect();
        levels.push(next);
    }
    // Reverse so levels[0] is root (len 1) and levels[depth - 1] is 1 level above leaves.
    levels.reverse();
    let root = levels[0][0];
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
                [levels[1][0], levels[1][1]]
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
            let mut acc0 = [F::ZERO; 3];
            let mut acc1 = [F::ZERO; 3];
            let mut acc2 = [F::ZERO; 3];
            for (eq_pair, q4) in eq_tbl.chunks_exact(2).zip(queries.chunks_exact(4)) {
                let eq_v = interp023(eq_pair[0], eq_pair[1]);
                let ql = interp023_m31(q4[0], q4[2]);
                let qr = interp023_m31(q4[1], q4[3]);
                for t in 0..3 {
                    let s = ql[t] + qr[t];
                    let p = ql[t] * qr[t];
                    acc0[t] += eq_v[t];
                    if s != M31::ZERO {
                        acc1[t] += eq_v[t].scale_m31(s);
                    }
                    if p != M31::ZERO {
                        acc2[t] += eq_v[t].scale_m31(p);
                    }
                }
            }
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
            let mut leaf_state: Vec<[F; 3]> = queries
                .chunks_exact(4)
                .map(|q4| {
                    let ld = (alpha - F::from_m31(q4[0])) - r0.scale_m31(q4[2] - q4[0]);
                    let rd = (alpha - F::from_m31(q4[1])) - r0.scale_m31(q4[3] - q4[1]);
                    let rc = F::ONE + eta * rd;
                    [ld, rd, rc]
                })
                .collect();

            // Remaining rounds 1..d: joined.combine(eta) = rd + ld * rc (only 2 Ext16 muls/point!).
            for _ in 1..d {
                let mut m023 = [F::ZERO; 3];
                for (eq_pair, cp) in eq_tbl.chunks_exact(2).zip(leaf_state.chunks_exact(2)) {
                    let eq_v = interp023(eq_pair[0], eq_pair[1]);
                    let ld = interp023(cp[0][0], cp[1][0]);
                    let rd = interp023(cp[0][1], cp[1][1]);
                    let rc = interp023(cp[0][2], cp[1][2]);
                    for t in 0..3 {
                        m023[t] += eq_v[t] * (rd[t] + ld[t] * rc[t]);
                    }
                }
                let msg = [m023[0], claim - m023[0], m023[1], m023[2]];
                tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                claim = eval_cubic(msg, r);
                layer_rounds.push(msg);
                next_pt.push(r);
                fold_ext_lsb(&mut eq_tbl, r);
                let half = leaf_state.len() / 2;
                for j in 0..half {
                    let a = leaf_state[2 * j];
                    let b = leaf_state[2 * j + 1];
                    leaf_state[j] = [
                        a[0] + (b[0] - a[0]) * r,
                        a[1] + (b[1] - a[1]) * r,
                        a[2] + (b[2] - a[2]) * r,
                    ];
                }
                leaf_state.truncate(half);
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
            // Internal layer: store [l.num, l.den, r.den, r_comb = r.num + eta * r.den]
            // so joined.combine(eta) = l.num * r.den + l.den * r_comb (3 muls/point across t=0,2,3).
            tr.absorb_bytes(
                b"rfc0015-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
            let mut eq_tbl = build_eq_table_lsb(&point_lsb);
            let mut claim = parent.combine(eta);
            let mut layer_rounds = Vec::with_capacity(d);
            let mut next_pt = Vec::with_capacity(d);

            let children_level = &levels[d + 1];
            let mut state: Vec<[F; 4]> = children_level
                .chunks_exact(2)
                .map(|c| [c[0].num, c[0].den, c[1].den, c[1].num + eta * c[1].den])
                .collect();

            for _ in 0..d {
                let mut m023 = [F::ZERO; 3];
                for (eq_pair, cp) in eq_tbl.chunks_exact(2).zip(state.chunks_exact(2)) {
                    let eq_v = interp023(eq_pair[0], eq_pair[1]);
                    let ln = interp023(cp[0][0], cp[1][0]);
                    let ld = interp023(cp[0][1], cp[1][1]);
                    let rd = interp023(cp[0][2], cp[1][2]);
                    let rc = interp023(cp[0][3], cp[1][3]);
                    for t in 0..3 {
                        m023[t] += eq_v[t] * (ln[t] * rd[t] + ld[t] * rc[t]);
                    }
                }
                let msg = [m023[0], claim - m023[0], m023[1], m023[2]];
                tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                claim = eval_cubic(msg, r);
                layer_rounds.push(msg);
                next_pt.push(r);
                fold_ext_lsb(&mut eq_tbl, r);
                let half = state.len() / 2;
                for j in 0..half {
                    let a = state[2 * j];
                    let b = state[2 * j + 1];
                    state[j] = [
                        a[0] + (b[0] - a[0]) * r,
                        a[1] + (b[1] - a[1]) * r,
                        a[2] + (b[2] - a[2]) * r,
                        a[3] + (b[3] - a[3]) * r,
                    ];
                }
                state.truncate(half);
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
            (layer_rounds, end_pair, next_pt)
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
    let eq_r = build_eq_table_lsb(&r_idx);
    let eq_tau_orig = build_eq_table_lsb(&tau);
    let z_pows = powers(z, witness.carry_depth);
    let z2_pows = powers(z * z, witness.u_limbs + 1);
    let factor_128_z = F::from_i64(128) - z;
    let k_bias = carry_bias_constant(witness.regime, z, num_carries);

    let mut v_l = F::ZERO;
    let mut eq_live = vec![F::ZERO; witness.padded_rows];
    let mut h_dtop = vec![F::ZERO; witness.padded_rows];
    let mut h_aux = vec![F::ZERO; witness.padded_rows];
    let mut h_co = vec![F::ZERO; witness.padded_rows];
    let mut h_cc = vec![F::ZERO; witness.padded_rows];
    let mut h_oo = vec![F::ZERO; witness.padded_rows];
    let mut h_ge_u = vec![vec![F::ZERO; witness.padded_rows]; witness.u_limbs];
    let mut h_lt_u = vec![vec![F::ZERO; witness.padded_rows]; witness.u_limbs];
    let mut w_lin = vec![F::ZERO; witness.padded_rows];

    for idx in 0..witness.padded_rows {
        let cell = &witness.cells[idx];
        for u in 0..witness.u_limbs {
            if u >= cell.u_top {
                h_ge_u[u][idx] = eq_tau_orig[idx];
            } else {
                h_lt_u[u][idx] = eq_tau_orig[idx];
            }
        }
        let mut d_sum = F::ZERO;
        for u in 0..witness.u_limbs {
            d_sum += z2_pows[u].scale_m31(witness.d_limbs[u][idx]);
        }
        let mut q_sum = F::ZERO;
        for s in 0..num_carries {
            q_sum += z_pows[s].scale_m31(witness.q_lo[s][idx]);
        }
        if witness.regime == CarryRegime::Wide23 {
            let mut hi_sum = F::ZERO;
            for s in 0..num_carries {
                hi_sum += z_pows[s].scale_m31(witness.q_hi[s][idx]);
            }
            q_sum += hi_sum.scale_m31(M31::new(65_536));
        }
        w_lin[idx] = d_sum + factor_128_z * q_sum - k_bias;

        if idx < witness.live_rows {
            eq_live[idx] = eq_r[idx];
            h_dtop[idx] = eq_r[idx] * z2_pows[cell.u_top];
            for off in 0..3 {
                let digit = cell.l_digits[off];
                if digit != 0 {
                    v_l += eq_r[idx]
                        * z_pows[cell.l_start + off].scale_m31(M31::from_i64(i64::from(digit)));
                }
            }
            match cell.mode {
                CellBoundaryMode::ClosedClosed => {
                    h_cc[idx] = eq_tau_orig[idx];
                    h_aux[idx] = h_dtop[idx].scale_m31(M31::new(cell.m_top));
                }
                CellBoundaryMode::OpenOpen => {
                    h_oo[idx] = eq_tau_orig[idx];
                }
                CellBoundaryMode::ClosedOpen => {
                    h_co[idx] = eq_tau_orig[idx];
                }
            }
        } else {
            h_co[idx] = eq_tau_orig[idx];
        }
    }

    let mut eq_tau = eq_tau_orig;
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
        let mut acc_base = [F::ZERO; 3];
        let mut acc_ge = [F::ZERO; 3];
        let mut acc_co = [F::ZERO; 3];
        let mut acc_cc = [F::ZERO; 3];
        let mut acc_oo = [F::ZERO; 3];

        if round_idx == 0 {
            // Round 0: d_u, d_top, aux are pure base-field M31s -> use scale_m31 (16x cheaper!).
            for j in 0..half {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let eql = interp023(eq_live[i0], eq_live[i1]);
                let wl = interp023(w_lin[i0], w_lin[i1]);
                let hdt = interp023(h_dtop[i0], h_dtop[i1]);
                let dt = interp023_m31(witness.d_top[i0], witness.d_top[i1]);
                let hax = interp023(h_aux[i0], h_aux[i1]);
                let ax = interp023_m31(witness.aux[i0], witness.aux[i1]);
                let hco = interp023(h_co[i0], h_co[i1]);
                let hcc = interp023(h_cc[i0], h_cc[i1]);
                let hoo = interp023(h_oo[i0], h_oo[i1]);
                let eqt = interp023(eq_tau[i0], eq_tau[i1]);

                let mut sum_lt = [F::ZERO; 3];
                for u in 0..witness.u_limbs {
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
                    let mut b = eql[t] * wl[t];
                    if dt[t] != M31::ZERO {
                        b += hdt[t].scale_m31(dt[t]);
                    }
                    if ax[t] != M31::ZERO {
                        b += hax[t].scale_m31(ax[t]);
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
                    acc_base[t] += b;
                    acc_oo[t] -= hoo[t];
                }
            }
        } else {
            for j in 0..half {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let eql = interp023(eq_live[i0], eq_live[i1]);
                let wl = interp023(w_lin[i0], w_lin[i1]);
                let hdt = interp023(h_dtop[i0], h_dtop[i1]);
                let dt = interp023(d_top_tbl[i0], d_top_tbl[i1]);
                let hax = interp023(h_aux[i0], h_aux[i1]);
                let ax = interp023(aux_tbl[i0], aux_tbl[i1]);
                let hco = interp023(h_co[i0], h_co[i1]);
                let hcc = interp023(h_cc[i0], h_cc[i1]);
                let hoo = interp023(h_oo[i0], h_oo[i1]);
                let eqt = interp023(eq_tau[i0], eq_tau[i1]);

                let mut sum_lt = [F::ZERO; 3];
                for u in 0..witness.u_limbs {
                    let du = interp023(d_u_tbl[u][i0], d_u_tbl[u][i1]);
                    let hge = interp023(h_ge_u[u][i0], h_ge_u[u][i1]);
                    let hlt = interp023(h_lt_u[u][i0], h_lt_u[u][i1]);
                    for t in 0..3 {
                        acc_ge[t] += hge[t] * du[t];
                        sum_lt[t] += hlt[t] * du[t];
                    }
                }
                for t in 0..3 {
                    acc_base[t] += eql[t] * wl[t] + hdt[t] * dt[t] + hax[t] * ax[t];
                    acc_co[t] += hco[t] * ax[t];
                    acc_cc[t] += hcc[t] * (ax[t] * (ax[t] - F::ONE));
                    acc_oo[t] += ax[t] * (eqt[t] * dt[t] + sum_lt[t]) - hoo[t];
                }
            }
        }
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

        fold_ext_lsb(&mut eq_live, r);
        fold_ext_lsb(&mut w_lin, r);
        fold_ext_lsb(&mut h_dtop, r);
        fold_ext_lsb(&mut h_aux, r);
        fold_ext_lsb(&mut h_co, r);
        fold_ext_lsb(&mut h_cc, r);
        fold_ext_lsb(&mut h_oo, r);
        fold_ext_lsb(&mut eq_tau, r);
        for u in 0..witness.u_limbs {
            fold_ext_lsb(&mut h_ge_u[u], r);
            fold_ext_lsb(&mut h_lt_u[u], r);
        }
        if round_idx == 0 {
            let fold_m31 = |src: &[M31]| -> Vec<F> {
                src.chunks_exact(2)
                    .map(|p| F::from_m31(p[0]) + r.scale_m31(p[1] - p[0]))
                    .collect()
            };
            d_top_tbl = fold_m31(&witness.d_top);
            aux_tbl = fold_m31(&witness.aux);
            d_u_tbl = witness.d_limbs.iter().map(|c| fold_m31(c)).collect();
        } else {
            fold_ext_lsb(&mut d_top_tbl, r);
            fold_ext_lsb(&mut aux_tbl, r);
            for col in &mut d_u_tbl {
                fold_ext_lsb(col, r);
            }
        }
    }

    let committed_cols = witness.committed_columns();
    let eq_s = build_eq_table_lsb(&s_star);
    let col_evals_at_s: Vec<F> = committed_cols
        .iter()
        .map(|col| eval_mle_with_eq(col, &eq_s))
        .collect();

    // 7. Binary fraction-tree GKR proofs for range_16 and optional range_14.
    let q16 = witness.build_range16_queries()?;
    let (range16_gkr, r_lut_16) =
        prove_fraction_tree(transcript, b"rfc0015-range16-root", &q16, alpha_16)?;
    let r_lut_16_row = &r_lut_16[..n];
    let eq_16 = build_eq_table_lsb(r_lut_16_row);
    let col_evals_at_lut16: Vec<F> = committed_cols
        .iter()
        .map(|col| eval_mle_with_eq(col, &eq_16))
        .collect();

    // Terminal unified check using the already-folded prover tables (zero extra O(N) sweep!).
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
    let terminal_g = evaluate_unified_terminal(
        witness.regime,
        witness.u_limbs,
        num_carries,
        z,
        &tau,
        &s_star,
        rho,
        &col_evals_at_s,
        &folded_oracle,
    )?;
    if terminal_g != claim {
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
        let evals14: Vec<F> = committed_cols
            .iter()
            .map(|col| eval_mle_with_eq(col, &eq14))
            .collect();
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
    let col_pows = powers(eta_col, committed_cols.len());
    let mut w_batched = vec![F::ZERO; witness.padded_rows];
    for (col, &cp) in committed_cols.iter().zip(&col_pows) {
        for (dst, &v) in w_batched.iter_mut().zip(col.iter()) {
            if v != M31::ZERO {
                *dst += cp.scale_m31(v);
            }
        }
    }
    let mut eq_comb: Vec<F> = (0..witness.padded_rows)
        .map(|i| {
            let mut v = eq_s[i] + eta_16 * eq_16[i];
            if let (Some(e14), Some(t14)) = (eta_14, eq_14.as_ref()) {
                v += e14 * t14[i];
            }
            v
        })
        .collect();

    let v_s = F::dot(&col_evals_at_s, &col_pows);
    let v_16 = F::dot(&col_evals_at_lut16, &col_pows);
    let mut fold_claim = v_s + eta_16 * v_16;
    if let Some(e14) = eta_14 {
        fold_claim += e14 * F::dot(&col_evals_at_lut14, &col_pows);
    }

    let mut fold_rounds = Vec::with_capacity(n);
    let mut r_pcs = Vec::with_capacity(n);
    for _ in 0..n {
        let half = w_batched.len() / 2;
        let mut m02 = [F::ZERO; 2];
        for j in 0..half {
            let a = interp02(eq_comb[2 * j], eq_comb[2 * j + 1]);
            let b = interp02(w_batched[2 * j], w_batched[2 * j + 1]);
            m02[0] += a[0] * b[0];
            m02[1] += a[1] * b[1];
        }
        let msg = [m02[0], fold_claim - m02[0], m02[1]];
        transcript.absorb_bytes(b"rfc0015-fold-quad", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-fold-coord")?;
        fold_claim = eval_quad(msg, r);
        fold_rounds.push(msg);
        r_pcs.push(r);
        fold_ext_lsb(&mut eq_comb, r);
        fold_ext_lsb(&mut w_batched, r);
    }

    let mut denom = eval_eq_point(&s_star, &r_pcs) + eta_16 * eval_eq_point(r_lut_16_row, &r_pcs);
    if let (Some(e14), Some(p14)) = (eta_14, r_lut_14_row.as_deref()) {
        denom += e14 * eval_eq_point(p14, &r_pcs);
    }
    let inv_denom = denom
        .inv()
        .ok_or_else(|| invalid("multi-point folding denominator vanished"))?;
    let w_at_r_pcs = fold_claim * inv_denom;
    if w_at_r_pcs != w_batched[0] {
        return Err(invalid("multi-point folding terminal mismatch"));
    }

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
