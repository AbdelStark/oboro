//! Deterministic CPU reference implementations and analytical HBM/PCIe roofline
//! for the in-HBM RFC-0015 Carry-Collapse unified sumcheck, binary fraction-tree
//! `LogUp` GKR, and multi-point MLE evaluation kernels (`carry_collapse_sumcheck.cuh`).

use crate::gemv_tc::{reserved_vec, CudaError};
use crate::roofline::EvidenceClass;
use oboro_core::{Ext16M31 as F, M31};

#[inline]
fn interp023(a: F, b: F) -> [F; 3] {
    let d = b - a;
    let t2 = b + d;
    [a, t2, t2 + d]
}

#[inline]
fn interp023_m31(a: M31, b: M31) -> [M31; 3] {
    let d = b - a;
    let t2 = b + d;
    [a, t2, t2 + d]
}

/// LSB-first multilinear equality table expansion `eq(point_lsb, .)` of length `2^n`.
pub fn cpu_cc_expand_eq(point_lsb: &[F]) -> Result<Vec<F>, CudaError> {
    if point_lsb.len() > 24 {
        return Err(CudaError::InvalidKernelShape {
            reason: "eq expansion dimension exceeds 24",
        });
    }
    expand_eq_bounded(point_lsb)
}

/// Caller has bounded the dimension for its own kernel.
pub(crate) fn expand_eq_bounded(point_lsb: &[F]) -> Result<Vec<F>, CudaError> {
    let len = 1usize << point_lsb.len();
    let mut table = reserved_vec(len)?;
    table.push(F::ONE);
    for &r in point_lsb {
        let cur = table.len();
        table.resize(2 * cur, F::ZERO);
        let (lo, hi) = table.split_at_mut(cur);
        for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
            let v = *l;
            let prod = v * r;
            *l = v - prod;
            *h = prod;
        }
    }
    Ok(table)
}

/// Batched canonical `M31` witness column MLE evaluation:
/// `out[c] = sum_{i < padded_rows} eq[i] * w_cols[c * padded_rows + i]`.
pub fn cpu_cc_eval_m31_cols(
    w_cols: &[M31],
    eq: &[F],
    num_cols: usize,
    padded_rows: usize,
) -> Result<Vec<F>, CudaError> {
    if num_cols == 0
        || padded_rows == 0
        || w_cols.len()
            != num_cols
                .checked_mul(padded_rows)
                .ok_or(CudaError::InvalidKernelShape {
                    reason: "witness matrix size overflow",
                })?
        || eq.len() != padded_rows
    {
        return Err(CudaError::InvalidKernelShape {
            reason: "invalid witness column MLE shape",
        });
    }
    let mut out = reserved_vec(num_cols)?;
    for col in w_cols.chunks_exact(padded_rows) {
        out.push(F::scale_dot_m31(eq, col));
    }
    Ok(out)
}

/// Multi-table / multi-lane `Ext16M31` LSB pair fold matching `oboro_cc_fold_ext16_sm90`.
pub fn cpu_cc_fold_ext16(
    src: &[F],
    r: F,
    num_tables: usize,
    half: usize,
    lanes: usize,
) -> Result<Vec<F>, CudaError> {
    let dst_len = num_tables
        .checked_mul(half)
        .and_then(|v| v.checked_mul(lanes))
        .ok_or(CudaError::InvalidKernelShape {
            reason: "fold_ext16 size overflow",
        })?;
    let src_len = dst_len
        .checked_mul(2)
        .ok_or(CudaError::InvalidKernelShape {
            reason: "fold_ext16 src overflow",
        })?;
    if num_tables == 0 || half == 0 || !(1..=8).contains(&lanes) || src.len() != src_len {
        return Err(CudaError::InvalidKernelShape {
            reason: "invalid fold_ext16 geometry",
        });
    }
    let table_dst = half * lanes;
    let table_src = 2 * table_dst;
    let mut dst = reserved_vec(dst_len)?;
    for t in 0..num_tables {
        let s = &src[t * table_src..(t + 1) * table_src];
        for i in 0..half {
            for l in 0..lanes {
                let a = s[(2 * i) * lanes + l];
                let b = s[(2 * i + 1) * lanes + l];
                dst.push(a + (b - a) * r);
            }
        }
    }
    Ok(dst)
}

/// Round-0 `M31` witness -> `Ext16M31` LSB pair fold matching `oboro_cc_fold_m31_to_ext16_sm90`.
pub fn cpu_cc_fold_m31_to_ext16(
    src_m31: &[M31],
    r: F,
    num_tables: usize,
    half: usize,
) -> Result<Vec<F>, CudaError> {
    let dst_len = num_tables
        .checked_mul(half)
        .ok_or(CudaError::InvalidKernelShape {
            reason: "fold_m31 size overflow",
        })?;
    let src_len = dst_len
        .checked_mul(2)
        .ok_or(CudaError::InvalidKernelShape {
            reason: "fold_m31 src overflow",
        })?;
    if num_tables == 0 || half == 0 || src_m31.len() != src_len {
        return Err(CudaError::InvalidKernelShape {
            reason: "invalid fold_m31 geometry",
        });
    }
    let mut dst = reserved_vec(dst_len)?;
    for p in src_m31.chunks_exact(2) {
        dst.push(F::from_m31(p[0]) + r.scale_m31(p[1] - p[0]));
    }
    Ok(dst)
}

/// Unified degree-3 Carry-Collapse rounding sumcheck round 0 (base-field `M31` witness)
/// matching `oboro_cc_unified_cubic_sm90(..., is_round0 = 1)` and `oboro-ir` bit-for-bit.
pub fn cpu_cc_unified_cubic_round0(
    ext_tables: &[F],
    wit_m31: &[M31],
    half: usize,
    u_limbs: usize,
) -> Result<[[F; 3]; 5], CudaError> {
    if half == 0 || u_limbs > 40 {
        return Err(CudaError::InvalidKernelShape {
            reason: "invalid unified cubic round0 geometry",
        });
    }
    let rows = half.checked_mul(2).ok_or(CudaError::InvalidKernelShape {
        reason: "unified cubic rows overflow",
    })?;
    if ext_tables.len() != (8 + 2 * u_limbs) * rows || wit_m31.len() != (2 + u_limbs) * rows {
        return Err(CudaError::InvalidKernelShape {
            reason: "unified cubic round0 table length mismatch",
        });
    }
    let ext = |idx: usize| &ext_tables[idx * rows..(idx + 1) * rows];
    let wit = |idx: usize| &wit_m31[idx * rows..(idx + 1) * rows];
    let (eq_live, w_lin, h_dtop, h_aux, h_co, h_cc, h_oo, eq_tau) = (
        ext(0),
        ext(1),
        ext(2),
        ext(3),
        ext(4),
        ext(5),
        ext(6),
        ext(7),
    );
    let (d_top, aux) = (wit(0), wit(1));

    let mut acc_base = [F::ZERO; 3];
    let mut acc_ge = [F::ZERO; 3];
    let mut acc_co = [F::ZERO; 3];
    let mut acc_cc = [F::ZERO; 3];
    let mut acc_oo = [F::ZERO; 3];

    for j in 0..half {
        let i0 = 2 * j;
        let i1 = i0 + 1;
        let eql = interp023(eq_live[i0], eq_live[i1]);
        let wl = interp023(w_lin[i0], w_lin[i1]);
        let hdt = interp023(h_dtop[i0], h_dtop[i1]);
        let hax = interp023(h_aux[i0], h_aux[i1]);
        let hco = interp023(h_co[i0], h_co[i1]);
        let hcc = interp023(h_cc[i0], h_cc[i1]);
        let hoo = interp023(h_oo[i0], h_oo[i1]);
        let eqt = interp023(eq_tau[i0], eq_tau[i1]);
        let dt = interp023_m31(d_top[i0], d_top[i1]);
        let ax = interp023_m31(aux[i0], aux[i1]);

        let mut sum_lt = [F::ZERO; 3];
        for u in 0..u_limbs {
            let du_col = wit(2 + u);
            let du = interp023_m31(du_col[i0], du_col[i1]);
            let hge = interp023(ext(8 + u)[i0], ext(8 + u)[i1]);
            let hlt = interp023(ext(8 + u_limbs + u)[i0], ext(8 + u_limbs + u)[i1]);
            for t in 0..3 {
                acc_ge[t] += hge[t].scale_m31(du[t]);
                sum_lt[t] += hlt[t].scale_m31(du[t]);
            }
        }
        for t in 0..3 {
            acc_base[t] += eql[t] * wl[t] + hdt[t].scale_m31(dt[t]) + hax[t].scale_m31(ax[t]);
            acc_co[t] += hco[t].scale_m31(ax[t]);
            acc_cc[t] += hcc[t].scale_m31(ax[t] * (ax[t] - M31::ONE));
            let inner = sum_lt[t] + eqt[t].scale_m31(dt[t]);
            acc_oo[t] += inner.scale_m31(ax[t]) - hoo[t];
        }
    }
    Ok([acc_base, acc_ge, acc_co, acc_cc, acc_oo])
}

/// Unified degree-3 Carry-Collapse rounding sumcheck round `>= 1` (`Ext16M31` witness)
/// matching `oboro_cc_unified_cubic_sm90(..., is_round0 = 0)` and `oboro-ir` bit-for-bit.
pub fn cpu_cc_unified_cubic_round_n(
    ext_tables: &[F],
    wit_ext: &[F],
    half: usize,
    u_limbs: usize,
) -> Result<[[F; 3]; 5], CudaError> {
    if half == 0 || u_limbs > 40 {
        return Err(CudaError::InvalidKernelShape {
            reason: "invalid unified cubic round_n geometry",
        });
    }
    let rows = half.checked_mul(2).ok_or(CudaError::InvalidKernelShape {
        reason: "unified cubic rows overflow",
    })?;
    if ext_tables.len() != (8 + 2 * u_limbs) * rows || wit_ext.len() != (2 + u_limbs) * rows {
        return Err(CudaError::InvalidKernelShape {
            reason: "unified cubic round_n table length mismatch",
        });
    }
    let ext = |idx: usize| &ext_tables[idx * rows..(idx + 1) * rows];
    let wit = |idx: usize| &wit_ext[idx * rows..(idx + 1) * rows];
    let (eq_live, w_lin, h_dtop, h_aux, h_co, h_cc, h_oo, eq_tau) = (
        ext(0),
        ext(1),
        ext(2),
        ext(3),
        ext(4),
        ext(5),
        ext(6),
        ext(7),
    );
    let (d_top, aux) = (wit(0), wit(1));

    let mut acc_base = [F::ZERO; 3];
    let mut acc_ge = [F::ZERO; 3];
    let mut acc_co = [F::ZERO; 3];
    let mut acc_cc = [F::ZERO; 3];
    let mut acc_oo = [F::ZERO; 3];

    for j in 0..half {
        let i0 = 2 * j;
        let i1 = i0 + 1;
        let eql = interp023(eq_live[i0], eq_live[i1]);
        let wl = interp023(w_lin[i0], w_lin[i1]);
        let hdt = interp023(h_dtop[i0], h_dtop[i1]);
        let hax = interp023(h_aux[i0], h_aux[i1]);
        let hco = interp023(h_co[i0], h_co[i1]);
        let hcc = interp023(h_cc[i0], h_cc[i1]);
        let hoo = interp023(h_oo[i0], h_oo[i1]);
        let eqt = interp023(eq_tau[i0], eq_tau[i1]);
        let dt = interp023(d_top[i0], d_top[i1]);
        let ax = interp023(aux[i0], aux[i1]);

        let mut sum_lt = [F::ZERO; 3];
        for u in 0..u_limbs {
            let du_col = wit(2 + u);
            let du = interp023(du_col[i0], du_col[i1]);
            let hge = interp023(ext(8 + u)[i0], ext(8 + u)[i1]);
            let hlt = interp023(ext(8 + u_limbs + u)[i0], ext(8 + u_limbs + u)[i1]);
            for t in 0..3 {
                acc_ge[t] += hge[t] * du[t];
                sum_lt[t] += hlt[t] * du[t];
            }
        }
        for t in 0..3 {
            acc_base[t] += eql[t] * wl[t] + hdt[t] * dt[t] + hax[t] * ax[t];
            acc_co[t] += hco[t] * ax[t];
            acc_cc[t] += hcc[t] * ax[t] * (ax[t] - F::ONE);
            acc_oo[t] += ax[t] * (eqt[t] * dt[t] + sum_lt[t]) - hoo[t];
        }
    }
    Ok([acc_base, acc_ge, acc_co, acc_cc, acc_oo])
}

/// Unified degree-3 Stage B v3 (`p_rs`-only) rounding sumcheck round 0 (base-field `M31`
/// witness `[d_top, aux, d_limbs[0..u_limbs], g_plus_d]`, slot 6 = `h_const` added to `acc_base`)
/// matching `oboro_cc_unified_cubic_sm90(..., flags = 3)` and `stage_b_v3.rs` bit-for-bit.
pub fn cpu_cc_unified_cubic_v3_round0(
    ext_tables: &[F],
    wit_m31: &[M31],
    half: usize,
    u_limbs: usize,
) -> Result<[[F; 3]; 6], CudaError> {
    if half == 0 || u_limbs > 40 {
        return Err(CudaError::InvalidKernelShape {
            reason: "invalid unified cubic v3 round0 geometry",
        });
    }
    let rows = half.checked_mul(2).ok_or(CudaError::InvalidKernelShape {
        reason: "unified cubic v3 rows overflow",
    })?;
    if ext_tables.len() != (8 + 2 * u_limbs) * rows || wit_m31.len() != (3 + u_limbs) * rows {
        return Err(CudaError::InvalidKernelShape {
            reason: "unified cubic v3 round0 table length mismatch",
        });
    }
    let ext = |idx: usize| &ext_tables[idx * rows..(idx + 1) * rows];
    let wit = |idx: usize| &wit_m31[idx * rows..(idx + 1) * rows];
    let (eq_live, w_lin, h_dtop, h_aux, h_co, h_cc, h_const, eq_tau) = (
        ext(0),
        ext(1),
        ext(2),
        ext(3),
        ext(4),
        ext(5),
        ext(6),
        ext(7),
    );
    let (d_top, aux, g_plus_d) = (wit(0), wit(1), wit(2 + u_limbs));

    let mut acc_base = [F::ZERO; 3];
    let mut acc_ge = [F::ZERO; 3];
    let mut acc_co = [F::ZERO; 3];
    let mut acc_cc = [F::ZERO; 3];
    let mut acc_oo = [F::ZERO; 3];
    let mut acc_gtop = [F::ZERO; 3];

    for j in 0..half {
        let i0 = 2 * j;
        let i1 = i0 + 1;
        let eql = interp023(eq_live[i0], eq_live[i1]);
        let wl = interp023(w_lin[i0], w_lin[i1]);
        let hdt = interp023(h_dtop[i0], h_dtop[i1]);
        let hax = interp023(h_aux[i0], h_aux[i1]);
        let hco = interp023(h_co[i0], h_co[i1]);
        let hcc = interp023(h_cc[i0], h_cc[i1]);
        let hcst = interp023(h_const[i0], h_const[i1]);
        let eqt = interp023(eq_tau[i0], eq_tau[i1]);
        let dt = interp023_m31(d_top[i0], d_top[i1]);
        let ax = interp023_m31(aux[i0], aux[i1]);
        let gd = interp023_m31(g_plus_d[i0], g_plus_d[i1]);

        let mut sum_lt = [F::ZERO; 3];
        for u in 0..u_limbs {
            let du_col = wit(2 + u);
            let du = interp023_m31(du_col[i0], du_col[i1]);
            let hge = interp023(ext(8 + u)[i0], ext(8 + u)[i1]);
            let hlt = interp023(ext(8 + u_limbs + u)[i0], ext(8 + u_limbs + u)[i1]);
            for t in 0..3 {
                acc_ge[t] += hge[t].scale_m31(du[t]);
                sum_lt[t] += hlt[t].scale_m31(du[t]);
            }
        }
        for t in 0..3 {
            acc_base[t] +=
                hcst[t] + eql[t] * wl[t] + hdt[t].scale_m31(dt[t]) + hax[t].scale_m31(ax[t]);
            acc_co[t] += hco[t].scale_m31(ax[t]);
            acc_cc[t] += hcc[t].scale_m31(ax[t] * (ax[t] - M31::ONE));
            let inner = sum_lt[t] + eqt[t].scale_m31(dt[t]);
            acc_oo[t] += inner.scale_m31(ax[t]);
            acc_gtop[t] += eqt[t].scale_m31(gd[t]);
        }
    }
    Ok([acc_base, acc_ge, acc_co, acc_cc, acc_oo, acc_gtop])
}

/// Unified degree-3 Stage B v3 (`p_rs`-only) rounding sumcheck round `>= 1` (`Ext16M31`
/// witness `[d_top, aux, d_limbs[0..u_limbs], g_plus_d]`, slot 6 = `h_const` added to `acc_base`)
/// matching `oboro_cc_unified_cubic_sm90(..., flags = 2)` and `stage_b_v3.rs` bit-for-bit.
pub fn cpu_cc_unified_cubic_v3_round_n(
    ext_tables: &[F],
    wit_ext: &[F],
    half: usize,
    u_limbs: usize,
) -> Result<[[F; 3]; 6], CudaError> {
    if half == 0 || u_limbs > 40 {
        return Err(CudaError::InvalidKernelShape {
            reason: "invalid unified cubic v3 round_n geometry",
        });
    }
    let rows = half.checked_mul(2).ok_or(CudaError::InvalidKernelShape {
        reason: "unified cubic v3 rows overflow",
    })?;
    if ext_tables.len() != (8 + 2 * u_limbs) * rows || wit_ext.len() != (3 + u_limbs) * rows {
        return Err(CudaError::InvalidKernelShape {
            reason: "unified cubic v3 round_n table length mismatch",
        });
    }
    let ext = |idx: usize| &ext_tables[idx * rows..(idx + 1) * rows];
    let wit = |idx: usize| &wit_ext[idx * rows..(idx + 1) * rows];
    let (eq_live, w_lin, h_dtop, h_aux, h_co, h_cc, h_const, eq_tau) = (
        ext(0),
        ext(1),
        ext(2),
        ext(3),
        ext(4),
        ext(5),
        ext(6),
        ext(7),
    );
    let (d_top, aux, g_plus_d) = (wit(0), wit(1), wit(2 + u_limbs));

    let mut acc_base = [F::ZERO; 3];
    let mut acc_ge = [F::ZERO; 3];
    let mut acc_co = [F::ZERO; 3];
    let mut acc_cc = [F::ZERO; 3];
    let mut acc_oo = [F::ZERO; 3];
    let mut acc_gtop = [F::ZERO; 3];

    for j in 0..half {
        let i0 = 2 * j;
        let i1 = i0 + 1;
        let eql = interp023(eq_live[i0], eq_live[i1]);
        let wl = interp023(w_lin[i0], w_lin[i1]);
        let hdt = interp023(h_dtop[i0], h_dtop[i1]);
        let hax = interp023(h_aux[i0], h_aux[i1]);
        let hco = interp023(h_co[i0], h_co[i1]);
        let hcc = interp023(h_cc[i0], h_cc[i1]);
        let hcst = interp023(h_const[i0], h_const[i1]);
        let eqt = interp023(eq_tau[i0], eq_tau[i1]);
        let dt = interp023(d_top[i0], d_top[i1]);
        let ax = interp023(aux[i0], aux[i1]);
        let gd = interp023(g_plus_d[i0], g_plus_d[i1]);

        let mut sum_lt = [F::ZERO; 3];
        for u in 0..u_limbs {
            let du_col = wit(2 + u);
            let du = interp023(du_col[i0], du_col[i1]);
            let hge = interp023(ext(8 + u)[i0], ext(8 + u)[i1]);
            let hlt = interp023(ext(8 + u_limbs + u)[i0], ext(8 + u_limbs + u)[i1]);
            for t in 0..3 {
                acc_ge[t] += hge[t] * du[t];
                sum_lt[t] += hlt[t] * du[t];
            }
        }
        for t in 0..3 {
            acc_base[t] += hcst[t] + eql[t] * wl[t] + hdt[t] * dt[t] + hax[t] * ax[t];
            acc_co[t] += hco[t] * ax[t];
            acc_cc[t] += hcc[t] * ax[t] * (ax[t] - F::ONE);
            acc_oo[t] += ax[t] * (eqt[t] * dt[t] + sum_lt[t]);
            acc_gtop[t] += eqt[t] * gd[t];
        }
    }
    Ok([acc_base, acc_ge, acc_co, acc_cc, acc_oo, acc_gtop])
}

/// Build level `depth - 1` (or full bottom-up tree `[level_{D-1}, ..., root]` when
/// `build_full_tree == true`) matching `oboro_cc_gkr_leaf_join_sm90` + `oboro_cc_gkr_layer_join_sm90`.
pub fn cpu_cc_gkr_build_tree(
    queries: &[M31],
    weights: Option<&[F]>,
    alpha: F,
    build_full_tree: bool,
) -> Result<Vec<(F, F)>, CudaError> {
    if queries.len() < 2 || queries.len() % 2 != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "fraction tree queries must have even length >= 2",
        });
    }
    let leaf_pairs = queries.len() / 2;
    if build_full_tree && !leaf_pairs.is_power_of_two() {
        return Err(CudaError::InvalidKernelShape {
            reason: "full fraction tree requires power-of-two query count",
        });
    }
    if let Some(w) = weights {
        if w.len() != queries.len() {
            return Err(CudaError::InvalidKernelShape {
                reason: "weighted fraction tree weights/queries length mismatch",
            });
        }
    }
    let two_alpha = alpha + alpha;
    let alpha_sq = alpha * alpha;
    let total = if build_full_tree {
        2 * leaf_pairs - 1
    } else {
        leaf_pairs
    };
    let mut out = reserved_vec(total)?;
    match weights {
        None => {
            for p in queries.chunks_exact(2) {
                let s = p[0] + p[1];
                let prod = p[0] * p[1];
                out.push((
                    two_alpha - F::from_m31(s),
                    alpha_sq - alpha.scale_m31(s) + F::from_m31(prod),
                ));
            }
        }
        Some(w) => {
            for (q, wp) in queries.chunks_exact(2).zip(w.chunks_exact(2)) {
                let s = q[0] + q[1];
                let prod = q[0] * q[1];
                let num = (wp[0] + wp[1]) * alpha - wp[0].scale_m31(q[1]) - wp[1].scale_m31(q[0]);
                let den = alpha_sq - alpha.scale_m31(s) + F::from_m31(prod);
                out.push((num, den));
            }
        }
    }
    if build_full_tree {
        let mut src_off = 0usize;
        let mut src_len = leaf_pairs;
        while src_len > 1 {
            let next_len = src_len / 2;
            for i in 0..next_len {
                let (ln, ld) = out[src_off + 2 * i];
                let (rn, rd) = out[src_off + 2 * i + 1];
                out.push((ln * rd + rn * ld, ld * rd));
            }
            src_off += src_len;
            src_len = next_len;
        }
    }
    Ok(out)
}

/// Join one internal binary fraction-tree level matching `oboro_cc_gkr_layer_join_sm90(..., eta = None)`.
pub fn cpu_cc_gkr_layer_join(src_pairs: &[(F, F)]) -> Result<Vec<(F, F)>, CudaError> {
    if src_pairs.len() < 2 || src_pairs.len() % 2 != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "fraction layer join requires even length >= 2",
        });
    }
    let mut out = reserved_vec(src_pairs.len() / 2)?;
    for p in src_pairs.chunks_exact(2) {
        let (ln, ld) = p[0];
        let (rn, rd) = p[1];
        out.push((ln * rd + rn * ld, ld * rd));
    }
    Ok(out)
}

/// Initialize internal GKR layer state `[l.num, l.den, r.den, r.num + eta*r.den]`
/// matching `oboro_cc_gkr_layer_join_sm90(..., eta = Some(eta))`.
pub fn cpu_cc_gkr_init_internal_state(
    src_pairs: &[(F, F)],
    eta: F,
) -> Result<Vec<[F; 4]>, CudaError> {
    if src_pairs.len() < 2 || src_pairs.len() % 2 != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "internal GKR state init requires even length >= 2",
        });
    }
    let mut out = reserved_vec(src_pairs.len() / 2)?;
    for p in src_pairs.chunks_exact(2) {
        let (ln, ld) = p[0];
        let (rn, rd) = p[1];
        out.push([ln, ld, rd, rn + eta * rd]);
    }
    Ok(out)
}

/// Internal GKR layer cubic round `[m(0), m(2), m(3)]` matching `oboro_cc_gkr_cubic_sm90(..., mode = 0)`.
pub fn cpu_cc_gkr_internal_cubic(eq_tbl: &[F], state: &[[F; 4]]) -> Result<[F; 3], CudaError> {
    if eq_tbl.len() < 2 || eq_tbl.len() % 2 != 0 || eq_tbl.len() != state.len() {
        return Err(CudaError::InvalidKernelShape {
            reason: "internal GKR cubic shape mismatch",
        });
    }
    Ok(F::gkr_cubic_internal_sum(eq_tbl, state))
}

/// Leaf GKR layer round 0 `[acc0, acc1, acc2]` at `t in {0, 2, 3}` matching `oboro_cc_gkr_cubic_sm90(..., mode = 2)`.
pub fn cpu_cc_gkr_leaf_round0(eq_tbl: &[F], queries: &[M31]) -> Result<[[F; 3]; 3], CudaError> {
    if eq_tbl.len() < 2 || eq_tbl.len() % 2 != 0 || queries.len() != eq_tbl.len() * 2 {
        return Err(CudaError::InvalidKernelShape {
            reason: "leaf GKR round0 shape mismatch",
        });
    }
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
            a1[t] += eq_v[t].scale_m31(s);
            a2[t] += eq_v[t].scale_m31(p);
        }
    }
    Ok([a0, a1, a2])
}

/// Leaf GKR round-0 fold `queries[4*quads] -> leaf_state[quads][3]` matching `oboro_cc_gkr_leaf_fold0_sm90`.
pub fn cpu_cc_gkr_leaf_fold0(
    queries: &[M31],
    alpha: F,
    r0: F,
    eta: F,
) -> Result<Vec<[F; 3]>, CudaError> {
    if queries.len() < 4 || queries.len() % 4 != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "leaf GKR fold0 requires length divisible by 4",
        });
    }
    let one_plus_eta_alpha = F::ONE + eta * alpha;
    let eta_r0 = eta * r0;
    let mut out = reserved_vec(queries.len() / 4)?;
    for q4 in queries.chunks_exact(4) {
        let ld = (alpha - F::from_m31(q4[0])) - r0.scale_m31(q4[2] - q4[0]);
        let rd = (alpha - F::from_m31(q4[1])) - r0.scale_m31(q4[3] - q4[1]);
        let rc = one_plus_eta_alpha - eta.scale_m31(q4[1]) - eta_r0.scale_m31(q4[3] - q4[1]);
        out.push([ld, rd, rc]);
    }
    Ok(out)
}

/// Leaf GKR rounds `1..d` cubic sum `[m(0), m(2), m(3)]` matching `oboro_cc_gkr_cubic_sm90(..., mode = 1)`.
pub fn cpu_cc_gkr_leaf_cubic(eq_tbl: &[F], leaf_state: &[[F; 3]]) -> Result<[F; 3], CudaError> {
    if eq_tbl.len() < 2 || eq_tbl.len() % 2 != 0 || eq_tbl.len() != leaf_state.len() {
        return Err(CudaError::InvalidKernelShape {
            reason: "leaf GKR cubic shape mismatch",
        });
    }
    Ok(F::gkr_cubic_leaf_sum(eq_tbl, leaf_state))
}

/// Multi-point folding degree-2 sumcheck round `[m(0), m(2)]` matching `oboro_cc_quad_round_sm90`.
pub fn cpu_cc_quad_round(eq_comb: &[F], w_batched: &[F]) -> Result<[F; 2], CudaError> {
    if eq_comb.len() < 2 || eq_comb.len() % 2 != 0 || eq_comb.len() != w_batched.len() {
        return Err(CudaError::InvalidKernelShape {
            reason: "multi-point fold quad round shape mismatch",
        });
    }
    Ok(F::quad_round_interleaved_sum(eq_comb, w_batched))
}

/// Analytical PCIe & HBM roofline comparing CPU-host Carry-Collapse sumcheck + LogUp GKR
/// (which pulls `W_wit` across PCIe to CPU) against in-HBM GPU sumcheck + LogUp GKR
/// (`carry_collapse_sumcheck.cuh`, where only `O(n)` round messages + column evals cross PCIe).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarryCollapseSumcheckRoofline {
    pub evidence: EvidenceClass,
    pub padded_rows: u64,
    pub num_cols: u64,
    pub u_limbs: u64,
    pub host_sumcheck_pcie_bytes: u64,
    pub gpu_hbm_sumcheck_pcie_bytes: u64,
    pub pcie_reduction_x: f64,
    pub gpu_hbm_total_bytes: u64,
    pub gpu_hbm_ms: f64,
}

impl CarryCollapseSumcheckRoofline {
    /// Derived roofline for one RFC-0015 Carry-Collapse batch on `hbm_bw_bytes_per_sec`.
    /// Never a measured GPU wall-clock benchmark claim.
    pub fn estimate(
        padded_rows: u64,
        num_cols: u64,
        u_limbs: u64,
        hbm_bw_bytes_per_sec: f64,
    ) -> Self {
        let n = padded_rows.max(1).ilog2() as u64;
        // Unfused host sumcheck must copy the full M31 witness matrix W_wit D2H.
        let host_sumcheck_pcie_bytes = padded_rows.saturating_mul(num_cols).saturating_mul(4);
        // In-HBM GPU sumcheck + GKR transfers only:
        // - Unified sumcheck: n rounds x 4 Ext16 (64 B) = 256*n B
        // - GKR layers (range_16 + range_14): ~n*(n+1) cubic rounds x 256 B
        // - Multi-point fold: n rounds x 3 Ext16 = 192*n B
        // - Column evals at <= 4 points: 4 * num_cols * 64 B
        let gpu_hbm_sumcheck_pcie_bytes =
            (256 * n) + (256 * n * (n + 1)) + (192 * n) + (4 * num_cols * 64);
        let pcie_reduction_x = if gpu_hbm_sumcheck_pcie_bytes > 0 {
            host_sumcheck_pcie_bytes as f64 / gpu_hbm_sumcheck_pcie_bytes as f64
        } else {
            1.0
        };
        // Analytical HBM traffic across geometric halving (sum_{k=0..n} 2^-k <= 2x top level):
        // - Unified sumcheck: (8 + 2*u_limbs) Ext16 tables + (2 + u_limbs) witness tables, read+fold <= 3x top level
        // - Range GKR bottom-up build + top-down sumcheck: <= 6x top level (~num_cols * padded_rows * 64 B)
        // - Multi-point fold + MLE evals: <= 4x top level
        let ext16_bytes = 64u64;
        let unified_hbm = padded_rows
            .saturating_mul(10 + 3 * u_limbs)
            .saturating_mul(ext16_bytes)
            .saturating_mul(3);
        let gkr_hbm = padded_rows
            .saturating_mul(num_cols.next_power_of_two())
            .saturating_mul(ext16_bytes)
            .saturating_mul(4);
        let fold_hbm = padded_rows.saturating_mul(ext16_bytes).saturating_mul(8);
        let gpu_hbm_total_bytes = unified_hbm.saturating_add(gkr_hbm).saturating_add(fold_hbm);
        let gpu_hbm_ms = (gpu_hbm_total_bytes as f64 / hbm_bw_bytes_per_sec) * 1e3;
        Self {
            evidence: EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false,
            },
            padded_rows,
            num_cols,
            u_limbs,
            host_sumcheck_pcie_bytes,
            gpu_hbm_sumcheck_pcie_bytes,
            pcie_reduction_x,
            gpu_hbm_total_bytes,
            gpu_hbm_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roofline::GpuArchSpec;

    #[test]
    fn carry_collapse_sumcheck_roofline_carries_derived_evidence() {
        let h100 = GpuArchSpec::h100_sxm5();
        // 1M padded rows, 24 committed columns, u_limbs = 3.
        let est =
            CarryCollapseSumcheckRoofline::estimate(1 << 20, 24, 3, h100.hbm_bw_bytes_per_sec);
        assert_eq!(
            est.evidence,
            EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false
            }
        );
        assert_eq!(est.host_sumcheck_pcie_bytes, (1 << 20) * 24 * 4);
        assert!(est.pcie_reduction_x > 800.0);
        assert!(est.gpu_hbm_ms > 0.0);
    }
}
