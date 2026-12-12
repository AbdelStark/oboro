//! Lockstep RFC-0017 multi-point fold. The prover owns the transcript,
//! binds all window messages, and only then supplies the shared coordinate.

use crate::gemv_tc::reserved_vec;
use crate::{cpu_cc_expand_eq, cpu_cc_quad_round, CudaError, CARRY_COLLAPSE_MAX_DEPTH};
use oboro_core::{Ext16M31 as F, Redacted, M31};

/// A window's padded M31 columns in commitment order and LSB-first points.
#[derive(Clone, Copy)]
pub struct QuadWindow<'a> {
    pub columns: &'a [&'a [M31]],
    pub s: &'a [F],
    pub lut16: &'a [F],
    pub lut14: Option<&'a [F]>,
}

/// A single lockstep descent followed by one witness opening.
pub trait QuadSession {
    /// Return [m(0), m(2)] for every window. Pass None on the first call
    /// and the preceding round's coordinate on each following call.
    fn round(&mut self, previous: Option<F>) -> Result<Vec<[F; 2]>, CudaError>;
    /// Bind the last coordinate and return each window's batched witness MLE.
    fn terminals(&mut self, last: F) -> Result<Vec<F>, CudaError>;
    /// Contract the original batched witnesses after the terminal claims bind
    /// gamma. Weights are window-major, one per equal-size contiguous strip.
    fn combine(&mut self, weights: &[F]) -> Result<Vec<F>, CudaError>;
}

const BAD_INPUT: CudaError = CudaError::InvalidKernelShape {
    reason: "invalid multi-point fold geometry",
};
const BAD_ORDER: CudaError = CudaError::InvalidKernelShape {
    reason: "out-of-order multi-point fold operation",
};

/// None means well-formed but outside the equal-height device envelope.
pub(crate) fn common_rows(
    windows: &[QuadWindow<'_>],
    col_powers: &[F],
) -> Result<Option<usize>, CudaError> {
    const MAX_COLUMNS: usize =
        2 * (CARRY_COLLAPSE_MAX_DEPTH - 1) + (CARRY_COLLAPSE_MAX_DEPTH - 1) / 2 + 2;
    let rows = windows
        .first()
        .and_then(|w| w.columns.first())
        .ok_or(BAD_INPUT)?
        .len();
    let mut equal = true;
    let mut cols = 0;
    for w in windows {
        let n = w.columns.first().ok_or(BAD_INPUT)?.len();
        if !n.is_power_of_two()
            || w.columns.iter().any(|c| c.len() != n)
            || w.s.len() != n.ilog2() as usize
            || w.lut16.len() != w.s.len()
            || w.lut14.is_some_and(|p| p.len() != w.s.len())
        {
            return Err(BAD_INPUT);
        }
        equal &= n == rows;
        cols = cols.max(w.columns.len());
    }
    if col_powers.len() != cols || col_powers[0] != F::ONE {
        return Err(BAD_INPUT);
    }
    Ok((equal && windows.len() <= 20 && rows <= 1 << 21 && cols <= MAX_COLUMNS).then_some(rows))
}

#[cfg(any(feature = "cuda", test))]
fn append_eq(out: &mut Vec<F>, point: &[F], seed: F) {
    let start = out.len();
    out.push(seed);
    for &r in point {
        let len = out.len() - start;
        out.resize(start + 2 * len, F::ZERO);
        let (left, right) = out[start..].split_at_mut(len);
        F::expand_eq_layer(left, right, r);
    }
}

/// One low and one high factor per point, in point-major order.
#[cfg(any(feature = "cuda", test))]
pub(crate) struct ColumnFactors {
    pub width: usize,
    pub height: usize,
    pub values: Redacted<Vec<F>>,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn column_factors(
    columns: &[&[M31]],
    points: &[&[F]],
) -> Result<Option<ColumnFactors>, CudaError> {
    let n = columns.first().ok_or(BAD_INPUT)?.len();
    if !n.is_power_of_two()
        || points.is_empty()
        || columns.iter().any(|c| c.len() != n)
        || points.iter().any(|p| p.len() != n.ilog2() as usize)
    {
        return Err(BAD_INPUT);
    }
    // At most 197 committed columns and the extra virtual G_top.
    if n > 1 << 21 || columns.len() > 198 || points.len() > 3 {
        return Ok(None);
    }
    let d = n.ilog2() as usize;
    let low = d.div_ceil(2).max(7).min(d);
    let (width, height) = (1 << low, n >> low);
    let mut values = Redacted::new(reserved_vec((width + height) * points.len())?);
    for point in points {
        let (lo, hi) = point.split_at(low);
        append_eq(values.expose_secret_mut(), lo, F::ONE);
        append_eq(values.expose_secret_mut(), hi, F::ONE);
    }
    Ok(Some(ColumnFactors {
        width,
        height,
        values,
    }))
}

// A point's LSB-first equality vector is the tensor product of its low
// and high factors. Seed the high expansion with eta, so each output needs
// only one extension multiplication per point. At d=21 this sends 3,072
// field elements per point instead of materializing 2,097,152 on the host.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn controls(
    windows: &[QuadWindow<'_>],
    col_powers: &[F],
    eta16: F,
    eta14: F,
) -> Result<Redacted<Vec<F>>, CudaError> {
    let d = windows[0].s.len();
    let low = d.div_ceil(2).max(7).min(d);
    let count = (1 << low) + (1 << (d - low));
    let mut params = Redacted::new(reserved_vec(col_powers.len() + 3 * windows.len() * count)?);
    let out = params.expose_secret_mut();
    out.extend_from_slice(col_powers);
    for w in windows {
        for high in [false, true] {
            for (p, eta) in [
                (Some(w.s), F::ONE),
                (Some(w.lut16), eta16),
                (w.lut14, eta14),
            ] {
                let Some(point) = p else { continue };
                let (lo, hi) = point.split_at(low);
                append_eq(
                    out,
                    if high { hi } else { lo },
                    if high { eta } else { F::ONE },
                );
            }
        }
    }
    Ok(params)
}

struct State {
    original: Redacted<Vec<F>>,
    witness: Redacted<Vec<F>>,
    eq: Redacted<Vec<F>>,
}

/// Independent CPU oracle, including tiny windows for transcript parity tests.
pub struct CpuQuadSession {
    states: Vec<State>,
    active: usize,
    started: bool,
}

impl CpuQuadSession {
    pub fn new(
        windows: &[QuadWindow<'_>],
        col_powers: &[F],
        eta16: F,
        eta14: F,
    ) -> Result<Self, CudaError> {
        let rows = common_rows(windows, col_powers)?
            .filter(|&n| n >= 2)
            .ok_or(BAD_INPUT)?;
        let mut states = reserved_vec(windows.len())?;
        for w in windows {
            let mut eq = Redacted::new(cpu_cc_expand_eq(w.s)?);
            for (p, eta) in [(Some(w.lut16), eta16), (w.lut14, eta14)] {
                if let Some(point) = p {
                    let t = Redacted::new(cpu_cc_expand_eq(point)?);
                    F::add_scaled_slice(eq.expose_secret_mut(), t.expose_secret(), eta);
                }
            }
            let mut original = Redacted::new(reserved_vec(rows)?);
            original.expose_secret_mut().resize(rows, F::ZERO);
            for (col, &c) in w.columns.iter().zip(col_powers) {
                for (b, &x) in original.expose_secret_mut().iter_mut().zip(*col) {
                    *b += c.scale_m31(x);
                }
            }
            let mut witness = Redacted::new(reserved_vec(rows)?);
            witness
                .expose_secret_mut()
                .extend_from_slice(original.expose_secret());
            states.push(State {
                original,
                witness,
                eq,
            });
        }
        Ok(Self {
            states,
            active: rows,
            started: false,
        })
    }

    fn fold(&mut self, r: F) {
        for state in &mut self.states {
            for table in [&mut state.eq, &mut state.witness] {
                F::fold_interleaved_pairs_in_place(
                    &mut table.expose_secret_mut()[..self.active],
                    r,
                );
            }
        }
        self.active /= 2;
    }
}

impl QuadSession for CpuQuadSession {
    fn round(&mut self, previous: Option<F>) -> Result<Vec<[F; 2]>, CudaError> {
        if self.started != previous.is_some() || (self.started && self.active <= 2) {
            return Err(BAD_ORDER);
        }
        let mut out = reserved_vec(self.states.len())?;
        if let Some(r) = previous {
            self.fold(r);
        }
        self.started = true;
        for s in &self.states {
            out.push(cpu_cc_quad_round(
                &s.eq.expose_secret()[..self.active],
                &s.witness.expose_secret()[..self.active],
            )?);
        }
        Ok(out)
    }

    fn terminals(&mut self, last: F) -> Result<Vec<F>, CudaError> {
        if !self.started || self.active != 2 {
            return Err(BAD_ORDER);
        }
        self.fold(last);
        Ok(self
            .states
            .iter()
            .map(|s| s.witness.expose_secret()[0])
            .collect())
    }

    fn combine(&mut self, weights: &[F]) -> Result<Vec<F>, CudaError> {
        if self.active != 1 {
            return Err(BAD_ORDER);
        }
        let n = self.states[0].original.expose_secret().len();
        let strips = weights.len() / self.states.len();
        if !strips.is_power_of_two() || strips > n || strips * self.states.len() != weights.len() {
            return Err(BAD_INPUT);
        }
        let width = n / strips;
        let mut out = reserved_vec(width)?;
        out.resize(width, F::ZERO);
        for (s, ws) in self.states.iter().zip(weights.chunks_exact(strips)) {
            for (row, &k) in s.original.expose_secret().chunks_exact(width).zip(ws) {
                F::add_scaled_slice(&mut out, row, k);
            }
        }
        self.active = 0;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuReferenceGpuBackend, GpuKernelBackend};

    #[test]
    fn column_factors_match_dense_lsb_tables() {
        for d in [0, 1, 7, 8, 13, 16] {
            let column = vec![M31::ONE; 1 << d];
            let dense: Vec<_> = (0..d)
                .map(|j| F::from_m31_limbs(core::array::from_fn(|i| M31::new((17 * j + i) as u32))))
                .collect();
            let sparse: Vec<_> = (0..d)
                .map(|i| if i % 2 == 0 { F::ONE } else { F::ZERO })
                .collect();
            let points = [dense.as_slice(), sparse.as_slice(), dense.as_slice()];
            let factors = column_factors(&[&column], &points).unwrap().unwrap();
            let (w, h) = (factors.width, factors.height);
            assert_eq!(w * h, column.len());
            assert_eq!(factors.values.expose_secret().len(), points.len() * (w + h));
            for (p, f) in points
                .iter()
                .zip(factors.values.expose_secret().chunks_exact(w + h))
            {
                let (lo, hi) = f.split_at(w);
                for (i, eq) in cpu_cc_expand_eq(p).unwrap().into_iter().enumerate() {
                    assert_eq!(lo[i % w] * hi[i / w], eq);
                }
            }
        }
        let c = [M31::ZERO; 2];
        let p = &[F::ONE][..];
        assert!(CpuReferenceGpuBackend
            .evaluate_m31_columns(&[&c], &[p])
            .unwrap()
            .is_none());
        assert!(column_factors(&[], &[p]).is_err());
        assert!(column_factors(&[&c], &[]).is_err());
        assert!(column_factors(&[&[]], &[&[]]).is_err());
        assert!(column_factors(&[&c, &c[..1]], &[p]).is_err());
        assert!(column_factors(&[&[M31::ZERO; 3]], &[p]).is_err());
        assert!(column_factors(&[&c], &[p, &[]]).is_err());
        assert!(column_factors(&[&c], &[p; 4]).unwrap().is_none());
        assert!(column_factors(&[&c[..]; 199], &[p]).unwrap().is_none());
    }

    #[test]
    fn short_factors_expand_to_the_same_weighted_mle() {
        let p: Vec<_> = (0..13)
            .map(|k| F::from_m31_limbs(core::array::from_fn(|i| M31::new(i as u32 + k))))
            .collect();
        let eta = p[3];
        let w = QuadWindow {
            columns: &[],
            s: &p,
            lut16: &p,
            lut14: None,
        };
        let params = controls(&[w], &[F::ONE], eta, F::ZERO).unwrap();
        let (lo, hi) = params.expose_secret()[1..].split_at(256);
        for (i, eq) in cpu_cc_expand_eq(&p).unwrap().into_iter().enumerate() {
            assert_eq!(lo[i % 128] * hi[i / 128], eq);
            assert_eq!(lo[128 + i % 128] * hi[64 + i / 128], eq * eta);
        }
    }

    #[test]
    fn mixed_windows_keep_the_unfolded_witness_for_opening() {
        let f = F::from_i64;
        let a = [1, 2, 3, 4].map(M31::new);
        let b = [4, 3, 2, 1].map(M31::new);
        let w = QuadWindow {
            columns: &[&a, &b],
            s: &[F::ZERO; 2],
            lut16: &[F::ONE; 2],
            lut14: Some(&[F::ZERO, F::ONE]),
        };
        let windows = [
            w,
            QuadWindow {
                columns: &[&a],
                lut14: None,
                ..w
            },
        ];
        let powers = [F::ONE, f(2)];
        assert!(CpuReferenceGpuBackend
            .quad_session(&windows, &powers, f(3), f(4))
            .unwrap()
            .is_none());
        let mut s = CpuQuadSession::new(&windows, &powers, f(3), f(4)).unwrap();
        let weights = [1, 2, 3, 4].map(f);
        // First window has W = [9,8,7,6], eq = [1,0,4,3].
        // Second has W = [1,2,3,4], eq = [1,0,0,3].
        assert!(s.round(Some(F::ONE)).is_err());
        assert!(s.terminals(F::ONE).is_err());
        assert!(s.combine(&weights).is_err());
        assert_eq!(s.round(None).unwrap(), [[f(37), f(3)], [f(1), f(27)]]);
        assert!(s.round(None).is_err());
        assert_eq!(
            s.round(Some(f(2))).unwrap(),
            [[f(-7), f(15)], [f(-3), f(91)]]
        );
        assert!(s.round(Some(F::ZERO)).is_err());
        assert_eq!(s.terminals(f(-1)).unwrap(), [f(9), f(1)]);
        assert!(s.terminals(f(-1)).is_err());
        assert!(s.combine(&[]).is_err());
        assert!(s.combine(&weights[..3]).is_err());
        assert_eq!(s.combine(&weights).unwrap(), [f(38), f(42)]);
        assert!(s.combine(&weights).is_err());

        assert!(common_rows(&[], &powers).is_err());
        assert!(common_rows(&windows, &powers[..1]).is_err());
        assert_eq!(common_rows(&[w; 21], &powers), Ok(None));
        let w = QuadWindow {
            columns: &[&a, &b[..2]],
            ..w
        };
        assert!(common_rows(&[w], &powers).is_err());
    }
}
