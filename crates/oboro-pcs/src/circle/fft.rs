//! Radix-2 transforms for the coefficient basis `1, y, x, xy, ...`.

use super::{CircleError, CirclePoint};
use core::ops::{Add, Sub};
use oboro_core::{ExtensionField, M31};

/// Reusable twiddles for `N = 2^log_domain` points in
/// [`CirclePoint::standard_coset_domain`] order. Each transform takes
/// `O(N log N)` field operations and uses the caller's output as its work space.
///
/// The final butterfly pairs `P_j` with its conjugate `P_(N-1-j)`. At each
/// preceding projection the second half of coordinates is the negation of
/// the first half in reverse order. Thus the same butterfly works for `y`,
/// `x` and every successive `2x²-1` projection.
/// Every domain point has order `2N >= 4`, so its `y` is nonzero. Even the
/// last x-projection has order eight, whereas a point with `x = 0` has order four.
#[derive(Debug)]
pub struct CircleFftPlan {
    log_domain: u32,
    // Stage with h positive representatives starts at h-1 and has length h.
    // The final N/2 entries hold y; preceding stages hold the x projections.
    twiddles: Vec<M31>,
    inverse_twiddles: Vec<M31>,
}

impl CircleFftPlan {
    /// Build the odd-coset twiddles and invert them with one base-field inversion.
    pub fn new(log_domain: u32) -> Result<Self, CircleError> {
        if !(1..=30).contains(&log_domain) {
            return Err(CircleError::InvalidFftLogDomain { log_domain });
        }
        let n = 1usize << log_domain;
        let mut twiddles = twiddle_table(n)?;
        let mut point = CirclePoint::subgroup_generator(log_domain + 1)?;
        let step = CirclePoint::subgroup_generator(log_domain)?;
        for j in 0..n / 2 {
            twiddles[n / 2 - 1 + j] = point.y;
            if j < n / 4 {
                twiddles[n / 4 - 1 + j] = point.x;
            }
            point = point.add_point(step);
        }
        let mut half = n / 8;
        while half != 0 {
            for j in 0..half {
                let x = twiddles[2 * half - 1 + j];
                twiddles[half - 1 + j] = (x * x).double() - M31::ONE;
            }
            half /= 2;
        }

        // Montgomery batch inversion. A zero factor invalidates the plan.
        let mut inverse_twiddles = twiddle_table(n)?;
        let mut product = M31::ONE;
        for (prefix, &t) in inverse_twiddles.iter_mut().zip(&twiddles) {
            *prefix = product;
            product *= t;
        }
        let mut inverse = product.inv().ok_or(CircleError::ZeroFftTwiddle)?;
        for (prefix, &t) in inverse_twiddles.iter_mut().zip(&twiddles).rev() {
            *prefix *= inverse;
            inverse *= t;
        }

        Ok(Self {
            log_domain,
            twiddles,
            inverse_twiddles,
        })
    }

    /// Number of points in this transform.
    pub fn domain_size(&self) -> usize {
        self.twiddles.len() + 1
    }

    /// Canonical forward butterfly factors. The stage of width `2*h`
    /// uses entries `h-1..2*h-1` in standard coset order.
    pub fn forward_twiddles(&self) -> &[M31] {
        &self.twiddles
    }

    /// Multiplicative inverses in the same order as [`Self::forward_twiddles`].
    pub fn inverse_twiddles(&self) -> &[M31] {
        &self.inverse_twiddles
    }

    /// Evaluate a base-field coefficient row, zero-padding it to the full domain.
    pub fn forward_eval_m31(
        &self,
        coeffs: &[M31],
        out_evals: &mut [M31],
    ) -> Result<(), CircleError> {
        self.forward(coeffs, out_evals, M31::ZERO, |value, twiddle| {
            value * twiddle
        })
    }

    /// Evaluate a coefficient row from either challenge field. Each butterfly
    /// scales the odd term by a base-field twiddle.
    pub fn forward_eval_ext<F: ExtensionField>(
        &self,
        coeffs: &[F],
        out_evals: &mut [F],
    ) -> Result<(), CircleError> {
        self.forward(coeffs, out_evals, F::ZERO, F::scale_m31)
    }

    fn forward<T: Copy + Add<Output = T> + Sub<Output = T>>(
        &self,
        coeffs: &[T],
        out: &mut [T],
        zero: T,
        scale: impl Fn(T, M31) -> T,
    ) -> Result<(), CircleError> {
        let n = self.domain_size();
        if out.len() != n || coeffs.len() > n {
            return Err(CircleError::FftLengthMismatch {
                domain_size: n,
                input: coeffs.len(),
                output: out.len(),
            });
        }
        // Bit reversal puts even and odd coefficient polynomials in contiguous halves.
        out.fill(zero);
        for (index, &coefficient) in coeffs.iter().enumerate() {
            out[self.reverse_index(index)] = coefficient;
        }
        let mut half = 1;
        while half < n {
            let twiddles = &self.twiddles[half - 1..2 * half - 1];
            for group in out.chunks_exact_mut(2 * half) {
                let (left, right) = group.split_at_mut(half);
                for ((a, b), &t) in left.iter_mut().zip(right.iter_mut()).zip(twiddles) {
                    let even = *a;
                    let odd = scale(*b, t);
                    *a = even + odd;
                    *b = even - odd;
                }
                right.reverse();
            }
            half *= 2;
        }
        Ok(())
    }

    /// Recover all `N` coefficients from `N` base-field evaluations in canonical
    /// domain order. Every inverse butterfly computes `(u+v)/2, (u-v)/(2t)`.
    pub fn inverse_coeff_m31(
        &self,
        evals: &[M31],
        out_coeffs: &mut [M31],
    ) -> Result<(), CircleError> {
        let n = self.domain_size();
        if evals.len() != n || out_coeffs.len() != n {
            return Err(CircleError::FftLengthMismatch {
                domain_size: n,
                input: evals.len(),
                output: out_coeffs.len(),
            });
        }
        out_coeffs.copy_from_slice(evals);
        self.reverse_stages(out_coeffs, &self.inverse_twiddles, |u, v, t| {
            ((u + v).halve(), (u - v).halve() * t)
        });
        Ok(())
    }

    pub(crate) fn inverse_coeff_ext_in_place<F: ExtensionField>(
        &self,
        values: &mut [F],
    ) -> Result<(), CircleError> {
        if values.len() != self.domain_size() {
            return Err(CircleError::FftLengthMismatch {
                domain_size: self.domain_size(),
                input: values.len(),
                output: values.len(),
            });
        }
        self.reverse_stages(values, &self.inverse_twiddles, |u, v, t| {
            ((u + v).halve(), (u - v).halve().scale_m31(t))
        });
        Ok(())
    }

    /// Apply the transpose of the forward generator to weights in canonical domain order.
    pub(crate) fn transpose_ext<F: ExtensionField>(
        &self,
        values: &mut [F],
    ) -> Result<(), CircleError> {
        let n = self.domain_size();
        if values.len() != n {
            return Err(CircleError::FftLengthMismatch {
                domain_size: n,
                input: values.len(),
                output: values.len(),
            });
        }
        self.reverse_stages(values, &self.twiddles, |u, v, t| {
            (u + v, (u - v).scale_m31(t))
        });
        Ok(())
    }

    fn reverse_stages<T: Copy>(
        &self,
        values: &mut [T],
        factors: &[M31],
        butterfly: impl Fn(T, T, M31) -> (T, T),
    ) {
        let n = self.domain_size();
        let mut half = n / 2;
        while half != 0 {
            let twiddles = &factors[half - 1..2 * half - 1];
            for group in values.chunks_exact_mut(2 * half) {
                let (left, right) = group.split_at_mut(half);
                right.reverse();
                for ((a, b), &twiddle) in left.iter_mut().zip(right).zip(twiddles) {
                    (*a, *b) = butterfly(*a, *b, twiddle);
                }
            }
            half /= 2;
        }
        for i in 0..n {
            let reversed = self.reverse_index(i);
            if i < reversed {
                values.swap(i, reversed);
            }
        }
    }

    fn reverse_index(&self, index: usize) -> usize {
        index.reverse_bits() >> (usize::BITS - self.log_domain)
    }
}

fn twiddle_table(domain_size: usize) -> Result<Vec<M31>, CircleError> {
    let mut table = Vec::new();
    table
        .try_reserve_exact(domain_size - 1)
        .map_err(|_| CircleError::FftAllocationFailed { domain_size })?;
    table.resize(domain_size - 1, M31::ZERO);
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circle::{
        eval_circle_coeff_row, eval_circle_coeff_row_ext, eval_circle_tensor_basis_ext,
    };
    use oboro_core::{Ext12M31, Ext16M31};

    fn test_limbs() -> impl Iterator<Item = M31> {
        let mut state = 0x1199_9377_2244_b7adu64;
        core::iter::from_fn(move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Some(M31::from_u64(state))
        })
    }

    #[test]
    fn canonical_dense_and_sparse_rows_and_inverse() {
        for log in [1, 2, 4, 8, 12, 16] {
            if cfg!(miri) && log > 4 {
                continue;
            }
            let plan = CircleFftPlan::new(log).unwrap();
            let domain = CirclePoint::standard_coset_domain(log).unwrap();
            let n = domain.len();
            assert!(plan
                .twiddles
                .iter()
                .zip(&plan.inverse_twiddles)
                .all(|(&t, &inv)| t * inv == M31::ONE));

            // The highest coefficient selects y and every x projection. Check
            // all points, including large N, without scanning N zero terms per point.
            let mut row = vec![M31::ZERO; n];
            row[n - 1] = M31::new(73);
            let mut evals = vec![M31::ZERO; n];
            plan.forward_eval_m31(&row, &mut evals).unwrap();
            for (&p, &value) in domain.iter().zip(&evals) {
                let mut expected = M31::new(73) * p.y;
                let mut x = p.x;
                for _ in 1..log {
                    expected *= x;
                    x = (x * x).double() - M31::ONE;
                }
                assert_eq!(value, expected);
            }

            // All points also agree with the historical evaluator on a short
            // row. Coefficients above its declared length must be zero-padded.
            let short: Vec<_> = test_limbs().take(n.min(5)).collect();
            plan.forward_eval_m31(&short, &mut evals).unwrap();
            for (&p, &value) in domain.iter().zip(&evals) {
                assert_eq!(value, eval_circle_coeff_row(&short, log, p));
            }

            let dense: Vec<_> = test_limbs().take(n).collect();
            plan.forward_eval_m31(&dense, &mut evals).unwrap();
            if n <= 256 {
                for (&p, &value) in domain.iter().zip(&evals) {
                    assert_eq!(value, eval_circle_coeff_row(&dense, log, p));
                }
            } else {
                for j in [0, 1, n / 7, n / 4, n / 2 - 1, n / 2, n - 2, n - 1] {
                    assert_eq!(evals[j], eval_circle_coeff_row(&dense, log, domain[j]));
                }
            }
            plan.inverse_coeff_m31(&evals, &mut row).unwrap();
            assert_eq!(dense, row);
        }
    }

    fn check_extension<F: ExtensionField>(coeffs: &[F]) {
        let log = 4;
        let n = 1 << log;
        let plan = CircleFftPlan::new(log).unwrap();
        let domain = CirclePoint::standard_coset_domain(log).unwrap();
        let mut evals = vec![F::ZERO; n];
        plan.forward_eval_ext(coeffs, &mut evals).unwrap();
        let challenges = &coeffs[..log as usize];
        for (&point, &actual) in domain.iter().zip(&evals) {
            let mut direct = F::ZERO;
            let mut direct_mle = F::ZERO;
            let mut basis = vec![M31::ZERO; n];
            for i in 0..n {
                basis[i] = M31::ONE;
                let weight = eval_circle_coeff_row(&basis, log, point);
                basis[i] = M31::ZERO;
                if let Some(coefficient) = coeffs.get(i) {
                    direct += coefficient.scale_m31(weight);
                }
                let mut eq = F::ONE;
                for (bit, &r) in challenges.iter().enumerate() {
                    eq *= if (i >> bit) & 1 == 1 { r } else { F::ONE - r };
                }
                direct_mle += eq.scale_m31(weight);
            }
            assert_eq!(actual, direct);
            assert_eq!(eval_circle_coeff_row_ext(coeffs, log, point), actual);
            assert_eq!(eval_circle_tensor_basis_ext(point, challenges), direct_mle);
        }
    }

    #[test]
    fn both_extension_fields_match_direct_evaluation() {
        let mut limbs = test_limbs();
        let mut next = |_| limbs.next().unwrap();
        let short: Vec<_> = (0..13)
            .map(|_| Ext12M31::from_m31_limbs(core::array::from_fn(&mut next)))
            .collect();
        let long: Vec<_> = (0..16)
            .map(|_| Ext16M31::from_m31_limbs(core::array::from_fn(&mut next)))
            .collect();
        check_extension(&short);
        check_extension(&long);
    }

    #[test]
    fn validates_geometry_before_writing_and_zero_pads_empty_rows() {
        for log in [0, 31, u32::MAX] {
            assert!(matches!(
                CircleFftPlan::new(log),
                Err(CircleError::InvalidFftLogDomain { .. })
            ));
        }
        let plan = CircleFftPlan::new(2).unwrap();
        let mut out = [M31::ONE; 4];
        assert!(plan.forward_eval_m31(&[M31::ZERO; 5], &mut out).is_err());
        assert!(plan.forward_eval_m31(&[], &mut out[..3]).is_err());
        assert!(plan.inverse_coeff_m31(&[M31::ZERO; 3], &mut out).is_err());
        assert!(plan
            .inverse_coeff_m31(&[M31::ZERO; 4], &mut out[..3])
            .is_err());
        assert_eq!(out, [M31::ONE; 4]);
        plan.forward_eval_m31(&[], &mut out).unwrap();
        assert_eq!(out, [M31::ZERO; 4]);
    }

    fn check_transpose<F: ExtensionField>(theta: F) {
        let dot = |x: &[F], y: &[F]| x.iter().zip(y).fold(F::ZERO, |s, (&a, &b)| s + a * b);
        for log in 1..=7 {
            let plan = CircleFftPlan::new(log).unwrap();
            let n = plan.domain_size();
            let coeffs: Vec<_> = (0..n)
                .map(|i| theta * F::from_i64(i as i64) + F::ONE)
                .collect();
            let mut weights: Vec<_> = (0..n)
                .map(|i| theta + F::from_i64(i as i64 * i as i64 - 17))
                .collect();
            let mut evals = vec![F::ZERO; n];
            plan.forward_eval_ext(&coeffs, &mut evals).unwrap();
            let expected = dot(&evals, &weights);
            assert!(plan.transpose_ext(&mut weights[..n - 1]).is_err());
            plan.transpose_ext(&mut weights).unwrap();
            assert_eq!(dot(&coeffs, &weights), expected);
        }
    }

    #[test]
    fn transpose_matches_forward_inner_product() {
        check_transpose(Ext12M31::W);
        check_transpose(Ext16M31::from_m31_limbs([M31::TWO; 16]));
    }
}
