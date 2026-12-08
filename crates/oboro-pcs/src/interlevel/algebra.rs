use crate::{wire::VerifyError, CircleFftPlan, CirclePoint};
use oboro_core::{ExtensionField, M31};

fn domain_size<F: ExtensionField>(
    log_domain: u32,
    running: &[F],
    indices: &[usize],
    betas: &[F],
) -> Result<usize, VerifyError> {
    let invalid = VerifyError::InvalidPolicy {
        reason: "invalid interlevel generator geometry",
    };
    if !(1..=30).contains(&log_domain) {
        return Err(invalid);
    }
    let n = 1 << log_domain;
    if !running.len().is_power_of_two()
        || running.len() >= n
        || indices.len() != betas.len()
        || indices.iter().any(|&i| i >= n)
    {
        return Err(invalid);
    }
    Ok(n)
}

/// Prover's full batched weight vector w + Gᵀβ in coefficient order.
pub(super) fn batched_weights<F: ExtensionField>(
    log_domain: u32,
    running: &[F],
    indices: &[usize],
    betas: &[F],
) -> Result<Vec<F>, VerifyError> {
    let n = domain_size(log_domain, running, indices, betas)?;
    let plan = CircleFftPlan::new(log_domain)?;
    let mut weights = vec![F::ZERO; n];
    for (&index, &beta) in indices.iter().zip(betas) {
        weights[index] += beta;
    }
    plan.transpose_ext(&mut weights)?;
    weights.truncate(running.len());
    for (weight, &w) in weights.iter_mut().zip(running) {
        *weight += w;
    }
    Ok(weights)
}

/// Equality basis in ascending Boolean row order. The first challenge is the low bit.
pub fn row_equality<F: ExtensionField>(row_challenges: &[F]) -> Vec<F> {
    let mut eq = vec![F::ONE];
    for &r in row_challenges {
        let half = eq.len();
        eq.resize(2 * half, F::ZERO);
        let (low, high) = eq.split_at_mut(half);
        for (lo, hi) in low.iter_mut().zip(high) {
            *hi = *lo * r;
            *lo -= *hi;
        }
    }
    eq
}

/// Verifier's batched weights at the fixed high (row) bits. The index of
/// column b in row a is a * width + b. Challenges fix the low bit of a first.
pub(super) fn reduced_weights<F: ExtensionField>(
    log_domain: u32,
    running: &[F],
    indices: &[usize],
    betas: &[F],
    row_challenges: &[F],
) -> Result<Vec<F>, VerifyError> {
    domain_size(log_domain, running, indices, betas)?;
    let log_size = running.len().ilog2() as usize;
    if row_challenges.len() > log_size {
        return Err(VerifyError::InvalidPolicy {
            reason: "too many row challenges",
        });
    }
    let log_width = log_size - row_challenges.len();
    let width = 1 << log_width;
    let mut weights = vec![F::ZERO; width];
    for (row, eq) in running
        .chunks_exact(width)
        .zip(row_equality(row_challenges))
    {
        for (dst, &value) in weights.iter_mut().zip(row) {
            *dst += eq * value;
        }
    }

    let generator = CirclePoint::subgroup_generator(log_domain + 1)?;
    let mut low_basis = vec![M31::ONE; width];
    for (&index, &beta) in indices.iter().zip(betas) {
        let point = generator.mul_scalar(2 * index as u64 + 1);
        let mut x = point.x;
        let mut high = beta;
        for bit in 0..log_size {
            let factor = if bit == 0 {
                point.y
            } else {
                let factor = x;
                x = (x * x).double() - M31::ONE;
                factor
            };
            if bit < log_width {
                let half = 1 << bit;
                let (low, upper) = low_basis[..2 * half].split_at_mut(half);
                for (&lo, hi) in low.iter().zip(upper) {
                    *hi = lo * factor;
                }
            } else {
                let r = row_challenges[bit - log_width];
                high *= F::ONE + r.scale_m31(factor - M31::ONE);
            }
        }
        for (dst, &factor) in weights.iter_mut().zip(&low_basis) {
            *dst += high.scale_m31(factor);
        }
    }
    Ok(weights)
}

/// Sum the product of the two row interpolants at 0, 1, and 2.
pub(super) fn row_round<F: ExtensionField>(data: &[F], weights: &[F], width: usize) -> [F; 3] {
    debug_assert_eq!(data.len(), weights.len());
    debug_assert_eq!(data.len() % (2 * width), 0);
    let mut sums = [F::ZERO; 3];
    let (mut c, mut w) = (Vec::with_capacity(width), Vec::with_capacity(width));
    for (pair, w_pair) in data
        .chunks_exact(2 * width)
        .zip(weights.chunks_exact(2 * width))
    {
        let (a, b) = pair.split_at(width);
        let (u, v) = w_pair.split_at(width);
        sums[0] += F::dot(a, u);
        sums[1] += F::dot(b, v);
        // The round polynomial at 2: (2b - a)(2v - u).
        c.clear();
        c.extend(a.iter().zip(b).map(|(&a, &b)| b + b - a));
        w.clear();
        w.extend(u.iter().zip(v).map(|(&u, &v)| v + v - u));
        sums[2] += F::dot(&c, &w);
    }
    sums
}

pub(super) fn fold_rows<F: ExtensionField>(table: &mut Vec<F>, width: usize, challenge: F) {
    debug_assert_eq!(table.len() % (2 * width), 0);
    let half_len = table.len() / 2;
    for row in 0..half_len / width {
        for b in 0..width {
            let i = (2 * row) * width + b;
            table[row * width + b] = table[i] + challenge * (table[i + width] - table[i]);
        }
    }
    table.truncate(half_len);
}

pub(super) fn eval_round<F: ExtensionField>([y0, y1, y2]: [F; 3], r: F) -> F {
    let first = y1 - y0;
    let second = (y2 - y1 - first).halve();
    y0 + r * (first + (r - F::ONE) * second)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circle::eval_circle_coeff_row;
    use oboro_core::{Ext12M31, Ext16M31};

    fn dot<F: ExtensionField>(x: &[F], y: &[F]) -> F {
        x.iter().zip(y).fold(F::ZERO, |s, (&a, &b)| s + a * b)
    }

    fn check<F: ExtensionField>(theta: F) {
        let points = CirclePoint::standard_coset_domain(5).unwrap();
        let indices = [27, 0, 3, 27];
        let betas = [theta, -F::ONE, theta * theta, F::from_i64(7)];
        let running: Vec<_> = (0..16).map(|i| F::from_i64(i * i - 3)).collect();
        let dense: Vec<_> = (0..16)
            .map(|i| {
                let mut unit = [M31::ZERO; 16];
                unit[i] = M31::ONE;
                indices.iter().zip(betas).fold(running[i], |w, (&j, beta)| {
                    w + beta.scale_m31(eval_circle_coeff_row(&unit, 4, points[j]))
                })
            })
            .collect();
        assert_eq!(
            batched_weights(5, &running, &indices, &betas).unwrap(),
            dense
        );
        let challenges = [theta + F::ONE, theta * theta - F::ONE];
        let eq: Vec<_> = (0..4)
            .map(|a| {
                challenges.iter().enumerate().fold(F::ONE, |v, (bit, &r)| {
                    v * if a >> bit & 1 == 1 { r } else { F::ONE - r }
                })
            })
            .collect();
        assert_eq!(row_equality(&challenges), eq);
        let expected: Vec<_> = (0..4)
            .map(|b| (0..4).fold(F::ZERO, |s, a| s + eq[a] * dense[a * 4 + b]))
            .collect();
        assert_eq!(
            reduced_weights(5, &running, &indices, &betas, &challenges).unwrap(),
            expected
        );

        let mut data: Vec<_> = (0..16)
            .map(|i| theta * F::from_i64(i) + F::from_i64(i * i * i))
            .collect();
        let mut weights = dense;
        for r in challenges {
            let ys = row_round(&data, &weights, 4);
            assert_eq!(ys[0] + ys[1], dot(&data, &weights));
            for (i, &y) in ys.iter().enumerate() {
                assert_eq!(eval_round(ys, F::from_i64(i as i64)), y);
            }
            fold_rows(&mut data, 4, r);
            fold_rows(&mut weights, 4, r);
            assert_eq!(eval_round(ys, r), dot(&data, &weights));
        }
        assert_eq!(weights, expected);
    }

    #[test]
    fn two_strided_row_rounds_match_direct_generator_and_mle_in_both_fields() {
        check(Ext12M31::W);
        check(Ext16M31::from_m31_limbs([M31::TWO; 16]));
    }
}
