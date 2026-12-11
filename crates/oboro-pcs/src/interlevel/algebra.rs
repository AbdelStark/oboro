use crate::{wire::VerifyError, CircleFftPlan, CirclePoint};
#[cfg(feature = "simd-sha512")]
use oboro_core::{ExtSlice, ExtSliceMut};
use oboro_core::{ExtensionField, M31};

#[inline]
fn fold_rows_by_weights_fast<F: ExtensionField>(
    running: &[F],
    row_weights: &[F],
    width: usize,
) -> Vec<F> {
    #[cfg(feature = "simd-sha512")]
    {
        let mut out = vec![F::ZERO; width];
        if let (ExtSlice::Ext16(r16), ExtSlice::Ext16(w16), ExtSliceMut::Ext16(o16)) = (
            F::as_ext_slice(running),
            F::as_ext_slice(row_weights),
            F::as_ext_slice_mut(&mut out),
        ) {
            if oboro_sha512_simd::circle_simd::try_fold_rows_by_weights_ext16(r16, w16, width, o16)
            {
                return out;
            }
        }
    }
    F::fold_rows_by_weights(running, row_weights, width)
}

#[inline]
fn row_round_pair_fast<F: ExtensionField>(a: &[F], b: &[F], u: &[F], v: &[F]) -> [F; 3] {
    #[cfg(feature = "simd-sha512")]
    {
        let mut out = [F::ZERO; 3];
        if let (
            ExtSlice::Ext16(a16),
            ExtSlice::Ext16(b16),
            ExtSlice::Ext16(u16),
            ExtSlice::Ext16(v16),
            ExtSliceMut::Ext16(o16),
        ) = (
            F::as_ext_slice(a),
            F::as_ext_slice(b),
            F::as_ext_slice(u),
            F::as_ext_slice(v),
            F::as_ext_slice_mut(&mut out),
        ) {
            if oboro_sha512_simd::circle_simd::try_row_round_pair_ext16(a16, b16, u16, v16, o16) {
                return out;
            }
        }
    }
    F::row_round_pair(a, b, u, v)
}

#[inline]
fn fold_slice_pair_fast<F: ExtensionField>(lo: &mut [F], hi: &[F], challenge: F) {
    #[cfg(feature = "simd-sha512")]
    {
        let ch = [challenge];
        if let (ExtSliceMut::Ext16(l16), ExtSlice::Ext16(h16), ExtSlice::Ext16(c16)) = (
            F::as_ext_slice_mut(lo),
            F::as_ext_slice(hi),
            F::as_ext_slice(&ch),
        ) {
            if oboro_sha512_simd::circle_simd::try_fold_slice_pair_ext16(l16, h16, c16[0]) {
                return;
            }
        }
    }
    F::fold_slice_pair(lo, hi, challenge);
}

#[inline]
fn fold_row_pairs_fast<F: ExtensionField>(table: &mut [F], width: usize, challenge: F) {
    #[cfg(feature = "simd-sha512")]
    {
        let ch = [challenge];
        if let (ExtSliceMut::Ext16(t16), ExtSlice::Ext16(c16)) =
            (F::as_ext_slice_mut(table), F::as_ext_slice(&ch))
        {
            if oboro_sha512_simd::circle_simd::try_fold_row_pairs_ext16(t16, width, c16[0]) {
                return;
            }
        }
    }
    F::fold_row_pairs(table, width, challenge);
}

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
    domain_size(log_domain, running, indices, betas)?;
    let plan = CircleFftPlan::cached(log_domain)?;
    let mut weights = running.to_vec();
    plan.add_transpose_ext_prefix_parallel(indices, betas, &mut weights)?;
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
    let n = domain_size(log_domain, running, indices, betas)?;
    let log_size = running.len().ilog2() as usize;
    if row_challenges.len() > log_size {
        return Err(VerifyError::InvalidPolicy {
            reason: "too many row challenges",
        });
    }
    let log_width = log_size - row_challenges.len();
    let width = 1 << log_width;
    let eq = row_equality(row_challenges);
    let mut weights = fold_rows_by_weights_fast(running, &eq, width);

    let generator = CirclePoint::subgroup_generator(log_domain + 1)?;
    // When direct q * width expansion exceeds sparse-to-dense transpose work, fold
    // only the high row bits per query and evaluate the low-basis sum via prefix transpose.
    if n >= 256 && log_width >= 4 && indices.len().saturating_mul(width) > n {
        let mut highs = Vec::with_capacity(indices.len());
        let high_gen = generator.repeated_double((log_width - 1) as u32);
        let order_mask = (1u64 << (log_domain + 2 - log_width as u32)) - 1;
        for (&index, &beta) in indices.iter().zip(betas) {
            let exp = (2 * index as u64 + 1) & order_mask;
            let mut x = high_gen.mul_scalar(exp).x;
            let mut high = beta;
            for &r in row_challenges {
                high *= F::ONE + r.scale_m31(x - M31::ONE);
                x = (x * x).double() - M31::ONE;
            }
            highs.push(high);
        }
        let plan = CircleFftPlan::cached(log_domain)?;
        plan.add_transpose_ext_prefix_parallel(indices, &highs, &mut weights)?;
        return Ok(weights);
    }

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

#[inline]
fn prover_worker_count(elems: usize, min_per_worker: usize) -> usize {
    if cfg!(miri) || elems < 2 * min_per_worker {
        return 1;
    }
    let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
    avail.min(16).min(elems / min_per_worker).max(1)
}

/// Sum the product of the two row interpolants at 0, 1, and 2.
pub(super) fn row_round<F: ExtensionField>(data: &[F], weights: &[F], width: usize) -> [F; 3] {
    debug_assert_eq!(data.len(), weights.len());
    debug_assert_eq!(data.len() % (2 * width), 0);
    let pairs = data.len() / (2 * width);
    let workers = prover_worker_count(data.len(), 8_192);
    if workers <= 1 {
        let mut sums = [F::ZERO; 3];
        for (pair, w_pair) in data
            .chunks_exact(2 * width)
            .zip(weights.chunks_exact(2 * width))
        {
            let (a, b) = pair.split_at(width);
            let (u, v) = w_pair.split_at(width);
            let part = row_round_pair_fast(a, b, u, v);
            sums[0] += part[0];
            sums[1] += part[1];
            sums[2] += part[2];
        }
        return sums;
    }
    // When few row pairs remain (e.g. final L0 sumcheck rounds with wide rows),
    // parallelize horizontally across `width` chunks as well.
    if pairs < workers && width >= 2048 {
        let col_workers = (workers / pairs.max(1)).max(2).min(width / 1024);
        let col_chunk = width.div_ceil(col_workers);
        let partials: Vec<[F; 3]> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (pair, w_pair) in data
                .chunks_exact(2 * width)
                .zip(weights.chunks_exact(2 * width))
            {
                let (a, b) = pair.split_at(width);
                let (u, v) = w_pair.split_at(width);
                for (((ac, bc), uc), vc) in a
                    .chunks(col_chunk)
                    .zip(b.chunks(col_chunk))
                    .zip(u.chunks(col_chunk))
                    .zip(v.chunks(col_chunk))
                {
                    handles.push(scope.spawn(move || row_round_pair_fast(ac, bc, uc, vc)));
                }
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut sums = [F::ZERO; 3];
        for p in partials {
            sums[0] += p[0];
            sums[1] += p[1];
            sums[2] += p[2];
        }
        return sums;
    }
    let pairs_per_worker = pairs.div_ceil(workers);
    let chunk_elems = pairs_per_worker * 2 * width;
    let partials: Vec<[F; 3]> = std::thread::scope(|scope| {
        let handles: Vec<_> = data
            .chunks(chunk_elems)
            .zip(weights.chunks(chunk_elems))
            .map(|(d_chunk, w_chunk)| {
                scope.spawn(move || {
                    let mut sums = [F::ZERO; 3];
                    for (pair, w_pair) in d_chunk
                        .chunks_exact(2 * width)
                        .zip(w_chunk.chunks_exact(2 * width))
                    {
                        let (a, b) = pair.split_at(width);
                        let (u, v) = w_pair.split_at(width);
                        let part = row_round_pair_fast(a, b, u, v);
                        sums[0] += part[0];
                        sums[1] += part[1];
                        sums[2] += part[2];
                    }
                    sums
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    let mut sums = [F::ZERO; 3];
    for p in partials {
        sums[0] += p[0];
        sums[1] += p[1];
        sums[2] += p[2];
    }
    sums
}

pub(super) fn fold_rows<F: ExtensionField>(table: &mut Vec<F>, width: usize, challenge: F) {
    debug_assert_eq!(table.len() % (2 * width), 0);
    let half_len = table.len() / 2;
    let pairs = table.len() / (2 * width);
    let workers = prover_worker_count(table.len(), 8_192);
    if workers <= 1 {
        fold_row_pairs_fast(table, width, challenge);
        table.truncate(half_len);
        return;
    }
    if pairs < workers && width >= 2048 {
        let col_workers = (workers / pairs.max(1)).max(2).min(width / 1024);
        let col_chunk = width.div_ceil(col_workers);
        std::thread::scope(|scope| {
            for pair in table.chunks_exact_mut(2 * width) {
                let (a, b) = pair.split_at_mut(width);
                for (ac, bc) in a.chunks_mut(col_chunk).zip(b.chunks(col_chunk)) {
                    scope.spawn(move || {
                        fold_slice_pair_fast(ac, bc, challenge);
                    });
                }
            }
        });
        for p in 1..pairs {
            table.copy_within(2 * p * width..2 * p * width + width, p * width);
        }
        table.truncate(half_len);
        return;
    }
    let pairs_per_worker = pairs.div_ceil(workers);
    let chunk_elems = pairs_per_worker * 2 * width;
    std::thread::scope(|scope| {
        for chunk in table.chunks_mut(chunk_elems) {
            scope.spawn(move || {
                fold_row_pairs_fast(chunk, width, challenge);
            });
        }
    });
    // Compact each worker's folded front half contiguously into table[..half_len].
    let mut dst = chunk_elems / 2;
    let mut src = chunk_elems;
    while src < table.len() {
        let len = (table.len() - src).min(chunk_elems) / 2;
        table.copy_within(src..src + len, dst);
        dst += len;
        src += chunk_elems;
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

    fn check_reduced_weights_fft_path<F: ExtensionField>(theta: F) {
        // Trigger the FFT prefix-transpose branch (`n >= 256 && log_width >= 4 && q * width > n`)
        // and verify exact agreement against folding `batched_weights` directly.
        for (log_domain, log_size, row_bits) in [(8u32, 7usize, 2usize), (10, 8, 4), (12, 10, 4)] {
            let n = 1usize << log_domain;
            let size = 1usize << log_size;
            let width = 1usize << (log_size - row_bits);
            let q = (n / width) + 9;
            let mut cur = theta + F::ONE;
            let running: Vec<_> = (0..size)
                .map(|_| {
                    cur = cur * theta + F::from_i64(3);
                    cur
                })
                .collect();
            let mut indices: Vec<_> = (0..q).map(|i| (i * 53 + 11) & (n - 1)).collect();
            let mut betas: Vec<_> = (0..q)
                .map(|_| {
                    cur = cur * theta - F::ONE;
                    cur
                })
                .collect();
            // Include duplicate query index.
            indices.push(indices[0]);
            betas.push(theta);
            let challenges: Vec<_> = (0..row_bits)
                .map(|b| theta.pow((b + 2) as u64) + F::from_i64(b as i64 - 1))
                .collect();

            let mut folded = batched_weights(log_domain, &running, &indices, &betas).unwrap();
            for &r in &challenges {
                fold_rows(&mut folded, width, r);
            }
            let got = reduced_weights(log_domain, &running, &indices, &betas, &challenges).unwrap();
            assert_eq!(
                got, folded,
                "reduced_weights FFT path mismatch log_domain={log_domain} log_size={log_size} row_bits={row_bits}"
            );
        }
    }

    #[test]
    fn reduced_weights_fft_prefix_path_matches_folded_batched_weights() {
        check_reduced_weights_fft_path(Ext12M31::W);
        check_reduced_weights_fft_path(Ext16M31::from_m31_limbs([M31::TWO; 16]));
    }

    fn check_parallel_row_round_and_fold<F: ExtensionField>(theta: F) {
        // Cover both horizontal parallelism (`pairs < workers && width >= 2048`)
        // and vertical parallelism (`pairs >= workers`) with compaction.
        for (pairs, width) in [(1usize, 4096usize), (2, 4096), (32, 512)] {
            let total = pairs * 2 * width;
            let mut cur = theta + F::ONE;
            let data: Vec<F> = (0..total)
                .map(|_| {
                    cur = cur * theta + F::from_i64(5);
                    cur
                })
                .collect();
            let weights: Vec<F> = (0..total)
                .map(|_| {
                    cur = cur * theta - F::from_i64(3);
                    cur
                })
                .collect();
            let got_round = row_round(&data, &weights, width);
            let mut expected_round = [F::ZERO; 3];
            for (pair, w_pair) in data
                .chunks_exact(2 * width)
                .zip(weights.chunks_exact(2 * width))
            {
                let (a, b) = pair.split_at(width);
                let (u, v) = w_pair.split_at(width);
                let part = row_round_pair_fast(a, b, u, v);
                expected_round[0] += part[0];
                expected_round[1] += part[1];
                expected_round[2] += part[2];
            }
            assert_eq!(
                got_round, expected_round,
                "row_round mismatch pairs={pairs} width={width}"
            );

            let challenge = theta.pow(7) + F::ONE;
            let mut got_fold = data.clone();
            fold_rows(&mut got_fold, width, challenge);
            let mut expected_fold = data;
            let half = expected_fold.len() / 2;
            F::fold_row_pairs(&mut expected_fold, width, challenge);
            expected_fold.truncate(half);
            assert_eq!(
                got_fold, expected_fold,
                "fold_rows mismatch pairs={pairs} width={width}"
            );
        }
    }

    #[test]
    fn parallel_row_round_and_fold_rows_match_scalar_modes() {
        check_parallel_row_round_and_fold(Ext12M31::W);
        check_parallel_row_round_and_fold(Ext16M31::from_m31_limbs([M31::TWO; 16]));
    }
}
