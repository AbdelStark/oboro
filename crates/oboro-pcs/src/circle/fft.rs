//! Radix-2 transforms for the coefficient basis `1, y, x, xy, ...`.

use super::{CircleError, CirclePoint};
use core::ops::{Add, Sub};
use oboro_core::{ExtensionField, M31};
use std::sync::{Arc, OnceLock};

const MAX_CACHED_LOG_DOMAIN: usize = 23;
const M31_CACHE_BLOCK: usize = 4096;
const M31_X8_CACHE_BLOCK: usize = 1024;
const EXT_CACHE_BLOCK: usize = 512;
const EXT_L2_CHUNK: usize = 4096;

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

    /// Return a cached plan for `log_domain <= 23` or build a fresh one above that.
    pub fn cached(log_domain: u32) -> Result<Arc<Self>, CircleError> {
        if !(1..=30).contains(&log_domain) {
            return Err(CircleError::InvalidFftLogDomain { log_domain });
        }
        let idx = log_domain as usize;
        if idx > MAX_CACHED_LOG_DOMAIN {
            return Ok(Arc::new(Self::new(log_domain)?));
        }
        static CACHE: [OnceLock<Arc<CircleFftPlan>>; MAX_CACHED_LOG_DOMAIN + 1] =
            [const { OnceLock::new() }; MAX_CACHED_LOG_DOMAIN + 1];
        if let Some(plan) = CACHE[idx].get() {
            return Ok(Arc::clone(plan));
        }
        let built = Arc::new(Self::new(log_domain)?);
        Ok(Arc::clone(CACHE[idx].get_or_init(|| built)))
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
    /// Uses forward-stride butterflies so LLVM vectorizes adjacent M31 elements,
    /// and skips initial zero-butterfly stages when trailing coefficients are zero.
    pub fn forward_eval_m31(
        &self,
        coeffs: &[M31],
        out_evals: &mut [M31],
    ) -> Result<(), CircleError> {
        let n = self.domain_size();
        if out_evals.len() != n || coeffs.len() > n {
            return Err(CircleError::FftLengthMismatch {
                domain_size: n,
                input: coeffs.len(),
                output: out_evals.len(),
            });
        }
        // Trim trailing zeros so blowup-2/blowup-4 rows skip zero-padded scatter & early stages.
        let active = coeffs
            .iter()
            .rposition(|&c| c != M31::ZERO)
            .map_or(0, |i| i + 1);
        out_evals.fill(M31::ZERO);
        if active == 0 {
            return Ok(());
        }
        let start_half = if active <= n / 4 && n >= 4 {
            // Every nonzero lands at 4*k; stages half=1 and half=2 replicate c to [c, c, c, c].
            for (index, &c) in coeffs[..active].iter().enumerate() {
                let dst = self.reverse_index(index);
                out_evals[dst] = c;
                out_evals[dst + 1] = c;
                out_evals[dst + 2] = c;
                out_evals[dst + 3] = c;
            }
            4
        } else if active <= n / 2 && n >= 2 {
            // Every nonzero lands at 2*k; stage half=1 replicates c to [c, c].
            for (index, &c) in coeffs[..active].iter().enumerate() {
                let dst = self.reverse_index(index);
                out_evals[dst] = c;
                out_evals[dst + 1] = c;
            }
            2
        } else {
            for (index, &c) in coeffs[..active].iter().enumerate() {
                out_evals[self.reverse_index(index)] = c;
            }
            1
        };

        let block = M31_CACHE_BLOCK.min(n);
        if start_half < block {
            for chunk in out_evals.chunks_exact_mut(block) {
                let mut half = start_half;
                while half < block {
                    let twiddles = &self.twiddles[half - 1..2 * half - 1];
                    forward_stage_m31(chunk, half, twiddles);
                    half *= 2;
                }
            }
        }
        let mut half = block.max(start_half);
        while half < n {
            let twiddles = &self.twiddles[half - 1..2 * half - 1];
            forward_stage_m31(out_evals, half, twiddles);
            half *= 2;
        }
        Ok(())
    }

    /// Evaluate eight equal-length base-field rows in place using packed `[M31; 8]`
    /// butterflies so every stage vectorizes across all eight lanes.
    pub fn forward_eval_m31_batch8(&self, rows: &mut [M31]) -> Result<(), CircleError> {
        let n = self.domain_size();
        if rows.len() != 8 * n {
            return Err(CircleError::FftLengthMismatch {
                domain_size: n,
                input: rows.len(),
                output: 8 * n,
            });
        }
        let mut max_active = 0usize;
        for row in rows.chunks_exact(n) {
            if let Some(last) = row.iter().rposition(|&c| c != M31::ZERO) {
                max_active = max_active.max(last + 1);
            }
        }
        if max_active == 0 {
            return Ok(());
        }
        let mut packed = vec![[M31::ZERO; 8]; n];
        let start_half = if max_active <= n / 4 && n >= 4 {
            for idx in 0..max_active {
                let v = core::array::from_fn(|r| rows[r * n + idx]);
                let dst = self.reverse_index(idx);
                packed[dst] = v;
                packed[dst + 1] = v;
                packed[dst + 2] = v;
                packed[dst + 3] = v;
            }
            4
        } else if max_active <= n / 2 && n >= 2 {
            for idx in 0..max_active {
                let v = core::array::from_fn(|r| rows[r * n + idx]);
                let dst = self.reverse_index(idx);
                packed[dst] = v;
                packed[dst + 1] = v;
            }
            2
        } else {
            for idx in 0..max_active {
                let v = core::array::from_fn(|r| rows[r * n + idx]);
                packed[self.reverse_index(idx)] = v;
            }
            1
        };

        let block = M31_X8_CACHE_BLOCK.min(n);
        if start_half < block {
            for chunk in packed.chunks_exact_mut(block) {
                let mut half = start_half;
                while half < block {
                    let twiddles = &self.twiddles[half - 1..2 * half - 1];
                    forward_stage_m31_x8(chunk, half, twiddles);
                    half *= 2;
                }
            }
        }
        let mut half = block.max(start_half);
        while half < n {
            let twiddles = &self.twiddles[half - 1..2 * half - 1];
            forward_stage_m31_x8(&mut packed, half, twiddles);
            half *= 2;
        }
        for (col_block, chunk) in packed.chunks(64).enumerate() {
            let base = col_block * 64;
            for r in 0..8 {
                let dst = &mut rows[r * n + base..r * n + base + chunk.len()];
                for (slot, lane) in dst.iter_mut().zip(chunk) {
                    *slot = lane[r];
                }
            }
        }
        Ok(())
    }

    /// Evaluate a coefficient row from either challenge field. Each butterfly
    /// scales the odd term by a base-field twiddle.
    pub fn forward_eval_ext<F: ExtensionField>(
        &self,
        coeffs: &[F],
        out_evals: &mut [F],
    ) -> Result<(), CircleError> {
        self.forward(coeffs, out_evals, F::ZERO, EXT_CACHE_BLOCK, F::scale_m31)
    }

    fn forward<T: Copy + Add<Output = T> + Sub<Output = T>>(
        &self,
        coeffs: &[T],
        out: &mut [T],
        zero: T,
        cache_block: usize,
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
        // When `coeffs` occupies at most n/4 (or n/2) entries, stages half=1,2 (or
        // half=1) only combine each coefficient with zero, reducing to replication.
        let active_len = coeffs.len();
        let start_half = if active_len <= n / 4 && n >= 4 {
            if active_len < n / 4 {
                out.fill(zero);
            }
            for (index, &coefficient) in coeffs.iter().enumerate() {
                let dst = self.reverse_index(index);
                out[dst] = coefficient;
                out[dst + 1] = coefficient;
                out[dst + 2] = coefficient;
                out[dst + 3] = coefficient;
            }
            4
        } else if active_len <= n / 2 && n >= 2 {
            if active_len < n / 2 {
                out.fill(zero);
            }
            for (index, &coefficient) in coeffs.iter().enumerate() {
                let dst = self.reverse_index(index);
                out[dst] = coefficient;
                out[dst + 1] = coefficient;
            }
            2
        } else {
            if active_len < n {
                out.fill(zero);
            }
            for (index, &coefficient) in coeffs.iter().enumerate() {
                out[self.reverse_index(index)] = coefficient;
            }
            1
        };
        let block = cache_block.min(n);
        if start_half < block {
            for chunk in out.chunks_exact_mut(block) {
                let mut half = start_half;
                while half < block {
                    let twiddles = &self.twiddles[half - 1..2 * half - 1];
                    forward_stage(chunk, half, twiddles, &scale);
                    half *= 2;
                }
            }
        }
        let mut half = block.max(start_half);
        while half < n {
            let twiddles = &self.twiddles[half - 1..2 * half - 1];
            forward_stage(out, half, twiddles, &scale);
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
        let block = M31_CACHE_BLOCK.min(n);
        let mut half = n / 2;
        while half >= block {
            let twiddles = &self.inverse_twiddles[half - 1..2 * half - 1];
            inverse_stage_m31(out_coeffs, half, twiddles);
            half /= 2;
        }
        if half != 0 {
            let start_half = half;
            for chunk in out_coeffs.chunks_exact_mut(block) {
                let mut h = start_half;
                while h != 0 {
                    let twiddles = &self.inverse_twiddles[h - 1..2 * h - 1];
                    inverse_stage_m31(chunk, h, twiddles);
                    h /= 2;
                }
            }
        }
        for i in 0..n {
            let reversed = self.reverse_index(i);
            if i < reversed {
                out_coeffs.swap(i, reversed);
            }
        }
        Ok(())
    }

    /// Apply the transpose of the forward generator to weights in canonical domain order.
    #[cfg(test)]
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
        self.reverse_stages(values, &self.twiddles, EXT_CACHE_BLOCK, |u, v, t| {
            (u + v, (u - v).scale_m31(t))
        });
        Ok(())
    }

    /// Add the first `prefix_len` entries of `G^T * sparse(indices, values)` into `out`.
    /// Exploits sparsity in the top stages and skips the final `log(n / prefix_len)`
    /// twiddle stages by summing each `n / prefix_len`-sized group directly.
    pub(crate) fn add_transpose_ext_prefix<F: ExtensionField>(
        &self,
        indices: &[usize],
        values: &[F],
        out: &mut [F],
    ) -> Result<(), CircleError> {
        self.add_transpose_ext_prefix_inner(indices, values, out, false)
    }

    /// Prover-only parallel variant of [`Self::add_transpose_ext_prefix`].
    /// Parallelizes the independent L2-chunk / cache-block butterfly stages across
    /// worker threads without altering verifier single-threaded replay paths.
    pub(crate) fn add_transpose_ext_prefix_parallel<F: ExtensionField>(
        &self,
        indices: &[usize],
        values: &[F],
        out: &mut [F],
    ) -> Result<(), CircleError> {
        self.add_transpose_ext_prefix_inner(indices, values, out, true)
    }

    fn add_transpose_ext_prefix_inner<F: ExtensionField>(
        &self,
        indices: &[usize],
        values: &[F],
        out: &mut [F],
        parallel: bool,
    ) -> Result<(), CircleError> {
        let n = self.domain_size();
        let prefix_len = out.len();
        if indices.len() != values.len()
            || !prefix_len.is_power_of_two()
            || prefix_len > n
            || indices.iter().any(|&i| i >= n)
        {
            return Err(CircleError::FftLengthMismatch {
                domain_size: n,
                input: indices.len(),
                output: prefix_len,
            });
        }
        let mut entries: Vec<(usize, F)> = indices
            .iter()
            .zip(values)
            .filter_map(|(&idx, &val)| (val != F::ZERO).then_some((idx, val)))
            .collect();
        if entries.is_empty() {
            return Ok(());
        }
        entries.sort_unstable_by_key(|&(idx, _)| idx);
        let mut write = 0usize;
        for read in 0..entries.len() {
            let (idx, val) = entries[read];
            if write > 0 && entries[write - 1].0 == idx {
                entries[write - 1].1 += val;
            } else {
                entries[write] = (idx, val);
                write += 1;
            }
        }
        entries.truncate(write);
        entries.retain(|&(_, val)| val != F::ZERO);
        if entries.is_empty() {
            return Ok(());
        }

        let group_size = n / prefix_len;
        let log_prefix = prefix_len.trailing_zeros();
        let l2_chunk = EXT_L2_CHUNK.min(n).max(2 * group_size);
        let mut half = n / 2;
        let mut next = Vec::new();
        let mut right_buf = Vec::new();

        // Keep top stages sparse until either the subproblems fit in one L2 chunk
        // (`2 * half <= l2_chunk`) or occupancy exceeds 1/2 of the domain.
        while half >= group_size && 2 * half > l2_chunk && entries.len().saturating_mul(2) < n {
            let span = 2 * half;
            let mask = span - 1;
            let twiddles = &self.twiddles[half - 1..span - 1];
            next.clear();
            next.reserve(entries.len().saturating_mul(2).min(n));

            let mut cursor = 0;
            while cursor < entries.len() {
                let base = entries[cursor].0 & !mask;
                let mut end = cursor + 1;
                while end < entries.len() && (entries[end].0 & !mask) == base {
                    end += 1;
                }
                let group = &entries[cursor..end];
                let split = group.partition_point(|&(idx, _)| (idx & mask) < half);
                let (left_slice, right_slice) = group.split_at(split);
                right_buf.clear();

                let mut li = 0;
                let mut ri = right_slice.len();
                while li < left_slice.len() && ri > 0 {
                    let lj = left_slice[li].0 & mask;
                    let rj = mask ^ (right_slice[ri - 1].0 & mask);
                    if lj < rj {
                        let u = left_slice[li].1;
                        next.push((base + lj, u));
                        right_buf.push((base + half + lj, u.scale_m31(twiddles[lj])));
                        li += 1;
                    } else if rj < lj {
                        let v = right_slice[ri - 1].1;
                        next.push((base + rj, v));
                        right_buf.push((base + half + rj, (-v).scale_m31(twiddles[rj])));
                        ri -= 1;
                    } else {
                        let u = left_slice[li].1;
                        let v = right_slice[ri - 1].1;
                        next.push((base + lj, u + v));
                        right_buf.push((base + half + lj, (u - v).scale_m31(twiddles[lj])));
                        li += 1;
                        ri -= 1;
                    }
                }
                while li < left_slice.len() {
                    let lj = left_slice[li].0 & mask;
                    let u = left_slice[li].1;
                    next.push((base + lj, u));
                    right_buf.push((base + half + lj, u.scale_m31(twiddles[lj])));
                    li += 1;
                }
                while ri > 0 {
                    let rj = mask ^ (right_slice[ri - 1].0 & mask);
                    let v = right_slice[ri - 1].1;
                    next.push((base + rj, v));
                    right_buf.push((base + half + rj, (-v).scale_m31(twiddles[rj])));
                    ri -= 1;
                }
                next.extend_from_slice(&right_buf);
                cursor = end;
            }
            core::mem::swap(&mut entries, &mut next);
            half /= 2;
        }

        let rev_prefix = |g: usize| -> usize {
            if log_prefix == 0 {
                0
            } else {
                g.reverse_bits() >> (usize::BITS - log_prefix)
            }
        };

        if half < group_size {
            for (idx, val) in entries {
                out[rev_prefix(idx / group_size)] += val;
            }
            return Ok(());
        }

        let butterfly = |u: F, v: F, t: M31| (u + v, (u - v).scale_m31(t));
        // When remaining stages fit inside `l2_chunk`, process each independent chunk
        // in an L2-resident buffer (zero 32 MiB allocation!). Prover paths parallelize
        // across disjoint L2 chunks when enough chunks are active.
        if 2 * half <= l2_chunk {
            let chunk_mask = l2_chunk - 1;
            let l1_block = EXT_CACHE_BLOCK.min(l2_chunk).max(2 * group_size);
            let mut spans: Vec<(usize, usize, usize)> = Vec::new();
            let mut cursor = 0;
            while cursor < entries.len() {
                let base = entries[cursor].0 & !chunk_mask;
                let mut end = cursor + 1;
                while end < entries.len() && (entries[end].0 & !chunk_mask) == base {
                    end += 1;
                }
                spans.push((base, cursor, end));
                cursor = end;
            }
            let workers = if !parallel || cfg!(miri) || spans.len() < 4 || l2_chunk < 512 {
                1
            } else {
                std::thread::available_parallelism()
                    .map_or(1, |t| t.get())
                    .min(16)
                    .min(spans.len() / 2)
                    .max(1)
            };
            if workers <= 1 {
                let mut buf = vec![F::ZERO; l2_chunk];
                for &(base, start, end) in &spans {
                    buf.fill(F::ZERO);
                    for &(idx, val) in &entries[start..end] {
                        buf[idx & chunk_mask] = val;
                    }
                    let mut h = half;
                    while h >= l1_block {
                        let twiddles = &self.twiddles[h - 1..2 * h - 1];
                        reverse_stage(&mut buf, h, twiddles, &butterfly);
                        h /= 2;
                    }
                    if h >= group_size {
                        let start_h = h;
                        for sub in buf.chunks_exact_mut(l1_block) {
                            let mut sh = start_h;
                            while sh >= group_size {
                                let twiddles = &self.twiddles[sh - 1..2 * sh - 1];
                                reverse_stage(sub, sh, twiddles, &butterfly);
                                sh /= 2;
                            }
                        }
                    }
                    let base_g = base / group_size;
                    if group_size == 1 {
                        for (local_g, &val) in buf.iter().enumerate() {
                            out[rev_prefix(base_g + local_g)] += val;
                        }
                    } else {
                        for (local_g, chunk) in buf.chunks_exact(group_size).enumerate() {
                            let sum = chunk.iter().fold(F::ZERO, |acc, &v| acc + v);
                            out[rev_prefix(base_g + local_g)] += sum;
                        }
                    }
                }
            } else {
                let entries_ref = &entries;
                let twiddles_all = &self.twiddles;
                let chunk_g = l2_chunk / group_size;
                let spans_per_worker = spans.len().div_ceil(workers);
                let worker_results: Vec<Vec<(usize, Vec<F>)>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = spans
                        .chunks(spans_per_worker)
                        .map(|span_slice| {
                            scope.spawn(move || {
                                let mut buf = vec![F::ZERO; l2_chunk];
                                let mut local = Vec::with_capacity(span_slice.len());
                                for &(base, start, end) in span_slice {
                                    buf.fill(F::ZERO);
                                    for &(idx, val) in &entries_ref[start..end] {
                                        buf[idx & chunk_mask] = val;
                                    }
                                    let mut h = half;
                                    while h >= l1_block {
                                        let twiddles = &twiddles_all[h - 1..2 * h - 1];
                                        reverse_stage(&mut buf, h, twiddles, &butterfly);
                                        h /= 2;
                                    }
                                    if h >= group_size {
                                        let start_h = h;
                                        for sub in buf.chunks_exact_mut(l1_block) {
                                            let mut sh = start_h;
                                            while sh >= group_size {
                                                let twiddles = &twiddles_all[sh - 1..2 * sh - 1];
                                                reverse_stage(sub, sh, twiddles, &butterfly);
                                                sh /= 2;
                                            }
                                        }
                                    }
                                    let reduced = if group_size == 1 {
                                        buf.clone()
                                    } else {
                                        let mut sums = Vec::with_capacity(chunk_g);
                                        for chunk in buf.chunks_exact(group_size) {
                                            sums.push(
                                                chunk.iter().fold(F::ZERO, |acc, &v| acc + v),
                                            );
                                        }
                                        sums
                                    };
                                    local.push((base / group_size, reduced));
                                }
                                local
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                        .collect()
                });
                for batch in worker_results {
                    for (base_g, reduced) in batch {
                        for (local_g, val) in reduced.into_iter().enumerate() {
                            out[rev_prefix(base_g + local_g)] += val;
                        }
                    }
                }
            }
            return Ok(());
        }

        let mut dense = vec![F::ZERO; n];
        for (idx, val) in entries {
            dense[idx] = val;
        }
        let block = EXT_CACHE_BLOCK.min(n).max(2 * group_size);
        let dense_workers = if !parallel || cfg!(miri) || n < 8_192 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |t| t.get())
                .min(16)
        };
        while half >= block {
            let twiddles = &self.twiddles[half - 1..2 * half - 1];
            let groups = n / (2 * half);
            if dense_workers > 1 && groups >= 2 {
                let w = dense_workers.min(groups);
                let g_per = groups.div_ceil(w);
                std::thread::scope(|scope| {
                    for sub in dense.chunks_mut(g_per * 2 * half) {
                        scope.spawn(move || reverse_stage(sub, half, twiddles, &butterfly));
                    }
                });
            } else {
                reverse_stage(&mut dense, half, twiddles, &butterfly);
            }
            half /= 2;
        }
        if half >= group_size {
            let start_half = half;
            let num_blocks = n / block;
            if dense_workers > 1 && num_blocks >= 4 {
                let w = dense_workers.min(num_blocks / 2).max(1);
                let b_per = num_blocks.div_ceil(w);
                let twiddles_all = &self.twiddles;
                std::thread::scope(|scope| {
                    for sub in dense.chunks_mut(b_per * block) {
                        scope.spawn(move || {
                            for chunk in sub.chunks_exact_mut(block) {
                                let mut h = start_half;
                                while h >= group_size {
                                    let twiddles = &twiddles_all[h - 1..2 * h - 1];
                                    reverse_stage(chunk, h, twiddles, &butterfly);
                                    h /= 2;
                                }
                            }
                        });
                    }
                });
            } else {
                for chunk in dense.chunks_exact_mut(block) {
                    let mut h = start_half;
                    while h >= group_size {
                        let twiddles = &self.twiddles[h - 1..2 * h - 1];
                        reverse_stage(chunk, h, twiddles, &butterfly);
                        h /= 2;
                    }
                }
            }
        }
        if group_size == 1 {
            for (g, &val) in dense.iter().enumerate() {
                out[rev_prefix(g)] += val;
            }
        } else {
            for (g, chunk) in dense.chunks_exact(group_size).enumerate() {
                let sum = chunk.iter().fold(F::ZERO, |acc, &v| acc + v);
                out[rev_prefix(g)] += sum;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn reverse_stages<T: Copy>(
        &self,
        values: &mut [T],
        factors: &[M31],
        cache_block: usize,
        butterfly: impl Fn(T, T, M31) -> (T, T),
    ) {
        let n = self.domain_size();
        let block = cache_block.min(n);
        let mut half = n / 2;
        while half >= block {
            let twiddles = &factors[half - 1..2 * half - 1];
            reverse_stage(values, half, twiddles, &butterfly);
            half /= 2;
        }
        let start_half = half;
        if start_half != 0 {
            for chunk in values.chunks_exact_mut(block) {
                let mut h = start_half;
                while h != 0 {
                    let twiddles = &factors[h - 1..2 * h - 1];
                    reverse_stage(chunk, h, twiddles, &butterfly);
                    h /= 2;
                }
            }
        }
        for i in 0..n {
            let reversed = self.reverse_index(i);
            if i < reversed {
                values.swap(i, reversed);
            }
        }
    }

    #[inline]
    fn reverse_index(&self, index: usize) -> usize {
        index.reverse_bits() >> (usize::BITS - self.log_domain)
    }
}

#[inline]
fn forward_stage_m31(values: &mut [M31], half: usize, twiddles: &[M31]) {
    for group in values.chunks_exact_mut(2 * half) {
        let (left, right) = group.split_at_mut(half);
        for ((a, b), &t) in left.iter_mut().zip(right.iter_mut()).zip(twiddles) {
            let even = *a;
            let odd = *b * t;
            *a = even + odd;
            *b = even - odd;
        }
        right.reverse();
    }
}

#[inline]
fn inverse_stage_m31(values: &mut [M31], half: usize, twiddles: &[M31]) {
    for group in values.chunks_exact_mut(2 * half) {
        let (left, right) = group.split_at_mut(half);
        right.reverse();
        for ((a, b), &t) in left.iter_mut().zip(right.iter_mut()).zip(twiddles) {
            let u = *a;
            let v = *b;
            *a = (u + v).halve();
            *b = (u - v).halve() * t;
        }
    }
}

#[inline]
fn add_x8(a: [M31; 8], b: [M31; 8]) -> [M31; 8] {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
        a[6] + b[6],
        a[7] + b[7],
    ]
}

#[inline]
fn sub_x8(a: [M31; 8], b: [M31; 8]) -> [M31; 8] {
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
        a[6] - b[6],
        a[7] - b[7],
    ]
}

#[inline]
fn scale_x8(a: [M31; 8], t: M31) -> [M31; 8] {
    [
        a[0] * t,
        a[1] * t,
        a[2] * t,
        a[3] * t,
        a[4] * t,
        a[5] * t,
        a[6] * t,
        a[7] * t,
    ]
}

#[inline]
fn forward_stage_m31_x8(values: &mut [[M31; 8]], half: usize, twiddles: &[M31]) {
    if half == 1 {
        let t = twiddles[0];
        for pair in values.chunks_exact_mut(2) {
            let even = pair[0];
            let odd = scale_x8(pair[1], t);
            pair[0] = add_x8(even, odd);
            pair[1] = sub_x8(even, odd);
        }
        return;
    }
    let quarter = half / 2;
    for group in values.chunks_exact_mut(2 * half) {
        let (left, right) = group.split_at_mut(half);
        let (left_lo, left_hi) = left.split_at_mut(quarter);
        let (right_lo, right_hi) = right.split_at_mut(quarter);
        let (tw_lo, tw_hi) = twiddles.split_at(quarter);
        for j in 0..quarter {
            let k = quarter - 1 - j;
            let l0 = left_lo[j];
            let r0 = scale_x8(right_lo[j], tw_lo[j]);
            let l1 = left_hi[k];
            let r1 = scale_x8(right_hi[k], tw_hi[k]);
            left_lo[j] = add_x8(l0, r0);
            left_hi[k] = add_x8(l1, r1);
            right_lo[j] = sub_x8(l1, r1);
            right_hi[k] = sub_x8(l0, r0);
        }
    }
}

#[inline]
fn forward_stage<T: Copy + Add<Output = T> + Sub<Output = T>>(
    values: &mut [T],
    half: usize,
    twiddles: &[M31],
    scale: &impl Fn(T, M31) -> T,
) {
    if half == 1 {
        let t = twiddles[0];
        for pair in values.chunks_exact_mut(2) {
            let even = pair[0];
            let odd = scale(pair[1], t);
            pair[0] = even + odd;
            pair[1] = even - odd;
        }
        return;
    }
    let quarter = half / 2;
    for group in values.chunks_exact_mut(2 * half) {
        let (left, right) = group.split_at_mut(half);
        let (left_lo, left_hi) = left.split_at_mut(quarter);
        let (right_lo, right_hi) = right.split_at_mut(quarter);
        let (tw_lo, tw_hi) = twiddles.split_at(quarter);
        for j in 0..quarter {
            let k = quarter - 1 - j;
            let l0 = left_lo[j];
            let r0 = scale(right_lo[j], tw_lo[j]);
            let l1 = left_hi[k];
            let r1 = scale(right_hi[k], tw_hi[k]);
            left_lo[j] = l0 + r0;
            left_hi[k] = l1 + r1;
            right_lo[j] = l1 - r1;
            right_hi[k] = l0 - r0;
        }
    }
}

#[inline]
fn reverse_stage<T: Copy>(
    values: &mut [T],
    half: usize,
    twiddles: &[M31],
    butterfly: &impl Fn(T, T, M31) -> (T, T),
) {
    if half == 1 {
        let t = twiddles[0];
        for pair in values.chunks_exact_mut(2) {
            let (a, b) = butterfly(pair[0], pair[1], t);
            pair[0] = a;
            pair[1] = b;
        }
        return;
    }
    let quarter = half / 2;
    for group in values.chunks_exact_mut(2 * half) {
        let (left, right) = group.split_at_mut(half);
        let (left_lo, left_hi) = left.split_at_mut(quarter);
        let (right_lo, right_hi) = right.split_at_mut(quarter);
        let (tw_lo, tw_hi) = twiddles.split_at(quarter);
        for j in 0..quarter {
            let k = quarter - 1 - j;
            let l0 = left_lo[j];
            let l1 = left_hi[k];
            let r0 = right_lo[j];
            let r1 = right_hi[k];
            let (nl0, nr0) = butterfly(l0, r1, tw_lo[j]);
            let (nl1, nr1) = butterfly(l1, r0, tw_hi[k]);
            left_lo[j] = nl0;
            left_hi[k] = nl1;
            right_lo[j] = nr0;
            right_hi[k] = nr1;
        }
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

    #[test]
    fn forward_m31_batch8_and_zero_tail_paths_match_scalar() {
        for log in 1..=10 {
            let plan = CircleFftPlan::cached(log).unwrap();
            let n = plan.domain_size();
            let mut active_lens = vec![0, 1, n];
            if n >= 2 {
                active_lens.push(n / 2);
            }
            if n >= 4 {
                active_lens.push(n / 4);
                active_lens.push(n / 4 + 1);
            }
            for active in active_lens {
                let mut rows = vec![M31::ZERO; 8 * n];
                let mut expected = vec![M31::ZERO; 8 * n];
                for r in 0..8 {
                    let lim = if r == 7 && active > 0 {
                        active
                    } else {
                        active.min(r * 13 + 1)
                    };
                    for i in 0..lim {
                        rows[r * n + i] = M31::new(((r + 1) * 997 + i * 31 + 7) as u32);
                    }
                    plan.forward_eval_m31(&rows[r * n..r * n + n], &mut expected[r * n..r * n + n])
                        .unwrap();
                }
                plan.forward_eval_m31_batch8(&mut rows).unwrap();
                assert_eq!(rows, expected, "batch8 log={log} active={active}");
            }
        }
        // Exercise forward_eval_ext across n/4, n/2, and full coefficient lengths.
        for log in 2..=6 {
            let plan = CircleFftPlan::cached(log).unwrap();
            let n = plan.domain_size();
            for active in [1, n / 4, n / 4 - 1, n / 2, n / 2 - 1, n] {
                if active == 0 {
                    continue;
                }
                let coeffs: Vec<_> = (0..active)
                    .map(|i| Ext16M31::from_m31_limbs([M31::new((i * 17 + 3) as u32); 16]))
                    .collect();
                let mut padded = coeffs.clone();
                padded.resize(n, Ext16M31::ZERO);
                let mut got = vec![Ext16M31::ZERO; n];
                let mut expected = vec![Ext16M31::ZERO; n];
                plan.forward_eval_ext(&coeffs, &mut got).unwrap();
                plan.forward_eval_ext(&padded, &mut expected).unwrap();
                assert_eq!(got, expected, "forward_eval_ext log={log} active={active}");
            }
        }
    }

    fn check_transpose_prefix<F: ExtensionField>(theta: F) {
        // Test across small domains, L2-chunk boundary (log=12..14), sparse/dense,
        // duplicates, empty, and cancelling pairs.
        for log in [1u32, 2, 4, 8, 12, 13] {
            let plan = CircleFftPlan::cached(log).unwrap();
            let n = plan.domain_size();
            let query_count = (n / 3).clamp(1, 300);
            let mut indices = Vec::with_capacity(query_count + 4);
            let mut values = Vec::with_capacity(query_count + 4);
            let mut cur = theta;
            for q in 0..query_count {
                indices.push((q * 131 + 7) & (n - 1));
                values.push(cur);
                cur = cur * theta + F::ONE;
            }
            // Add an explicit duplicate index and an exact cancelling pair.
            indices.push(indices[0]);
            values.push(F::from_i64(19));
            let cancel_idx = n - 1;
            indices.push(cancel_idx);
            values.push(cur);
            indices.push(cancel_idx);
            values.push(-cur);

            let mut full = vec![F::ZERO; n];
            for (&idx, &val) in indices.iter().zip(&values) {
                full[idx] += val;
            }
            plan.transpose_ext(&mut full).unwrap();

            let mut prefix_len = 1usize;
            while prefix_len <= n {
                let mut out: Vec<_> = (0..prefix_len).map(|i| F::from_i64(i as i64 - 5)).collect();
                let mut expected = out.clone();
                for (dst, &src) in expected.iter_mut().zip(&full[..prefix_len]) {
                    *dst += src;
                }
                plan.add_transpose_ext_prefix(&indices, &values, &mut out)
                    .unwrap();
                assert_eq!(
                    out, expected,
                    "add_transpose_ext_prefix log={log} prefix={prefix_len}"
                );
                prefix_len *= 2;
            }
            // Empty query slice leaves `out` unchanged.
            let mut untouched = vec![theta; n.min(16)];
            plan.add_transpose_ext_prefix(&[], &[], &mut untouched)
                .unwrap();
            assert_eq!(untouched, vec![theta; n.min(16)]);
        }
    }

    #[test]
    fn transpose_prefix_matches_full_transpose_in_both_fields() {
        check_transpose_prefix(Ext12M31::W);
        check_transpose_prefix(Ext16M31::from_m31_limbs([M31::TWO; 16]));
    }

    fn check_transpose_prefix_parallel<F: ExtensionField>(theta: F) {
        // Exercise both the parallel L2-chunk path (`q = 64`) and the parallel
        // dense fallback path (`q = 4096`) on `n = 16,384`.
        let log = 14u32;
        let plan = CircleFftPlan::new(log).unwrap();
        let n = 1usize << log;
        for (query_count, prefix_len) in [(64usize, n / 2), (64, n / 4), (4096, n / 2)] {
            let mut indices = Vec::with_capacity(query_count);
            let mut values = Vec::with_capacity(query_count);
            let mut cur = theta + F::ONE;
            for q in 0..query_count {
                indices.push((q * 251 + 17) & (n - 1));
                values.push(cur);
                cur = cur * theta + F::from_i64(3);
            }
            let base: Vec<_> = (0..prefix_len)
                .map(|i| F::from_i64((i as i64) - 11))
                .collect();
            let mut serial = base.clone();
            let mut parallel = base;
            plan.add_transpose_ext_prefix(&indices, &values, &mut serial)
                .unwrap();
            plan.add_transpose_ext_prefix_parallel(&indices, &values, &mut parallel)
                .unwrap();
            assert_eq!(
                parallel, serial,
                "parallel transpose prefix mismatch q={query_count} prefix={prefix_len}"
            );
        }
    }

    #[test]
    fn transpose_prefix_parallel_matches_serial_in_both_fields() {
        check_transpose_prefix_parallel(Ext12M31::W);
        check_transpose_prefix_parallel(Ext16M31::from_m31_limbs([M31::TWO; 16]));
    }
}
