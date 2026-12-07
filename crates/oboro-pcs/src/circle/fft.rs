//! Radix-2 transforms for the coefficient basis `1, y, x, xy, ...`.

use super::{CircleError, CirclePoint};
use core::ops::{Add, Sub};
#[cfg(feature = "simd-sha512")]
use oboro_core::{ExtSlice, ExtSliceMut, ExtVecMut};
use oboro_core::{ExtensionField, M31};
use std::sync::{Arc, OnceLock};

const MAX_CACHED_LOG_DOMAIN: usize = 23;
const M31_L1_BLOCK: usize = 4096;
const M31_L2_BLOCK: usize = 65536;
const M31_X8_CACHE_BLOCK: usize = 1024;
const EXT_L1_BLOCK: usize = 256;
const EXT_L2_CHUNK: usize = 8192;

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
        if active == 0 {
            out_evals.fill(M31::ZERO);
            return Ok(());
        }
        let (rep, log_rep, start_half) = if active <= n / 4 && n >= 4 {
            (4usize, 2u32, 4usize)
        } else if active <= n / 2 && n >= 2 {
            (2usize, 1u32, 2usize)
        } else {
            (1usize, 0u32, 1usize)
        };
        let log_active = self.log_domain - log_rep;
        if log_active >= 10 {
            scatter_bitrev_rep::<32, 5, M31>(
                &coeffs[..active],
                out_evals,
                M31::ZERO,
                log_active,
                rep,
            );
        } else {
            if active < (1usize << log_active) {
                out_evals.fill(M31::ZERO);
            }
            match rep {
                4 => {
                    for (index, &c) in coeffs[..active].iter().enumerate() {
                        let dst = self.reverse_index(index);
                        out_evals[dst] = c;
                        out_evals[dst + 1] = c;
                        out_evals[dst + 2] = c;
                        out_evals[dst + 3] = c;
                    }
                }
                2 => {
                    for (index, &c) in coeffs[..active].iter().enumerate() {
                        let dst = self.reverse_index(index);
                        out_evals[dst] = c;
                        out_evals[dst + 1] = c;
                    }
                }
                _ => {
                    for (index, &c) in coeffs[..active].iter().enumerate() {
                        out_evals[self.reverse_index(index)] = c;
                    }
                }
            }
        }

        let l1 = M31_L1_BLOCK.min(n);
        let l2 = M31_L2_BLOCK.min(n);
        if start_half < l2 {
            for l2_chunk in out_evals.chunks_exact_mut(l2) {
                if start_half < l1 {
                    for l1_chunk in l2_chunk.chunks_exact_mut(l1) {
                        forward_stages_m31_range(l1_chunk, &self.twiddles, start_half, l1);
                    }
                }
                if l1 < l2 {
                    forward_stages_m31_range(l2_chunk, &self.twiddles, l1.max(start_half), l2);
                }
            }
        }
        if l2 < n {
            forward_stages_m31_range(out_evals, &self.twiddles, l2.max(start_half), n);
        }
        Ok(())
    }

    /// Evaluate eight equal-length base-field rows in place using packed `[M31; 8]`
    /// butterflies (or single-row L2-resident AVX2 butterflies when available).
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
        #[cfg(feature = "simd-sha512")]
        if n >= 64 && oboro_sha512_simd::circle_simd::avx2_available() {
            let mut scratch = vec![M31::ZERO; max_active];
            for row in rows.chunks_exact_mut(n) {
                let Some(last) = row[..max_active].iter().rposition(|&c| c != M31::ZERO) else {
                    continue;
                };
                let active = last + 1;
                scratch[..active].copy_from_slice(&row[..active]);
                self.forward_eval_m31(&scratch[..active], row)?;
            }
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
        let n = self.domain_size();
        if out_evals.len() != n || coeffs.len() > n {
            return Err(CircleError::FftLengthMismatch {
                domain_size: n,
                input: coeffs.len(),
                output: out_evals.len(),
            });
        }
        let active_len = coeffs.len();
        let (rep, log_rep, start_half) = if active_len <= n / 4 && n >= 4 {
            (4usize, 2u32, 4usize)
        } else if active_len <= n / 2 && n >= 2 {
            (2usize, 1u32, 2usize)
        } else {
            (1usize, 0u32, 1usize)
        };
        if !cfg!(miri) && n >= 131_072 {
            let avail = std::thread::available_parallelism()
                .map_or(1, |t| t.get())
                .min(16);
            let mut num_blocks = 1usize << (usize::BITS - 1 - avail.leading_zeros());
            while num_blocks > 1 && n / num_blocks < EXT_L2_CHUNK {
                num_blocks /= 2;
            }
            if num_blocks >= 2 {
                self.forward_eval_ext_parallel(
                    coeffs, out_evals, rep, log_rep, start_half, num_blocks,
                );
                return Ok(());
            }
        }
        let log_active = self.log_domain - log_rep;
        if log_active >= 6 {
            scatter_bitrev_rep::<8, 3, F>(coeffs, out_evals, F::ZERO, log_active, rep);
        } else {
            if active_len < (1usize << log_active) {
                out_evals.fill(F::ZERO);
            }
            match rep {
                4 => {
                    for (index, &coefficient) in coeffs.iter().enumerate() {
                        let dst = self.reverse_index(index);
                        out_evals[dst] = coefficient;
                        out_evals[dst + 1] = coefficient;
                        out_evals[dst + 2] = coefficient;
                        out_evals[dst + 3] = coefficient;
                    }
                }
                2 => {
                    for (index, &coefficient) in coeffs.iter().enumerate() {
                        let dst = self.reverse_index(index);
                        out_evals[dst] = coefficient;
                        out_evals[dst + 1] = coefficient;
                    }
                }
                _ => {
                    for (index, &coefficient) in coeffs.iter().enumerate() {
                        out_evals[self.reverse_index(index)] = coefficient;
                    }
                }
            }
        }

        let l1 = EXT_L1_BLOCK.min(n);
        let l2 = EXT_L2_CHUNK.min(n);
        if start_half < l2 {
            for l2_chunk in out_evals.chunks_exact_mut(l2) {
                if start_half < l1 {
                    for l1_chunk in l2_chunk.chunks_exact_mut(l1) {
                        forward_stages_ext_range(l1_chunk, &self.twiddles, start_half, l1);
                    }
                }
                if l1 < l2 {
                    forward_stages_ext_range(l2_chunk, &self.twiddles, l1.max(start_half), l2);
                }
            }
        }
        if l2 < n {
            forward_stages_ext_range(out_evals, &self.twiddles, l2.max(start_half), n);
        }
        Ok(())
    }

    fn forward_eval_ext_parallel<F: ExtensionField>(
        &self,
        coeffs: &[F],
        out_evals: &mut [F],
        rep: usize,
        log_rep: u32,
        start_half: usize,
        num_blocks: usize,
    ) {
        let n = self.domain_size();
        let block_size = n / num_blocks;
        let log_num_blocks = num_blocks.trailing_zeros();
        let log_local_active = (self.log_domain - log_rep) - log_num_blocks;
        let twiddles = &self.twiddles;
        let l1 = EXT_L1_BLOCK.min(block_size);
        let l2 = EXT_L2_CHUNK.min(block_size);

        // Phase 1: independent bit-reversed scatter + L1/L2-blocked local stages per block.
        std::thread::scope(|scope| {
            for (b, chunk) in out_evals.chunks_exact_mut(block_size).enumerate() {
                let lo_offset = bit_rev(b, log_num_blocks);
                scope.spawn(move || {
                    if log_local_active >= 6 {
                        scatter_bitrev_rep_strided::<8, 3, F>(
                            coeffs,
                            chunk,
                            F::ZERO,
                            log_local_active,
                            rep,
                            log_num_blocks,
                            lo_offset,
                        );
                    } else {
                        let local_active = 1usize << log_local_active;
                        for q in 0..local_active {
                            let src_idx = (q << log_num_blocks) | lo_offset;
                            let v = if src_idx < coeffs.len() {
                                coeffs[src_idx]
                            } else {
                                F::ZERO
                            };
                            let dst = bit_rev(q, log_local_active) * rep;
                            chunk[dst..dst + rep].fill(v);
                        }
                    }
                    if start_half < l2 {
                        for l2_chunk in chunk.chunks_exact_mut(l2) {
                            if start_half < l1 {
                                for l1_chunk in l2_chunk.chunks_exact_mut(l1) {
                                    forward_stages_ext_range(l1_chunk, twiddles, start_half, l1);
                                }
                            }
                            if l1 < l2 {
                                forward_stages_ext_range(
                                    l2_chunk,
                                    twiddles,
                                    l1.max(start_half),
                                    l2,
                                );
                            }
                        }
                    }
                    if l2 < block_size {
                        forward_stages_ext_range(chunk, twiddles, l2.max(start_half), block_size);
                    }
                });
            }
        });

        // Phase 2: fuse all remaining `log_num_blocks` top stages in a single RAM pass using
        // closed mirror pairs `{j, block_size - 1 - j}` inside L1d-resident tiles.
        let h = block_size / 2;
        const TILE: usize = 8;
        let workers = num_blocks.min((h / TILE).max(1));
        let strip_len = (h / workers).max(TILE);
        debug_assert_eq!(h % strip_len, 0);
        let num_strips = h / strip_len;

        let mut worker_lo: Vec<Vec<&mut [F]>> = (0..num_strips)
            .map(|_| Vec::with_capacity(num_blocks))
            .collect();
        let mut worker_hi: Vec<Vec<&mut [F]>> = (0..num_strips)
            .map(|_| Vec::with_capacity(num_blocks))
            .collect();
        for blk in out_evals.chunks_exact_mut(block_size) {
            let (blk_lo, blk_hi) = blk.split_at_mut(h);
            for (w, strip) in blk_lo.chunks_exact_mut(strip_len).enumerate() {
                worker_lo[w].push(strip);
            }
            for (rev_w, strip) in blk_hi.chunks_exact_mut(strip_len).enumerate() {
                let w = num_strips - 1 - rev_w;
                worker_hi[w].push(strip);
            }
        }

        std::thread::scope(|scope| {
            for (w, (mut lo_slices, mut hi_slices)) in
                worker_lo.into_iter().zip(worker_hi).enumerate()
            {
                let strip_j0 = w * strip_len;
                scope.spawn(move || {
                    let tile = TILE.min(strip_len);
                    let mut buf = vec![F::ZERO; 2 * num_blocks * tile];
                    let mut off = 0usize;
                    while off < strip_len {
                        let j0 = strip_j0 + off;
                        let hi_off = strip_len - off - tile;
                        for b in 0..num_blocks {
                            let lo_dst = &mut buf[(2 * b) * tile..(2 * b + 1) * tile];
                            lo_dst.copy_from_slice(&lo_slices[b][off..off + tile]);
                            let hi_src = &hi_slices[b][hi_off..hi_off + tile];
                            let hi_dst = &mut buf[(2 * b + 1) * tile..(2 * b + 2) * tile];
                            for t in 0..tile {
                                hi_dst[t] = hi_src[tile - 1 - t];
                            }
                        }
                        forward_top_stages_tile_ext(
                            &mut buf, num_blocks, tile, block_size, j0, twiddles,
                        );
                        for b in 0..num_blocks {
                            let lo_src = &buf[(2 * b) * tile..(2 * b + 1) * tile];
                            lo_slices[b][off..off + tile].copy_from_slice(lo_src);
                            let hi_src = &buf[(2 * b + 1) * tile..(2 * b + 2) * tile];
                            let hi_dst = &mut hi_slices[b][hi_off..hi_off + tile];
                            for t in 0..tile {
                                hi_dst[tile - 1 - t] = hi_src[t];
                            }
                        }
                        off += tile;
                    }
                });
            }
        });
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
        let l1 = M31_L1_BLOCK.min(n);
        let l2 = M31_L2_BLOCK.min(n);
        if n > l2 {
            inverse_stages_m31_range(out_coeffs, &self.inverse_twiddles, n / 2, l2 / 2);
        }
        let l2_start = (n / 2).min(l2 / 2);
        if l2_start > 0 {
            for l2_chunk in out_coeffs.chunks_exact_mut(l2) {
                if l2_start >= l1 {
                    inverse_stages_m31_range(l2_chunk, &self.inverse_twiddles, l2_start, l1 / 2);
                }
                let l1_start = l2_start.min(l1 / 2);
                if l1_start > 0 {
                    for l1_chunk in l2_chunk.chunks_exact_mut(l1) {
                        inverse_stages_m31_range(l1_chunk, &self.inverse_twiddles, l1_start, 0);
                    }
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
        self.reverse_stages(values, &self.twiddles, EXT_L1_BLOCK, |u, v, t| {
            (u + v, (u - v).scale_m31(t))
        });
        Ok(())
    }

    /// Serial reference for [`Self::add_transpose_ext_prefix_parallel`], retained for differential tests.
    #[cfg(test)]
    pub(crate) fn add_transpose_ext_prefix<F: ExtensionField>(
        &self,
        indices: &[usize],
        values: &[F],
        out: &mut [F],
    ) -> Result<(), CircleError> {
        self.add_transpose_ext_prefix_inner(indices, values, out, false)
    }

    /// Add the first `prefix_len` entries of `G^T * sparse(indices, values)` into `out`.
    /// Exploits sparsity in the top stages, skips the final `log(n / prefix_len)` twiddle stages
    /// by summing each `n / prefix_len`-sized group directly, and parallelizes independent subtrees.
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
        let l1_block = EXT_L1_BLOCK.min(l2_chunk).max(2 * group_size);
        let avail_workers = if !parallel || cfg!(miri) {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |t| t.get())
                .min(16)
        };

        let mut idxs: Vec<usize> = Vec::with_capacity(entries.len());
        let mut vals: Vec<F> = Vec::with_capacity(entries.len());
        for (idx, val) in entries {
            idxs.push(idx);
            vals.push(val);
        }

        let mut half = n / 2;
        let mut next_idxs = Vec::new();
        let mut next_vals = Vec::new();
        let mut right_idxs = Vec::new();
        let mut right_vals = Vec::new();

        // Keep top stages sparse until either subproblems fit in one L2 chunk,
        // enough disjoint subtrees exist for parallel workers, or occupancy hits 1/2.
        while half >= group_size && 2 * half > l2_chunk && idxs.len().saturating_mul(2) < n {
            if avail_workers > 1 && n / (2 * half) >= avail_workers && idxs.len() >= 1024 {
                break;
            }
            sparse_reverse_stage_ext(
                &idxs,
                &vals,
                half,
                &self.twiddles[half - 1..2 * half - 1],
                n,
                &mut next_idxs,
                &mut next_vals,
                &mut right_idxs,
                &mut right_vals,
            );
            core::mem::swap(&mut idxs, &mut next_idxs);
            core::mem::swap(&mut vals, &mut next_vals);
            half /= 2;
        }

        if half < group_size {
            for (&idx, &val) in idxs.iter().zip(&vals) {
                out[bit_rev(idx / group_size, log_prefix)] += val;
            }
            return Ok(());
        }

        let chunk_g = l2_chunk / group_size;
        let log_chunk_g = chunk_g.trailing_zeros();
        let num_chunks = n / l2_chunk;
        let log_num_chunks = num_chunks.trailing_zeros();

        // Parallel subtree-split path: once `n / (2 * half) >= avail_workers`, each
        // `2 * half`-aligned subtree runs its remaining sparse stages + L2-chunk Radix-4
        // AVX2 butterflies + per-chunk bit-reversal independently across all cores.
        if avail_workers > 1
            && 2 * half > l2_chunk
            && idxs.len().saturating_mul(2) < n
            && n / (2 * half) >= avail_workers
        {
            let subtree_size = 2 * half;
            let subtree_mask = subtree_size - 1;
            let mut subtrees: Vec<(usize, usize, usize)> = Vec::new();
            let mut cursor = 0;
            while cursor < idxs.len() {
                let base = idxs[cursor] & !subtree_mask;
                let mut end = cursor + 1;
                while end < idxs.len() && (idxs[end] & !subtree_mask) == base {
                    end += 1;
                }
                subtrees.push((base, cursor, end));
                cursor = end;
            }
            let workers = avail_workers.min(subtrees.len()).max(1);
            let sub_per_worker = subtrees.len().div_ceil(workers);
            let idxs_ref = &idxs;
            let vals_ref = &vals;
            let twiddles_all = &self.twiddles;
            let worker_results: Vec<Vec<(usize, Vec<F>)>> = std::thread::scope(|scope| {
                let handles: Vec<_> = subtrees
                    .chunks(sub_per_worker)
                    .map(|sub_slice| {
                        scope.spawn(move || {
                            let mut buf = vec![F::ZERO; l2_chunk];
                            let mut cur_idxs = Vec::new();
                            let mut cur_vals = Vec::new();
                            let mut nxt_idxs = Vec::new();
                            let mut nxt_vals = Vec::new();
                            let mut r_idxs = Vec::new();
                            let mut r_vals = Vec::new();
                            let mut local = Vec::new();

                            for &(sub_base, start, end) in sub_slice {
                                sparse_reverse_stage_ext(
                                    &idxs_ref[start..end],
                                    &vals_ref[start..end],
                                    half,
                                    &twiddles_all[half - 1..2 * half - 1],
                                    subtree_size,
                                    &mut cur_idxs,
                                    &mut cur_vals,
                                    &mut r_idxs,
                                    &mut r_vals,
                                );
                                let mut h = half / 2;
                                while 2 * h > l2_chunk
                                    && cur_idxs.len().saturating_mul(2) < subtree_size
                                {
                                    sparse_reverse_stage_ext(
                                        &cur_idxs,
                                        &cur_vals,
                                        h,
                                        &twiddles_all[h - 1..2 * h - 1],
                                        subtree_size,
                                        &mut nxt_idxs,
                                        &mut nxt_vals,
                                        &mut r_idxs,
                                        &mut r_vals,
                                    );
                                    core::mem::swap(&mut cur_idxs, &mut nxt_idxs);
                                    core::mem::swap(&mut cur_vals, &mut nxt_vals);
                                    h /= 2;
                                }
                                if 2 * h <= l2_chunk {
                                    let chunk_mask = l2_chunk - 1;
                                    let mut c_cur = 0;
                                    while c_cur < cur_idxs.len() {
                                        let base = cur_idxs[c_cur] & !chunk_mask;
                                        let mut c_end = c_cur + 1;
                                        while c_end < cur_idxs.len()
                                            && (cur_idxs[c_end] & !chunk_mask) == base
                                        {
                                            c_end += 1;
                                        }
                                        buf.fill(F::ZERO);
                                        for (&idx, &val) in cur_idxs[c_cur..c_end]
                                            .iter()
                                            .zip(&cur_vals[c_cur..c_end])
                                        {
                                            buf[idx & chunk_mask] = val;
                                        }
                                        let mut reduced = vec![F::ZERO; chunk_g];
                                        reduce_l2_chunk_ext(
                                            &mut buf,
                                            twiddles_all,
                                            h,
                                            group_size,
                                            l1_block,
                                            &mut reduced,
                                        );
                                        local.push((base / l2_chunk, reduced));
                                        c_cur = c_end;
                                    }
                                } else {
                                    let mut dense_sub = vec![F::ZERO; subtree_size];
                                    for (&idx, &val) in cur_idxs.iter().zip(&cur_vals) {
                                        dense_sub[idx - sub_base] = val;
                                    }
                                    reverse_stages_ext_range(
                                        &mut dense_sub,
                                        twiddles_all,
                                        h,
                                        l2_chunk / 2,
                                    );
                                    let base_chunk = sub_base / l2_chunk;
                                    for (ci, chunk_slice) in
                                        dense_sub.chunks_exact_mut(l2_chunk).enumerate()
                                    {
                                        let mut reduced = vec![F::ZERO; chunk_g];
                                        reduce_l2_chunk_ext(
                                            chunk_slice,
                                            twiddles_all,
                                            l2_chunk / 2,
                                            group_size,
                                            l1_block,
                                            &mut reduced,
                                        );
                                        local.push((base_chunk + ci, reduced));
                                    }
                                }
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
            let mut slots: Vec<Option<Vec<F>>> = (0..num_chunks).map(|_| None).collect();
            for batch in worker_results {
                for (chunk_id, reduced) in batch {
                    slots[bit_rev(chunk_id, log_num_chunks)] = Some(reduced);
                }
            }
            merge_chunk_slots_into_out(&slots, out, log_chunk_g, true);
            return Ok(());
        }

        // L2-chunk path: process each active `l2_chunk` in an L2-resident buffer,
        // fusing final `group_size` stage + group sum + tiled sequential write into `out`.
        if 2 * half <= l2_chunk {
            let chunk_mask = l2_chunk - 1;
            let mut spans: Vec<(usize, usize, usize)> = Vec::new();
            let mut cursor = 0;
            while cursor < idxs.len() {
                let base = idxs[cursor] & !chunk_mask;
                let mut end = cursor + 1;
                while end < idxs.len() && (idxs[end] & !chunk_mask) == base {
                    end += 1;
                }
                spans.push((base / l2_chunk, cursor, end));
                cursor = end;
            }
            let workers = if avail_workers <= 1 || spans.len() < 4 || l2_chunk < 512 {
                1
            } else {
                avail_workers.min(spans.len() / 2).max(1)
            };
            if workers <= 1 {
                spans.sort_unstable_by_key(|&(chunk_id, _, _)| bit_rev(chunk_id, log_num_chunks));
                let batch_k = (32_768 / chunk_g).clamp(1, 16).min(num_chunks);
                let mut buf = vec![F::ZERO; l2_chunk];
                let mut batch_reds: Vec<Vec<F>> =
                    (0..batch_k).map(|_| vec![F::ZERO; chunk_g]).collect();
                let mut s_idx = 0;
                while s_idx < spans.len() {
                    let first_rev = bit_rev(spans[s_idx].0, log_num_chunks);
                    let bucket_start = (first_rev / batch_k) * batch_k;
                    let bucket_end = (bucket_start + batch_k).min(num_chunks);
                    let mut present_mask = 0u32;
                    while s_idx < spans.len() {
                        let (chunk_id, start, end) = spans[s_idx];
                        let c_rev = bit_rev(chunk_id, log_num_chunks);
                        if c_rev >= bucket_end {
                            break;
                        }
                        let local_c = c_rev - bucket_start;
                        buf.fill(F::ZERO);
                        for (&idx, &val) in idxs[start..end].iter().zip(&vals[start..end]) {
                            buf[idx & chunk_mask] = val;
                        }
                        reduce_l2_chunk_ext(
                            &mut buf,
                            &self.twiddles,
                            half,
                            group_size,
                            l1_block,
                            &mut batch_reds[local_c],
                        );
                        present_mask |= 1u32 << local_c;
                        s_idx += 1;
                    }
                    flush_c_bucket_into_out(
                        &batch_reds,
                        present_mask,
                        bucket_start,
                        bucket_end - bucket_start,
                        num_chunks,
                        chunk_g,
                        out,
                    );
                }
            } else {
                let idxs_ref = &idxs;
                let vals_ref = &vals;
                let twiddles_all = &self.twiddles;
                let spans_per_worker = spans.len().div_ceil(workers);
                let worker_results: Vec<Vec<(usize, Vec<F>)>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = spans
                        .chunks(spans_per_worker)
                        .map(|span_slice| {
                            scope.spawn(move || {
                                let mut buf = vec![F::ZERO; l2_chunk];
                                let mut local = Vec::with_capacity(span_slice.len());
                                for &(chunk_id, start, end) in span_slice {
                                    buf.fill(F::ZERO);
                                    for (&idx, &val) in
                                        idxs_ref[start..end].iter().zip(&vals_ref[start..end])
                                    {
                                        buf[idx & chunk_mask] = val;
                                    }
                                    let mut reduced = vec![F::ZERO; chunk_g];
                                    reduce_l2_chunk_ext(
                                        &mut buf,
                                        twiddles_all,
                                        half,
                                        group_size,
                                        l1_block,
                                        &mut reduced,
                                    );
                                    local.push((chunk_id, reduced));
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
                let mut slots: Vec<Option<Vec<F>>> = (0..num_chunks).map(|_| None).collect();
                for batch in worker_results {
                    for (chunk_id, reduced) in batch {
                        slots[bit_rev(chunk_id, log_num_chunks)] = Some(reduced);
                    }
                }
                merge_chunk_slots_into_out(&slots, out, log_chunk_g, true);
            }
            return Ok(());
        }

        // Dense fallback when occupancy reached 1/2 before subproblems fit in `l2_chunk`.
        let mut dense = vec![F::ZERO; n];
        for (idx, val) in idxs.into_iter().zip(vals) {
            dense[idx] = val;
        }
        let dense_workers = if avail_workers <= 1 || n < 8_192 {
            1
        } else {
            avail_workers
        };
        let twiddles_all = &self.twiddles;
        let mut h = half;
        while h >= l2_chunk {
            let step_stop = if h >= 2 * l2_chunk { h / 4 } else { h / 2 };
            let groups = n / (2 * h);
            if dense_workers > 1 && groups >= 2 {
                let w = dense_workers.min(groups);
                let g_per = groups.div_ceil(w);
                std::thread::scope(|scope| {
                    for sub in dense.chunks_mut(g_per * 2 * h) {
                        scope.spawn(move || {
                            reverse_stages_ext_range(sub, twiddles_all, h, step_stop)
                        });
                    }
                });
            } else {
                reverse_stages_ext_range(&mut dense, twiddles_all, h, step_stop);
            }
            h = step_stop;
        }
        if dense_workers > 1 && num_chunks >= 4 {
            let w = dense_workers.min(num_chunks / 2).max(1);
            let c_per = num_chunks.div_ceil(w);
            let worker_results: Vec<Vec<(usize, Vec<F>)>> = std::thread::scope(|scope| {
                let handles: Vec<_> = dense
                    .chunks_mut(c_per * l2_chunk)
                    .enumerate()
                    .map(|(w_idx, sub)| {
                        let base_chunk = w_idx * c_per;
                        scope.spawn(move || {
                            let mut local = Vec::with_capacity(sub.len() / l2_chunk);
                            for (ci, chunk_slice) in sub.chunks_exact_mut(l2_chunk).enumerate() {
                                let mut reduced = vec![F::ZERO; chunk_g];
                                reduce_l2_chunk_ext(
                                    chunk_slice,
                                    twiddles_all,
                                    l2_chunk / 2,
                                    group_size,
                                    l1_block,
                                    &mut reduced,
                                );
                                local.push((base_chunk + ci, reduced));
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
            let mut slots: Vec<Option<Vec<F>>> = (0..num_chunks).map(|_| None).collect();
            for batch in worker_results {
                for (chunk_id, reduced) in batch {
                    slots[bit_rev(chunk_id, log_num_chunks)] = Some(reduced);
                }
            }
            merge_chunk_slots_into_out(&slots, out, log_chunk_g, true);
        } else {
            let batch_k = (32_768 / chunk_g).clamp(1, 16).min(num_chunks);
            let mut batch_reds: Vec<Vec<F>> =
                (0..batch_k).map(|_| vec![F::ZERO; chunk_g]).collect();
            let mut chunk_order: Vec<usize> = (0..num_chunks).collect();
            chunk_order.sort_unstable_by_key(|&cid| bit_rev(cid, log_num_chunks));
            let mut s_idx = 0;
            while s_idx < chunk_order.len() {
                let first_rev = bit_rev(chunk_order[s_idx], log_num_chunks);
                let bucket_start = (first_rev / batch_k) * batch_k;
                let bucket_end = (bucket_start + batch_k).min(num_chunks);
                let mut present_mask = 0u32;
                while s_idx < chunk_order.len() {
                    let chunk_id = chunk_order[s_idx];
                    let c_rev = bit_rev(chunk_id, log_num_chunks);
                    if c_rev >= bucket_end {
                        break;
                    }
                    let local_c = c_rev - bucket_start;
                    let slice = &mut dense[chunk_id * l2_chunk..(chunk_id + 1) * l2_chunk];
                    reduce_l2_chunk_ext(
                        slice,
                        twiddles_all,
                        l2_chunk / 2,
                        group_size,
                        l1_block,
                        &mut batch_reds[local_c],
                    );
                    present_mask |= 1u32 << local_c;
                    s_idx += 1;
                }
                flush_c_bucket_into_out(
                    &batch_reds,
                    present_mask,
                    bucket_start,
                    bucket_end - bucket_start,
                    num_chunks,
                    chunk_g,
                    out,
                );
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
fn bit_rev(x: usize, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        x.reverse_bits() >> (usize::BITS - bits)
    }
}

/// Cache-blocked bit-reversal scatter with replication `rep in {1, 2, 4}`:
/// reads `T` consecutive inputs per row into a `T x T` L1 tile and writes
/// `T * rep` consecutive outputs per burst, eliminating TLB thrashing and
/// pre-zeroing of `out`.
fn scatter_bitrev_rep_strided<const T: usize, const K: u32, P: Copy>(
    coeffs: &[P],
    out: &mut [P],
    zero: P,
    log_local_active: u32,
    rep: usize,
    log_stride: u32,
    lo_offset: usize,
) {
    debug_assert_eq!(T, 1usize << K);
    debug_assert!(log_local_active >= 2 * K);
    debug_assert_eq!(out.len(), (1usize << log_local_active) * rep);
    let active = coeffs.len();
    let mid_bits = log_local_active - 2 * K;
    let mid_count = 1usize << mid_bits;
    let hi_shift = log_local_active - K;
    let rev_t: [usize; T] = core::array::from_fn(|i| bit_rev(i, K));
    let mut tile = [[zero; T]; T];

    for mid in 0..mid_count {
        let mid_in = mid << K;
        let mid_out = bit_rev(mid, mid_bits) << K;
        for (hi, row_buf) in tile.iter_mut().enumerate() {
            let row_start = (hi << hi_shift) | mid_in;
            for (c, slot) in row_buf.iter_mut().enumerate() {
                let idx = ((row_start + c) << log_stride) | lo_offset;
                *slot = if idx < active { coeffs[idx] } else { zero };
            }
        }
        for (lo, &lo_rev) in rev_t.iter().enumerate() {
            let dst_base = ((lo_rev << hi_shift) | mid_out) * rep;
            let dst = &mut out[dst_base..dst_base + T * rep];
            match rep {
                1 => {
                    for (hi_rev, &hi) in rev_t.iter().enumerate() {
                        dst[hi_rev] = tile[hi][lo];
                    }
                }
                2 => {
                    for (hi_rev, &hi) in rev_t.iter().enumerate() {
                        let v = tile[hi][lo];
                        dst[2 * hi_rev] = v;
                        dst[2 * hi_rev + 1] = v;
                    }
                }
                4 => {
                    for (hi_rev, &hi) in rev_t.iter().enumerate() {
                        let v = tile[hi][lo];
                        dst[4 * hi_rev] = v;
                        dst[4 * hi_rev + 1] = v;
                        dst[4 * hi_rev + 2] = v;
                        dst[4 * hi_rev + 3] = v;
                    }
                }
                _ => unreachable!("rep must be 1, 2, or 4"),
            }
        }
    }
}

fn forward_top_stages_tile_ext<F: ExtensionField>(
    buf: &mut [F],
    num_blocks: usize,
    tile: usize,
    block_size: usize,
    j0: usize,
    twiddles: &[M31],
) {
    #[cfg(feature = "simd-sha512")]
    if let ExtSliceMut::Ext16(ext16) = F::as_ext_slice_mut(buf) {
        if oboro_sha512_simd::circle_simd::try_forward_top_stages_tile_ext16(
            ext16, num_blocks, tile, block_size, j0, twiddles,
        ) {
            return;
        }
    }
    let h = block_size / 2;
    let total_hb = 2 * num_blocks;
    let top_stages = num_blocks.trailing_zeros();
    for d in 0..top_stages {
        let orig_half = block_size << d;
        let stage_tw = &twiddles[orig_half - 1..2 * orig_half - 1];
        let q_hb = 1usize << d;
        let h_hb = 2 * q_hb;
        let step_hb = 4 * q_hb;
        let mut gb = 0usize;
        while gb < total_hb {
            for r in 0..q_hb {
                let m = q_hb - 1 - r;
                let l_lo_base = (gb + r) * tile;
                let l_hi_base = (gb + q_hb + m) * tile;
                let r_lo_base = (gb + h_hb + r) * tile;
                let r_hi_base = (gb + h_hb + q_hb + m) * tile;

                let tw0_even = (r & 1) == 0;
                let tw1_hb = q_hb + m;
                let tw1_even = (tw1_hb & 1) == 0;
                let tw0_base = r * h;
                let tw1_base = tw1_hb * h;

                for t in 0..tile {
                    let tw0 = stage_tw[if tw0_even {
                        tw0_base + j0 + t
                    } else {
                        tw0_base + (h - 1 - j0 - t)
                    }];
                    let tw1 = stage_tw[if tw1_even {
                        tw1_base + j0 + t
                    } else {
                        tw1_base + (h - 1 - j0 - t)
                    }];
                    let a0 = buf[l_lo_base + t];
                    let r0 = buf[r_lo_base + t].scale_m31(tw0);
                    let a1 = buf[l_hi_base + t];
                    let r1 = buf[r_hi_base + t].scale_m31(tw1);
                    buf[l_lo_base + t] = a0 + r0;
                    buf[l_hi_base + t] = a1 + r1;
                    buf[r_lo_base + t] = a1 - r1;
                    buf[r_hi_base + t] = a0 - r0;
                }
            }
            gb += step_hb;
        }
    }
}

fn scatter_bitrev_rep<const T: usize, const K: u32, P: Copy>(
    coeffs: &[P],
    out: &mut [P],
    zero: P,
    log_active: u32,
    rep: usize,
) {
    debug_assert_eq!(T, 1usize << K);
    debug_assert!(log_active >= 2 * K);
    debug_assert_eq!(out.len(), (1usize << log_active) * rep);
    let active = coeffs.len();
    let mid_bits = log_active - 2 * K;
    let mid_count = 1usize << mid_bits;
    let hi_shift = log_active - K;
    let rev_t: [usize; T] = core::array::from_fn(|i| bit_rev(i, K));
    let mut tile = [[zero; T]; T];

    for mid in 0..mid_count {
        let mid_in = mid << K;
        let mid_out = bit_rev(mid, mid_bits) << K;
        for (hi, row_buf) in tile.iter_mut().enumerate() {
            let row_start = (hi << hi_shift) | mid_in;
            if row_start >= active {
                row_buf.fill(zero);
            } else if row_start + T <= active {
                row_buf.copy_from_slice(&coeffs[row_start..row_start + T]);
            } else {
                let take = active - row_start;
                row_buf[..take].copy_from_slice(&coeffs[row_start..active]);
                row_buf[take..].fill(zero);
            }
        }
        for (lo, &lo_rev) in rev_t.iter().enumerate() {
            let dst_base = ((lo_rev << hi_shift) | mid_out) * rep;
            let dst = &mut out[dst_base..dst_base + T * rep];
            match rep {
                1 => {
                    for (hi_rev, &hi) in rev_t.iter().enumerate() {
                        dst[hi_rev] = tile[hi][lo];
                    }
                }
                2 => {
                    for (hi_rev, &hi) in rev_t.iter().enumerate() {
                        let v = tile[hi][lo];
                        dst[2 * hi_rev] = v;
                        dst[2 * hi_rev + 1] = v;
                    }
                }
                4 => {
                    for (hi_rev, &hi) in rev_t.iter().enumerate() {
                        let v = tile[hi][lo];
                        let p = 4 * hi_rev;
                        dst[p] = v;
                        dst[p + 1] = v;
                        dst[p + 2] = v;
                        dst[p + 3] = v;
                    }
                }
                _ => unreachable!(),
            }
        }
    }
}

fn forward_stages_m31_range(
    values: &mut [M31],
    twiddles: &[M31],
    start_half: usize,
    end_half: usize,
) {
    let mut half = start_half;
    #[cfg(feature = "simd-sha512")]
    {
        if half <= 4
            && end_half >= 8
            && oboro_sha512_simd::circle_simd::try_forward_small_stages_m31(values, twiddles, half)
        {
            half = 8;
        }
        while half < end_half {
            if half >= 8
                && 2 * half < end_half
                && oboro_sha512_simd::circle_simd::try_forward_stage_radix4_m31(
                    values,
                    half,
                    &twiddles[half - 1..2 * half - 1],
                    &twiddles[2 * half - 1..4 * half - 1],
                )
            {
                half *= 4;
                continue;
            }
            if half >= 8
                && oboro_sha512_simd::circle_simd::try_forward_stage_radix2_m31(
                    values,
                    half,
                    &twiddles[half - 1..2 * half - 1],
                )
            {
                half *= 2;
                continue;
            }
            forward_stage_m31(values, half, &twiddles[half - 1..2 * half - 1]);
            half *= 2;
        }
    }
    #[cfg(not(feature = "simd-sha512"))]
    {
        while half < end_half {
            forward_stage_m31(values, half, &twiddles[half - 1..2 * half - 1]);
            half *= 2;
        }
    }
}

fn inverse_stages_m31_range(
    values: &mut [M31],
    inv_twiddles: &[M31],
    start_half: usize,
    stop_above_half: usize,
) {
    let mut half = start_half;
    #[cfg(feature = "simd-sha512")]
    {
        while half > stop_above_half {
            if half == 4
                && stop_above_half == 0
                && oboro_sha512_simd::circle_simd::try_inverse_small_stages_m31(
                    values,
                    inv_twiddles,
                )
            {
                return;
            }
            if half >= 8
                && oboro_sha512_simd::circle_simd::try_inverse_stage_radix2_m31(
                    values,
                    half,
                    &inv_twiddles[half - 1..2 * half - 1],
                )
            {
                half /= 2;
                continue;
            }
            inverse_stage_m31(values, half, &inv_twiddles[half - 1..2 * half - 1]);
            half /= 2;
        }
    }
    #[cfg(not(feature = "simd-sha512"))]
    {
        while half > stop_above_half {
            inverse_stage_m31(values, half, &inv_twiddles[half - 1..2 * half - 1]);
            half /= 2;
        }
    }
}

fn forward_stages_ext_range<F: ExtensionField>(
    values: &mut [F],
    twiddles: &[M31],
    start_half: usize,
    end_half: usize,
) {
    let mut half = start_half;
    #[cfg(feature = "simd-sha512")]
    if let ExtSliceMut::Ext16(ext16) = F::as_ext_slice_mut(values) {
        if oboro_sha512_simd::circle_simd::try_forward_stages_ext16(
            ext16, twiddles, start_half, end_half,
        ) {
            return;
        }
    }
    while half < end_half {
        forward_stage(
            values,
            half,
            &twiddles[half - 1..2 * half - 1],
            &F::scale_m31,
        );
        half *= 2;
    }
}

fn reverse_stages_ext_range<F: ExtensionField>(
    values: &mut [F],
    twiddles: &[M31],
    start_half: usize,
    stop_above_half: usize,
) {
    let mut half = start_half;
    #[cfg(feature = "simd-sha512")]
    if let ExtSliceMut::Ext16(ext16) = F::as_ext_slice_mut(values) {
        if oboro_sha512_simd::circle_simd::try_reverse_stages_ext16(
            ext16,
            twiddles,
            start_half,
            stop_above_half,
        ) {
            return;
        }
    }
    let butterfly = |u: F, v: F, t: M31| (u + v, (u - v).scale_m31(t));
    while half > stop_above_half {
        reverse_stage(values, half, &twiddles[half - 1..2 * half - 1], &butterfly);
        half /= 2;
    }
}

#[allow(clippy::too_many_arguments)]
fn sparse_reverse_stage_ext<F: ExtensionField>(
    idxs: &[usize],
    vals: &[F],
    half: usize,
    twiddles: &[M31],
    max_n: usize,
    next_idxs: &mut Vec<usize>,
    next_vals: &mut Vec<F>,
    right_idxs: &mut Vec<usize>,
    right_vals: &mut Vec<F>,
) {
    #[cfg(feature = "simd-sha512")]
    if let (ExtSlice::Ext16(v_in), ExtVecMut::Ext16(v_next), ExtVecMut::Ext16(v_right)) = (
        F::as_ext_slice(vals),
        F::as_ext_vec_mut(next_vals),
        F::as_ext_vec_mut(right_vals),
    ) {
        if oboro_sha512_simd::circle_simd::try_sparse_reverse_stage_ext16(
            idxs, v_in, half, twiddles, max_n, next_idxs, v_next, right_idxs, v_right,
        ) {
            return;
        }
    }
    let span = 2 * half;
    let mask = span - 1;
    let cap = idxs.len().saturating_mul(2).min(max_n);
    next_idxs.clear();
    next_vals.clear();
    next_idxs.reserve(cap);
    next_vals.reserve(cap);

    let mut cursor = 0;
    while cursor < idxs.len() {
        let base = idxs[cursor] & !mask;
        let mut end = cursor + 1;
        while end < idxs.len() && (idxs[end] & !mask) == base {
            end += 1;
        }
        let group_idxs = &idxs[cursor..end];
        let group_vals = &vals[cursor..end];
        let split = group_idxs.partition_point(|&idx| (idx & mask) < half);
        let (left_idxs, right_src_idxs) = group_idxs.split_at(split);
        let (left_vals, right_src_vals) = group_vals.split_at(split);
        right_idxs.clear();
        right_vals.clear();

        let mut li = 0;
        let mut ri = right_src_idxs.len();
        while li < left_idxs.len() && ri > 0 {
            let lj = left_idxs[li] & mask;
            let rj = mask ^ (right_src_idxs[ri - 1] & mask);
            if lj < rj {
                let u = left_vals[li];
                next_idxs.push(base + lj);
                next_vals.push(u);
                right_idxs.push(base + half + lj);
                right_vals.push(u.scale_m31(twiddles[lj]));
                li += 1;
            } else if rj < lj {
                let v = right_src_vals[ri - 1];
                next_idxs.push(base + rj);
                next_vals.push(v);
                right_idxs.push(base + half + rj);
                right_vals.push((-v).scale_m31(twiddles[rj]));
                ri -= 1;
            } else {
                let u = left_vals[li];
                let v = right_src_vals[ri - 1];
                next_idxs.push(base + lj);
                next_vals.push(u + v);
                right_idxs.push(base + half + lj);
                right_vals.push((u - v).scale_m31(twiddles[lj]));
                li += 1;
                ri -= 1;
            }
        }
        while li < left_idxs.len() {
            let lj = left_idxs[li] & mask;
            let u = left_vals[li];
            next_idxs.push(base + lj);
            next_vals.push(u);
            right_idxs.push(base + half + lj);
            right_vals.push(u.scale_m31(twiddles[lj]));
            li += 1;
        }
        while ri > 0 {
            let rj = mask ^ (right_src_idxs[ri - 1] & mask);
            let v = right_src_vals[ri - 1];
            next_idxs.push(base + rj);
            next_vals.push(v);
            right_idxs.push(base + half + rj);
            right_vals.push((-v).scale_m31(twiddles[rj]));
            ri -= 1;
        }
        next_idxs.extend_from_slice(right_idxs);
        next_vals.extend_from_slice(right_vals);
        cursor = end;
    }
}

/// Reduce one `l2_chunk`-sized buffer from stage `half` down to `group_size`,
/// fusing the final stage + group sum and bit-reversing `out_reduced` in place.
fn reduce_l2_chunk_ext<F: ExtensionField>(
    buf: &mut [F],
    twiddles: &[M31],
    half: usize,
    group_size: usize,
    l1_block: usize,
    out_reduced: &mut [F],
) {
    if half >= l1_block {
        reverse_stages_ext_range(buf, twiddles, half, l1_block / 2);
    }
    let start_h = half.min(l1_block / 2);
    let red_per_l1 = l1_block / group_size;
    let final_tw = &twiddles[group_size - 1..2 * group_size - 1];
    let butterfly = |u: F, v: F, t: M31| (u + v, (u - v).scale_m31(t));

    for (sub, red_sub) in buf
        .chunks_exact_mut(l1_block)
        .zip(out_reduced.chunks_exact_mut(red_per_l1))
    {
        if start_h > group_size {
            reverse_stages_ext_range(sub, twiddles, start_h, group_size);
        }
        #[allow(unused_mut)]
        let mut fused = false;
        #[cfg(feature = "simd-sha512")]
        if let (ExtSlice::Ext16(s_in), ExtSliceMut::Ext16(r_out)) =
            (F::as_ext_slice(sub), F::as_ext_slice_mut(red_sub))
        {
            fused = oboro_sha512_simd::circle_simd::try_reverse_stage_sum_ext16(
                s_in, group_size, final_tw, r_out,
            );
        }
        if !fused {
            reverse_stage(sub, group_size, final_tw, &butterfly);
            if group_size == 1 {
                red_sub.copy_from_slice(sub);
            } else {
                for (dst, grp) in red_sub.iter_mut().zip(sub.chunks_exact(group_size)) {
                    *dst = grp.iter().fold(F::ZERO, |acc, &v| acc + v);
                }
            }
        }
    }

    let log_chunk_g = out_reduced.len().trailing_zeros();
    for i in 0..out_reduced.len() {
        let rev = bit_rev(i, log_chunk_g);
        if i < rev {
            out_reduced.swap(i, rev);
        }
    }
}

#[inline]
fn add_assign_ext_slice<F: ExtensionField>(dst: &mut [F], src: &[F]) {
    #[cfg(feature = "simd-sha512")]
    if let (ExtSliceMut::Ext16(d), ExtSlice::Ext16(s)) =
        (F::as_ext_slice_mut(dst), F::as_ext_slice(src))
    {
        if oboro_sha512_simd::circle_simd::try_add_assign_ext16_slice(d, s) {
            return;
        }
    }
    for (a, &b) in dst.iter_mut().zip(src) {
        *a += b;
    }
}

fn flush_c_bucket_into_out<F: ExtensionField>(
    batch_reds: &[Vec<F>],
    present_mask: u32,
    bucket_start: usize,
    cols: usize,
    num_chunks: usize,
    chunk_g: usize,
    out: &mut [F],
) {
    if present_mask == 0 {
        return;
    }
    if num_chunks == 1 {
        add_assign_ext_slice(out, &batch_reds[0]);
        return;
    }
    const B_TILE: usize = 8;
    const C_TILE: usize = 16;
    let full_mask = (1u32 << cols) - 1;
    if present_mask == full_mask {
        let mut tile = [[F::ZERO; C_TILE]; B_TILE];
        let mut b0 = 0;
        while b0 < chunk_g {
            let rows = (chunk_g - b0).min(B_TILE);
            for (dc, red) in batch_reds[..cols].iter().enumerate() {
                for db in 0..rows {
                    tile[db][dc] = red[b0 + db];
                }
            }
            for (db, tile_row) in tile[..rows].iter().enumerate() {
                let off = (b0 + db) * num_chunks + bucket_start;
                add_assign_ext_slice(&mut out[off..off + cols], &tile_row[..cols]);
            }
            b0 += rows;
        }
    } else {
        let mut b0 = 0;
        while b0 < chunk_g {
            let rows = (chunk_g - b0).min(B_TILE);
            for (dc, red) in batch_reds[..cols].iter().enumerate() {
                if ((present_mask >> dc) & 1) == 0 {
                    continue;
                }
                for db in 0..rows {
                    out[(b0 + db) * num_chunks + bucket_start + dc] += red[b0 + db];
                }
            }
            b0 += rows;
        }
    }
}

fn merge_b_range_into_out<F: ExtensionField>(
    slots: &[Option<Vec<F>>],
    out_slice: &mut [F],
    b_start: usize,
    b_count: usize,
    num_chunks: usize,
) {
    const B_TILE: usize = 8;
    const C_TILE: usize = 16;
    let mut tile = [[F::ZERO; C_TILE]; B_TILE];
    let mut b_rel = 0;
    while b_rel < b_count {
        let rows = (b_count - b_rel).min(B_TILE);
        let b0 = b_start + b_rel;
        let mut c0 = 0;
        while c0 < num_chunks {
            let cols = (num_chunks - c0).min(C_TILE);
            let mut present = 0u32;
            for dc in 0..cols {
                if slots[c0 + dc].is_some() {
                    present |= 1u32 << dc;
                }
            }
            if present == 0 {
                c0 += cols;
                continue;
            }
            if present == (1u32 << cols) - 1 {
                for dc in 0..cols {
                    let red = slots[c0 + dc].as_ref().expect("present slot");
                    for db in 0..rows {
                        tile[db][dc] = red[b0 + db];
                    }
                }
                for (db, tile_row) in tile[..rows].iter().enumerate() {
                    let off = (b_rel + db) * num_chunks + c0;
                    add_assign_ext_slice(&mut out_slice[off..off + cols], &tile_row[..cols]);
                }
            } else {
                for dc in 0..cols {
                    if let Some(ref red) = slots[c0 + dc] {
                        for db in 0..rows {
                            out_slice[(b_rel + db) * num_chunks + c0 + dc] += red[b0 + db];
                        }
                    }
                }
            }
            c0 += cols;
        }
        b_rel += rows;
    }
}

fn merge_chunk_slots_into_out<F: ExtensionField>(
    slots: &[Option<Vec<F>>],
    out: &mut [F],
    log_chunk_g: u32,
    parallel: bool,
) {
    let num_chunks = slots.len();
    let chunk_g = 1usize << log_chunk_g;
    debug_assert_eq!(out.len(), chunk_g * num_chunks);
    if num_chunks == 1 {
        if let Some(ref red) = slots[0] {
            add_assign_ext_slice(out, red);
        }
        return;
    }
    let workers = if !parallel || cfg!(miri) || chunk_g < 16 || out.len() < 8_192 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |t| t.get())
            .min(16)
            .min(chunk_g / 8)
            .max(1)
    };
    if workers <= 1 {
        merge_b_range_into_out(slots, out, 0, chunk_g, num_chunks);
        return;
    }
    let b_per = chunk_g.div_ceil(workers).div_ceil(8) * 8;
    std::thread::scope(|scope| {
        for (w_idx, out_chunk) in out.chunks_mut(b_per * num_chunks).enumerate() {
            let b_start = w_idx * b_per;
            let b_count = out_chunk.len() / num_chunks;
            scope.spawn(move || {
                merge_b_range_into_out(slots, out_chunk, b_start, b_count, num_chunks);
            });
        }
    });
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

    fn check_forward_eval_ext_parallel<F: ExtensionField>(seed: F) {
        for log in [8u32, 9, 10] {
            let plan = CircleFftPlan::new(log).unwrap();
            let n = plan.domain_size();
            for active in [0usize, 1, 7, n / 4 - 3, n / 4, n / 2 - 5, n / 2, n - 9, n] {
                let mut cur = seed;
                let coeffs: Vec<F> = (0..active)
                    .map(|i| {
                        cur = cur.scale_m31(M31::new(37)) + F::from_m31(M31::new(i as u32 + 1));
                        cur
                    })
                    .collect();
                let mut serial = vec![F::ZERO; n];
                plan.forward_eval_ext(&coeffs, &mut serial).unwrap();
                let (rep, log_rep, start_half) = if active <= n / 4 {
                    (4usize, 2u32, 4usize)
                } else if active <= n / 2 {
                    (2usize, 1u32, 2usize)
                } else {
                    (1usize, 0u32, 1usize)
                };
                for num_blocks in [2usize, 4, 8, 16] {
                    if n / num_blocks < 16 {
                        continue;
                    }
                    let mut par = vec![F::ZERO; n];
                    plan.forward_eval_ext_parallel(
                        &coeffs, &mut par, rep, log_rep, start_half, num_blocks,
                    );
                    assert_eq!(
                        par, serial,
                        "forward_eval_ext_parallel mismatch log={log} active={active} num_blocks={num_blocks}"
                    );
                }
            }
        }
    }

    #[test]
    fn forward_eval_ext_parallel_matches_serial_in_both_fields() {
        check_forward_eval_ext_parallel(Ext12M31::W);
        check_forward_eval_ext_parallel(Ext16M31::from_m31_limbs([M31::TWO; 16]));
    }
}
