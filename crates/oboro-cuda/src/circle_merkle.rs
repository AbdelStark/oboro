//! Shared shape checks for the CPU and CUDA Circle and VZP operations.

use crate::gemv_tc::reserved_vec;
use crate::CudaError;
use oboro_core::{Ext16M31, Redacted, M31};
use oboro_pcs::circle::{CircleError, CircleFftPlan};

/// Direction of the base-field transform on a standard odd Circle coset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FftDirection {
    /// Circle coefficients to evaluations in the standard odd-coset order.
    Forward,
    /// Evaluations in standard order to Circle coefficients.
    Inverse,
}

pub(crate) fn circle_log(total: usize, row_len: usize) -> Result<u32, CudaError> {
    if !row_len.is_power_of_two() || !(2..=1 << 23).contains(&row_len) || total % row_len != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "Circle rows must have power-of-two width 2..=2^23 and fill the batch",
        });
    }
    Ok(row_len.trailing_zeros())
}

pub(crate) fn circle_error(e: CircleError) -> CudaError {
    match e {
        CircleError::FftAllocationFailed { .. } => CudaError::AllocationFailed,
        _ => CudaError::KernelLaunchFailed {
            reason: "could not evaluate the canonical Circle plan",
        },
    }
}

pub(crate) fn cpu_circle(
    rows: &mut [M31],
    row_len: usize,
    direction: FftDirection,
) -> Result<(), CudaError> {
    let log = circle_log(rows.len(), row_len)?;
    if rows.is_empty() {
        return Ok(());
    }
    let plan = CircleFftPlan::cached(log).map_err(circle_error)?;
    if direction == FftDirection::Forward {
        let num_rows = rows.len() / row_len;
        let avail = if cfg!(miri) {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
        };
        let batch_words = 8 * row_len;
        let full = rows.len() / batch_words * batch_words;
        let groups = full / batch_words;
        // When there are too few 8-row batches to keep half the cores busy (e.g.
        // 16 level-0 digit rows on 16 cores), parallelize per-row `forward_eval_m31`
        // across all cores instead of starving cores on 2 batches.
        if avail >= 4 && num_rows >= 4 && rows.len() >= 1 << 17 && groups * 2 < avail {
            let workers = avail.min(num_rows);
            let rows_per_worker = num_rows.div_ceil(workers);
            let plan_ref = &plan;
            std::thread::scope(|scope| {
                let handles: Vec<_> = rows
                    .chunks_mut(rows_per_worker * row_len)
                    .map(|chunk| {
                        scope.spawn(move || -> Result<(), CudaError> {
                            let mut scratch = Redacted::new(reserved_vec(row_len)?);
                            scratch.expose_secret_mut().resize(row_len, M31::ZERO);
                            for row in chunk.chunks_exact_mut(row_len) {
                                // Only inspect public power-of-two blowup zero tails
                                // (n/4 or n/2) so secret coefficient prefixes are never
                                // branched on.
                                let active = if row_len >= 4
                                    && row[row_len / 4..].iter().all(|&c| c == M31::ZERO)
                                {
                                    row_len / 4
                                } else if row_len >= 2
                                    && row[row_len / 2..].iter().all(|&c| c == M31::ZERO)
                                {
                                    row_len / 2
                                } else {
                                    row_len
                                };
                                let out = scratch.expose_secret_mut();
                                plan_ref
                                    .forward_eval_m31(&row[..active], out)
                                    .map_err(circle_error)?;
                                row.copy_from_slice(out);
                            }
                            Ok(())
                        })
                    })
                    .collect();
                for handle in handles {
                    handle
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                }
                Ok::<(), CudaError>(())
            })?;
            return Ok(());
        }
        let workers = if cfg!(miri) || groups < 2 || full < 1 << 17 {
            1
        } else {
            avail.min(groups)
        };
        if workers <= 1 {
            for group in rows[..full].chunks_exact_mut(batch_words) {
                plan.forward_eval_m31_batch8(group).map_err(circle_error)?;
            }
        } else {
            let groups_per_worker = groups.div_ceil(workers);
            let chunk_words = groups_per_worker * batch_words;
            let plan_ref = &plan;
            std::thread::scope(|scope| {
                let handles: Vec<_> = rows[..full]
                    .chunks_mut(chunk_words)
                    .map(|chunk| {
                        scope.spawn(move || -> Result<(), CudaError> {
                            for group in chunk.chunks_exact_mut(batch_words) {
                                plan_ref
                                    .forward_eval_m31_batch8(group)
                                    .map_err(circle_error)?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                for handle in handles {
                    handle
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                }
                Ok::<(), CudaError>(())
            })?;
        }
        if full < rows.len() {
            let mut scratch = Redacted::new(reserved_vec(row_len)?);
            scratch.expose_secret_mut().resize(row_len, M31::ZERO);
            for row in rows[full..].chunks_exact_mut(row_len) {
                let out = scratch.expose_secret_mut();
                plan.forward_eval_m31(row, out).map_err(circle_error)?;
                row.copy_from_slice(out);
            }
        }
        return Ok(());
    }
    let num_rows = rows.len() / row_len;
    let inv_workers = if cfg!(miri) || num_rows < 2 || rows.len() < 1 << 17 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
            .min(num_rows)
    };
    if inv_workers <= 1 {
        let mut scratch = Redacted::new(reserved_vec(row_len)?);
        scratch.expose_secret_mut().resize(row_len, M31::ZERO);
        for row in rows.chunks_exact_mut(row_len) {
            let out = scratch.expose_secret_mut();
            plan.inverse_coeff_m31(row, out).map_err(circle_error)?;
            row.copy_from_slice(out);
        }
    } else {
        let rows_per_worker = num_rows.div_ceil(inv_workers);
        let plan_ref = &plan;
        std::thread::scope(|scope| {
            let handles: Vec<_> = rows
                .chunks_mut(rows_per_worker * row_len)
                .map(|chunk| {
                    scope.spawn(move || -> Result<(), CudaError> {
                        let mut scratch = Redacted::new(reserved_vec(row_len)?);
                        scratch.expose_secret_mut().resize(row_len, M31::ZERO);
                        for row in chunk.chunks_exact_mut(row_len) {
                            let out = scratch.expose_secret_mut();
                            plan_ref.inverse_coeff_m31(row, out).map_err(circle_error)?;
                            row.copy_from_slice(out);
                        }
                        Ok(())
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
            }
            Ok::<(), CudaError>(())
        })?;
    }
    Ok(())
}

/// Row-major codeword of signed digit rows, each zero-extended from `width`
/// coefficients to `n`. Backends without a resident encoder build it on the host.
pub(crate) fn source_codeword<B: crate::GpuKernelBackend + ?Sized>(
    backend: &B,
    digits: &[i8],
    width: usize,
    n: usize,
) -> Result<Vec<M31>, CudaError> {
    if !(1..=n).contains(&width) || digits.is_empty() || digits.len() % width != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "digit rows must be whole, nonempty and no wider than the codeword",
        });
    }
    let num_rows = digits.len() / width;
    let words = num_rows.checked_mul(n).ok_or(CudaError::AllocationFailed)?;
    let mut work = vec![M31::ZERO; words];
    let lift: [M31; 256] = std::array::from_fn(|b| M31::from_i64(i64::from(b as i8)));
    let workers = if cfg!(miri) || num_rows < 2 || words < 1 << 17 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |t| t.get())
            .min(16)
            .min(num_rows)
    };
    if workers <= 1 {
        for (src, dst) in digits.chunks_exact(width).zip(work.chunks_exact_mut(n)) {
            for (slot, &d) in dst[..width].iter_mut().zip(src) {
                *slot = lift[d as u8 as usize];
            }
        }
    } else {
        let per = num_rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (src_chunk, dst_chunk) in digits.chunks(per * width).zip(work.chunks_mut(per * n)) {
                scope.spawn(move || {
                    for (src, dst) in src_chunk
                        .chunks_exact(width)
                        .zip(dst_chunk.chunks_exact_mut(n))
                    {
                        for (slot, &d) in dst[..width].iter_mut().zip(src) {
                            *slot = lift[d as u8 as usize];
                        }
                    }
                });
            }
        });
    }
    backend.circle_fft_batch_m31(&mut work, n, FftDirection::Forward)?;
    Ok(work)
}

/// Row-major codeword of canonical `M31` witness rows, each zero-extended from
/// `width` coefficients to `n`. Backends without a resident encoder build it on the host.
pub(crate) fn m31_source_codeword<B: crate::GpuKernelBackend + ?Sized>(
    backend: &B,
    values: &[M31],
    width: usize,
    n: usize,
) -> Result<Vec<M31>, CudaError> {
    if !(1..=n).contains(&width) || values.is_empty() || values.len() % width != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "witness rows must be whole, nonempty and no wider than the codeword",
        });
    }
    let num_rows = values.len() / width;
    let words = num_rows.checked_mul(n).ok_or(CudaError::AllocationFailed)?;
    let mut work = vec![M31::ZERO; words];
    let workers = if cfg!(miri) || num_rows < 2 || words < 1 << 17 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |t| t.get())
            .min(16)
            .min(num_rows)
    };
    if workers <= 1 {
        for (src, dst) in values.chunks_exact(width).zip(work.chunks_exact_mut(n)) {
            dst[..width].copy_from_slice(src);
        }
    } else {
        let per = num_rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (src_chunk, dst_chunk) in values.chunks(per * width).zip(work.chunks_mut(per * n)) {
                scope.spawn(move || {
                    for (src, dst) in src_chunk
                        .chunks_exact(width)
                        .zip(dst_chunk.chunks_exact_mut(n))
                    {
                        dst[..width].copy_from_slice(src);
                    }
                });
            }
        });
    }
    backend.circle_fft_batch_m31(&mut work, n, FftDirection::Forward)?;
    Ok(work)
}

/// Transpose a row-major `rows x n` codeword into a flat column-major `n x rows`
/// buffer using an 8x64 L1-resident tile parallelized across column blocks.
pub(crate) fn transpose_codeword_flat(codeword: &[M31], n: usize) -> Result<Vec<M31>, CudaError> {
    if n == 0 || codeword.len() % n != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "codeword length must be a multiple of domain width",
        });
    }
    let rows = codeword.len() / n;
    let mut out = vec![M31::ZERO; codeword.len()];
    if codeword.is_empty() {
        return Ok(out);
    }
    const COL_BLOCK: usize = 64;
    const ROW_BLOCK: usize = 8;
    let physical: Vec<&[M31]> = codeword.chunks_exact(n).collect();
    let transpose_range = |col_start: usize, dst_flat: &mut [M31], phys: &[&[M31]]| {
        let mut tile = [[M31::ZERO; ROW_BLOCK]; COL_BLOCK];
        for (block_idx, dst_block) in dst_flat.chunks_mut(COL_BLOCK * rows).enumerate() {
            let offset = col_start + block_idx * COL_BLOCK;
            let cols = dst_block.len() / rows;
            for (rg_idx, row_group) in phys.chunks(ROW_BLOCK).enumerate() {
                let row_off = rg_idx * ROW_BLOCK;
                let r_cnt = row_group.len();
                for (r, phys_row) in row_group.iter().enumerate() {
                    let cells = &phys_row[offset..offset + cols];
                    for (dst, &cell) in tile[..cols].iter_mut().zip(cells) {
                        dst[r] = cell;
                    }
                }
                for (c, src) in tile[..cols].iter().enumerate() {
                    let base = c * rows + row_off;
                    dst_block[base..base + r_cnt].copy_from_slice(&src[..r_cnt]);
                }
            }
        }
    };
    let workers = if cfg!(miri) || n < 1024 || codeword.len() < 1 << 17 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |t| t.get())
            .min(16)
            .min((n / COL_BLOCK).max(1))
    };
    if workers <= 1 {
        transpose_range(0, &mut out, &physical);
    } else {
        let cols_per_worker = n.div_ceil(workers).div_ceil(COL_BLOCK) * COL_BLOCK;
        let phys_ref = &physical;
        std::thread::scope(|scope| {
            for (chunk_idx, dst_chunk) in out.chunks_mut(cols_per_worker * rows).enumerate() {
                let col_start = chunk_idx * cols_per_worker;
                scope.spawn(move || transpose_range(col_start, dst_chunk, phys_ref));
            }
        });
    }
    Ok(out)
}

pub(crate) fn check_parents(children: usize, parents: usize) -> Result<(), CudaError> {
    if parents.checked_mul(2) != Some(children) {
        return Err(CudaError::InvalidKernelShape {
            reason: "Merkle parent count requires exactly two children per output",
        });
    }
    Ok(())
}

pub(crate) fn check_leaves(
    rows: u32,
    first: u64,
    words: usize,
    salts: usize,
    outputs: usize,
) -> Result<(), CudaError> {
    if salts != outputs || outputs.checked_mul(rows as usize) != Some(words) {
        return Err(CudaError::InvalidKernelShape {
            reason: "VZP leaves require one salt and one complete column per output",
        });
    }
    if outputs != 0
        && u64::try_from(outputs - 1)
            .ok()
            .and_then(|i| first.checked_add(i))
            .is_none()
    {
        return Err(CudaError::InvalidKernelShape {
            reason: "final VZP column index exceeds u64",
        });
    }
    Ok(())
}

pub(crate) fn check_subtree(
    children: usize,
    levels: u32,
    emit_all_levels: bool,
    out_len: usize,
) -> Result<usize, CudaError> {
    if !(1..=6).contains(&levels) {
        return Err(CudaError::InvalidKernelShape {
            reason: "Merkle subtree levels must lie in 1..=6",
        });
    }
    let factor = 1usize << levels;
    if children % factor != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "Merkle subtree children count must be a multiple of 2^levels",
        });
    }
    let num_subtrees = children >> levels;
    let expected = if emit_all_levels {
        children - num_subtrees
    } else {
        num_subtrees
    };
    if out_len != expected {
        return Err(CudaError::InvalidKernelShape {
            reason: "Merkle subtree output slice length mismatch",
        });
    }
    Ok(num_subtrees)
}

pub(crate) fn circle_ext16_log(total: usize, row_len: usize) -> Result<u32, CudaError> {
    if !row_len.is_power_of_two() || !(2..=1 << 20).contains(&row_len) || total % row_len != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "Ext16 Circle rows must have power-of-two width 2..=2^20 and fill the batch",
        });
    }
    Ok(row_len.trailing_zeros())
}

pub(crate) fn cpu_circle_ext16(
    rows: &mut [Ext16M31],
    row_len: usize,
    direction: FftDirection,
) -> Result<(), CudaError> {
    let log = circle_ext16_log(rows.len(), row_len)?;
    if rows.is_empty() {
        return Ok(());
    }
    let plan = CircleFftPlan::cached(log).map_err(circle_error)?;
    match direction {
        FftDirection::Forward => {
            let mut scratch = Redacted::new(reserved_vec(row_len)?);
            scratch.expose_secret_mut().resize(row_len, Ext16M31::ZERO);
            for row in rows.chunks_exact_mut(row_len) {
                let out = scratch.expose_secret_mut();
                plan.forward_eval_ext(row, out).map_err(circle_error)?;
                row.copy_from_slice(out);
            }
        }
        FftDirection::Inverse => {
            // Apply base-field inverse Circle transform independently per M31 limb.
            let mut lane_in = Redacted::new(reserved_vec(row_len)?);
            lane_in.expose_secret_mut().resize(row_len, M31::ZERO);
            let mut lane_out = Redacted::new(reserved_vec(row_len)?);
            lane_out.expose_secret_mut().resize(row_len, M31::ZERO);
            let mut out_limbs = Redacted::new(reserved_vec::<[M31; 16]>(row_len)?);
            out_limbs
                .expose_secret_mut()
                .resize(row_len, [M31::ZERO; 16]);
            for row in rows.chunks_exact_mut(row_len) {
                for limb in 0..16 {
                    {
                        let src = lane_in.expose_secret_mut();
                        for (dst, val) in src.iter_mut().zip(row.iter()) {
                            *dst = val.to_m31_limbs()[limb];
                        }
                    }
                    plan.inverse_coeff_m31(lane_in.expose_secret(), lane_out.expose_secret_mut())
                        .map_err(circle_error)?;
                    for (dst, &val) in out_limbs
                        .expose_secret_mut()
                        .iter_mut()
                        .zip(lane_out.expose_secret())
                    {
                        dst[limb] = val;
                    }
                }
                for (dst, &limbs) in row.iter_mut().zip(out_limbs.expose_secret()) {
                    *dst = Ext16M31::from_m31_limbs(limbs);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn cpu_ext16_fold_rows(
    table: &[Ext16M31],
    width: usize,
    challenge: Ext16M31,
) -> Result<Vec<Ext16M31>, CudaError> {
    if width == 0 || table.len() % (2 * width) != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "Ext16 fold_rows requires nonzero width and even row pairs",
        });
    }
    let half = table.len() / 2;
    let mut out = reserved_vec(half)?;
    for pair in table.chunks_exact(2 * width) {
        let (a, b) = pair.split_at(width);
        for (&va, &vb) in a.iter().zip(b) {
            out.push(va + challenge * (vb - va));
        }
    }
    Ok(out)
}

pub(crate) fn cpu_ext16_row_round(
    data: &[Ext16M31],
    weights: &[Ext16M31],
    width: usize,
) -> Result<[Ext16M31; 3], CudaError> {
    if width == 0 || data.len() != weights.len() || data.len() % (2 * width) != 0 {
        return Err(CudaError::InvalidKernelShape {
            reason: "Ext16 row_round requires equal-length even row pairs and nonzero width",
        });
    }
    let pairs = data.len() / (2 * width);
    if (pairs as u64).saturating_mul(width as u64) > u64::from(u32::MAX) {
        return Err(CudaError::InvalidKernelShape {
            reason: "Ext16 row_round item count exceeds u32::MAX",
        });
    }
    let mut sums = [Ext16M31::ZERO; 3];
    for (pair, w_pair) in data
        .chunks_exact(2 * width)
        .zip(weights.chunks_exact(2 * width))
    {
        let (a, b) = pair.split_at(width);
        let (u, v) = w_pair.split_at(width);
        let part = Ext16M31::row_round_pair(a, b, u, v);
        sums[0] += part[0];
        sums[1] += part[1];
        sums[2] += part[2];
    }
    Ok(sums)
}

/// Apply the transpose of the forward Circle generator `G^T` to `values` in place.
fn cpu_transpose_ext16_in_place(plan: &CircleFftPlan, values: &mut [Ext16M31]) {
    let n = values.len();
    let log_n = n.trailing_zeros();
    let twiddles = plan.forward_twiddles();
    let mut half = n / 2;
    while half >= 1 {
        let stage_tw = &twiddles[half - 1..2 * half - 1];
        if half == 1 {
            let t = stage_tw[0];
            for pair in values.chunks_exact_mut(2) {
                let u = pair[0];
                let v = pair[1];
                pair[0] = u + v;
                pair[1] = (u - v).scale_m31(t);
            }
        } else {
            let quarter = half / 2;
            for group in values.chunks_exact_mut(2 * half) {
                let (left, right) = group.split_at_mut(half);
                let (left_lo, left_hi) = left.split_at_mut(quarter);
                let (right_lo, right_hi) = right.split_at_mut(quarter);
                let (tw_lo, tw_hi) = stage_tw.split_at(quarter);
                for j in 0..quarter {
                    let k = quarter - 1 - j;
                    let l0 = left_lo[j];
                    let l1 = left_hi[k];
                    let r0 = right_lo[j];
                    let r1 = right_hi[k];
                    left_lo[j] = l0 + r1;
                    right_lo[j] = (l0 - r1).scale_m31(tw_lo[j]);
                    left_hi[k] = l1 + r0;
                    right_hi[k] = (l1 - r0).scale_m31(tw_hi[k]);
                }
            }
        }
        half /= 2;
    }
    for i in 0..n {
        let rev = i.reverse_bits() >> (usize::BITS - log_n);
        if i < rev {
            values.swap(i, rev);
        }
    }
}

pub(crate) fn cpu_ext16_batched_weights(
    log_domain: u32,
    running: &[Ext16M31],
    indices: &[usize],
    betas: &[Ext16M31],
) -> Result<Vec<Ext16M31>, CudaError> {
    if !(1..=20).contains(&log_domain) {
        return Err(CudaError::InvalidKernelShape {
            reason: "Ext16 batched_weights log_domain must lie in 1..=20",
        });
    }
    let n = 1usize << log_domain;
    if running.is_empty()
        || !running.len().is_power_of_two()
        || running.len() > n
        || indices.len() != betas.len()
        || indices.iter().any(|&i| i >= n)
    {
        return Err(CudaError::InvalidKernelShape {
            reason: "invalid Ext16 batched_weights geometry or query index",
        });
    }
    if indices.is_empty() {
        return Ok(running.to_vec());
    }
    let plan = CircleFftPlan::cached(log_domain).map_err(circle_error)?;
    let mut dense = Redacted::new(reserved_vec(n)?);
    dense.expose_secret_mut().resize(n, Ext16M31::ZERO);
    for (&idx, &beta) in indices.iter().zip(betas) {
        dense.expose_secret_mut()[idx] += beta;
    }
    cpu_transpose_ext16_in_place(&plan, dense.expose_secret_mut());
    let mut out = reserved_vec(running.len())?;
    for (&r, &g) in running.iter().zip(&dense.expose_secret()[..running.len()]) {
        out.push(r + g);
    }
    Ok(out)
}
