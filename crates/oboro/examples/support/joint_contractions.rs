//! Compute exact contractions for an ordered cohort sharing one authenticated weight tile.
use oboro::cuda::GpuKernelBackend;
use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::public_bf16_projection::{profile, Bf16ProjectionAnchor};
use std::error::Error;

// Bounds one uploaded weight slice together with its returned sums. A whole
// reply has about 4,000 digit lanes, so a smaller slice would re-send them often.
const CHUNK_BYTES: usize = 256 << 20;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
/// One cohort's activations and the outputs expected for them, by position.
pub(super) type Cohort<'a, O = Vec<u16>> = (&'a [Vec<u16>], &'a [O]);

/// The caller checks the root before exposing `Bf16DigitSource::packed`.
/// Each returned vector is ordered by output row and then convolution diagonal.
pub(super) fn check_cohort(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &[i8],
    activations: &[Vec<u16>],
    expected: &[Vec<u16>],
) -> Result<Vec<Vec<i32>>> {
    let mut all = check_cohorts(backend, anchor, packed, &[(activations, expected)])?;
    let diagonals = all.pop().expect("one cohort");
    for ((x, sums), outputs) in activations.iter().zip(&diagonals).zip(expected) {
        Bf16ProjectionContractions::verify_diagonal_outputs(
            anchor.weight_grid,
            Bf16DigitGrid::from_words(x)?,
            anchor.k,
            anchor.rows,
            sums,
            outputs,
        )
        .map_err(|_| "joint projection differs from expected BF16 output")?;
    }
    Ok(diagonals)
}

/// The diagonals of every cohort, in order. Each weight digit's rows go to the
/// backend once per output chunk for all positions of all cohorts. The outputs fix
/// the extents only: the opening that absorbs the diagonals checks them against
/// the outputs before its first challenge, and `check_cohort` checks them here.
pub(super) fn check_cohorts<O: AsRef<[u16]>>(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &[i8],
    cohorts: &[Cohort<'_, O>],
) -> Result<Vec<Vec<Vec<i32>>>> {
    for (activations, expected) in cohorts {
        // The portable statement checks the entire prefix budget, T, K, and each
        // input's exact extent before allocating the potentially large result.
        anchor.joint_receipt_prefix_bytes(activations)?;
        if activations.len() != expected.len() {
            return Err("incorrect joint projection output extent".into());
        }
    }
    let activations: Vec<_> = cohorts.iter().flat_map(|c| c.0).collect();
    let expected: Vec<&[u16]> = cohorts
        .iter()
        .flat_map(|c| c.1.iter().map(AsRef::as_ref))
        .collect();
    let mut flat = check_chunks(
        backend,
        anchor,
        packed,
        &activations,
        &expected,
        CHUNK_BYTES,
    )?
    .into_iter();
    Ok(cohorts
        .iter()
        .map(|c| flat.by_ref().take(c.0.len()).collect())
        .collect())
}

fn check_chunks(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &[i8],
    activations: &[&Vec<u16>],
    expected: &[&[u16]],
    chunk_bytes: usize,
) -> Result<Vec<Vec<i32>>> {
    if expected.iter().any(|out| out.len() != anchor.rows) {
        return Err("incorrect joint projection output extent".into());
    }
    let (k, rows, dw) = (anchor.k, anchor.rows, anchor.weight_grid.len());
    let padded_k = k.next_power_of_two();
    let plane = padded_k
        .checked_mul(rows.next_power_of_two())
        .ok_or("weight plane overflow")?;
    if plane.checked_mul(dw.next_power_of_two()) != Some(packed.len()) {
        return Err("incorrect registered weight plane extent".into());
    }
    let grids = activations
        .iter()
        .map(|x| Bf16DigitGrid::from_words(x))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let started = profile::start();
    let lanes = pack_lanes(activations, &grids, k, padded_k)?;
    profile::add(profile::DIGIT_LANES, started);
    let width = lanes.len() / padded_k;
    let digits: Vec<_> = grids.iter().map(|g| g.len()).collect();
    // Row chunks arrive in order, so every position's sums are appended once.
    let mut result: Vec<_> = grids
        .iter()
        .map(|x| Vec::with_capacity(rows * (dw + x.len() - 1)))
        .collect();

    // Limit one weight slice together with its returned sums.
    let chunk_rows = (chunk_bytes / (padded_k + size_of::<i32>() * width)).clamp(1, rows);
    for first in (0..rows).step_by(chunk_rows) {
        let count = chunk_rows.min(rows - first);
        // Plane d of the registered digits holds K-contiguous rows at d * plane.
        let start = first * padded_k;
        let weights = &packed[start..(dw - 1) * plane + start + count * padded_k];
        let started = profile::start();
        let sums = backend.int8_diagonals(weights, plane, dw, count, &lanes, padded_k, &digits)?;
        profile::add(profile::DEVICE_SUMS, started);
        let started = profile::start();
        let mut sums = sums.as_slice();
        for (diagonals, grid) in result.iter_mut().zip(&grids) {
            let pitch = dw + grid.len() - 1;
            let (chunk, rest) = sums
                .split_at_checked(count * pitch)
                .ok_or("incorrect joint diagonal extent")?;
            diagonals.extend_from_slice(chunk);
            sums = rest;
        }
        if !sums.is_empty() {
            return Err("incorrect joint diagonal extent".into());
        }
        profile::add(profile::SUMS_COPY, started);
    }
    Ok(result)
}

// One unsigned byte lane per (position, digit) plane, each `stride` bytes with
// signed zeros past K, then one lane of ones. A signed digit travels as digit + 128.
fn pack_lanes(
    activations: &[&Vec<u16>],
    grids: &[Bf16DigitGrid],
    k: usize,
    stride: usize,
) -> Result<Vec<u8>> {
    let planes: usize = grids.iter().map(|x| x.len()).sum();
    // Keep the unit lane valid across the whole padded width. Padding
    // contributes exactly (128 - 128 * 1) * w = 0 for every weight.
    let mut out = vec![128u8; (planes + 1) * stride];
    let (mut rest, ones) = out.split_at_mut(planes * stride);
    ones.fill(1);
    for (x, &grid) in activations.iter().zip(grids) {
        let (block, tail) = rest.split_at_mut(grid.len() * stride);
        rest = tail;
        // Every digit starts as zero. A word then sets its one or two digits.
        for (i, &word) in x[..k].iter().enumerate() {
            let (plane, low, high) = grid.digit_pair(word)?;
            block[plane * stride + i] = (low as u8).wrapping_add(128);
            if high != 0 {
                block[(plane + 1) * stride + i] = (high as u8).wrapping_add(128);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::pcs::LigeritoLevelSpec;

    #[test]
    fn ragged_digit_planes_match_independent_per_position_dots() {
        let weights = [
            0x3f80, 0xc300, 0x3fc0, 0, 0x4080, 0xc000, 0x8000, 0x3f80, 0x4300, 0, 0xbe80, 0x3f00,
            0xc000, 0x4040, 0x4000,
        ];
        let xs = vec![
            vec![0x4000, 0xbf80, 0x8000, 0x4000, 0x3f80],
            vec![0x0080, 0x3f80, 0xbe80, 0, 0xc040],
            vec![0; 5],
        ];
        let grid = Bf16DigitGrid::from_words(&weights).unwrap();
        assert_eq!(grid.len(), 2);
        let level = |level, log_cols| LigeritoLevelSpec {
            level,
            log_cols,
            log_rows: 1,
            blowup_bits: 1,
            cap_depth: 2,
            q_queries: 1800,
        };
        let anchor = Bf16ProjectionAnchor {
            root: [0; 64],
            raw_sha512: [0; 64],
            weight_grid: grid,
            rows: 3,
            k: 5,
            low_output_bits: 2,
            levels: vec![level(0, 5), level(1, 4)],
            source_ids: vec![19, 20],
        };
        let mut packed = vec![0; 2 * 4 * 8];
        for (r, row) in weights.chunks_exact(5).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                let mut digits = [0; 2];
                grid.digits(v, &mut digits).unwrap();
                for (d, &cell) in digits.iter().enumerate() {
                    packed[d * 32 + r * 8 + i] = cell;
                }
            }
        }
        let reference: Vec<_> = xs
            .iter()
            .map(|x| Bf16ProjectionContractions::from_operands(&weights, x).unwrap())
            .collect();
        let ys: Vec<_> = reference.iter().map(|c| c.output_bits.clone()).collect();
        let ds: Vec<_> = reference.iter().map(|c| c.diagonals().unwrap()).collect();
        let backend = CpuReferenceGpuBackend;
        assert_eq!(
            check_cohort(&backend, &anchor, &packed, &xs, &ys).unwrap(),
            ds
        );
        // Force two output chunks (2 real rows, then 1).
        let cells: usize = reference.iter().map(|c| c.input_grid.len()).sum();
        let bytes = 2 * (8 + size_of::<i32>() * (cells + 1));
        let (x_refs, y_refs): (Vec<_>, Vec<&[u16]>) =
            (xs.iter().collect(), ys.iter().map(Vec::as_slice).collect());
        assert_eq!(
            check_chunks(&backend, &anchor, &packed, &x_refs, &y_refs, bytes).unwrap(),
            ds
        );
        // Two cohorts share the chunks and come back in their own order and sizes.
        let split = check_cohorts(
            &backend,
            &anchor,
            &packed,
            &[(&xs[..1], &ys[..1]), (&xs[1..], &ys[1..])],
        )
        .unwrap();
        assert_eq!(split, [ds[..1].to_vec(), ds[1..].to_vec()]);
        // The many-cohort entry fixes extents. Its caller's opening checks the outputs.
        assert!(check_cohorts(&backend, &anchor, &packed, &[(&xs[..1], &ys[..2])]).is_err());
        let mut wrong = ys.clone();
        wrong[1][2] ^= 1;
        assert!(check_cohort(&backend, &anchor, &packed, &xs, &wrong).is_err());
        assert!(check_cohort(&backend, &anchor, &packed[1..], &xs, &ys).is_err());
        assert!(check_cohort(&backend, &anchor, &packed, &xs, &ys[..2]).is_err());
    }
}
