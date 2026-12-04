//! Compute exact contractions for an ordered cohort sharing one authenticated weight tile.
use oboro::core::{Ext16M31, M31};
use oboro::cuda::GpuKernelBackend;
use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::public_bf16_projection::Bf16ProjectionAnchor;
use std::error::Error;

const LANES: usize = 16;
const TILE_BYTES: usize = 16 << 20;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The caller checks the root before exposing `Bf16DigitSource::packed`.
/// Each returned vector is ordered by output row and then convolution diagonal.
pub(super) fn check_cohort(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &[i8],
    activations: &[Vec<u16>],
    expected: &[Vec<u16>],
) -> Result<Vec<Vec<i32>>> {
    check_chunks(backend, anchor, packed, activations, expected, TILE_BYTES)
}

fn check_chunks(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &[i8],
    activations: &[Vec<u16>],
    expected: &[Vec<u16>],
    tile_bytes: usize,
) -> Result<Vec<Vec<i32>>> {
    // The portable statement checks the entire prefix budget, T, K, and each
    // input's exact extent before allocating the potentially large result.
    anchor.joint_receipt_prefix_bytes(activations)?;
    if activations.len() != expected.len() || expected.iter().any(|out| out.len() != anchor.rows) {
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
    let lanes: Vec<_> = grids
        .iter()
        .enumerate()
        .flat_map(|(p, grid)| (0..grid.len()).map(move |d| (p, d)))
        .collect();
    let inputs = pack_inputs(activations, &grids, lanes.len(), k)?;
    let mut result: Vec<_> = grids
        .iter()
        .map(|x| Vec::with_capacity(rows * (dw + x.len() - 1)))
        .collect();

    // Limit the transposed i8 tile, the returned Ext16s and signed pair sums
    // together. The same transpose is used for every 16-lane activation group.
    let per_row = dw * (k + size_of::<Ext16M31>() + size_of::<i32>() * lanes.len());
    let tile_rows = (tile_bytes / per_row).clamp(1, rows);
    let mut weights = vec![0i8; k * tile_rows * dw];
    for first in (0..rows).step_by(tile_rows) {
        let count = tile_rows.min(rows - first);
        let cols = count * dw;
        let weights = &mut weights[..k * cols];
        // Blocking K bounds the stride between writes to [input][row][weight digit].
        for (block, slab) in weights.chunks_mut(32 * cols).enumerate() {
            for d in 0..dw {
                for r in 0..count {
                    let start = d * plane + (first + r) * padded_k + block * 32;
                    for (dst, &digit) in slab.chunks_exact_mut(cols).zip(&packed[start..]) {
                        dst[r * dw + d] = digit;
                    }
                }
            }
        }
        let mut sums: Vec<_> = grids.iter().map(|x| vec![0; cols * x.len()]).collect();
        for (group, x) in lanes.chunks(LANES).zip(inputs.chunks_exact(k)) {
            let components = backend.tensor_core_split_gemv_ext16(x, weights, cols)?;
            if components.len() != cols {
                return Err("incorrect joint split-GEMV extent".into());
            }
            for (col, value) in components.iter().enumerate() {
                let limbs = value.to_m31_limbs();
                if limbs[group.len()..].iter().any(|&v| v != M31::ZERO) {
                    return Err("nonzero unused joint split-GEMV lane".into());
                }
                for (&(p, digit), &v) in group.iter().zip(&limbs) {
                    sums[p][col * grids[p].len() + digit] = v.to_centered_i64() as i32;
                }
            }
        }
        for (p, cells) in sums.into_iter().enumerate() {
            let claims = Bf16ProjectionContractions::from_sums(
                anchor.weight_grid,
                grids[p],
                k,
                count,
                cells,
            )?;
            if claims.output_bits != expected[p][first..first + count] {
                return Err("joint projection differs from expected BF16 output".into());
            }
            result[p].extend(claims.diagonals()?);
        }
    }
    Ok(result)
}

// A base-field weight scales each tower limb independently. Pack each complete
// (position,digit) plane into its own lane, padding only the last lane group.
fn pack_inputs(
    activations: &[Vec<u16>],
    grids: &[Bf16DigitGrid],
    lane_count: usize,
    k: usize,
) -> Result<Vec<Ext16M31>> {
    let groups = lane_count.div_ceil(LANES);
    let mut out = vec![Ext16M31::ZERO; k * groups];
    let mut limbs = vec![M31::ZERO; groups * LANES];
    let mut digits = [0i8; 38];
    for i in 0..k {
        let mut offset = 0;
        for (x, &grid) in activations.iter().zip(grids) {
            let ds = &mut digits[..grid.len()];
            grid.digits(x[i], ds)?;
            for (&d, dest) in ds.iter().zip(&mut limbs[offset..]) {
                *dest = M31::from_i64(i64::from(d));
            }
            offset += grid.len();
        }
        for (group, ls) in limbs.chunks_exact(LANES).enumerate() {
            out[group * k + i] = Ext16M31::from_m31_limbs(ls.try_into().expect("complete tower"));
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
        assert!(Bf16DigitGrid::from_words(&xs[1]).unwrap().len() > LANES);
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
        // Force two output chunks (2 real rows, then 1). The last 16-lane
        // group mixes the end of one activation with all digits of the next.
        let cells: usize = reference.iter().map(|c| c.input_grid.len()).sum();
        let bytes = 2 * grid.len() * (anchor.k + size_of::<Ext16M31>() + size_of::<i32>() * cells);
        assert_eq!(
            check_chunks(&backend, &anchor, &packed, &xs, &ys, bytes).unwrap(),
            ds
        );
        let mut wrong = ys.clone();
        wrong[1][2] ^= 1;
        assert!(check_cohort(&backend, &anchor, &packed, &xs, &wrong).is_err());
        assert!(check_cohort(&backend, &anchor, &packed[1..], &xs, &ys).is_err());
        assert!(check_cohort(&backend, &anchor, &packed, &xs, &ys[..2]).is_err());
    }
}
