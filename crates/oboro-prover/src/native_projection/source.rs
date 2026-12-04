//! Registered BF16 digit planes in the physical Circle source layout.

use super::{filled, Bf16DigitGrid, GpuKernelBackend, NativeFpError, ProverError};
use oboro_core::{WireLimits, M31};
use oboro_cuda::FftDirection;
use oboro_ir::native_fp::MAX_NATIVE_DOT_LEN;
use oboro_pcs::{LigeritoLevelSpec, SaltedMerkleTree512};

// Up to 32 MiB of base cells per FFT or salted-leaf batch.
const BATCH_CELLS: usize = 1 << 23;

pub struct Bf16DigitSource {
    pub packed: Vec<i8>,
    pub columns: Vec<Vec<M31>>,
    pub tree: SaltedMerkleTree512,
}

impl Bf16DigitSource {
    /// Encode a complete output tile using the whole tensor's registered grid.
    /// Independent dyadic padding applies to the weight digit, output and input
    /// axes. The caller authenticates the raw checkpoint and tile interval.
    pub fn build(
        backend: &dyn GpuKernelBackend,
        words: &[u16],
        k: usize,
        grid: Bf16DigitGrid,
        level: &LigeritoLevelSpec,
        source_id: u32,
        salts: Vec<[u8; 64]>,
    ) -> Result<Self, ProverError> {
        if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) || words.is_empty() || words.len() % k != 0 {
            return Err(NativeFpError::Shape.into());
        }
        let rows = words.len() / k;
        let padded_k = k.next_power_of_two();
        let stride = rows
            .checked_next_power_of_two()
            .and_then(|r| r.checked_mul(padded_k))
            .ok_or(NativeFpError::Shape)?;
        let packed_len = stride
            .checked_mul(grid.len().next_power_of_two())
            .ok_or(NativeFpError::Shape)?;
        let width = 1usize
            .checked_shl(level.log_cols)
            .ok_or(NativeFpError::Shape)?;
        let active = 1usize
            .checked_shl(level.log_rows)
            .ok_or(NativeFpError::Shape)?;
        let log_n = level
            .log_cols
            .checked_add(level.blowup_bits)
            .ok_or(NativeFpError::Shape)?;
        if level.level != 0
            || level.blowup_bits == 0
            || !(1..=23).contains(&log_n)
            || width < padded_k
            || active.checked_mul(width) != Some(packed_len)
            || active > WireLimits::default().max_active_rows as usize
            || salts.len() != 1usize << log_n
        {
            return Err(NativeFpError::Shape.into());
        }

        let mut packed = filled(packed_len, 0i8)?;
        let dw = grid.len();
        // Check and decompose each distinct BF16 bit pattern once per tile.
        let mut digits = filled(65536 * dw, 0i8)?;
        let mut seen = filled(65536, false)?;
        for (row, src) in words.chunks_exact(k).enumerate() {
            for (col, &raw) in src.iter().enumerate() {
                let i = usize::from(raw);
                let ds = &mut digits[i * dw..(i + 1) * dw];
                if !seen[i] {
                    grid.digits(raw, ds)?;
                    seen[i] = true;
                }
                let idx = row * padded_k + col;
                for (d, &v) in ds.iter().enumerate() {
                    packed[d * stride + idx] = v;
                }
            }
        }
        let columns = encode(backend, &packed, width, salts.len())?;
        let tree = SaltedMerkleTree512::build_with_hashers::<ProverError>(
            source_id,
            &columns,
            salts,
            |id, rows, columns, salts, hashes| {
                let batch = (BATCH_CELLS / rows as usize).max(1).min(columns.len());
                let mut flat = Vec::with_capacity(batch * rows as usize);
                for (block, ((cs, ss), hs)) in columns
                    .chunks(batch)
                    .zip(salts.chunks(batch))
                    .zip(hashes.chunks_mut(batch))
                    .enumerate()
                {
                    flat.clear();
                    for column in cs {
                        flat.extend_from_slice(column);
                    }
                    backend.sha512_salted_leaves(
                        id,
                        rows,
                        (block * batch) as u64,
                        &flat,
                        ss,
                        hs,
                    )?;
                }
                Ok(())
            },
            |children, parents| Ok(backend.sha512_merkle_layer(children, parents)?),
        )?;
        Ok(Self {
            packed,
            columns,
            tree,
        })
    }
}

fn encode(
    backend: &dyn GpuKernelBackend,
    packed: &[i8],
    width: usize,
    n: usize,
) -> Result<Vec<Vec<M31>>, ProverError> {
    let active = packed.len() / width;
    let batch = (BATCH_CELLS / n).max(1).min(active);
    let mut work = filled(batch * n, M31::ZERO)?;
    let mut columns: Vec<_> = (0..n).map(|_| Vec::with_capacity(active)).collect();
    let lift: [M31; 256] = std::array::from_fn(|b| M31::from_i64(i64::from(b as i8)));
    for rows in packed.chunks(batch * width) {
        let count = rows.len() / width;
        let work = &mut work[..count * n];
        for (src, dst) in rows.chunks_exact(width).zip(work.chunks_exact_mut(n)) {
            for (word, &v) in dst[..width].iter_mut().zip(src) {
                *word = lift[v as u8 as usize];
            }
            dst[width..].fill(M31::ZERO);
        }
        backend.circle_fft_batch_m31(work, n, FftDirection::Forward)?;
        for (col, out) in columns.iter_mut().enumerate() {
            for row in work.chunks_exact(n) {
                out.push(row[col]);
            }
        }
    }
    Ok(columns)
}
