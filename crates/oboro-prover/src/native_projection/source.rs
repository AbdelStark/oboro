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

/// The same registered source for a prover that keeps no codeword. The backend
/// encodes the digit planes where it hashes them, and again when an opening
/// names its columns. A device moves one byte per coefficient and no evaluation.
pub struct Bf16ResidentSource {
    pub packed: Vec<i8>,
    pub tree: SaltedMerkleTree512,
    width: usize,
}

impl Bf16ResidentSource {
    /// As [`Bf16DigitSource::build`], with the same leaves and root.
    pub fn build(
        backend: &dyn GpuKernelBackend,
        words: &[u16],
        k: usize,
        grid: Bf16DigitGrid,
        level: &LigeritoLevelSpec,
        source_id: u32,
        salts: Vec<[u8; 64]>,
    ) -> Result<Self, ProverError> {
        let (packed, _) = pack(words, k, grid, level, salts.len())?;
        Self::from_planes(backend, packed, level, source_id, salts)
    }

    /// As `build`, from the planes [`Self::planes`] gave for the same tile. The
    /// caller checks the tree's root against the registered one.
    pub fn from_planes(
        backend: &dyn GpuKernelBackend,
        packed: Vec<i8>,
        level: &LigeritoLevelSpec,
        source_id: u32,
        salts: Vec<[u8; 64]>,
    ) -> Result<Self, ProverError> {
        let width = 1usize
            .checked_shl(level.log_cols)
            .ok_or(NativeFpError::Shape)?;
        let leaves = level
            .log_cols
            .checked_add(level.blowup_bits)
            .and_then(|log_n| 1usize.checked_shl(log_n));
        if packed.is_empty() || packed.len() % width != 0 || leaves != Some(salts.len()) {
            return Err(NativeFpError::Shape.into());
        }
        let tree = SaltedMerkleTree512::build_from_leaves::<ProverError>(
            source_id,
            salts.len(),
            packed.len() / width,
            salts,
            |id, _, salts, hashes| {
                Ok(backend.circle_source_leaves(id, &packed, width, salts, hashes)?)
            },
            |children, parents| Ok(backend.sha512_merkle_layer(children, parents)?),
        )?;
        Ok(Self {
            packed,
            tree,
            width,
        })
    }

    /// The digit planes `build` holds, without the tree: what a contraction of
    /// the tile needs before the tile is opened.
    pub fn planes(
        words: &[u16],
        k: usize,
        grid: Bf16DigitGrid,
        level: &LigeritoLevelSpec,
    ) -> Result<Vec<i8>, ProverError> {
        let leaves = level
            .log_cols
            .checked_add(level.blowup_bits)
            .and_then(|log_n| 1usize.checked_shl(log_n))
            .ok_or(NativeFpError::Shape)?;
        Ok(pack(words, k, grid, level, leaves)?.0)
    }

    /// The codeword columns at `indices`, in that order.
    pub fn columns(
        &self,
        backend: &dyn GpuKernelBackend,
        indices: &[usize],
    ) -> Result<Vec<Vec<M31>>, ProverError> {
        let n = 1usize << self.tree.depth();
        let flat = backend.circle_source_columns(&self.packed, self.width, n, indices)?;
        Ok(flat
            .chunks_exact(self.packed.len() / self.width)
            .map(<[M31]>::to_vec)
            .collect())
    }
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
        let (packed, width) = pack(words, k, grid, level, salts.len())?;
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

/// Check the tile against its level-zero geometry and lay its signed digits out
/// as `(packed, width)`: plane-major rows of `width` coefficients.
fn pack(
    words: &[u16],
    k: usize,
    grid: Bf16DigitGrid,
    level: &LigeritoLevelSpec,
    leaves: usize,
) -> Result<(Vec<i8>, usize), ProverError> {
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
        || leaves != 1usize << log_n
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
    Ok((packed, width))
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
