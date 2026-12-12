//! Encode the occupied strips once. Proving reads only the columns selected
//! by the transcript, after committing every salted leaf including padding.

use super::*;
use oboro_pcs::interlevel::DeferredSuccessor;
use oboro_pcs::merkle_q44::{hash_merkle_layer, hash_salted_leaves_row_major};

struct HostRows {
    domain: usize,
    rows: usize,
    evals: Vec<M31>,
}

fn workers(len: usize) -> usize {
    if cfg!(miri) || len < 256 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
    }
}

impl HostRows {
    fn encode(level: &LigeritoLevelSpec, strips: &[&[M31]]) -> Result<Self, OboroError> {
        let log = level
            .log_cols
            .checked_add(level.blowup_bits)
            .ok_or_else(|| invalid("witness domain overflow"))?;
        let fft = CircleFftPlan::cached(log).map_err(VerifyError::from)?;
        let domain = fft.domain_size();
        let rows = strips.len().next_power_of_two();
        let mut evals = Vec::new();
        let size = domain
            .checked_mul(strips.len())
            .ok_or_else(|| invalid("witness codeword overflow"))?;
        evals
            .try_reserve_exact(size)
            .map_err(|_| invalid("witness FFT allocation failed"))?;
        evals.resize(size, M31::ZERO);
        // Direct FFT from borrowed strips. In-place batch8 would copy
        // coefficients twice on AVX2 and limit parallelism on narrow tiles.
        let encode = |first: usize, data: &mut [M31]| -> Result<(), OboroError> {
            for (dst, &src) in data.chunks_exact_mut(domain).zip(&strips[first..]) {
                fft.forward_eval_m31(src, dst).map_err(VerifyError::from)?;
            }
            Ok(())
        };
        let batch = strips.len().div_ceil(workers(domain));
        if batch >= strips.len() {
            encode(0, &mut evals)?;
        } else {
            std::thread::scope(|scope| {
                let jobs: Vec<_> = evals
                    .chunks_mut(batch * domain)
                    .enumerate()
                    .map(|(i, part)| scope.spawn(move || encode(i * batch, part)))
                    .collect();
                for job in jobs {
                    job.join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                }
                Ok::<_, OboroError>(())
            })?;
        }
        Ok(Self {
            domain,
            rows,
            evals,
        })
    }

    fn columns(&self, count: usize, index: impl Fn(usize) -> usize + Sync) -> Vec<Vec<M31>> {
        let mut columns = vec![Vec::new(); count];
        let copy = |base: usize, dst: &mut [Vec<M31>]| {
            for (i, block) in dst.chunks_mut(64).enumerate() {
                for col in &mut *block {
                    col.resize(self.rows, M31::ZERO);
                }
                for (r, row) in self.evals.chunks_exact(self.domain).enumerate() {
                    for (j, col) in block.iter_mut().enumerate() {
                        col[r] = row[index(base + 64 * i + j)];
                    }
                }
            }
        };
        if count < 4096 || workers(count) == 1 {
            copy(0, &mut columns);
        } else {
            let batch = count.div_ceil(workers(count));
            std::thread::scope(|scope| {
                for (i, part) in columns.chunks_mut(batch).enumerate() {
                    scope.spawn(move || copy(i * batch, part));
                }
            });
        }
        columns
    }
}

impl DeferredSuccessor<OboroError> for HostRows {
    fn commit(&self, id: u32, salts: Vec<[u8; 64]>) -> Result<SaltedMerkleTree512, OboroError> {
        Ok(SaltedMerkleTree512::build_from_leaves(
            id,
            self.domain,
            self.rows,
            salts,
            |source, rows, salts, leaves| {
                hash_salted_leaves_row_major(source, rows, &self.evals, salts, leaves);
                Ok::<_, oboro_pcs::MerkleError>(())
            },
            |prev, next| {
                hash_merkle_layer(prev, next);
                Ok::<_, oboro_pcs::MerkleError>(())
            },
        )
        .map_err(VerifyError::from)?)
    }

    fn select(&self, indices: &[usize]) -> Result<Vec<Vec<M31>>, OboroError> {
        if indices.iter().any(|&i| i >= self.domain) {
            return Err(invalid("witness column index outside FFT domain"));
        }
        Ok(self.columns(indices.len(), |i| indices[i]))
    }
}

fn strips<'a>(
    cols: &[&'a [M31]],
    padded: usize,
    level: &LigeritoLevelSpec,
    leaves: usize,
) -> Result<Vec<&'a [M31]>, OboroError> {
    let log = level
        .log_cols
        .checked_add(level.blowup_bits)
        .ok_or_else(|| invalid("witness domain overflow"))?;
    if !(1..=30).contains(&log) || level.blowup_bits == 0 || leaves != (1usize << log) {
        return Err(invalid("witness salt count disagrees with FFT domain"));
    }
    let width = 1usize
        .checked_shl(level.log_cols)
        .ok_or_else(|| invalid("witness width overflow"))?;
    if !padded.is_power_of_two()
        || cols.is_empty()
        || cols.iter().any(|c| c.len() != padded)
        || cols
            .len()
            .checked_next_power_of_two()
            .and_then(|n| n.checked_mul(padded.div_ceil(width)))
            != 1usize.checked_shl(level.log_rows)
        || level.log_rows > WireLimits::default().max_active_rows.ilog2()
    {
        return Err(invalid("witness strips disagree with PCS geometry"));
    }
    Ok(cols.iter().flat_map(|&c| c.chunks(width)).collect())
}

/// The public materializing interface is still used by persisted Stage B chains.
pub(in crate::public_bf16_projection) fn commit_m31_columns_matrix(
    cols: &[&[M31]],
    padded: usize,
    levels: &[LigeritoLevelSpec],
    id: u32,
    base_salts: Vec<[u8; 64]>,
) -> Result<WitnessCommitment, OboroError> {
    let mut pending = oboro_core::Redacted::new(base_salts);
    let base_salts = pending.expose_secret_mut();
    let level = levels
        .first()
        .ok_or_else(|| invalid("missing witness PCS level"))?;
    let strips = strips(cols, padded, level, base_salts.len())?;
    let source = HostRows::encode(level, &strips)?;
    let tree = source.commit(id, core::mem::take(base_salts))?;
    let encoded_columns = source.columns(source.domain, |i| i);
    let rows = source.rows;
    drop(source);
    let width = 1 << level.log_cols;
    let mut coeff_rows: Vec<_> = strips
        .into_iter()
        .map(|s| {
            let mut row = s.to_vec();
            row.resize(width, M31::ZERO);
            row
        })
        .collect();
    coeff_rows.resize_with(rows, || vec![M31::ZERO; width]);
    Ok(WitnessCommitment {
        coeff_rows,
        tree,
        encoded_columns,
    })
}

pub(in crate::public_bf16_projection) struct WitnessSource<'a> {
    pub tree: SaltedMerkleTree512,
    strips: Vec<&'a [M31]>,
    encoded: Box<dyn DeferredSuccessor<OboroError> + 'a>,
}

impl<'a> WitnessSource<'a> {
    pub fn commit(
        backend: &'a dyn GpuKernelBackend,
        cols: &[&'a [M31]],
        padded: usize,
        level: &LigeritoLevelSpec,
        id: u32,
        base_salts: Vec<[u8; 64]>,
    ) -> Result<Self, OboroError> {
        let mut pending = oboro_core::Redacted::new(base_salts);
        let base_salts = pending.expose_secret_mut();
        let strips = strips(cols, padded, level, base_salts.len())?;
        let device = if padded >= 1 << level.log_cols && level.log_cols + level.blowup_bits <= 23 {
            StreamedCircleRows::from_m31_rows(backend, level, &strips)?
        } else {
            None
        };
        let encoded: Box<dyn DeferredSuccessor<OboroError> + 'a> = match device {
            Some(source) => Box::new(source),
            None => Box::new(HostRows::encode(level, &strips)?),
        };
        let tree = encoded.commit(id, core::mem::take(base_salts))?;
        Ok(Self {
            tree,
            strips,
            encoded,
        })
    }

    pub fn open(
        self,
        claim: &PublicRecursiveClaim<'_, F>,
        tr: &mut Transcript512,
        successor_salts: Vec<Vec<[u8; 64]>>,
        backend: &dyn GpuKernelBackend,
    ) -> Result<PublicRecursiveProof<F>, OboroError> {
        self.open_with_fold(claim, None, tr, successor_salts, backend)
    }

    pub fn open_with_fold(
        self,
        claim: &PublicRecursiveClaim<'_, F>,
        folded: Option<Vec<F>>,
        tr: &mut Transcript512,
        successor_salts: Vec<Vec<[u8; 64]>>,
        backend: &dyn GpuKernelBackend,
    ) -> Result<PublicRecursiveProof<F>, OboroError> {
        // The PCS checks both the claimed evaluation and the selected
        // predecessor symbols against the supplied coefficients.
        let folded = folded.unwrap_or_else(|| {
            let mut rows =
                fold_witness_coeff_rows(&self.strips, claim.row_weights, self.strips[0].len());
            rows.resize(claim.running_weights.len(), F::ZERO);
            rows
        });
        open_with_backend(
            claim,
            tr,
            &folded,
            &self.tree,
            |ids| self.encoded.select(ids),
            successor_salts,
            backend,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ragged_committed_rows_match_scalar_columns_and_paths() {
        let level = LigeritoLevelSpec {
            level: 0,
            log_rows: 5,
            log_cols: 6,
            blowup_bits: 2,
            cap_depth: 4,
            q_queries: 900,
        };
        let inputs: Vec<Vec<_>> = (0..5)
            .map(|row| {
                (0..256)
                    .map(|i| M31::from_i64(13 * row - 1723 * i))
                    .collect()
            })
            .collect();
        let columns: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let strips = strips(&columns, 256, &level, 256).unwrap();
        let source = HostRows::encode(&level, &strips).unwrap();
        let salts: Vec<_> = (0..256).map(|i| [i as u8; 64]).collect();
        let mut expected = vec![vec![M31::ZERO; 32]; 256];
        let plan = CircleFftPlan::new(8).unwrap();
        for (r, strip) in strips.iter().enumerate() {
            let mut out = vec![M31::ZERO; 256];
            plan.forward_eval_m31(strip, &mut out).unwrap();
            for (col, value) in expected.iter_mut().zip(out) {
                col[r] = value;
            }
        }
        let reference = SaltedMerkleTree512::build(41, &expected, salts.clone()).unwrap();
        let tree = source.commit(41, salts.clone()).unwrap();
        assert_eq!(tree.root(), reference.root());
        let ids = [255, 32, 1, 128, 0, 1];
        for (id, values) in ids.into_iter().zip(source.select(&ids).unwrap()) {
            assert_eq!(values, expected[id]);
            assert_eq!(tree.open(id).unwrap(), reference.open(id).unwrap());
        }
        assert!(source.select(&[256]).is_err());
        let oversized = LigeritoLevelSpec {
            log_cols: 28,
            log_rows: 3,
            ..level
        };
        assert!(commit_m31_columns_matrix(&columns, 256, &[oversized], 41, vec![]).is_err());
        assert!(commit_m31_columns_matrix(&columns, 128, &[level], 41, salts).is_err());
    }
}
