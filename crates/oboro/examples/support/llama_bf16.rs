use oboro::core::secret::{EntropySource, OsCsprng};
use oboro::core::{Sha512, M31};
use oboro::cuda::{FftDirection, GpuKernelBackend};
use oboro::pcs::CircleFftPlan;
use oboro::prover::certify::Llama31Bf16Checkpoint;
use std::error::Error;
use std::path::PathBuf;

pub(super) const TENSOR: &str = "model.layers.0.self_attn.q_proj.weight";

pub(super) fn source_words<T>(
    paths: &[PathBuf],
    decode: impl Fn(u16) -> T,
) -> Result<(Vec<T>, [u8; 64]), Box<dyn Error>> {
    let mut checkpoint = Llama31Bf16Checkpoint::open(paths, 64 << 20)?;
    let mut words = Vec::with_capacity(4096 * 4096);
    let mut hash = Sha512::new();
    let mut low = None;
    checkpoint.stream_tensor(TENSOR, |bytes| {
        hash.update(bytes);
        for &byte in bytes {
            if let Some(lo) = low.take() {
                words.push(decode(u16::from_le_bytes([lo, byte])));
            } else {
                low = Some(byte);
            }
        }
        Ok(())
    })?;
    if low.is_some() || words.len() != 4096 * 4096 {
        return Err("unexpected BF16 projection size".into());
    }
    Ok((words, hash.finalize()))
}

pub(super) fn source_columns<T: Copy>(
    backend: &dyn GpuKernelBackend,
    log_cols: u32,
    words: &[T],
    coefficient: impl Fn(T) -> M31,
) -> Result<Vec<Vec<M31>>, Box<dyn Error>> {
    let plan = CircleFftPlan::new(log_cols + 1)?;
    let n = plan.domain_size();
    let width = n / 2;
    if words.is_empty() || words.len() % width != 0 {
        return Err("incomplete source row".into());
    }
    let mut columns: Vec<_> = (0..n)
        .map(|_| Vec::with_capacity(words.len() / width))
        .collect();
    let mut plane = vec![M31::ZERO; n];
    let mut reference = vec![M31::ZERO; n];
    for row in words.chunks_exact(width) {
        for (dst, value) in plane.iter_mut().zip(row) {
            *dst = coefficient(*value);
        }
        plane[width..].fill(M31::ZERO);
        plan.forward_eval_m31(&plane[..width], &mut reference)?;
        backend.circle_fft_batch_m31(&mut plane, n, FftDirection::Forward)?;
        if plane != reference {
            return Err("GPU predecessor encoding disagrees with CPU".into());
        }
        for (c, &word) in columns.iter_mut().zip(&plane) {
            c.push(word);
        }
    }
    Ok(columns)
}

pub(super) fn salts(rng: &mut OsCsprng, count: usize) -> Result<Vec<[u8; 64]>, Box<dyn Error>> {
    let mut salts = vec![[0u8; 64]; count];
    for salt in &mut salts {
        rng.fill_bytes(salt)?;
    }
    Ok(salts)
}
