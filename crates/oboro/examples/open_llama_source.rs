//! Open the complete public layer-zero query projection of the BF16 Llama
//! checkpoint. The claim is a multilinear evaluation of raw BF16 words.
use oboro::core::secret::{EntropySource, OsCsprng};
use oboro::core::{
    ArithmeticProfile, ChallengePhase, Ext16M31 as F, ObroHeader, RegimeFlags, Sha512,
    Transcript512, TranscriptError, M31,
};
use oboro::cuda::{CudaKernelBackend, FftDirection, GpuKernelBackend};
use oboro::pcs::interlevel::{PublicRecursiveClaim, SourceKind};
use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
use oboro::prover::{certify::Llama31Bf16Checkpoint, encode_circle_extension_rows};
use std::error::Error;
use std::path::PathBuf;

const TENSOR: &str = "model.layers.0.self_attn.q_proj.weight";
const LOG_ROWS: u32 = 6;
const LOG_COLS: u32 = 18;
const WIDTH: usize = 1 << LOG_COLS;
const ROWS: usize = 1 << LOG_ROWS;
const DRAW_COUNT: usize = 1800;

fn source_words(paths: &[PathBuf]) -> Result<(Vec<M31>, [u8; 64]), Box<dyn Error>> {
    let mut checkpoint = Llama31Bf16Checkpoint::open(paths, 64 << 20)?;
    let mut words = Vec::with_capacity(WIDTH * ROWS);
    let mut hash = Sha512::new();
    let mut low = None;
    checkpoint.stream_tensor(TENSOR, |bytes| {
        hash.update(bytes);
        for &byte in bytes {
            if let Some(lo) = low.take() {
                words.push(M31::new(u32::from(u16::from_le_bytes([lo, byte]))));
            } else {
                low = Some(byte);
            }
        }
        Ok(())
    })?;
    if low.is_some() || words.len() != WIDTH * ROWS {
        return Err("unexpected BF16 projection size".into());
    }
    Ok((words, hash.finalize()))
}

fn source_columns(gpu: &CudaKernelBackend, words: &[M31]) -> Result<Vec<Vec<M31>>, Box<dyn Error>> {
    let plan = CircleFftPlan::new(LOG_COLS + 1)?;
    let n = plan.domain_size();
    let mut columns: Vec<_> = (0..n).map(|_| Vec::with_capacity(ROWS)).collect();
    let mut plane = vec![M31::ZERO; n];
    let mut reference = vec![M31::ZERO; n];
    for row in words.chunks_exact(WIDTH) {
        plane[..WIDTH].copy_from_slice(row);
        plane[WIDTH..].fill(M31::ZERO);
        gpu.circle_fft_batch_m31(&mut plane, n, FftDirection::Forward)?;
        plan.forward_eval_m31(row, &mut reference)?;
        if plane != reference {
            return Err("GPU predecessor encoding disagrees with CPU".into());
        }
        for (c, &word) in columns.iter_mut().zip(&plane) {
            c.push(word);
        }
    }
    Ok(columns)
}

fn equality(tr: &mut Transcript512, bits: u32, label: &[u8]) -> Result<Vec<F>, TranscriptError> {
    let mut eq = vec![F::ONE];
    for _ in 0..bits {
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, label)?;
        let len = eq.len();
        eq.resize(2 * len, F::ZERO);
        let (lo, hi) = eq.split_at_mut(len);
        for (a, b) in lo.iter_mut().zip(hi) {
            *b = *a * r;
            *a -= *b;
        }
    }
    Ok(eq)
}

fn start(
    digest: &[u8; 64],
    root: &[u8; 64],
) -> Result<(Transcript512, Vec<F>, Vec<F>), TranscriptError> {
    let flags = RegimeFlags::from_bits_checked(0).expect("public source opening");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0);
    let mut tr = Transcript512::new(b"OBORO-public-llama31-bf16-word-opening-v1");
    tr.absorb_wire_header(&header.encode())?;
    tr.absorb_bytes(b"tensor", TENSOR.as_bytes())?;
    tr.absorb_digest(b"raw-bf16-sha512", digest)?;
    tr.absorb_phase1_root(b"predecessor", root)?;
    let rows = equality(&mut tr, LOG_ROWS, b"row-coordinate")?;
    let weights = equality(&mut tr, LOG_COLS, b"column-coordinate")?;
    Ok((tr, rows, weights))
}

fn salts(rng: &mut OsCsprng, count: usize) -> Result<Vec<[u8; 64]>, Box<dyn Error>> {
    let mut salts = vec![[0u8; 64]; count];
    for salt in &mut salts {
        rng.fill_bytes(salt)?;
    }
    Ok(salts)
}

fn level(level: u8, log_cols: u32) -> LigeritoLevelSpec {
    LigeritoLevelSpec {
        level,
        log_rows: LOG_ROWS,
        log_cols,
        blowup_bits: 1,
        q_queries: DRAW_COUNT,
        cap_depth: 6,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let paths: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let (words, digest) = source_words(&paths)?;
    let gpu = CudaKernelBackend::open(0)?;
    let columns = source_columns(&gpu, &words)?;
    let mut rng = OsCsprng::new()?;
    let tree = SaltedMerkleTree512::build(1, &columns, salts(&mut rng, columns.len())?)?;
    let root = tree.root();
    let (mut prover_tr, rows, weights) = start(&digest, &root)?;
    let mut folded = vec![F::ZERO; WIDTH];
    for (row, &r) in words.chunks_exact(WIDTH).zip(&rows) {
        for (out, &v) in folded.iter_mut().zip(row) {
            *out += r.scale_m31(v);
        }
    }
    let levels = [level(0, 18), level(1, 12), level(2, 6)];
    let prover = PublicRecursiveClaim {
        levels: &levels,
        source_ids: &[1, 2, 3],
        source_kind: SourceKind::M31,
        root,
        row_weights: &rows,
        running_weights: &weights,
        value: folded
            .iter()
            .zip(&weights)
            .fold(F::ZERO, |s, (&a, &b)| s + a * b),
    };
    let successor_salts = levels[1..]
        .iter()
        .map(|l| salts(&mut rng, 1 << (l.log_cols + l.blowup_bits)))
        .collect::<Result<Vec<_>, _>>()?;
    let proof = prover.open_with_encoder(
        &mut prover_tr,
        &folded,
        &tree,
        &columns,
        successor_salts,
        |log, width, data| encode_circle_extension_rows(&gpu, log, width, data),
    )?;
    // The local anchor builder computes the expected value independently,
    // accumulating columns first. The proof verifier receives only the claim.
    let (mut verifier_tr, rows, weights) = start(&digest, &root)?;
    let value = words
        .chunks_exact(WIDTH)
        .zip(&rows)
        .fold(F::ZERO, |s, (row, &r)| {
            s + r * row
                .iter()
                .zip(&weights)
                .fold(F::ZERO, |sum, (&v, &w)| sum + w.scale_m31(v))
        });
    let verifier = PublicRecursiveClaim {
        row_weights: &rows,
        running_weights: &weights,
        value,
        ..prover
    };
    verifier.verify(&mut verifier_tr, &proof)?;
    let source_sha512: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    println!(
        r#"{{"schema_version":1,"kind":"public_bf16_source_opening","tensor":"{TENSOR}","source_sha512":"{source_sha512}","source_cells":{},"compared_encoded_cells":{},"levels":3,"queries_per_level":{DRAW_COUNT},"verified":true}}"#,
        words.len(),
        columns.len() * ROWS
    );
    Ok(())
}
