//! Generate the complete public BF16 witness at position zero and empty KV.
use oboro::core::{secret::OsCsprng, Sha512};
use oboro::cuda::{CudaKernelBackend, GpuKernelBackend};
use oboro::ir::{llama3_1_8b, native_fp::bf16_dot};
use oboro::prover::{certify::Llama31Bf16Checkpoint, native_projection::project_bf16_with_backend};
use oboro::public_bf16_singleton::{
    execute_singleton, BlockAudit, NormRole, ProjectionRole, SingletonShape, SingletonSource,
};
use std::error::Error;
use std::io;
use std::path::PathBuf;

const EPSILON_BITS: u32 = 0x3727c5ac;
const EMBEDDING_SOURCE_ID: u32 = 4;

fn hex(digest: &[u8; 64]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn words_sha512(words: &[u16]) -> String {
    let mut sha = Sha512::new();
    for &w in words {
        sha.update(&w.to_le_bytes());
    }
    hex(&sha.finalize())
}

fn projection_name(role: ProjectionRole) -> String {
    use ProjectionRole::*;
    let (i, suffix) = match role {
        Query(i) => (i, "self_attn.q_proj"),
        Key(i) => (i, "self_attn.k_proj"),
        Value(i) => (i, "self_attn.v_proj"),
        AttentionOutput(i) => (i, "self_attn.o_proj"),
        Gate(i) => (i, "mlp.gate_proj"),
        Up(i) => (i, "mlp.up_proj"),
        Down(i) => (i, "mlp.down_proj"),
        Head => return "lm_head.weight".into(),
    };
    format!("model.layers.{i}.{suffix}.weight")
}

struct CheckpointSource<'a> {
    checkpoint: Llama31Bf16Checkpoint,
    backend: &'a dyn GpuKernelBackend,
    // These records contain only fixed model roles, dimensions and public digests.
    projections: Vec<String>,
    norms: Vec<String>,
    embedding_digest: String,
    products: u64,
    outputs: u64,
}

fn check_outputs(weights: &[u16], input: &[u16], out: &[u16]) -> Result<(), Box<dyn Error>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let per_worker = out.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = weights
            .chunks(per_worker * input.len())
            .zip(out.chunks(per_worker))
            .map(|(matrix, ys)| {
                scope.spawn(move || {
                    for (row, &y) in matrix.chunks_exact(input.len()).zip(ys) {
                        if bf16_dot(row, input)?.bits != y {
                            return Err(oboro::ir::native_fp::NativeFpError::ClaimMismatch);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for task in handles {
            task.join()
                .map_err(|_| io::Error::other("CPU projection check worker stopped"))??;
        }
        Ok(())
    })
}

impl SingletonSource for CheckpointSource<'_> {
    type Error = Box<dyn Error>;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
        let row = self.checkpoint.register_public_embedding_row(
            EMBEDDING_SOURCE_ID,
            token as usize,
            self.backend,
            &mut OsCsprng::new()?,
        )?;
        self.embedding_digest = hex(&row.raw_sha512);
        Ok(row.words)
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>, Self::Error> {
        let name = match role {
            NormRole::Input(i) => format!("model.layers.{i}.input_layernorm.weight"),
            NormRole::PostAttention(i) => {
                format!("model.layers.{i}.post_attention_layernorm.weight")
            }
            NormRole::Final => "model.norm.weight".to_owned(),
        };
        let (words, digest) = self
            .checkpoint
            .read_bf16_words(&name, llama3_1_8b().d_model)?;
        self.norms.push(format!(
            r#"{{"tensor":"{name}","sha512":"{}"}}"#,
            hex(&digest)
        ));
        Ok(words)
    }
    fn project(
        &mut self,
        role: ProjectionRole,
        input: &[u16],
        outputs: usize,
    ) -> Result<Vec<u16>, Self::Error> {
        let name = projection_name(role);
        let count = input
            .len()
            .checked_mul(outputs)
            .ok_or("projection size overflow")?;
        let (weights, digest) = self.checkpoint.read_bf16_words(&name, count)?;
        let claims = project_bf16_with_backend(self.backend, &weights, input)?;
        if claims.output_bits.len() != outputs {
            return Err("GPU output count differs from model".into());
        }
        check_outputs(&weights, input, &claims.output_bits)?;
        self.projections.push(format!(r#"{{"tensor":"{name}","k":{},"rows":{outputs},"weight_digits":{},"activation_digits":{},"weight_sha512":"{}","input_sha512":"{}","output_sha512":"{}"}}"#,input.len(),claims.weight_grid.len(),claims.input_grid.len(),hex(&digest),words_sha512(input),words_sha512(&claims.output_bits)));
        self.products += count as u64;
        self.outputs += outputs as u64;
        Ok(claims.output_bits)
    }
    fn completed_block(&mut self, audit: &BlockAudit) -> Result<(), Self::Error> {
        eprintln!(
            "layer {} complete, state SHA-512 {}",
            audit.layer,
            hex(&audit.state_sha512)
        );
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [token, shards @ ..] = args.as_slice() else {
        return Err("expected token ID and four BF16 checkpoint shards".into());
    };
    let token: u32 = token.to_str().ok_or("expected decimal token ID")?.parse()?;
    let model = llama3_1_8b();
    let shape = SingletonShape::from_blueprint(&model)?;
    let gpu = CudaKernelBackend::open(0)?;
    let checkpoint = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let mut source = CheckpointSource {
        checkpoint,
        backend: &gpu,
        projections: vec![],
        norms: vec![],
        embedding_digest: String::new(),
        products: 0,
        outputs: 0,
    };
    let result = execute_singleton(&shape, token, EPSILON_BITS, &mut source)?;
    if source.projections.len() != 7 * model.num_layers + 1
        || source.norms.len() != 2 * model.num_layers + 1
        || result.blocks.len() != model.num_layers
        || source.products + (model.d_model * model.vocab_size) as u64 != model.total_matrix_params
    {
        return Err("singleton witness does not cover the full model".into());
    }
    let blocks: Vec<_> = result
        .blocks
        .iter()
        .map(|b| {
            format!(
                r#"{{"layer":{},"trace_sha512":"{}","state_sha512":"{}"}}"#,
                b.layer,
                hex(&b.trace_sha512),
                hex(&b.state_sha512)
            )
        })
        .collect();
    println!(
        r#"{{"schema_version":1,"kind":"public_llama31_bf16_singleton_witness","input_token":{token},"position":0,"kv_length":0,"batch_size":1,"epsilon_bits":{EPSILON_BITS},"token_id":{},"logits":{},"logits_sha512":"{}","embedding_sha512":"{}","projection_outputs_checked":{},"projection_products_checked":{},"projections":[{}],"norms":[{}],"blocks":[{}]}}"#,
        result.token_id,
        result.logits.len(),
        words_sha512(&result.logits),
        source.embedding_digest,
        source.outputs,
        source.products,
        source.projections.join(","),
        source.norms.join(","),
        blocks.join(",")
    );
    Ok(())
}
