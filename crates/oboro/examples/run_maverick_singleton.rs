//! Generate the complete public active-expert BF16 Maverick singleton witness.
#[path = "support/bf16_oracle.rs"]
mod bf16_oracle;
#[path = "support/maverick_weights.rs"]
mod maverick_weights;
use maverick_weights::WeightCache;

use oboro::core::Sha512;
use oboro::cuda::CudaKernelBackend;
use oboro::ir::llama4_maverick_17b_128e;
use oboro::prover::{certify::maverick::REVISION, native_projection::project_bf16_with_backend};
use oboro::public_bf16_maverick::{
    execute_singleton, norm_name, BlockAudit, MaverickSource, NormRole, ProjectionRole,
};
use std::error::Error;
use std::path::PathBuf;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn words_hash(words: &[u16]) -> String {
    let mut sha = Sha512::new();
    for word in words {
        sha.update(&word.to_le_bytes());
    }
    hex(&sha.finalize())
}

struct Source {
    weights: WeightCache,
    gpu: CudaKernelBackend,
    projections: Vec<String>,
    norms: Vec<String>,
    embedding: String,
    outputs: u64,
    products: u64,
}

impl MaverickSource for Source {
    type Error = Box<dyn Error>;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>> {
        let range = self.weights.catalog.embedding(token)?;
        let (row, digest) = self.weights.ordinary(&range)?;
        self.embedding = hex(&digest);
        Ok(row)
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>> {
        let name = norm_name(role);
        let (row, digest) = self
            .weights
            .ordinary(&self.weights.catalog.tensor(&name)?)?;
        self.norms.push(format!(
            r#"{{"tensor":"{name}","sha512":"{}"}}"#,
            hex(&digest)
        ));
        Ok(row)
    }
    fn project(&mut self, role: ProjectionRole, input: &[u16], rows: usize) -> Result<Vec<u16>> {
        let (range, weights, physical) = self.weights.projection(role)?;
        if (range.rows, range.k) != (rows, input.len()) {
            return Err("graph dimensions disagree with physical Maverick tensor".into());
        }
        let claims = project_bf16_with_backend(&self.gpu, &weights, input)?;
        if claims.output_bits.len() != rows {
            return Err("incorrect GPU result length".into());
        }
        bf16_oracle::check_outputs(&weights, input, &claims.output_bits)?;
        let logical = if range.selected_expert.is_some() {
            words_hash(&weights)
        } else {
            hex(&physical)
        };
        let expert = match role {
            ProjectionRole::Routed(_, e, _) => e.to_string(),
            _ => "null".into(),
        };
        let part = match role {
            ProjectionRole::Routed(_, _, m) => format!(r#""{m:?}""#),
            _ => "null".into(),
        };
        self.projections.push(format!(r#"{{"tensor":"{}","expert":{expert},"matrix":{part},"shard":{},"offset":{},"bytes":{},"rows":{rows},"k":{},"weight_digits":{},"activation_digits":{},"physical_sha512":"{}","weight_sha512":"{logical}","input_sha512":"{}","output_sha512":"{}"}}"#,range.name,range.shard,range.offset,range.bytes,input.len(),claims.weight_grid.len(),claims.input_grid.len(),hex(&physical),words_hash(input),words_hash(&claims.output_bits)));
        self.products += weights.len() as u64;
        self.outputs += rows as u64;
        Ok(claims.output_bits)
    }
    fn completed_block(&mut self, block: &BlockAudit) -> Result<()> {
        eprintln!(
            "layer {} complete, routed expert {:?}, state {}",
            block.layer,
            block.expert,
            hex(&block.state_sha512)
        );
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut fetch_active = false;
    let mut require_audit = false;
    let mut args = vec![];
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--fetch-active" => fetch_active = true,
            "--require-audit" => require_audit = true,
            _ => args.push(arg),
        }
    }
    let [dir, token] = args.as_slice() else {
        return Err(
            "expected cache directory, input token, optional --fetch-active and --require-audit"
                .into(),
        );
    };
    let token: u32 = token.parse()?;
    let dir = PathBuf::from(dir);
    let weights = WeightCache::open(dir, fetch_active, require_audit)?;
    weights.verify_common()?;
    let gpu = CudaKernelBackend::open(0)?;
    let mut source = Source {
        weights,
        gpu,
        projections: vec![],
        norms: vec![],
        embedding: String::new(),
        outputs: 0,
        products: 0,
    };
    let result = execute_singleton(token, &mut source)?;
    let model = llama4_maverick_17b_128e();
    if result.blocks.len() != 48
        || source.norms.len() != 97
        || result.experts.len() != 24
        || source.projections.len() != 433
        || result.logits.len() != model.vocab_size
        || source.products != model.active_matrix_params_no_emb
    {
        return Err("Maverick witness does not cover the complete active model".into());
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
        r#"{{"schema_version":1,"kind":"public_maverick_active_touch_bf16_singleton_witness","revision":"{REVISION}","input_token":{token},"token_id":{},"position":0,"kv_length":0,"audited_expert_parents":{},"trace_sha512":"{}","logits":{},"logits_sha512":"{}","embedding_row_sha512":"{}","projection_outputs_checked":{},"projection_products_checked":{},"experts":{:?},"projections":[{}],"norms":[{}],"blocks":[{}]}}"#,
        result.token_id,
        source.weights.checked_banks.len(),
        hex(&result.trace_sha512),
        result.logits.len(),
        words_hash(&result.logits),
        source.embedding,
        source.outputs,
        source.products,
        result.experts,
        source.projections.join(","),
        source.norms.join(","),
        blocks.join(",")
    );
    Ok(())
}
