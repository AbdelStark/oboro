//! Generate the complete public active-expert BF16 Maverick singleton witness.
#[path = "support/bf16_oracle.rs"]
mod bf16_oracle;

use oboro::core::Sha512;
use oboro::cuda::CudaKernelBackend;
use oboro::ir::llama4_maverick_17b_128e;
use oboro::prover::{
    certify::maverick::{ExpertMatrix, MaverickBf16Catalog, MaverickRange, REVISION},
    native_projection::project_bf16_with_backend,
};
use oboro::public_bf16_maverick::{
    execute_singleton, norm_name, BlockAudit, FfnMatrix, MaverickSource, NormRole, ProjectionRole,
};
use std::collections::BTreeSet;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn shard_name(shard: u16) -> String {
    format!("model-{shard:05}-of-00055.safetensors")
}

fn fetch_script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/fetch-maverick-bf16.py")
}

struct Source {
    dir: PathBuf,
    catalog: MaverickBf16Catalog,
    gpu: CudaKernelBackend,
    fetch_active: bool,
    require_audit: bool,
    checked_banks: BTreeSet<u16>,
    projections: Vec<String>,
    norms: Vec<String>,
    embedding: String,
    outputs: u64,
    products: u64,
}

impl Source {
    fn ordinary(&self, range: &MaverickRange) -> Result<(Vec<u16>, [u8; 64])> {
        Ok(range.read_from_shard(&self.dir.join("common").join(shard_name(range.shard)))?)
    }

    fn routed(
        &mut self,
        layer: usize,
        expert: u8,
        matrix: FfnMatrix,
    ) -> Result<(MaverickRange, Vec<u16>, [u8; 64])> {
        let (part, kind) = match matrix {
            FfnMatrix::Gate => (ExpertMatrix::Gate, "gate_up"),
            FfnMatrix::Up => (ExpertMatrix::Up, "gate_up"),
            FfnMatrix::Down => (ExpertMatrix::Down, "down"),
        };
        let range = self.catalog.expert(layer, expert, part)?;
        let path = self
            .dir
            .join("experts")
            .join(format!("layer-{layer:02}-expert-{expert:03}-{kind}.bf16"));
        if !path.try_exists()? && self.fetch_active {
            let mut fetch = Command::new("python3");
            fetch
                .arg(fetch_script())
                .arg("expert")
                .arg(&self.dir)
                .arg(layer.to_string())
                .arg(expert.to_string());
            if self.require_audit {
                fetch.arg("--require-audit");
            }
            if !fetch.status()?.success() {
                return Err("failed to fetch selected Maverick expert".into());
            }
        }
        let (words, digest) = range.read_words(&path)?;
        let tape = self
            .dir
            .join("bank-audit")
            .join(format!("{}.sha512", shard_name(range.shard)));
        if tape.try_exists()? {
            let bytes = read_expert_tape(&tape)?;
            let index = 64 * usize::from(expert);
            if digest != bytes[index..index + 64] {
                return Err("expert SHA-512 disagrees with audited parent shard".into());
            }
            self.checked_banks.insert(range.shard);
        } else if self.require_audit {
            return Err("missing audited expert digest tape".into());
        }
        Ok((range, words, digest))
    }
}

fn read_expert_tape(path: &Path) -> Result<[u8; 8192]> {
    use std::io::Read;
    let mut file = fs::File::open(path)?;
    if file.metadata()?.len() != 8192 {
        return Err("expected exactly 128 expert digests".into());
    }
    let mut tape = [0; 8192];
    file.read_exact(&mut tape)?;
    if file.read(&mut [0])? != 0 {
        return Err("excess expert digest bytes".into());
    }
    Ok(tape)
}

impl MaverickSource for Source {
    type Error = Box<dyn Error>;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>> {
        let range = self.catalog.embedding(token)?;
        let (row, digest) = self.ordinary(&range)?;
        self.embedding = hex(&digest);
        Ok(row)
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>> {
        let name = norm_name(role);
        let (row, digest) = self.ordinary(&self.catalog.tensor(&name)?)?;
        self.norms.push(format!(
            r#"{{"tensor":"{name}","sha512":"{}"}}"#,
            hex(&digest)
        ));
        Ok(row)
    }
    fn project(&mut self, role: ProjectionRole, input: &[u16], rows: usize) -> Result<Vec<u16>> {
        let (range, weights, physical) = match role {
            ProjectionRole::Routed(layer, expert, mat) => self.routed(layer, expert, mat)?,
            _ => {
                let name = role
                    .tensor_name()
                    .ok_or("projection role has no physical tensor")?;
                let r = self.catalog.tensor(&name)?;
                let (w, h) = self.ordinary(&r)?;
                (r, w, h)
            }
        };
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
    let catalog = MaverickBf16Catalog::open(&dir.join("catalog"))?;
    // The pinned LFS digests identify whole upstream files. Verify the trusted,
    // immutable worker cache again before consuming ordinary matrix ranges.
    if !Command::new("python3")
        .arg(fetch_script())
        .arg("verify-common")
        .arg(&dir)
        .status()?
        .success()
    {
        return Err("ordinary Maverick checkpoint authentication failed".into());
    }
    let gpu = CudaKernelBackend::open(0)?;
    let mut source = Source {
        dir,
        catalog,
        gpu,
        fetch_active,
        require_audit,
        checked_banks: BTreeSet::new(),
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
        source.checked_banks.len(),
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
