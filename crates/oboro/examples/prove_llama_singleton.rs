//! Register, capture and prove the pinned public singleton in independently retryable ranges.
#[path = "support/llama_append_issuer.rs"]
mod append;
#[path = "support/append_files.rs"]
mod append_files;
#[path = "support/block_arithmetic.rs"]
mod arithmetic;
#[path = "support/llama_block_issuer.rs"]
mod block;
#[path = "support/llama_embedding_catalog.rs"]
mod embedding_catalog;
#[path = "support/llama_generation_issuer.rs"]
mod generation;
#[path = "support/llama_joint_issuer.rs"]
mod joint;
#[path = "support/joint_contractions.rs"]
mod joint_contractions;
#[path = "support/llama_pair_issuer.rs"]
mod pair;
#[path = "support/public_files.rs"]
mod public_files;
#[path = "support/sha512_pin.rs"]
mod sha512_pin;
#[path = "support/singleton_files.rs"]
mod singleton_files;
#[path = "support/singleton_issuer.rs"]
mod singleton_issuer;
use singleton_issuer::{
    load_capture, publish, read_exact_file, register_tiles, registered_anchors, slot_dir,
    word_bytes, words, write_embedding, CapturedSlot,
};
#[path = "support/singleton_tiles.rs"]
mod singleton_tiles;

use oboro::core::{secret::OsCsprng, sha512};
use oboro::cuda::GpuKernelBackend;
use oboro::ir::{llama3_1_8b, native_fp::Bf16DigitGrid};
use oboro::prover::{certify::Llama31Bf16Checkpoint, native_projection::project_bf16_with_backend};
use oboro::public_bf16_model::{
    norm_name, norm_role, projection_name, projection_role, projection_shape, projection_slot,
    tile_templates, ModelRegistry, EMBEDDING_SOURCE_ID, EPSILON_BITS, MAX_REGISTRY_BYTES,
    NORM_COUNT, PROJECTION_COUNT,
};
use oboro::public_bf16_singleton::{
    execute_singleton, NormRole, ProjectionRole, SingletonShape, SingletonSource,
};
use public_files::read_bounded;
use singleton_files::{hex, read_embedding_for, words_sha512, Result};
use std::cell::RefCell;
use std::fs::{self, File};
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};

#[cfg(feature = "cuda")]
type Backend = oboro::cuda::CudaKernelBackend;
#[cfg(not(feature = "cuda"))]
type Backend = oboro::cuda::CpuReferenceGpuBackend;

#[cfg(feature = "cuda")]
fn open_backend() -> Result<Backend> {
    Ok(oboro::cuda::CudaKernelBackend::open(0)?)
}

#[cfg(not(feature = "cuda"))]
fn open_backend() -> Result<Backend> {
    Ok(oboro::cuda::CpuReferenceGpuBackend)
}

fn register_aux(
    cp: &mut Llama31Bf16Checkpoint,
    gpu: &dyn GpuKernelBackend,
    dir: &Path,
    token: u32,
) -> Result<()> {
    let row = cp.register_public_embedding_row(
        EMBEDDING_SOURCE_ID,
        token as usize,
        gpu,
        &mut OsCsprng::new()?,
    )?;
    write_embedding(dir, token, row)?;
    let mut gamma = File::create(dir.join("norms.bf16"))?;
    for index in 0..NORM_COUNT {
        let (row, _) = cp.read_bf16_words(&norm_name(norm_role(index)?), llama3_1_8b().d_model)?;
        gamma.write_all(&word_bytes(&row))?;
    }
    Ok(())
}

fn register(
    dir: &Path,
    token: u32,
    slots: Range<usize>,
    cp: &mut Llama31Bf16Checkpoint,
    gpu: &dyn GpuKernelBackend,
    mut held: Option<&mut joint::RegisteredRange>,
) -> Result<()> {
    fs::create_dir_all(dir.join("registration"))?;
    for slot in slots {
        let role = projection_role(slot)?;
        let destination = slot_dir(dir, slot);
        if destination.is_dir() {
            if held.is_some() {
                return Err("retained registration requires a fresh range".into());
            }
            if slot == 0
                && read_embedding_for(
                    &destination,
                    llama3_1_8b().d_model,
                    llama3_1_8b().vocab_size,
                )?
                .1
                .leaf_index
                    != token as usize
            {
                return Err(
                    "registration range already holds a different embedding opening".into(),
                );
            }
            continue;
        }
        let stage = destination.with_extension(format!("stage-{}", std::process::id()));
        fs::create_dir(&stage)?;
        let (rows, k) = projection_shape(role)?;
        let name = projection_name(role);
        let (weights, raw_sha512) = cp.read_bf16_words(&name, rows * k)?;
        let grid = Bf16DigitGrid::from_words(&weights)?;
        register_tiles(
            gpu,
            &stage,
            &weights,
            k,
            tile_templates(role, grid, raw_sha512)?,
            slot == 0,
            |row, source| {
                if let Some(held) = held.as_deref_mut() {
                    held.sources.insert((slot, row), source);
                }
            },
        )?;
        if let Some(held) = held.as_deref_mut() {
            held.weights.push((weights, raw_sha512));
        }
        if slot == 0 {
            register_aux(cp, gpu, &stage, token)?;
        }
        fs::rename(&stage, &destination)?;
        eprintln!("registered slot {slot} {name}");
    }
    Ok(())
}

struct RegisteredTiles {
    embedding_raw: [u8; 64],
    embedding_root: [u8; 64],
    norms: Vec<Vec<u16>>,
    projections: Vec<Vec<oboro::public_bf16_projection::Bf16ProjectionAnchor>>,
}

fn registered_tiles(dir: &Path) -> Result<RegisteredTiles> {
    let aux = slot_dir(dir, 0);
    let embedding = read_exact_file(&aux.join("embedding-root.bin"), 128)?;
    let width = llama3_1_8b().d_model;
    let norm_bytes = read_exact_file(&aux.join("norms.bf16"), 2 * width * NORM_COUNT)?;
    let norms = norm_bytes.chunks_exact(2 * width).map(words).collect();
    let mut projections = Vec::with_capacity(PROJECTION_COUNT);
    for slot in 0..PROJECTION_COUNT {
        let d = slot_dir(dir, slot);
        let role = projection_role(slot)?;
        let anchors = registered_anchors(&d, |grid, sha| Ok(tile_templates(role, grid, sha)?))?;
        projections.push(anchors);
    }
    Ok(RegisteredTiles {
        embedding_raw: embedding[..64].try_into()?,
        embedding_root: embedding[64..].try_into()?,
        norms,
        projections,
    })
}

fn enroll_slice_norms(args: &[String]) -> Result<()> {
    use oboro::core::WireLimits;
    use oboro::public_bf16_projection::slices::enroll_catalog;

    let [output, prior, prior_pin, shards @ ..] = args else {
        return Err("expected CATALOG PRIOR_REGISTRY PRIOR_PIN SHARDS...".into());
    };
    let registry = ModelRegistry::decode(
        &read_bounded(Path::new(prior), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(prior_pin)?,
    )?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let bytes = enroll_catalog(&registry, &mut cp, &WireLimits::default())?;
    publish(Path::new(output), &bytes)?;
    println!(
        r#"{{"kind":"llama31_public_slice_catalog","registry_sha512":"{prior_pin}","catalog_sha512":"{}","catalog_bytes":{}}}"#,
        hex(&sha512(&bytes)),
        bytes.len()
    );
    Ok(())
}

fn seal(dir: &Path) -> Result<()> {
    let RegisteredTiles {
        embedding_raw,
        embedding_root,
        norms,
        projections,
    } = registered_tiles(dir)?;
    let registry = ModelRegistry::seal(embedding_raw, embedding_root, norms, projections)?;
    let bytes = registry.encode()?;
    let public = dir.join("public");
    fs::create_dir_all(public.join("receipts"))?;
    let opening = read_bounded(&slot_dir(dir, 0).join("embedding.bin"), 16 << 10)?;
    publish(&public.join("embedding.bin"), &opening)?;
    publish(&public.join("registry.bin"), &bytes)?;
    println!(
        r#"{{"schema_version":1,"kind":"sealed_llama31_public_registry","registry_sha512":"{}","registry_bytes":{},"interactive_soundness_bits":{}}}"#,
        hex(&sha512(&bytes)),
        bytes.len(),
        registry.interactive_bits()
    );
    Ok(())
}

fn registry(dir: &Path) -> Result<ModelRegistry> {
    let entry = read_bounded(&dir.join("public/registry.bin"), MAX_REGISTRY_BYTES)?;
    Ok(ModelRegistry::decode(&entry, sha512(&entry))?)
}

struct Capture<'a> {
    cp: &'a RefCell<Llama31Bf16Checkpoint>,
    gpu: &'a dyn GpuKernelBackend,
    dir: PathBuf,
    token: u32,
    row: Vec<u16>,
}

impl SingletonSource for Capture<'_> {
    type Error = Box<dyn std::error::Error>;

    fn embedding(&mut self, token: u32) -> Result<Vec<u16>> {
        if token != self.token {
            return Err("capture token differs from embedding".into());
        }
        Ok(self.row.clone())
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>> {
        Ok(self
            .cp
            .borrow_mut()
            .read_bf16_words(&norm_name(role), llama3_1_8b().d_model)?
            .0)
    }
    fn project(&mut self, role: ProjectionRole, input: &[u16], outputs: usize) -> Result<Vec<u16>> {
        let slot = projection_slot(role)?;
        let (weights, _) = self
            .cp
            .borrow_mut()
            .read_bf16_words(&projection_name(role), input.len() * outputs)?;
        let out = project_bf16_with_backend(self.gpu, &weights, input)?.output_bits;
        let mut record = word_bytes(input);
        record.extend(word_bytes(&out));
        publish(&self.dir.join(format!("{slot:03}.bf16")), &record)?;
        Ok(out)
    }
}

fn capture_source<'a>(
    cp: &'a RefCell<Llama31Bf16Checkpoint>,
    gpu: &'a dyn GpuKernelBackend,
    opening: &Path,
    dir: PathBuf,
    token: u32,
) -> Result<Capture<'a>> {
    let (row, path) = read_embedding_for(opening, llama3_1_8b().d_model, llama3_1_8b().vocab_size)?;
    if path.leaf_index != token as usize {
        return Err("registered embedding is for a different input token".into());
    }
    fs::create_dir_all(&dir)?;
    Ok(Capture {
        cp,
        gpu,
        dir,
        row,
        token,
    })
}

fn capture(
    dir: &Path,
    token: u32,
    cp: Llama31Bf16Checkpoint,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    let cp = RefCell::new(cp);
    let mut capture = capture_source(
        &cp,
        gpu,
        &slot_dir(dir, 0),
        dir.join(format!("captures-{token}")),
        token,
    )?;
    let result = execute_singleton(
        &SingletonShape::from_blueprint(&llama3_1_8b())?,
        token,
        EPSILON_BITS,
        &mut capture,
    )?;
    println!(
        r#"{{"schema_version":1,"kind":"public_llama31_capture","input_token":{token},"token_id":{},"logits_sha512":"{}"}}"#,
        result.token_id,
        hex(&words_sha512(&result.logits))
    );
    Ok(())
}

fn prove(
    dir: &Path,
    token: u32,
    slots: Range<usize>,
    cp: &mut Llama31Bf16Checkpoint,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    let registry = registry(dir)?;
    for slot in slots {
        let role = projection_role(slot)?;
        let (rows, k) = projection_shape(role)?;
        let (input, outputs) = load_capture(&dir.join(format!("captures-{token}")), slot, rows, k)?;
        let (weights, raw) = cp.read_bf16_words(&projection_name(role), rows * k)?;
        let capture = CapturedSlot {
            input: &input,
            outputs: &outputs,
            weights: &weights,
            logical_sha512: raw,
        };
        capture.prove(
            gpu,
            &slot_dir(dir, slot),
            &dir.join("public/receipts"),
            registry.tiles(role)?,
            registry.context(token, slot as u32, 0),
        )?;
        eprintln!("proved slot {slot} {}", projection_name(role));
    }
    Ok(())
}

fn main() -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    eprintln!("CPU host surrogate, built without CUDA");
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let Some((stage, rest)) = args.split_first() {
        if stage == "append" {
            return append::run(rest);
        }
        if stage == "enroll-slice-norms" {
            return enroll_slice_norms(rest);
        }
        if stage == "enroll-full-embedding" {
            return embedding_catalog::enroll(rest);
        }
        if stage == "enroll-changed-k-control" {
            return embedding_catalog::enroll_changed_k(rest);
        }
        if stage == "open-enrolled-embedding" {
            return embedding_catalog::open(rest, embedding_catalog::Destination::Files);
        }
        if stage == "append-enrolled-embeddings" {
            return embedding_catalog::open(rest, embedding_catalog::Destination::ReplyParts);
        }
        if stage == "generation-register" {
            return generation::register(rest);
        }
        if stage == "generation-preflight" {
            return generation::preflight(rest);
        }
        if stage == "reply-preflight" {
            return generation::reply_preflight(rest);
        }
        if matches!(stage.as_str(), "block-joint" | "generation" | "reply-group") {
            return joint::run(rest, stage);
        }
        if matches!(stage.as_str(), "reply" | "reply-windowed" | "reply-indexed") {
            return joint::run_session(rest, stage, None, None);
        }
        if stage == "block-arithmetic" {
            return arithmetic::run(rest);
        }
        if stage == "block" || stage == "block-reuse" {
            return block::run(rest, stage == "block-reuse");
        }
        if stage == "pair" {
            return pair::run(rest);
        }
    }
    let [stage, dir, rest @ ..] = &args[..] else {
        return Err("expected stage and run directory".into());
    };
    let dir = Path::new(dir);
    if stage == "seal" && rest.is_empty() {
        return seal(dir);
    }
    let [token, rest @ ..] = rest else {
        return Err("expected public input token".into());
    };
    let token: u32 = token.parse()?;
    if token as usize >= llama3_1_8b().vocab_size {
        return Err("input token outside vocabulary".into());
    }
    let (slots, shards) = match (stage.as_str(), rest) {
        ("register" | "register-indexed" | "prove", [first, end, shards @ ..]) => {
            let (first, end) = (first.parse()?, end.parse()?);
            if first >= end || end > PROJECTION_COUNT {
                return Err("expected nonempty slot range within 0..225".into());
            }
            (first..end, shards)
        }
        ("capture", shards) => (0..PROJECTION_COUNT, shards),
        _ => return Err("expected register, seal, capture or prove".into()),
    };
    if stage == "register-indexed" {
        let mut held = joint::RegisteredRange {
            slots: slots.clone(),
            weights: Vec::new(),
            sources: joint::Sources::new(),
        };
        let gpu = open_backend()?;
        register(
            dir,
            token,
            slots,
            &mut Llama31Bf16Checkpoint::open(shards, 64 << 20)?,
            &gpu,
            Some(&mut held),
        )?;
        return held.serve(gpu);
    }
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let gpu = open_backend()?;
    match stage.as_str() {
        "register" => register(dir, token, slots, &mut cp, &gpu, None),
        "capture" => capture(dir, token, cp, &gpu),
        _ => prove(dir, token, slots, &mut cp, &gpu),
    }
}
