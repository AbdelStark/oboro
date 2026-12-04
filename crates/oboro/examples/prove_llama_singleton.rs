//! Register, capture and prove the pinned public singleton in independently retryable ranges.
#[path = "support/public_files.rs"]
mod public_files;
#[path = "support/singleton_files.rs"]
mod singleton_files;
#[path = "support/singleton_tiles.rs"]
mod singleton_tiles;

use oboro::core::{secret::OsCsprng, sha512, WireLimits};
use oboro::cuda::{CudaKernelBackend, GpuKernelBackend};
use oboro::ir::{llama3_1_8b, native_fp::Bf16DigitGrid};
use oboro::prover::{certify::Llama31Bf16Checkpoint, native_projection::project_bf16_with_backend};
use oboro::public_bf16_model::{
    norm_name, norm_role, projection_name, projection_role, projection_shape, projection_slot,
    tile_templates, ModelRegistry, EMBEDDING_SOURCE_ID, EPSILON_BITS, MAX_REGISTRY_BYTES,
    NORM_COUNT, PROJECTION_COUNT,
};
use oboro::public_bf16_projection::Bf16ProjectionAnchor;
use oboro::public_bf16_singleton::{
    execute_singleton, NormRole, ProjectionRole, SingletonShape, SingletonSource,
};
use public_files::read_bounded;
use singleton_files::{hex, read_embedding, receipt_name, words_sha512, Result};
use singleton_tiles::{prove_tile, register_tile};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

const ANCHOR_CAP: usize = 1024;

fn slot_dir(dir: &Path, slot: usize) -> PathBuf {
    dir.join("registration").join(format!("{slot:03}"))
}

fn word_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect()
}

// Concurrent retries may publish identical data. A conflicting existing
// artifact always requires a fresh run directory.
fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        match fs::hard_link(&temporary, path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if read_bounded(path, bytes.len())? == bytes {
                    Ok(())
                } else {
                    Err("existing artifact has different content".into())
                }
            }
            Err(e) => Err(e.into()),
        }
    })();
    fs::remove_file(temporary)?;
    result
}

fn read_exact_file(path: &Path, size: usize) -> Result<Vec<u8>> {
    let bytes = read_bounded(path, size)?;
    if bytes.len() != size {
        return Err(format!("incorrect extent for {}", path.display()).into());
    }
    Ok(bytes)
}

fn read_anchor(dir: &Path, offset: usize) -> Result<Bf16ProjectionAnchor> {
    let raw = read_bounded(&dir.join(format!("{offset}.obpa")), ANCHOR_CAP)?;
    Ok(Bf16ProjectionAnchor::decode(&raw, &WireLimits::default())?)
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
    let mut bytes = token.to_le_bytes().to_vec();
    bytes.extend(word_bytes(&row.words));
    bytes.extend(row.path.salt);
    for sibling in row.path.siblings {
        bytes.extend(sibling);
    }
    fs::write(dir.join("embedding.bin"), bytes)?;
    let mut info = row.raw_sha512.to_vec();
    info.extend(row.root);
    fs::write(dir.join("embedding-root.bin"), info)?;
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
) -> Result<()> {
    fs::create_dir_all(dir.join("registration"))?;
    for slot in slots {
        let role = projection_role(slot)?;
        let destination = slot_dir(dir, slot);
        if destination.is_dir() {
            if slot == 0 && read_embedding(&destination)?.1.leaf_index != token as usize {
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
        let mut offset = 0;
        for template in tile_templates(role, grid, raw_sha512)? {
            let end = offset + template.rows;
            let tile = &weights[offset * k..end * k];
            let salts = stage.join(format!("{offset}.salts"));
            let anchor = register_tile(gpu, tile, template, &salts)?;
            if slot == 0 && offset == 0 {
                let started = std::time::Instant::now();
                singleton_tiles::check_cpu_registration(&anchor, tile, &salts)?;
                eprintln!(
                    "layer-zero Q CPU and GPU registration roots match, CPU check {:.2} s",
                    started.elapsed().as_secs_f64()
                );
            }
            fs::write(
                stage.join(format!("{offset}.obpa")),
                anchor.encode(&WireLimits::default())?,
            )?;
            offset = end;
        }
        if offset != rows {
            return Err("incomplete projection registration".into());
        }
        if slot == 0 {
            register_aux(cp, gpu, &stage, token)?;
        }
        fs::rename(&stage, &destination)?;
        eprintln!("registered slot {slot} {name}");
    }
    Ok(())
}

fn seal(dir: &Path) -> Result<()> {
    let aux = slot_dir(dir, 0);
    let embedding = read_exact_file(&aux.join("embedding-root.bin"), 128)?;
    let width = llama3_1_8b().d_model;
    let norm_bytes = read_exact_file(&aux.join("norms.bf16"), 2 * width * NORM_COUNT)?;
    let norms = norm_bytes.chunks_exact(2 * width).map(words).collect();
    let mut projections = Vec::with_capacity(PROJECTION_COUNT);
    for slot in 0..PROJECTION_COUNT {
        let d = slot_dir(dir, slot);
        let first = read_anchor(&d, 0)?;
        let templates =
            tile_templates(projection_role(slot)?, first.weight_grid, first.raw_sha512)?;
        let mut offset = 0;
        let mut anchors = Vec::with_capacity(templates.len());
        for t in templates {
            let a = read_anchor(&d, offset)?;
            offset += t.rows;
            anchors.push(a);
        }
        projections.push(anchors);
    }
    let registry = ModelRegistry::seal(
        embedding[..64].try_into()?,
        embedding[64..].try_into()?,
        norms,
        projections,
    )?;
    let bytes = registry.encode()?;
    let public = dir.join("public");
    fs::create_dir_all(public.join("receipts"))?;
    let opening = read_bounded(&aux.join("embedding.bin"), 16 << 10)?;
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
    cp: &'a mut Llama31Bf16Checkpoint,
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
            .read_bf16_words(&norm_name(role), llama3_1_8b().d_model)?
            .0)
    }
    fn project(&mut self, role: ProjectionRole, input: &[u16], outputs: usize) -> Result<Vec<u16>> {
        let slot = projection_slot(role)?;
        let (weights, _) = self
            .cp
            .read_bf16_words(&projection_name(role), input.len() * outputs)?;
        let out = project_bf16_with_backend(self.gpu, &weights, input)?.output_bits;
        let mut record = word_bytes(input);
        record.extend(word_bytes(&out));
        publish(&self.dir.join(format!("{slot:03}.bf16")), &record)?;
        Ok(out)
    }
}

fn capture(
    dir: &Path,
    token: u32,
    cp: &mut Llama31Bf16Checkpoint,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    let (row, path) = read_embedding(&slot_dir(dir, 0))?;
    if path.leaf_index != token as usize {
        return Err("registered embedding is for a different input token".into());
    }
    let directory = dir.join(format!("captures-{token}"));
    fs::create_dir_all(&directory)?;
    let mut capture = Capture {
        cp,
        gpu,
        dir: directory,
        row,
        token,
    };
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
    let limits = WireLimits::default();
    for slot in slots {
        let role = projection_role(slot)?;
        let (rows, k) = projection_shape(role)?;
        let data = read_exact_file(
            &dir.join(format!("captures-{token}/{slot:03}.bf16")),
            2 * (rows + k),
        )?;
        let input = words(&data[..2 * k]);
        let outputs = words(&data[2 * k..]);
        let (weights, raw) = cp.read_bf16_words(&projection_name(role), rows * k)?;
        let mut offset = 0usize;
        for anchor in registry.tiles(role)? {
            if anchor.raw_sha512 != raw {
                return Err("checkpoint weight differs from sealed source".into());
            }
            let end = offset + anchor.rows;
            let ctx = registry.context(token, slot as u32, offset as u32);
            let dest = dir
                .join("public/receipts")
                .join(receipt_name(slot as u32, offset as u32));
            let expected = &outputs[offset..end];
            if dest.exists() {
                let b = read_bounded(&dest, limits.max_obp_bytes)?;
                if anchor.verify_receipt(&ctx, &input, &b, &limits)? != expected {
                    return Err("existing receipt conflicts with capture".into());
                }
            } else {
                let salts = slot_dir(dir, slot).join(format!("{offset}.salts"));
                let (out, receipt) = prove_tile(
                    gpu,
                    &ctx,
                    anchor,
                    &weights[offset * k..end * k],
                    &input,
                    &salts,
                )?;
                if out != expected {
                    return Err("proved tile conflicts with capture".into());
                }
                publish(&dest, &receipt)?;
            }
            offset = end;
        }
        eprintln!("proved slot {slot} {}", projection_name(role));
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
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
        ("register" | "prove", [first, end, shards @ ..]) => {
            let (first, end) = (first.parse()?, end.parse()?);
            if first >= end || end > PROJECTION_COUNT {
                return Err("expected nonempty slot range within 0..225".into());
            }
            (first..end, shards)
        }
        ("capture", shards) => (0..PROJECTION_COUNT, shards),
        _ => return Err("expected register, seal, capture or prove".into()),
    };
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let gpu = CudaKernelBackend::open(0)?;
    match stage.as_str() {
        "register" => register(dir, token, slots, &mut cp, &gpu),
        "capture" => capture(dir, token, &mut cp, &gpu),
        _ => prove(dir, token, slots, &mut cp, &gpu),
    }
}
