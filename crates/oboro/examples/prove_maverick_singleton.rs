//! Issue portable receipts for a public BF16 Maverick singleton on a selected route.
//! The offline registrar stages candidate roots on private worker storage. Sealing
//! admits them against an independently authenticated complete physical inventory.
#[path = "support/maverick_weights.rs"]
mod maverick_weights;
#[path = "support/public_files.rs"]
mod public_files;
#[path = "support/sha512_pin.rs"]
mod sha512_pin;
#[path = "support/singleton_files.rs"]
mod singleton_files;
#[path = "support/singleton_issuer.rs"]
mod singleton_issuer;
#[path = "support/singleton_tiles.rs"]
mod singleton_tiles;

use maverick_weights::WeightCache;
use oboro::core::{secret::OsCsprng, sha512, M31};
use oboro::cuda::{CudaKernelBackend, GpuKernelBackend};
use oboro::ir::{llama4_maverick_17b_128e, native_fp::Bf16DigitGrid};
use oboro::pcs::SaltedMerkleTree512;
use oboro::prover::native_projection::project_bf16_with_backend;
use oboro::public_bf16_maverick::{
    execute_singleton, norm_name, MaverickSource, NormRole, ProjectionRole,
};
use oboro::public_bf16_maverick_model::{
    norm_role, projection_role, projection_shape, projection_slot, tile_templates,
    MaverickActiveRegistry, RegisteredProjection, EMBEDDING_SOURCE_ID, INVENTORY_BYTES,
    MAX_REGISTRY_BYTES, NORM_COUNT, PROJECTION_COUNT,
};
use public_files::read_bounded;
use singleton_files::{hex, read_embedding_for, words_sha512, Result};
use singleton_issuer::{
    load_capture, publish, read_anchor, read_exact_file, register_tiles, registered_anchors,
    slot_dir, word_bytes, words, write_embedding, CapturedSlot,
};
use std::fs::{self, File};
use std::io::Write;
use std::ops::Range;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

fn route(dir: &Path) -> Result<(u32, [u8; 24])> {
    let data = read_exact_file(&dir.join("route.bin"), 28)?;
    let token = u32::from_le_bytes(data[..4].try_into()?);
    let route: [u8; 24] = data[4..].try_into()?;
    if token as usize >= llama4_maverick_17b_128e().vocab_size || route.iter().any(|id| *id >= 128)
    {
        return Err("invalid captured Maverick token or route".into());
    }
    Ok((token, route))
}

struct Matrix {
    words: Vec<u16>,
    physical: [u8; 64],
    logical: [u8; 64],
}

fn read_matrix(cache: &mut WeightCache, role: ProjectionRole) -> Result<Matrix> {
    let (range, words, physical) = cache.projection(role)?;
    let (rows, k) = projection_shape(role)?;
    if (range.rows, range.k) != (rows, k) || words.len() != rows * k {
        return Err("physical source differs from canonical Maverick projection dimensions".into());
    }
    let logical = if range.selected_expert.is_some() {
        words_sha512(&words)
    } else {
        physical
    };
    Ok(Matrix {
        words,
        physical,
        logical,
    })
}

struct Capture<'a> {
    cache: &'a mut WeightCache,
    gpu: &'a dyn GpuKernelBackend,
    directory: &'a Path,
    next_slot: usize,
}

impl MaverickSource for Capture<'_> {
    type Error = Box<dyn std::error::Error>;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>> {
        Ok(self
            .cache
            .ordinary(&self.cache.catalog.embedding(token)?)?
            .0)
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>> {
        Ok(self
            .cache
            .ordinary(&self.cache.catalog.tensor(&norm_name(role))?)?
            .0)
    }
    fn project(&mut self, role: ProjectionRole, input: &[u16], rows: usize) -> Result<Vec<u16>> {
        let slot = projection_slot(role)?;
        let (range, weights, _) = self.cache.projection(role)?;
        if slot != self.next_slot || (rows, input.len()) != (range.rows, range.k) {
            return Err("Maverick capture role or geometry differs from source".into());
        }
        let out = project_bf16_with_backend(self.gpu, &weights, input)?.output_bits;
        if out.len() != rows {
            return Err("GPU returned incomplete projection".into());
        }
        let mut bytes = word_bytes(input);
        bytes.extend(word_bytes(&out));
        publish(&self.directory.join(format!("{slot:03}.bf16")), &bytes)?;
        self.next_slot += 1;
        Ok(out)
    }
}

fn capture(
    dir: &Path,
    token: u32,
    cache: &mut WeightCache,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    cache.verify_common()?;
    let directory = dir.join(format!("captures-{token}"));
    fs::create_dir_all(&directory)?;
    let mut source = Capture {
        cache,
        gpu,
        directory: &directory,
        next_slot: 0,
    };
    let result = execute_singleton(token, &mut source)?;
    if source.next_slot != PROJECTION_COUNT || result.experts.len() != 24 {
        return Err("incomplete Maverick capture".into());
    }
    let mut record = token.to_le_bytes().to_vec();
    record.extend_from_slice(&result.experts);
    publish(&dir.join("route.bin"), &record)?;
    println!(
        r#"{{"schema_version":1,"kind":"candidate_maverick_singleton_capture","input_token":{token},"token_id":{},"experts":{:?},"logits_sha512":"{}","trace_sha512":"{}"}}"#,
        result.token_id,
        result.experts,
        hex(&words_sha512(&result.logits)),
        hex(&result.trace_sha512)
    );
    Ok(())
}

fn register_aux(
    cache: &WeightCache,
    gpu: &dyn GpuKernelBackend,
    token: u32,
    stage: &Path,
) -> Result<()> {
    let row = cache.catalog.register_public_embedding_row(
        &cache.dir.join("common"),
        EMBEDDING_SOURCE_ID,
        token,
        gpu,
        &mut OsCsprng::new()?,
    )?;
    write_embedding(stage, token, row)?;
    let mut gains = File::create(stage.join("norms.bf16"))?;
    for index in 0..NORM_COUNT {
        let source = cache.catalog.tensor(&norm_name(norm_role(index)?))?;
        let (row, _) = cache.ordinary(&source)?;
        gains.write_all(&word_bytes(&row))?;
    }
    Ok(())
}

fn register(
    dir: &Path,
    token: u32,
    slots: Range<usize>,
    cache: &mut WeightCache,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    let (captured_token, route) = route(dir)?;
    if captured_token != token {
        return Err("registration token differs from captured route".into());
    }
    fs::create_dir_all(dir.join("registration"))?;
    for slot in slots {
        let role = projection_role(slot, &route)?;
        let target = slot_dir(dir, slot);
        if target.is_dir() {
            let first = read_anchor(&target, 0)?;
            let expected = tile_templates(role, first.weight_grid, first.raw_sha512)?;
            if first.source_ids != expected[0].source_ids {
                return Err("existing candidate selects a different expert or layer".into());
            }
            if slot == 0 {
                let model = llama4_maverick_17b_128e();
                if read_embedding_for(&target, model.d_model, model.vocab_size)?
                    .1
                    .leaf_index
                    != token as usize
                {
                    return Err("existing candidate holds a different embedding opening".into());
                }
            }
            continue;
        }
        let m = read_matrix(cache, role)?;
        let (_, k) = projection_shape(role)?;
        let grid = Bf16DigitGrid::from_words(&m.words)?;
        let templates = tile_templates(role, grid, m.logical)?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let stage = target.with_extension(format!("stage-{}-{nonce}", std::process::id()));
        fs::create_dir(&stage)?;
        let staged = (|| -> Result<()> {
            register_tiles(gpu, &stage, &m.words, k, templates, slot == 0, |_, _| {})?;
            fs::write(stage.join("physical.sha512"), m.physical)?;
            if slot == 0 {
                register_aux(cache, gpu, token, &stage)?;
            }
            fs::rename(&stage, &target)?;
            Ok(())
        })();
        if staged.is_err() {
            let _ = fs::remove_dir_all(&stage);
        }
        staged?;
        eprintln!("staged candidate Maverick slot {slot} {role:?}");
    }
    Ok(())
}

// Recompute every handoff and every router choice from candidate projection outputs.
// Individual outputs are subsequently authenticated by the portable receipts.
struct CapturedGraph<'a> {
    dir: &'a Path,
    registry: &'a MaverickActiveRegistry,
    token: u32,
    embedding: Vec<u16>,
    next_slot: usize,
}

impl MaverickSource for CapturedGraph<'_> {
    type Error = Box<dyn std::error::Error>;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>> {
        if token != self.token {
            return Err("wrong capture token".into());
        }
        Ok(self.embedding.clone())
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>> {
        Ok(self.registry.gamma(role)?.to_vec())
    }
    fn project(&mut self, role: ProjectionRole, input: &[u16], rows: usize) -> Result<Vec<u16>> {
        let slot = self.next_slot;
        if projection_role(slot, self.registry.route())? != role {
            return Err("captured graph derived a different active role".into());
        }
        let (captured, outputs) = load_capture(
            &self.dir.join(format!("captures-{}", self.token)),
            slot,
            rows,
            input.len(),
        )?;
        if captured != input {
            return Err("captured projection input disagrees with graph handoff".into());
        }
        self.next_slot += 1;
        Ok(outputs)
    }
}

fn seal(dir: &Path, cache: &Path, inventory_pin: [u8; 64]) -> Result<()> {
    let (token, route) = route(dir)?;
    let model = llama4_maverick_17b_128e();
    let inventory = read_exact_file(&cache.join("inventory.bin"), INVENTORY_BYTES)?;
    if sha512(&inventory) != inventory_pin {
        return Err("raw inventory differs from independent registrar pin".into());
    }
    let aux = slot_dir(dir, 0);
    let info = read_exact_file(&aux.join("embedding-root.bin"), 128)?;
    let norms = read_exact_file(&aux.join("norms.bf16"), 2 * model.d_model * NORM_COUNT)?
        .chunks_exact(2 * model.d_model)
        .map(words)
        .collect();
    let mut projections = Vec::with_capacity(PROJECTION_COUNT);
    for slot in 0..PROJECTION_COUNT {
        let d = slot_dir(dir, slot);
        let role = projection_role(slot, &route)?;
        projections.push(RegisteredProjection {
            physical_sha512: read_exact_file(&d.join("physical.sha512"), 64)?
                .as_slice()
                .try_into()?,
            tiles: registered_anchors(&d, |grid, logical| {
                Ok(tile_templates(role, grid, logical)?)
            })?,
        });
    }
    let registry = MaverickActiveRegistry::seal(
        &inventory,
        inventory_pin,
        route,
        info[..64].try_into()?,
        info[64..].try_into()?,
        norms,
        projections,
    )?;
    let (embedding, path) = read_embedding_for(&aux, model.d_model, model.vocab_size)?;
    if path.leaf_index != token as usize {
        return Err("wrong captured embedding opening".into());
    }
    let cells: Vec<_> = embedding.iter().map(|&w| M31::new(u32::from(w))).collect();
    SaltedMerkleTree512::verify_opening(
        &registry.embedding_root(),
        EMBEDDING_SOURCE_ID,
        model.d_model as u32,
        model.vocab_padded.ilog2(),
        &cells,
        &path,
    )?;
    let verified_opening = singleton_issuer::embedding_opening(token, &embedding, &path)?;
    let mut source = CapturedGraph {
        dir,
        registry: &registry,
        token,
        embedding,
        next_slot: 0,
    };
    let outcome = execute_singleton(token, &mut source)?;
    if source.next_slot != PROJECTION_COUNT || outcome.experts.as_slice() != route {
        return Err("Maverick route does not match captured graph".into());
    }
    let public = dir.join("public");
    fs::create_dir_all(public.join("receipts"))?;
    let bytes = registry.encode()?;
    publish(&public.join("embedding.bin"), &verified_opening)?;
    publish(&public.join("inventory.sha512"), &inventory_pin)?;
    publish(&public.join("registry.bin"), &bytes)?;
    println!(
        r#"{{"schema_version":1,"kind":"sealed_maverick_active_registry","registry_sha512":"{}","inventory_sha512":"{}","registry_bytes":{},"interactive_soundness_bits":{},"input_token":{token},"token_id":{},"experts":{:?}}}"#,
        hex(&registry.digest()),
        hex(&inventory_pin),
        bytes.len(),
        registry.interactive_bits(),
        outcome.token_id,
        route
    );
    Ok(())
}

fn prove(
    dir: &Path,
    token: u32,
    slots: Range<usize>,
    cache: &mut WeightCache,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    let public = dir.join("public");
    let bytes = read_bounded(&public.join("registry.bin"), MAX_REGISTRY_BYTES)?;
    let pin = read_exact_file(&public.join("inventory.sha512"), 64)?;
    let registry =
        MaverickActiveRegistry::decode(&bytes, sha512(&bytes), pin.as_slice().try_into()?)?;
    let model = llama4_maverick_17b_128e();
    if read_embedding_for(&public, model.d_model, model.vocab_size)?
        .1
        .leaf_index
        != token as usize
    {
        return Err("sealed embedding is for a different request".into());
    }
    fs::create_dir_all(public.join("receipts"))?;
    for slot in slots {
        let role = projection_role(slot, registry.route())?;
        let (rows, k) = projection_shape(role)?;
        let m = read_matrix(cache, role)?;
        if registry.physical_sha512(role)? != m.physical {
            return Err("Maverick physical source differs from sealed inventory".into());
        }
        let (input, outputs) = load_capture(&dir.join(format!("captures-{token}")), slot, rows, k)?;
        let captured = CapturedSlot {
            weights: &m.words,
            input: &input,
            outputs: &outputs,
            logical_sha512: m.logical,
        };
        captured.prove(
            gpu,
            &slot_dir(dir, slot),
            &dir.join("public/receipts"),
            registry.tiles(role)?,
            registry.context(token, slot as u32, 0),
        )?;
        eprintln!("proved Maverick slot {slot} {role:?}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [stage, dir, cache, rest @ ..] = args.as_slice() else {
        return Err("expected stage DIR CACHE and stage arguments".into());
    };
    let dir = Path::new(dir);
    let cache_dir = Path::new(cache);
    if let ("seal", [pin]) = (stage.as_str(), rest) {
        return seal(dir, cache_dir, sha512_pin::parse_digest(pin)?);
    }
    let [token, range @ ..] = rest else {
        return Err("expected public input token".into());
    };
    let token: u32 = token.parse()?;
    if token as usize >= llama4_maverick_17b_128e().vocab_size {
        return Err("input token outside Maverick vocabulary".into());
    }
    let slots = match (stage.as_str(), range) {
        ("register" | "prove", [first, end]) => {
            let (first, end) = (first.parse()?, end.parse()?);
            if first >= end || end > PROJECTION_COUNT {
                return Err("expected nonempty slot range within 0..433".into());
            }
            first..end
        }
        ("capture", []) => 0..PROJECTION_COUNT,
        _ => {
            return Err("expected capture, register, seal or prove with matching arguments".into())
        }
    };
    // Registration and capture are provisional. A whole-bank digest tape, if
    // present, must already match. Sealing admits all selected ranges under the
    // independently authenticated raw inventory. Proving rechecks that registry.
    let mut cache = WeightCache::open(cache_dir.to_owned(), true, false)?;
    let gpu = CudaKernelBackend::open(0)?;
    match stage.as_str() {
        "capture" => capture(dir, token, &mut cache, &gpu),
        "register" => register(dir, token, slots, &mut cache, &gpu),
        _ => prove(dir, token, slots, &mut cache, &gpu),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sealing_rejects_replaced_inventory_before_publishing_registry() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "oboro-maverick-seal-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        let mut captured = 200000u32.to_le_bytes().to_vec();
        captured.extend([127u8; 24]);
        fs::write(dir.join("route.bin"), &captured).unwrap();
        let original = vec![1u8; INVENTORY_BYTES];
        let pin = sha512(&original);
        let mut swapped = original;
        swapped[INVENTORY_BYTES - 1] ^= 1;
        fs::write(dir.join("inventory.bin"), swapped).unwrap();
        let err = seal(&dir, &dir, pin).unwrap_err();
        assert_eq!(
            err.to_string(),
            "raw inventory differs from independent registrar pin"
        );
        assert!(!dir.join("public").exists());
        captured[27] = 128;
        fs::write(dir.join("route.bin"), captured).unwrap();
        assert!(route(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
