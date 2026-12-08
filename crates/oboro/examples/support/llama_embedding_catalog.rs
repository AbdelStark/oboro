//! Commit once before requests, then open arbitrary physical BF16 embedding rows.
use super::*;
use oboro::core::Sha512;
use oboro::prover::certify::{Llama31EmbeddingIndex, LLAMA31_EMBEDDING_INDEX_BYTES};
use std::io::{BufReader, BufWriter};
use std::time::{SystemTime, UNIX_EPOCH};

fn fresh_dir(path: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    if path.try_exists()? {
        return Err("select a new output directory".into());
    }
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let stage = path.with_extension(format!("stage-{}-{nonce}", std::process::id()));
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&stage)?;
    let result = write(&stage).and_then(|()| Ok(fs::rename(&stage, path)?));
    if result.is_err() {
        fs::remove_dir_all(stage)?;
    }
    result
}

pub(super) fn enroll(args: &[String]) -> Result<()> {
    let [directory, prior, prior_pin, shards @ ..] = args else {
        return Err("expected NEW_REGDIR PRIOR_REGISTRY PRIOR_PIN SHARDS...".into());
    };
    let original = ModelRegistry::decode(
        &read_bounded(Path::new(prior), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(prior_pin)?,
    )?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let mut projections = Vec::with_capacity(PROJECTION_COUNT);
    for slot in 0..PROJECTION_COUNT {
        let role = projection_role(slot)?;
        let tiles = original.tiles(role)?;
        let mut hash = Sha512::new();
        cp.stream_tensor(&projection_name(role), |block| {
            hash.update(block);
            Ok(())
        })?;
        let digest = hash.finalize();
        if tiles.iter().any(|tile| tile.raw_sha512 != digest) {
            return Err("checkpoint weight differs from sealed source".into());
        }
        projections.push(tiles.to_vec());
    }
    let mut norms = Vec::with_capacity(NORM_COUNT);
    for i in 0..NORM_COUNT {
        let role = norm_role(i)?;
        let (row, _) = cp.read_bf16_words(&norm_name(role), llama3_1_8b().d_model)?;
        if row != original.gamma(role)? {
            return Err("checkpoint normalization differs from sealed source".into());
        }
        norms.push(row);
    }
    let index = cp.register_public_embedding_table(
        EMBEDDING_SOURCE_ID,
        original.embedding_raw_sha512(),
        &CudaKernelBackend::open(0)?,
        &mut OsCsprng::new()?,
    )?;
    let registry = ModelRegistry::seal(index.raw_sha512(), index.root(), norms, projections)?;
    persist_index(directory, &index, &registry.encode()?)?;
    println!(
        r#"{{"kind":"registered_llama31_embedding_table","prior_registry_sha512":"{prior_pin}","registry_sha512":"{}","embedding_root":"{}","embedding_raw_sha512":"{}","private_index_bytes":{LLAMA31_EMBEDDING_INDEX_BYTES},"private_index_sha512":"{}","projection_roles":{PROJECTION_COUNT},"norm_rows":{NORM_COUNT}}}"#,
        hex(&registry.digest()),
        hex(&index.root()),
        hex(&index.raw_sha512()),
        hex(&index.digest())
    );
    Ok(())
}

pub(super) fn enroll_changed_k(args: &[String]) -> Result<()> {
    let [directory, registration, shards @ ..] = args else {
        return Err("expected NEW_REGDIR CHANGED_TILE_REGISTRATION SHARDS...".into());
    };
    let tiles = registered_tiles(Path::new(registration))?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let index = cp.register_public_embedding_table(
        EMBEDDING_SOURCE_ID,
        tiles.embedding_raw,
        &CudaKernelBackend::open(0)?,
        &mut OsCsprng::new()?,
    )?;
    let bytes = ModelRegistry::encode_changed_k_control(
        index.raw_sha512(),
        index.root(),
        tiles.norms,
        tiles.projections,
    )?;
    persist_index(directory, &index, &bytes)?;
    println!(
        r#"{{"kind":"registered_changed_k_control","registry_sha512":"{}","private_index_sha512":"{}"}}"#,
        hex(&sha512(&bytes)),
        hex(&index.digest())
    );
    Ok(())
}

fn persist_index(directory: &str, index: &Llama31EmbeddingIndex, registry: &[u8]) -> Result<()> {
    fresh_dir(Path::new(directory), |stage| {
        fs::create_dir(stage.join("public"))?;
        fs::create_dir(stage.join("private"))?;
        let mut key_file = fs::OpenOptions::new();
        key_file.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            key_file.mode(0o600);
        }
        let mut out = BufWriter::new(key_file.open(stage.join("private/embedding-index.bin"))?);
        index.write(&mut out)?;
        out.flush()?;
        out.get_ref().sync_all()?;
        fs::write(stage.join("public/registry.bin"), registry)?;
        Ok(())
    })
}

pub(super) fn open(args: &[String]) -> Result<()> {
    let [directory, pin, index_pin, output, rest @ ..] = args else {
        return Err(
            "expected REGDIR REGISTRY_PIN INDEX_PIN NEW_OUTDIR TOKENS... -- SHARDS...".into(),
        );
    };
    let split = rest
        .iter()
        .position(|v| v == "--")
        .ok_or("missing -- before shard paths")?;
    if split == 0 || split + 1 == rest.len() {
        return Err("expected tokens and shard paths".into());
    }
    let tokens = rest[..split]
        .iter()
        .map(|s| s.parse::<u32>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let dir = Path::new(directory);
    let registry = ModelRegistry::decode(
        &read_bounded(&dir.join("public/registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(pin)?,
    )?;
    let path = dir.join("private/embedding-index.bin");
    let meta = fs::symlink_metadata(&path)?;
    if !meta.is_file() || meta.len() != LLAMA31_EMBEDDING_INDEX_BYTES as u64 {
        return Err("incorrect private embedding index type or extent".into());
    }
    let index = Llama31EmbeddingIndex::read(
        BufReader::new(File::open(path)?),
        EMBEDDING_SOURCE_ID,
        registry.embedding_raw_sha512(),
        registry.embedding_root(),
        sha512_pin::parse_digest(index_pin)?,
    )?;
    let mut cp = Llama31Bf16Checkpoint::open(&rest[split + 1..], 64 << 20)?;
    fresh_dir(Path::new(output), |stage| {
        for (position, &token) in tokens.iter().enumerate() {
            let opening = index.open(&mut cp, token)?;
            let folder = stage.join(position.to_string());
            fs::create_dir(&folder)?;
            fs::write(
                folder.join("embedding.bin"),
                singleton_issuer::embedding_opening(token, &opening.words, &opening.path)?,
            )?;
        }
        Ok(())
    })?;
    println!(
        r#"{{"kind":"opened_llama31_embedding_rows","registry_sha512":"{pin}","tokens":{tokens:?}}}"#
    );
    Ok(())
}
