//! Commit once before requests, then open arbitrary physical BF16 embedding rows.
use super::*;
use oboro::core::Sha512;
use oboro::prover::certify::{Llama31EmbeddingIndex, LLAMA31_EMBEDDING_INDEX_BYTES};
use oboro::public_bf16_model::{ReplyRequest, MAX_REPLY_REQUEST_BYTES, REPLY_GROUP_POSITIONS};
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
        &open_backend()?,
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
        &open_backend()?,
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

pub(super) enum Destination {
    Files,
    ReplyParts,
}

/// The session driver owns this fresh stage. If any row fails, the driver
/// keeps the incomplete stage for diagnosis and never publishes it.
fn append_groups(
    stage: &Path,
    tokens: &[u32],
    mut encode: impl FnMut(u32) -> Result<Vec<u8>>,
) -> Result<()> {
    for (group, inputs) in tokens.chunks(REPLY_GROUP_POSITIONS).enumerate() {
        let path = stage.join(format!("group-{group:02}.tar"));
        let meta = fs::symlink_metadata(&path)?;
        if !meta.is_file() {
            return Err("expected a staged reply archive".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.nlink() != 1 {
                return Err("expected a private staged reply archive".into());
            }
        }
        let part = fs::OpenOptions::new().append(true).open(path)?;
        for (i, &token) in inputs.iter().enumerate() {
            joint::append_member(&part, &format!("emb-{i}.bin"), &encode(token)?)?;
        }
    }
    Ok(())
}

pub(super) fn open(args: &[String], destination: Destination) -> Result<()> {
    let [directory, pin, index_pin, output, rest @ ..] = args else {
        return Err("expected REGDIR REGISTRY_PIN INDEX_PIN OUTDIR and opening arguments".into());
    };
    let output = Path::new(output);
    let (tokens, shards) = match destination {
        Destination::Files => {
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
            (tokens, &rest[split + 1..])
        }
        Destination::ReplyParts => {
            let [request_pin, shards @ ..] = rest else {
                return Err("expected REQUEST_PIN SHARDS...".into());
            };
            if shards.is_empty() || !fs::symlink_metadata(output)?.is_dir() {
                return Err("expected staged reply directory and shard paths".into());
            }
            let request = ReplyRequest::decode(
                &read_bounded(&output.join("request.bin"), MAX_REPLY_REQUEST_BYTES)?,
                sha512_pin::parse_digest(request_pin)?,
            )?;
            (request.inputs().to_vec(), shards)
        }
    };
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
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let mut encode = |token| {
        let row = index.open(&mut cp, token)?;
        singleton_issuer::embedding_opening(token, &row.words, &row.path)
    };
    match destination {
        Destination::Files => fresh_dir(output, |stage| {
            for (position, &token) in tokens.iter().enumerate() {
                let folder = stage.join(position.to_string());
                fs::create_dir(&folder)?;
                fs::write(folder.join("embedding.bin"), encode(token)?)?;
            }
            Ok(())
        })?,
        Destination::ReplyParts => append_groups(output, &tokens, encode)?,
    }
    println!(
        r#"{{"kind":"opened_llama31_embedding_rows","registry_sha512":"{pin}","tokens":{tokens:?}}}"#
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embeddings_append_to_existing_groups_in_request_order() -> Result<()> {
        let path = std::env::temp_dir().join(format!("oboro-embeddings-{}", std::process::id()));
        fresh_dir(&path, |stage| {
            let first = stage.join("group-00.tar");
            let second = stage.join("group-01.tar");
            let tokens: Vec<_> = (0..33u32).map(|p| p % 7).collect();
            let encode = |token: u32| Ok(token.to_le_bytes().to_vec());
            assert!(append_groups(stage, &tokens, encode).is_err());
            assert!(!first.exists());
            fs::write(&first, [0x93; 512])?;
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&first, &second)?;
                assert!(append_groups(stage, &[0; 33], encode).is_err());
                assert_eq!(fs::metadata(&first)?.len(), 512 + 32 * 1024);
                fs::remove_file(&second)?;
                fs::hard_link(&first, &second)?;
                assert!(append_groups(stage, &[0], encode).is_err());
                fs::remove_file(&second)?;
                fs::write(&first, [0x93; 512])?;
            }
            File::create(&second)?;
            append_groups(stage, &tokens, encode)?;
            let first = fs::read(first)?;
            let second = fs::read(second)?;
            assert_eq!(&first[..512], &[0x93; 512]);
            assert_eq!(first.len(), 512 + 32 * 1024);
            assert_eq!(second.len(), 1024);
            for (p, bytes) in first[512..]
                .chunks_exact(1024)
                .chain([&second[..]])
                .enumerate()
            {
                let name = format!("emb-{}.bin\0", p % 32);
                assert!(bytes.starts_with(name.as_bytes()));
                assert_eq!(&bytes[512..516], &tokens[p].to_le_bytes());
                assert!(bytes[516..].iter().all(|&b| b == 0));
            }
            Ok(())
        })?;
        fs::remove_dir_all(path)?;
        Ok(())
    }
}
