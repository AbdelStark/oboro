//! Re-enroll public embedding openings while preserving the original matrix registration.
use super::*;
use oboro::public_bf16_model::{GenerationRequest, MAX_GENERATION_REQUEST_BYTES};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) fn request(path: &Path, requested: usize, pin: &str) -> Result<GenerationRequest> {
    Ok(GenerationRequest::decode(
        &read_bounded(path, MAX_GENERATION_REQUEST_BYTES)?,
        requested,
        sha512_pin::parse_digest(pin)?,
    )?)
}

pub(super) fn register(args: &[String]) -> Result<()> {
    let [directory, prior, prior_pin, input, count, input_pin, shards @ ..] = args else {
        return Err(
            "expected REGDIR PRIOR_REGISTRY PRIOR_PIN REQUEST REQUESTED REQUEST_PIN SHARDS..."
                .into(),
        );
    };
    let original = ModelRegistry::decode(
        &read_bounded(Path::new(prior), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(prior_pin)?,
    )?;
    let request = request(Path::new(input), count.parse()?, input_pin)?;
    let dir = Path::new(directory);
    if dir.try_exists()? {
        return Err("generation registration needs a fresh output directory".into());
    }
    let tokens: [usize; 32] = request
        .inputs()
        .iter()
        .map(|&v| v as usize)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "enroll the full 32-position prefix once for both cohorts")?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let rows = cp.register_public_embedding_rows(
        EMBEDDING_SOURCE_ID,
        tokens,
        &CudaKernelBackend::open(0)?,
        &mut OsCsprng::new()?,
    )?;
    if rows[0].raw_sha512 != original.embedding_raw_sha512() {
        return Err("embedding bytes differ from the independently pinned model".into());
    }
    let norms = (0..NORM_COUNT)
        .map(|i| Ok(original.gamma(norm_role(i)?)?.to_vec()))
        .collect::<Result<_>>()?;
    let projections = (0..PROJECTION_COUNT)
        .map(|s| Ok(original.tiles(projection_role(s)?)?.to_vec()))
        .collect::<Result<_>>()?;
    let registry = ModelRegistry::seal(rows[0].raw_sha512, rows[0].root, norms, projections)?;
    let bits = registry.generation_interactive_bits(tokens.len())?;
    let stage = dir.with_extension(format!(
        "stage-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    fs::create_dir(&stage)?;
    let result = (|| -> Result<()> {
        for (i, row) in rows.into_iter().enumerate() {
            let folder = stage.join("embeddings").join(i.to_string());
            fs::create_dir_all(&folder)?;
            fs::write(
                folder.join("embedding.bin"),
                singleton_issuer::embedding_opening(tokens[i] as u32, &row.words, &row.path)?,
            )?;
        }
        fs::write(stage.join("registry.bin"), registry.encode()?)?;
        fs::rename(&stage, dir)?;
        Ok(())
    })();
    if result.is_err() {
        fs::remove_dir_all(&stage)?;
    }
    result?;
    println!(
        r#"{{"schema_version":1,"kind":"llama31_public_generation_registry","prior_registry_sha512":"{}","registry_sha512":"{}","embedding_raw_sha512":"{}","embedding_root":"{}","embeddings":32,"interactive_soundness_bits":{bits}}}"#,
        hex(&original.digest()),
        hex(&registry.digest()),
        hex(&registry.embedding_raw_sha512()),
        hex(&registry.embedding_root())
    );
    Ok(())
}

pub(super) fn preflight(args: &[String]) -> Result<()> {
    let [run, captures, registry_pin, count, input_pin] = args else {
        return Err("expected RUN CAPTURES REGISTRY_PIN REQUESTED REQUEST_PIN".into());
    };
    let public = Path::new(run).join("public");
    let registry = ModelRegistry::decode(
        &read_bounded(&public.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    let request = request(&public.join("request.bin"), count.parse()?, input_pin)?;
    let n = request.inputs().len();
    let bits = registry.generation_interactive_bits(n)?;
    for slot in 0..PROJECTION_COUNT {
        let role = projection_role(slot)?;
        let (rows, k) = projection_shape(role)?;
        let xs = (0..n)
            .map(|p| Ok(load_capture(&Path::new(captures).join(p.to_string()), slot, rows, k)?.0))
            .collect::<Result<Vec<_>>>()?;
        let mut offset = 0;
        for anchor in registry.tiles(role)? {
            let prefix = anchor.joint_receipt_prefix_bytes(&xs)?;
            println!(
                r#"{{"slot":{slot},"offset":{offset},"rows":{},"k":{k},"weight_digits":{},"positions":{n},"prefix_bytes":{prefix},"interactive_soundness_bits":{bits}}}"#,
                anchor.rows,
                anchor.weight_grid.len()
            );
            offset += anchor.rows;
        }
    }
    Ok(())
}
