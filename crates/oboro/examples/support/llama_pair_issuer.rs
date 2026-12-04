//! Reuse an independently authorized 8B projection registration for a two-token prompt.
use super::*;
use oboro::public_bf16_singleton::execute_pair;
use std::time::{SystemTime, UNIX_EPOCH};

fn parse_tokens(first: &str, second: &str) -> Result<[u32; 2]> {
    let tokens = [first.parse::<u32>()?, second.parse::<u32>()?];
    if tokens
        .iter()
        .any(|&t| t as usize >= llama3_1_8b().vocab_size)
    {
        return Err("input token outside the registered vocabulary".into());
    }
    Ok(tokens)
}

fn captures(dir: &Path, tokens: [u32; 2], position: usize) -> PathBuf {
    dir.join(format!("captures-{}-{}", tokens[0], tokens[1]))
        .join(position.to_string())
}

fn register(
    dir: &Path,
    original: &ModelRegistry,
    tokens: [u32; 2],
    cp: &mut Llama31Bf16Checkpoint,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    let public = dir.join("public");
    if public.try_exists()? {
        return Err("pair registration requires a fresh public directory".into());
    }
    let rows = cp.register_public_embedding_pair(
        EMBEDDING_SOURCE_ID,
        tokens.map(|token| token as usize),
        gpu,
        &mut OsCsprng::new()?,
    )?;
    let norms = (0..NORM_COUNT)
        .map(|index| Ok(original.gamma(norm_role(index)?)?.to_vec()))
        .collect::<Result<_>>()?;
    let projections = (0..PROJECTION_COUNT)
        .map(|slot| Ok(original.tiles(projection_role(slot)?)?.to_vec()))
        .collect::<Result<_>>()?;
    let registry = ModelRegistry::seal(rows[0].raw_sha512, rows[0].root, norms, projections)?;
    let bits = registry.pair_interactive_bits()?;

    fs::create_dir_all(dir)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let stage = dir.join(format!(".pair-{}-{nonce}", std::process::id()));
    fs::create_dir(&stage)?;
    let result = (|| -> Result<()> {
        for (position, row) in rows.into_iter().enumerate() {
            let path = stage.join(position.to_string());
            fs::create_dir_all(path.join("receipts"))?;
            fs::write(
                path.join("embedding.bin"),
                singleton_issuer::embedding_opening(tokens[position], &row.words, &row.path)?,
            )?;
        }
        fs::write(stage.join("registry.bin"), registry.encode()?)?;
        fs::rename(&stage, &public)?;
        Ok(())
    })();
    if result.is_err() {
        fs::remove_dir_all(&stage)?;
    }
    result?;
    println!(
        r#"{{"schema_version":1,"kind":"sealed_llama31_pair_registry","input_tokens":{tokens:?},"prior_registry_sha512":"{}","registry_sha512":"{}","interactive_soundness_bits":{bits}}}"#,
        hex(&original.digest()),
        hex(&registry.digest())
    );
    Ok(())
}

fn capture_pair(
    dir: &Path,
    tokens: [u32; 2],
    cp: Llama31Bf16Checkpoint,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    let cp = RefCell::new(cp);
    let source = |position: usize| {
        capture_source(
            &cp,
            gpu,
            &dir.join("public").join(position.to_string()),
            captures(dir, tokens, position),
            tokens[position],
        )
    };
    let results = execute_pair(
        &SingletonShape::from_blueprint(&llama3_1_8b())?,
        tokens,
        EPSILON_BITS,
        &mut source(0)?,
        &mut source(1)?,
    )?;
    let blocks = results.each_ref().map(|position| {
        let records = position
            .blocks
            .iter()
            .map(|block| {
                format!(
                    r#"{{"layer":{},"state_sha512":"{}","trace_sha512":"{}"}}"#,
                    block.layer,
                    hex(&block.state_sha512),
                    hex(&block.trace_sha512)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!("[{records}]")
    });
    println!(
        r#"{{"schema_version":1,"kind":"llama31_public_pair_capture","input_tokens":{tokens:?},"winners":{:?},"logits_sha512":["{}","{}"],"blocks":[{},{}]}}"#,
        [results[0].token_id, results[1].token_id],
        hex(&words_sha512(&results[0].logits)),
        hex(&words_sha512(&results[1].logits)),
        blocks[0],
        blocks[1]
    );
    Ok(())
}

fn prove_pair(
    dir: &Path,
    registration: &Path,
    tokens: [u32; 2],
    slots: Range<usize>,
    cp: &mut Llama31Bf16Checkpoint,
    gpu: &dyn GpuKernelBackend,
) -> Result<()> {
    use singleton_issuer::{CapturedPosition, IssuanceCounts, RegisteredSlot};
    let (first_slot, end_slot) = (slots.start, slots.end);
    let mut counts = IssuanceCounts::default();
    let result = (|| -> Result<()> {
        let registry = registry(dir)?;
        registry.pair_interactive_bits()?;
        for slot in slots {
            let role = projection_role(slot)?;
            let (rows, k) = projection_shape(role)?;
            let (weights, raw) = cp.read_bf16_words(&projection_name(role), rows * k)?;
            let load = |p| load_capture(&captures(dir, tokens, p), slot, rows, k);
            let captured = [load(0)?, load(1)?];
            let mut positions = Vec::with_capacity(captured.len());
            for (position, (input, outputs)) in captured.iter().enumerate() {
                positions.push(CapturedPosition {
                    input,
                    outputs,
                    receipt_directory: dir
                        .join("public")
                        .join(position.to_string())
                        .join("receipts"),
                    context: registry.pair_context(tokens, position, slot as u32, 0)?,
                });
            }
            RegisteredSlot {
                directory: &registration.join(format!("{slot:03}")),
                anchors: registry.tiles(role)?,
                weights: &weights,
                logical_sha512: raw,
            }
            .prove(gpu, &dir.join(".receipt-staging"), &positions, &mut counts)?;
            eprintln!(
                "proved both positions for slot {slot} {}",
                projection_name(role)
            );
        }
        Ok(())
    })();
    println!(
        r#"{{"schema_version":1,"kind":"llama31_public_pair_issuance","first_slot":{first_slot},"end_slot":{end_slot},"complete":{},"base_source_builds":{},"receipts_generated":{},"receipts_published":{},"receipts_reused":{}}}"#,
        result.is_ok(),
        counts.base_source_builds,
        counts.receipts_generated,
        counts.receipts_published,
        counts.receipts_reused,
    );
    result
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [stage, dir, args @ ..] = args else {
        return Err("expected pair stage and run directory".into());
    };
    let dir = Path::new(dir);
    match (stage.as_str(), args) {
        ("register", [prior, pin, a, b, shards @ ..]) => {
            let tokens = parse_tokens(a, b)?;
            let original = ModelRegistry::decode(
                &read_bounded(Path::new(prior), MAX_REGISTRY_BYTES)?,
                sha512_pin::parse_digest(pin)?,
            )?;
            let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
            register(
                dir,
                &original,
                tokens,
                &mut cp,
                &CudaKernelBackend::open(0)?,
            )
        }
        ("capture", [a, b, shards @ ..]) => {
            let tokens = parse_tokens(a, b)?;
            let cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
            capture_pair(dir, tokens, cp, &CudaKernelBackend::open(0)?)
        }
        ("prove", [registration, a, b, first, end, shards @ ..]) => {
            let tokens = parse_tokens(a, b)?;
            let slots = first.parse()?..end.parse()?;
            if slots.is_empty() || slots.end > PROJECTION_COUNT {
                return Err("expected nonempty slot range within 0..225".into());
            }
            let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
            prove_pair(
                dir,
                Path::new(registration),
                tokens,
                slots,
                &mut cp,
                &CudaKernelBackend::open(0)?,
            )
        }
        _ => Err("expected pair register, capture or prove with stage-specific arguments".into()),
    }
}
