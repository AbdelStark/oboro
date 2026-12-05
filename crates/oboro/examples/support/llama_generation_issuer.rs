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

struct CapturedPosition<'a> {
    registry: &'a ModelRegistry,
    stream: &'a mut File,
    position: usize,
    row: Vec<u16>,
    next_slot: usize,
}

impl SingletonSource for CapturedPosition<'_> {
    type Error = Box<dyn std::error::Error>;

    fn embedding(&mut self, _: u32) -> Result<Vec<u16>> {
        Ok(self.row.clone())
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>> {
        Ok(self.registry.gamma(role)?.to_vec())
    }
    fn project(&mut self, role: ProjectionRole, input: &[u16], outputs: usize) -> Result<Vec<u16>> {
        let slot = projection_slot(role)?;
        let (x, y) = super::joint::load_stream(self.stream, self.position, slot)?;
        if slot != self.next_slot || x != input || y.len() != outputs {
            return Err(format!(
                "capture differs from the verifier graph at position {} slot {slot}",
                self.position
            )
            .into());
        }
        self.next_slot += 1;
        Ok(y)
    }
}

/// Before any proof is issued, replay the whole numerical capture on the verifier's
/// own graph. Every projection input and every greedy link must agree. This checks
/// no receipt and no embedding path: it is not a verification.
pub(super) fn reply_preflight(args: &[String]) -> Result<()> {
    use oboro::public_bf16_model::{ReplyRequest, MAX_REPLY_REQUEST_BYTES};
    use oboro::public_bf16_singleton::CausalSequence;
    let [registry, registry_pin, request, request_pin, capture, embeddings] = args else {
        return Err("expected REGISTRY REGISTRY_PIN REQUEST REQUEST_PIN CAPTURE EMBEDDINGS".into());
    };
    let registry = ModelRegistry::decode(
        &read_bounded(Path::new(registry), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    let request = ReplyRequest::decode(
        &read_bounded(Path::new(request), MAX_REPLY_REQUEST_BYTES)?,
        sha512_pin::parse_digest(request_pin)?,
    )?;
    let bits = registry.reply_interactive_bits(&request)?;
    let model = llama3_1_8b();
    let tokens = request.inputs();
    let prompt = tokens.len() + 1 - request.reply().len();
    let mut stream = File::open(capture)?;
    let mut graph = CausalSequence::new(&SingletonShape::from_blueprint(&model)?, EPSILON_BITS)?;
    let started = std::time::Instant::now();
    for (p, &token) in tokens.iter().enumerate() {
        let (row, path) = read_embedding_for(
            &Path::new(embeddings).join(p.to_string()),
            model.d_model,
            model.vocab_size,
        )?;
        if path.leaf_index != token as usize {
            return Err(format!("embedding {p} is for a different token").into());
        }
        let mut source = CapturedPosition {
            registry: &registry,
            stream: &mut stream,
            position: p,
            row,
            next_slot: 0,
        };
        let result = graph.append(token, &mut source)?;
        if source.next_slot != PROJECTION_COUNT
            || (p + 1 >= prompt && result.token_id != request.reply()[p + 1 - prompt])
        {
            return Err(format!("capture breaks the greedy reply at position {p}").into());
        }
        if (p + 1) % 32 == 0 || p + 1 == tokens.len() {
            println!(
                r#"{{"kind":"llama31_reply_capture_preflight_progress","positions":{},"elapsed_s":{:.3}}}"#,
                p + 1,
                started.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        r#"{{"schema_version":1,"kind":"llama31_reply_capture_preflight","registry_sha512":"{registry_pin}","request_sha512":"{request_pin}","positions":{},"groups":{},"projection_inputs_matched":{},"greedy_links_matched":{},"reply_interactive_soundness_bits":{bits},"graph_seconds":{:.3},"receipts_checked":0,"verified":false}}"#,
        tokens.len(),
        request.groups(),
        tokens.len() * PROJECTION_COUNT,
        request.reply().len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
