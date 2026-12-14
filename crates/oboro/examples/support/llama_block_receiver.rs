//! Check a transferred layer-zero benchmark package against independent pins.
use super::*;
use oboro::public_bf16_model::{
    BlockInputs, JointBlockFiles, JointTileBytes, SingletonReceipts, MAX_BLOCK_INPUT_BYTES,
};
use oboro::OboroError;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) enum Format {
    Scalar,
    Joint,
}

struct JointFiles {
    activations: PathBuf,
    activation_bytes: usize,
    frame_bytes: Vec<JointTileBytes>,
    receipts: ReceiptFiles,
    /// Claims and activation bytes read by every source that shares this cell.
    read: std::sync::Arc<[AtomicU64; 2]>,
}

impl JointFiles {
    fn open(
        dir: &Path,
        slots: impl IntoIterator<Item = usize>,
        limits: &WireLimits,
    ) -> Result<Self> {
        let names = slots
            .into_iter()
            .map(|i| format!("{i:03}.bf16"))
            .collect::<Vec<_>>();
        let entries = names
            .iter()
            .map(|s| (s.as_str(), false))
            .collect::<Vec<_>>();
        let activations = dir.join("activations");
        // A reply group carries no inputs: the verifier derives them by replay.
        if !entries.is_empty() {
            check_directory(&activations, &entries)?;
        }
        Ok(Self {
            activations,
            activation_bytes: 0,
            frame_bytes: Vec::new(),
            receipts: ReceiptFiles {
                dir: dir.join("receipts"),
                bytes: 0,
                tiles: 0,
                cap: limits.max_obp_bytes.min(32 << 20),
            },
            read: Default::default(),
        })
    }
}

impl SingletonReceipts for JointFiles {
    fn next_tile(&mut self, slot: u32, offset: u32) -> std::result::Result<Vec<u8>, OboroError> {
        let bytes = self.receipts.next_tile(slot, offset)?;
        self.read[0].fetch_add(bytes.len() as u64, Relaxed);
        Ok(bytes)
    }
    fn finish(&mut self) -> std::result::Result<(), OboroError> {
        self.receipts.finish()
    }
}

impl JointBlockFiles for JointFiles {
    fn verified_frame(&mut self, bytes: JointTileBytes) {
        self.frame_bytes.push(bytes);
    }
    fn activations(
        &mut self,
        slot: u32,
        positions: usize,
        width: usize,
    ) -> std::result::Result<Vec<Vec<u16>>, OboroError> {
        let row_bytes = 2 * width;
        let size = positions * row_bytes;
        let path = self.activations.join(format!("{slot:03}.bf16"));
        let data = read_bounded(&path, size)?;
        let rows = decode_activation_rows(&data, positions, width)?;
        self.activation_bytes += size;
        self.read[1].fetch_add(size as u64, Relaxed);
        Ok(rows)
    }
}

pub(super) fn decode_activation_rows(
    data: &[u8],
    positions: usize,
    width: usize,
) -> io::Result<Vec<Vec<u16>>> {
    let row_bytes = 2 * width;
    if data.len() != positions * row_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "wrong joint activation file extent",
        ));
    }
    Ok(data
        .chunks_exact(row_bytes)
        .map(|row| {
            row.chunks_exact(2)
                .map(|w| u16::from_le_bytes([w[0], w[1]]))
                .collect()
        })
        .collect())
}

pub(super) fn run(args: &[String], format: Format) -> Result<()> {
    let [directory, registry_pin, input_pin, expected_outputs] = args else {
        return Err("expected PUBLIC REGISTRY_PIN INPUT_PIN EXPECTED_RESIDUALS_SHA512".into());
    };
    let dir = Path::new(directory);
    let inputs = BlockInputs::decode(
        &read_bounded(&dir.join("input.bin"), MAX_BLOCK_INPUT_BYTES)?,
        sha512_pin::parse_digest(input_pin)?,
    )?;
    let registry = ModelRegistry::decode(
        &read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    let n = inputs.tokens().len();
    let limits = WireLimits::default();
    let expected = sha512_pin::parse_digest(expected_outputs)?;
    let (kind, audits, tiles, bytes, bits, extra) = match format {
        Format::Scalar => {
            let names = (0..n).map(|i| i.to_string()).collect::<Vec<_>>();
            let mut entries = vec![("registry.bin", false), ("input.bin", false)];
            entries.extend(names.iter().map(|name| (name.as_str(), true)));
            check_directory(dir, &entries)?;
            let mut files = Vec::with_capacity(n);
            for name in names {
                let path = dir.join(name);
                check_directory(&path, &[("receipts", true)])?;
                files.push(ReceiptFiles {
                    dir: path.join("receipts"),
                    tiles: 0,
                    bytes: 0,
                    cap: limits.max_obp_bytes,
                });
            }
            let audits = registry.verify_first_block(&inputs, expected, &mut files, &limits)?;
            (
                "verified_public_llama31_first_block",
                audits,
                files.iter().map(|f| f.tiles).sum::<usize>(),
                files.iter().map(|f| f.bytes).sum::<u64>(),
                registry.first_block_interactive_bits(n)?,
                String::new(),
            )
        }
        Format::Joint => {
            check_directory(
                dir,
                &[
                    ("registry.bin", false),
                    ("input.bin", false),
                    ("activations", true),
                    ("receipts", true),
                ],
            )?;
            let mut files = JointFiles::open(dir, 0..7, &limits)?;
            let audits =
                registry.verify_first_block_joint(&inputs, expected, &mut files, &limits)?;
            let frames = files.frame_bytes.iter().map(|f| format!(
                r#"{{"slot":{},"offset":{},"header":16,"context":64,"diagonals":{},"recursive_body":{},"openings":1}}"#,
                f.slot, f.row_offset, f.diagonals, f.recursive_body
            )).collect::<Vec<_>>().join(",");
            let registry_bytes = std::fs::metadata(dir.join("registry.bin"))?.len();
            let input_bytes = std::fs::metadata(dir.join("input.bin"))?.len();
            let extra = format!(
                r#","provisional_activation_bytes":{},"registry_bytes":{registry_bytes},"input_bytes":{input_bytes},"recursive_openings":{},"frame_bytes":[{frames}]"#,
                files.activation_bytes, files.receipts.tiles,
            );
            (
                "verified_public_llama31_joint_first_block",
                audits,
                files.receipts.tiles,
                files.receipts.bytes,
                registry.first_block_joint_interactive_bits(n)?,
                extra,
            )
        }
    };
    let rows = audits
        .iter()
        .map(|a| format!(r#""{}""#, hex(&a.state_sha512)))
        .collect::<Vec<_>>()
        .join(",");
    let traces = audits
        .iter()
        .map(|a| format!(r#""{}""#, hex(&a.trace_sha512)))
        .collect::<Vec<_>>()
        .join(",");
    println!(
        r#"{{"schema_version":1,"kind":"{kind}","registry_sha512":"{registry_pin}","input_sha512":"{input_pin}","residuals_sha512":"{expected_outputs}","positions":{n},"tokens":{:?},"tiles":{tiles},"receipt_bytes":{bytes},"residual_rows_sha512":[{rows}],"traces_sha512":[{traces}],"interactive_soundness_bits":{bits}{extra},"verified":true}}"#,
        inputs.tokens(),
    );
    Ok(())
}

pub(super) fn generation(args: &[String], export_prefixes: bool) -> Result<()> {
    let [directory, registry_pin, count, input_pin, oracle_file, oracle_pin, export @ ..] = args
    else {
        return Err(
            "expected PUBLIC REGISTRY_PIN REQUESTED REQUEST_PIN EXPECTED_BIN EXPECTED_PIN".into(),
        );
    };
    let export = match (export_prefixes, export) {
        (false, []) => None,
        (true, [session, out, lengths @ ..]) if !lengths.is_empty() => {
            let positions = lengths
                .iter()
                .map(|n| n.parse::<usize>())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Some((
                sha512_pin::parse_digest(session)?,
                Path::new(out),
                positions,
            ))
        }
        _ => return Err(
            "invalid export arguments; generation-checkpoints requires SESSION OUTDIR LENGTH..."
                .into(),
        ),
    };
    let dir = Path::new(directory);
    let (registry, request) = generation_inputs(dir, registry_pin, count, input_pin)?;
    let n = request.inputs().len();
    let expected = read_bounded(Path::new(oracle_file), n * 68)?;
    if expected.len() != n * 68
        || oboro::core::sha512(&expected) != sha512_pin::parse_digest(oracle_pin)?
    {
        return Err("independent oracle length or digest mismatch".into());
    }
    let (winners, logits): (Vec<u32>, Vec<[u8; 64]>) = expected
        .chunks_exact(68)
        .map(|r| {
            (
                u32::from_le_bytes(r[..4].try_into().expect("fixed word")),
                <[u8; 64]>::try_from(&r[4..]).expect("fixed digest"),
            )
        })
        .unzip();
    let embeddings = generation_embeddings(dir, n)?;
    let limits = WireLimits::default();
    let mut files = JointFiles::open(dir, 0..PROJECTION_COUNT, &limits)?;
    let checked = if let Some((session, dir, positions)) = export {
        let (checked, prefixes) = registry.verify_generation_prefixes(
            &request,
            &winners,
            &logits,
            &embeddings,
            &mut files,
            &limits,
            session,
            &positions,
        )?;
        std::fs::create_dir_all(dir)?;
        for prefix in prefixes {
            let bytes = prefix.encode();
            super::atomic_publish::publish(
                &dir.join(format!("{}.bin", prefix.position())),
                &bytes,
            )?;
            println!(
                r#"{{"kind":"verified_llama31_bf16_prefix","position":{},"next_token":{},"prefix_bytes":{},"prefix_sha512":"{}","session_sha512":"{}","registry_sha512":"{registry_pin}","request_sha512":"{input_pin}"}}"#,
                prefix.position(),
                prefix.next_token(),
                bytes.len(),
                hex(&prefix.digest()),
                hex(&session),
            );
        }
        checked
    } else {
        registry.verify_generation(
            &request,
            &winners,
            &logits,
            &embeddings,
            &mut files,
            &limits,
        )?
    };
    let bits = registry.generation_interactive_bits(n)?;
    let positions = checked
        .iter()
        .enumerate()
        .map(|(p, r)| {
            let blocks = block_audits(r);
            format!(
                r#"{{"position":{p},"winner":{},"logits_sha512":"{}","blocks":[{blocks}]}}"#,
                r.token_id,
                hex(&words_sha512(&r.logits))
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    println!(
        r#"{{"schema_version":1,"kind":"verified_public_llama31_bf16_generation","registry_sha512":"{registry_pin}","request_sha512":"{input_pin}","oracle_sha512":"{oracle_pin}","positions":{n},"reply":{:?},"tiles":{},"receipt_bytes":{},"activation_bytes":{},"interactive_soundness_bits":{bits},"results":[{positions}],"verified":true}}"#,
        request.reply(),
        files.receipts.tiles,
        files.receipts.bytes,
        files.activation_bytes
    );
    Ok(())
}

pub(super) fn block_audits(r: &oboro::public_bf16_singleton::SingletonResult) -> String {
    r.blocks
        .iter()
        .map(|b| {
            format!(
                r#"{{"layer":{},"state_sha512":"{}","trace_sha512":"{}"}}"#,
                b.layer,
                hex(&b.state_sha512),
                hex(&b.trace_sha512)
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Verify the one group that follows the supplied state. The first group takes
/// `- -` for the state. Every later state pin comes from this verifier's own
/// earlier output, never from the package.
pub(super) fn reply_group(args: &[String]) -> Result<()> {
    use oboro::public_bf16_model::{
        ReplyPrefix, ReplyRequest, MAX_REPLY_PREFIX_BYTES, MAX_REPLY_REQUEST_BYTES,
    };
    let [directory, registry_pin, request_pin, state_in, state_pin, state_out] = args else {
        return Err(
            "expected GROUP_PUBLIC REGISTRY_PIN REQUEST_PIN STATE_IN|- STATE_PIN|- STATE_OUTDIR"
                .into(),
        );
    };
    let dir = Path::new(directory);
    check_directory(dir, GENERATION_PACKAGE)?;
    let request = ReplyRequest::decode(
        &read_bounded(&dir.join("request.bin"), MAX_REPLY_REQUEST_BYTES)?,
        sha512_pin::parse_digest(request_pin)?,
    )?;
    let registry = ModelRegistry::decode(
        &read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    let prefix = match (state_in.as_str(), state_pin.as_str()) {
        ("-", "-") => ReplyPrefix::start(registry.digest(), &request)?,
        (path, pin) => ReplyPrefix::restore(
            registry.digest(),
            &request,
            &read_bounded(Path::new(path), MAX_REPLY_PREFIX_BYTES)?,
            sha512_pin::parse_digest(pin)?,
        )?,
    };
    let (start, total) = (prefix.position(), request.inputs().len());
    let n = total.saturating_sub(start).min(32);
    let embeddings = generation_embeddings(dir, n)?;
    let limits = WireLimits::default();
    let mut files = JointFiles::open(dir, 0..PROJECTION_COUNT, &limits)?;
    let (checked, next) =
        registry.verify_reply_group(&request, prefix, &embeddings, &mut files, &limits)?;
    let end = next.position();
    let successor = if end < total {
        let bytes = next.encode();
        std::fs::create_dir_all(state_out)?;
        super::atomic_publish::publish(&Path::new(state_out).join(format!("{end}.bin")), &bytes)?;
        format!(
            r#""state_bytes":{},"state_sha512":"{}""#,
            bytes.len(),
            hex(&oboro::core::sha512(&bytes))
        )
    } else {
        r#""reply_complete":true"#.into()
    };
    let positions = checked
        .iter()
        .enumerate()
        .map(|(p, r)| {
            format!(
                r#"{{"position":{},"winner":{},"logits_sha512":"{}","blocks":[{}]}}"#,
                start + p,
                r.token_id,
                hex(&words_sha512(&r.logits)),
                block_audits(r)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    println!(
        r#"{{"schema_version":1,"kind":"verified_public_llama31_reply_group","registry_sha512":"{registry_pin}","request_sha512":"{request_pin}","group":{},"groups":{},"position_range":[{start},{end}],"prior_state_sha512":"{state_pin}",{successor},"tiles":{},"receipt_bytes":{},"activation_bytes":{},"reply_interactive_soundness_bits":{},"results":[{positions}],"verified":true}}"#,
        start / 32,
        request.groups(),
        files.receipts.tiles,
        files.receipts.bytes,
        files.activation_bytes,
        registry.reply_interactive_bits(&request)?,
    );
    Ok(())
}

/// Verify complete replies whose every registered tile is opened once for all
/// their groups. One reply: RUN holds one package per group in `GG/public` and
/// `openings`, or with PARTS its request and archive indices. Several replies
/// issued together take one pin each, comma-separated in session order, and
/// keep each reply's request and indices in `RUN/BB`.
/// Only reply-indexed-parts takes an additional trusted catalog and pin.
pub(super) fn reply(args: &[String], command: &str) -> Result<()> {
    use oboro::public_bf16_model::{ReplyRequest, MAX_REPLY_REQUEST_BYTES};
    let [directory, registry_pin, request_pins, extra @ ..] = args else {
        return Err("expected RUN REGISTRY_PIN REQUEST_PIN[,REQUEST_PIN...] [PARTS]".into());
    };
    // Absolute opens identify every public input even when strace cannot resolve a descriptor.
    // Joining the working directory preserves symlinks for the existing file checks.
    let directory = std::path::absolute(directory)?;
    let run = directory.as_path();
    let max = oboro::public_bf16_projection::MAX_SESSION_REPLIES;
    let pins: Vec<_> = request_pins.split(',').take(max + 1).collect();
    if pins.len() > max {
        return Err("unsupported session reply count".into());
    }
    let (meta, parts, catalog) = match (command, extra) {
        ("reply", []) if pins.len() == 1 => (run.join("00/public"), None, None),
        ("reply-parts", [proof]) => (run.to_owned(), Some(std::path::absolute(proof)?), None),
        ("reply-indexed-parts", [proof, path, pin]) => {
            let limits = WireLimits::default();
            let cap = limits.max_obm_bytes.min(limits.max_obp_bytes).min(32 << 20);
            let bytes = read_bounded(&std::path::absolute(path)?, cap)?;
            (
                run.to_owned(),
                Some(std::path::absolute(proof)?),
                Some((sha512_pin::parse_digest(pin)?, bytes)),
            )
        }
        _ => return Err("wrong arguments for reply transport".into()),
    };
    let registry_bytes = read_bounded(&meta.join("registry.bin"), MAX_REGISTRY_BYTES)?;
    let mut request_bytes = Vec::new();
    let mut requests = Vec::with_capacity(pins.len());
    for (b, pin) in pins.iter().enumerate() {
        let folder = match pins.len() {
            1 => meta.clone(),
            _ => meta.join(format!("{b:02}")),
        };
        request_bytes = read_bounded(&folder.join("request.bin"), MAX_REPLY_REQUEST_BYTES)?;
        requests.push(ReplyRequest::decode(
            &request_bytes,
            sha512_pin::parse_digest(pin)?,
        )?);
    }
    let registry = ModelRegistry::decode(&registry_bytes, sha512_pin::parse_digest(registry_pin)?)?;
    let result = if let Some(proof) = parts {
        super::reply_parts::verify(run, &proof, &registry, &requests, catalog.as_ref())?
    } else {
        verify_directories(
            run,
            &registry,
            &requests[0],
            &registry_bytes,
            &request_bytes,
        )?
    };
    let replies: Vec<_> = requests
        .iter()
        .zip(&pins)
        .zip(&result.checked)
        .map(|((request, pin), checked)| {
            let positions = checked
                .iter()
                .enumerate()
                .map(|(p, r)| {
                    format!(
                        r#"{{"position":{p},"winner":{},"logits_sha512":"{}","blocks":[{}]}}"#,
                        r.token_id,
                        hex(&words_sha512(&r.logits)),
                        block_audits(r)
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            format!(
                r#""request_sha512":"{pin}","groups":{},"position_range":[0,{}],"results":[{positions}]"#,
                request.groups(),
                request.inputs().len(),
            )
        })
        .collect();
    // Both passes read every claims frame; the receipt carries no projection inputs.
    let totals = format!(
        r#""reply_complete":true,"tiles":{},"opening_bytes":{},"claims_bytes":{}"#,
        result.tiles, result.opening_bytes, result.claims_bytes,
    );
    let totals = match catalog {
        Some((pin, _)) => format!(
            r#"{totals},"catalog_sha512":"{}","claims_format":"OBIC-v1""#,
            hex(&pin)
        ),
        None => totals,
    };
    let bits = result.interactive_bits;
    if let [reply] = &replies[..] {
        println!(
            r#"{{"schema_version":1,"kind":"verified_public_llama31_reply","registry_sha512":"{registry_pin}",{reply},{totals},"reply_interactive_soundness_bits":{bits},"verified":true}}"#
        );
    } else {
        println!(
            r#"{{"schema_version":1,"kind":"verified_public_llama31_session","registry_sha512":"{registry_pin}","replies":[{{{}}}],{totals},"session_interactive_soundness_bits":{bits},"verified":true}}"#,
            replies.join("},{")
        );
    }
    Ok(())
}

pub(super) struct ReplyResult {
    pub interactive_bits: f64,
    /// Every position of every reply, in session order.
    pub checked: Vec<Vec<oboro::public_bf16_singleton::SingletonResult>>,
    pub tiles: usize,
    pub opening_bytes: u64,
    pub claims_bytes: u64,
}

fn verify_directories(
    run: &Path,
    registry: &ModelRegistry,
    request: &oboro::public_bf16_model::ReplyRequest,
    registry_bytes: &[u8],
    request_bytes: &[u8],
) -> Result<ReplyResult> {
    use oboro::public_bf16_model::MAX_REPLY_REQUEST_BYTES;
    let public = |g: usize| run.join(format!("{g:02}")).join("public");
    let names: Vec<_> = (0..request.groups()).map(|g| format!("{g:02}")).collect();
    let mut entries: Vec<_> = names.iter().map(|s| (s.as_str(), true)).collect();
    entries.push(("openings", true));
    check_directory(run, &entries)?;
    let total = request.inputs().len();
    let mut embeddings = Vec::with_capacity(total);
    for (g, name) in names.iter().enumerate() {
        check_directory(&run.join(name), &[("public", true)])?;
        let dir = public(g);
        check_directory(&dir, REPLY_PACKAGE)?;
        if read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)? != registry_bytes
            || read_bounded(&dir.join("request.bin"), MAX_REPLY_REQUEST_BYTES)? != request_bytes
        {
            return Err("a group package names another registry or request".into());
        }
        embeddings.extend(generation_embeddings(&dir, (total - 32 * g).min(32))?);
    }
    let limits = WireLimits::default();
    let mut openings = ReceiptFiles {
        dir: run.join("openings"),
        tiles: 0,
        bytes: 0,
        cap: limits.max_obp_bytes.min(32 << 20),
    };
    let read = std::sync::Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let checked = registry.verify_reply(
        request,
        &embeddings,
        |g| {
            let mut files = JointFiles::open(&public(g), [], &limits)
                .map_err(|e| Box::new(io::Error::other(e.to_string()).into()))?;
            files.read = read.clone();
            Ok(files)
        },
        &mut openings,
        &limits,
    )?;
    Ok(ReplyResult {
        interactive_bits: registry.reply_wide_interactive_bits(request)?,
        checked: vec![checked],
        tiles: openings.tiles,
        opening_bytes: openings.bytes,
        claims_bytes: read[0].load(Relaxed),
    })
}

/// A group of a whole-reply receipt: no projection inputs.
const REPLY_PACKAGE: &[(&str, bool)] = &[
    ("registry.bin", false),
    ("request.bin", false),
    ("embeddings", true),
    ("receipts", true),
];

const GENERATION_PACKAGE: &[(&str, bool)] = &[
    ("registry.bin", false),
    ("request.bin", false),
    ("embeddings", true),
    ("activations", true),
    ("receipts", true),
];

fn generation_inputs(
    dir: &Path,
    registry_pin: &str,
    count: &str,
    input_pin: &str,
) -> Result<(ModelRegistry, oboro::public_bf16_model::GenerationRequest)> {
    use oboro::public_bf16_model::{GenerationRequest, MAX_GENERATION_REQUEST_BYTES};
    check_directory(dir, GENERATION_PACKAGE)?;
    let request = GenerationRequest::decode(
        &read_bounded(&dir.join("request.bin"), MAX_GENERATION_REQUEST_BYTES)?,
        count.parse()?,
        sha512_pin::parse_digest(input_pin)?,
    )?;
    let registry = ModelRegistry::decode(
        &read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    Ok((registry, request))
}

fn generation_embeddings(
    dir: &Path,
    n: usize,
) -> Result<Vec<(Vec<u16>, oboro::pcs::MerkleAuthPath512)>> {
    let names = (0..n).map(|p| p.to_string()).collect::<Vec<_>>();
    let folder = dir.join("embeddings");
    check_directory(
        &folder,
        &names.iter().map(|s| (s.as_str(), true)).collect::<Vec<_>>(),
    )?;
    let shape = oboro::llama3_1_8b();
    names
        .iter()
        .map(|s| {
            let path = folder.join(s);
            check_directory(&path, &[("embedding.bin", false)])?;
            read_embedding_for(&path, shape.d_model, shape.vocab_size)
        })
        .collect()
}

pub(super) fn greedy_reply(args: &[String]) -> Result<()> {
    let [directory, registry_pin, count, input_pin] = args else {
        return Err("expected PUBLIC REGISTRY_PIN REQUESTED REQUEST_PIN".into());
    };
    let dir = Path::new(directory);
    let (registry, request) = generation_inputs(dir, registry_pin, count, input_pin)?;
    let embeddings = generation_embeddings(dir, request.inputs().len())?;
    let limits = WireLimits::default();
    let mut files = JointFiles::open(dir, 0..PROJECTION_COUNT, &limits)?;
    let results = registry.verify_greedy_reply(&request, &embeddings, &mut files, &limits)?;
    let reply: Vec<_> = results.iter().skip(1).map(|p| p.token_id).collect();
    println!(
        r#"{{"kind":"verified_public_llama31_greedy_reply","registry_sha512":"{registry_pin}","request_sha512":"{input_pin}","reply":{reply:?},"tiles":{},"verified":true}}"#,
        files.receipts.tiles,
    );
    Ok(())
}
