//! Text and JSON reports for the public model blueprints, derived rooflines, and executable fixture.

use crate::args::OutputFormat;
use crate::CliFailure;
use oboro::core::wire::{CheckedOutputRule, IoCommitmentMode, PublicIoContext};
use oboro::cuda::{check_rfc0014_hbm_budget, GpuArchSpec, RFC0014_4GPU_ASYNC_HBM_BYTES};
use oboro::moe::plan_maverick_attention_tiles;
use oboro::pcs::PcsQuerySchedule;
use oboro::prover::bridge::ExactRequestTrace;
use oboro::{
    commit_model_cached, llama3_1_8b, llama4_maverick_17b_128e, prove_public_fixture_single_pass,
    verify_public_fixture_obp_bytes, ArithmeticProfile, ModelBlueprint, ObmCertificate,
    PrivateStepWitness, PublicStatement, RegimeFlags,
};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn model_json(m: &ModelBlueprint) -> String {
    // All model names and IDs come from the compiled blueprints.
    format!(
        concat!(
            r#"{{"name":"{}","model_id":"{}","num_layers":{},"dense_layers":{},"moe_layers":{},"d_model":{},"#,
            r#""n_heads_q":{},"n_heads_kv":{},"d_head":{},"vocab_size":{},"vocab_padded":{},"irope_layers":{},"nope_layers":{},"#,
            r#""total_text_params":{},"total_matrix_params":{},"active_matrix_params_with_emb":{},"active_matrix_params_no_emb":{},"#,
            r#""certified_sources":{},"uniform_m0_bits":{},"padded_m0_cells":{},"dyadic_m0_cells":{},"m_cached_b1_codeword_bytes":{},"#,
            r#""vocab_shout_crossover_tmax":{},"moe_shout_crossover_tmax":{}}}"#
        ),
        m.name,
        m.model_id,
        m.num_layers,
        m.dense_layers,
        m.moe_layers,
        m.d_model,
        m.n_heads_q,
        m.n_heads_kv,
        m.d_head,
        m.vocab_size,
        m.vocab_padded,
        m.irope_layers,
        m.nope_layers,
        m.total_text_params,
        m.total_matrix_params,
        m.active_matrix_params_with_emb,
        m.active_matrix_params_no_emb,
        m.certified_sources,
        m.uniform_m0_bits,
        m.padded_m0_cells,
        m.dyadic_m0_cells,
        m.m_cached_b1_codeword_bytes,
        m.vocab_shout_crossover_tmax,
        m.moe_shout_crossover_tmax
            .map_or_else(|| "null".to_owned(), |v| v.to_string())
    )
}
pub(crate) fn models_report(format: OutputFormat) -> String {
    let m8b = llama3_1_8b();
    let mmav = llama4_maverick_17b_128e();
    let sched_b1 = PcsQuerySchedule::certified_model_m18(1).expect("m18 b1 schedule");
    let sched_b2 = PcsQuerySchedule::certified_model_m18(2).expect("m18 b2 schedule");
    let irope_128k = plan_maverick_attention_tiles(131_072);
    let irope_1m = plan_maverick_attention_tiles(1_048_576);

    if format == OutputFormat::Json {
        let attention = [irope_128k, irope_1m].map(|p| format!(
            r#"{{"context_tokens":{},"irope_layer_reduction_ratio":{},"whole_model_reduction_ratio":{}}}"#,
            p.seq_len, p.irope_layer_reduction_ratio, p.whole_model_48l_reduction_ratio
        ));
        return format!(
            r#"{{"schema_version":1,"command":"models","models":[{},{}],"policy3_sampling_only":{{"target_bits":{},"q_open_b1":{},"q_open_b2":{}}},"maverick_attention_plans":[{}]}}"#,
            model_json(&m8b),
            model_json(&mmav),
            sched_b1.target_bits,
            sched_b1.q_open,
            sched_b2.q_open,
            attention.join(",")
        );
    }

    let mut out = String::new();
    writeln!(out, "Oboro (朧) v0.1.0 - Target Model Blueprints").unwrap();
    writeln!(
        out,
        "================================================================================"
    )
    .unwrap();
    writeln!(out, "1. {} ({})", m8b.name, m8b.model_id).unwrap();
    writeln!(
        out,
        "   Layers: {} dense | d_model: {} | GQA: {}Q/{}KV (d_h={}) | Vocab: {} (pad {})",
        m8b.num_layers,
        m8b.d_model,
        m8b.n_heads_q,
        m8b.n_heads_kv,
        m8b.d_head,
        m8b.vocab_size,
        m8b.vocab_padded
    )
    .unwrap();
    writeln!(
        out,
        "   Total text params: {} | CertifiedModelSources (m_0={}): {}",
        m8b.total_text_params, m8b.uniform_m0_bits, m8b.certified_sources
    )
    .unwrap();
    writeln!(
        out,
        "   M_0^reg cells: {} padded (33 * 2^28) | {} exact dyadic (1.100x cut)",
        m8b.padded_m0_cells, m8b.dyadic_m0_cells
    )
    .unwrap();
    writeln!(
        out,
        "   M-Cached b=1 codeword: {} B (70.87 GB host DRAM/NVMe, 0 B GPU HBM)",
        m8b.m_cached_b1_codeword_bytes
    )
    .unwrap();
    writeln!(out,
        "   PCS Policy 3 D/3 sampling only (target {} bits): q_open = {} (b=1) / {} (b=2) | Vocab Shout D=3 T_max = {}",
        sched_b1.target_bits, sched_b1.q_open, sched_b2.q_open, m8b.vocab_shout_crossover_tmax
    ).unwrap();
    writeln!(out).unwrap();
    writeln!(out, "2. {} ({})", mmav.name, mmav.model_id).unwrap();
    writeln!(
        out,
        "   Layers: {} ({} even dense + {} odd MoE: 128 routed + 1 shared, top-1 sigmoid)",
        mmav.num_layers, mmav.dense_layers, mmav.moe_layers
    )
    .unwrap();
    writeln!(
        out,
        "   Attention: {} iRoPE (8,192-chunk local) + {} NoPE (global chunk-constant tau)",
        mmav.irope_layers, mmav.nope_layers
    )
    .unwrap();
    writeln!(
        out,
        "   Matrix params: {} total vs {} active w/ Emb+Wh ({:.2}x sparse ratio, {} w/o Emb)",
        mmav.total_matrix_params,
        mmav.active_matrix_params_with_emb,
        mmav.active_parameter_ratio(),
        mmav.active_matrix_params_no_emb
    )
    .unwrap();
    writeln!(
        out,
        "   Crossovers (TV=0): MoE Shout D=2 T <= {} (LogUp* T >= 70) | Vocab Shout D=3 T <= {}",
        mmav.moe_shout_crossover_tmax.unwrap_or(0),
        mmav.vocab_shout_crossover_tmax
    )
    .unwrap();
    writeln!(
        out,
        "   iRoPE linear scaling: {:.2}x score cut @ 128K (48L {:.2}x) | {:.2}x @ 1M (48L {:.2}x)",
        irope_128k.irope_layer_reduction_ratio,
        irope_128k.whole_model_48l_reduction_ratio,
        irope_1m.irope_layer_reduction_ratio,
        irope_1m.whole_model_48l_reduction_ratio
    )
    .unwrap();
    out.pop();
    out
}

pub(crate) fn comparison_report(format: OutputFormat) -> String {
    let model = llama3_1_8b();
    let rooflines = [GpuArchSpec::h100_sxm5(), GpuArchSpec::b200_sxm()].map(|gpu| {
        let estimate = gpu.estimate_single_pass_weight_gemv(model.padded_m0_cells, 1);
        (gpu, estimate)
    });
    let hbm_gib =
        check_rfc0014_hbm_budget(RFC0014_4GPU_ASYNC_HBM_BYTES).expect("reference HBM budget");
    let rows = [
        ("Soundness", "192b GF(p^3), 71 PoWs, 96.23b worst un-PoW, assumes ePrint 2025/2055", "NI-315 (2^-40), ExtSeed-153 (2^-20)", "Target >=128b GR-4 World B, Q_RO=2^100, k=0, Policy 3 D/3"),
        ("Zero-knowledge and privacy", "B=1 exact-match only, 688,127-batch depletion", "Folded ZK open. Relation 6 exposes public weight tiles", "Target TV=0 with Stele-U, PSC and MaskLedger, zero virtual column rematerialization"),
        ("Arithmetic semantics", "Custom integer surrogate, 6.81%-9.41% greedy float mismatch", "Sampled BF16/FP8/MXFP4 operations", "Exact-CQIS and Native-FP protocol targets with Ziv arithmetic and zero execution spot-checks"),
        ("Maverick 400B reads (B=1)", "3 scans, 1,202.13B reads, 2 extra commitments", "Spot-checked public tiles", "17.18B Active-Touch (69.96x cut) or 400.71B Private-ZK (1.000x scan, 3x cut)"),
        ("Maverick 400B reads (B=24/64)", "6/13 scans, 100.2B/81.4B reads per request, 25/65 extra commitments", "UNKNOWN_CONVERSION", "B-Sync: 16.70B/6.26B reads per request (6.0x/13.0x cut), zero extra commitments"),
        ("Context and KV scaling", "T <= 1,024 with recomputation", "Spot-checked KV", "128K..1M, O(T*8192) iRoPE and DLSM-KV"),
        ("8B single-pass s8 stream", "No 8B run in v0.16.0", "UNKNOWN_CONVERSION", "H100 and B200 analytical rooflines"),
        ("GPU HBM footprint", "72.9-81.6 GiB, B=64 OOM", "Unspecified", "4-GPU async model, <=40% per-GPU HBM cap"),
    ];
    let flashprove = "FlashProve v0.16.0 (9e2bdd8f, H100)";
    let next = "FlashProve-Next (arXiv:2611.33741, hardware unspecified in the comparison)";
    match format {
        OutputFormat::Json => {
            // Column text and source labels are fixed, quote-free protocol descriptions.
            let table = rows.map(|(metric, a, b, c)| format!(
                r#"{{"metric":"{metric}","flashprove":"{a}","flashprove_next":"{b}","oboro_target":"{c}"}}"#
            ));
            let estimates = rooflines.map(|(gpu, estimate)| {
                format!(
                    r#"{{"hardware":"{}","sm_arch":"{}","weight_bytes":{},"bottleneck_ms":{}}}"#,
                    gpu.name, gpu.sm_arch, estimate.weight_bytes, estimate.bottleneck_ms
                )
            });
            format!(
                concat!(
                    r#"{{"schema_version":1,"command":"compare-flashprove","evidence_class":"DerivedRoofline","measured_hardware_claims_permitted":false,"#,
                    r#""external_evidence":"measured or author-reported","field_conversion":"UNKNOWN_CONVERSION","flashprove_source":"{}","flashprove_next_source":"{}","#,
                    r#""comparison":[{}],"hbm_gib_per_gpu":{},"single_pass_rooflines":[{}]}}"#
                ),
                flashprove,
                next,
                table.join(","),
                hbm_gib,
                estimates.join(",")
            )
        }
        OutputFormat::Text => {
            let mut out = format!("Oboro (朧) vs FlashProve\n{flashprove}\n{next}\nExternal evidence: measured or author-reported (UNKNOWN_CONVERSION).\nOboro estimates: DerivedRoofline (measured_hardware_claims_permitted = false).\n");
            writeln!(
                out,
                "Metric | FlashProve v0.16.0 | FlashProve-Next | Oboro v1.0 target"
            )
            .unwrap();
            for (metric, a, b, c) in rows {
                writeln!(out, "{metric} | {a} | {b} | {c}").unwrap();
            }
            writeln!(out, "4-GPU async footprint: {hbm_gib:.3} GiB/GPU (derived)").unwrap();
            for (gpu, estimate) in rooflines {
                writeln!(
                    out,
                    "8B 1.000x s8 stream roofline: {:.2} ms ({}, {}, derived)",
                    estimate.bottleneck_ms, gpu.name, gpu.sm_arch
                )
                .unwrap();
            }
            out.pop();
            out
        }
    }
}

// The public fixture uses token IDs 0..rows twice. Each prompt position supplies
// one activation; each matrix row scores one possible next token. The host
// applies the declared rule. The matrix proof binds the resulting IO digest.
fn demo_request(
    weights: &[i8],
    capture: Option<ExactRequestTrace>,
) -> Result<(PrivateStepWitness, u32, [u8; 64]), CliFailure> {
    let rule = CheckedOutputRule::GreedyArgmaxLowestIndex;
    let prompt_tokens: Vec<u32> = (0..crate::demo_trace::COLS)
        .map(|k| (k % crate::demo_trace::ROWS) as u32)
        .collect();
    let activations: Vec<i16> = prompt_tokens
        .iter()
        .map(|&t| t as i16 * 257 - 4000)
        .collect();
    let output_token = match capture {
        Some(capture) => crate::demo_trace::validate(capture, weights, &activations)?,
        None => demo_greedy_token(weights, &activations),
    };

    // One static public request with no KV cache or trie lineage.
    let context = PublicIoContext {
        session_id: [0; 32],
        request_index: 0,
        trie_edge_id: [0; 32],
        kv_sys_root: [0; 64],
        kv_prev_root: [0; 64],
        kv_next_root: [0; 64],
    };
    let digest = IoCommitmentMode::PublicAudit {
        prompt_tokens,
        output_tokens: vec![output_token],
        checked_positions: vec![0],
        output_rule: rule,
    }
    .public_io_digest(&context)
    .map_err(CliFailure::typed)?;
    let witness = PrivateStepWitness {
        activations_i16: activations,
        moe_router: None,
    };
    Ok((witness, output_token, digest))
}

fn demo_greedy_token(weights: &[i8], activations: &[i16]) -> u32 {
    let mut best_score = i64::MIN;
    let mut best_token = 0;
    for (token, row) in weights.chunks_exact(activations.len()).enumerate() {
        let score: i64 = row
            .iter()
            .zip(activations)
            .map(|(&w, &a)| i64::from(w) * i64::from(a))
            .sum();
        if score > best_score {
            best_score = score;
            best_token = token as u32;
        }
    }
    best_token
}

pub(crate) fn demo_report(
    trace: Option<&Path>,
    init_epoch_store: Option<&Path>,
    audit_log: Option<&Path>,
    out_obm: Option<&Path>,
    out_obp: Option<&Path>,
    out_statement: Option<&Path>,
    format: OutputFormat,
) -> Result<String, CliFailure> {
    let requested = [out_obm, out_obp, out_statement, init_epoch_store, audit_log];
    let paths = output_paths(requested)?;
    if let Some(wal) = &paths[3] {
        check_journal_names(wal, &paths[..3])?;
    }
    if let Some(log) = &paths[4] {
        if log.try_exists().map_err(CliFailure::io)? {
            return Err(CliFailure::io(io::ErrorKind::AlreadyExists.into()));
        }
        check_journal_names(log, &paths[..4])?;
    }
    let capture = trace
        .map(|path| crate::demo_trace::load(path, &paths))
        .transpose()?;
    let rows_j = crate::demo_trace::ROWS;
    let cols_k = crate::demo_trace::COLS;
    let weights: Vec<i8> = (0..rows_j * cols_k)
        .map(|i| ((i as i32 * 29 - 113).rem_euclid(240) - 120) as i8)
        .collect();
    let (witness, output_token, public_io_digest) = demo_request(&weights, capture)?;
    let t_commit = Instant::now();
    let model = commit_model_cached(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::default_zk_cached(),
        weights,
        rows_j,
        cols_k,
        6,
        2,
        17,
        8,
        872,
    )
    .map_err(CliFailure::typed)?;
    let commit_us = t_commit.elapsed().as_micros();
    let obm_bytes = model
        .certificate
        .to_obm_bytes()
        .map_err(CliFailure::typed)?;
    let cert = ObmCertificate::from_obm_bytes(&obm_bytes).map_err(CliFailure::typed)?;
    let stmt = PublicStatement {
        model: cert,
        epoch_index: 0,
        public_io_digest,
        world_b_numerator: 347_463,
    };
    let t_prove = Instant::now();
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let mut audit_checkpoint = None;
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let audit_checkpoint: Option<oboro::core::observability::AuditCheckpoint> = None;
    let obp_bytes = if let Some(path) = &paths[3] {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let store =
                oboro::FsWalEpochStore::create(&stmt.model.model_root, path, stmt.model.epochs_p)
                    .map_err(CliFailure::typed)?;
            // Fresh differently-spelled paths can resolve to the new WAL on this
            // filesystem. Detect that identity before reserving an epoch.
            output_paths(requested)?;
            let policy = oboro::EpochStorePolicy::AllowLocalEpochWal;
            if let Some(log) = &paths[4] {
                let audit = crate::epoch_audit::EpochAudit::create(log, &stmt)?;
                output_paths(requested)?;
                let proof = oboro::prove_public_fixture_with_observability(
                    &model, &stmt, &witness, &store, policy, &audit,
                )
                .map_err(CliFailure::typed)?;
                audit_checkpoint = Some(audit.checkpoint()?);
                Ok(proof)
            } else {
                oboro::prove_public_fixture_with_epoch_store(
                    &model, &stmt, &witness, &store, policy,
                )
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = path;
            return Err(CliFailure::typed(oboro::EpochError::BackendUnavailable {
                backend: "FsWal",
                detail: "file locking is unavailable on this operating system",
            }));
        }
    } else {
        prove_public_fixture_single_pass(&model, &stmt, &witness)
    }
    .map_err(CliFailure::typed)?;
    let prove_us = t_prove.elapsed().as_micros();
    let t_verify = Instant::now();
    let report = verify_public_fixture_obp_bytes(&stmt, &obp_bytes).map_err(CliFailure::typed)?;
    let verify_us = t_verify.elapsed().as_micros();
    let statement_json = if out_statement.is_some() {
        Some(crate::statement::encode(&stmt)?)
    } else {
        None
    };
    let contents = [
        obm_bytes.as_slice(),
        obp_bytes.as_slice(),
        statement_json.as_deref().unwrap_or("").as_bytes(),
    ];
    if init_epoch_store.is_some() {
        // Keep the journal distinct from every destination through publication.
        output_paths(requested)?;
    }
    let [manifest, proof, statement, _, _] = paths;
    publish_outputs(&[manifest, proof, statement], &contents)?;
    let (wal_json, wal_text) = if init_epoch_store.is_some() {
        (r#""epoch_store":{"backend":"FsWal","epoch_index":0,"vm_rollback_protected":false},"#, "\nEpoch 0 consumed in the local crash-only WAL. Restoring a VM snapshot can roll it back.")
    } else {
        ("", "")
    };

    let (audit_json, audit_text) = audit_checkpoint.map_or_else(Default::default, |tip| {
        let hash = crate::digest_hex(&tip.event_hash);
        (
            format!(
                r#""audit_checkpoint":{{"records":{},"event_hash":"{}"}},"#,
                tip.records, hash
            ),
            format!("\nAudit checkpoint ({} records) {}", tip.records, hash),
        )
    });
    let result = match format {
        OutputFormat::Json => format!(
            concat!(r#"{{"schema_version":1,"assurance":"public_fixture","verified":true,"manifest_bytes":{},"proof_bytes":{},"#,
                r#""r_rand":{},"epochs_p":{},"verified_queries":{},"world_b_numerator":{},"modeled_pq_qrom_bits":{},"grind_bits":0,"#,
                r#""public_io":{{"binding":"P-Pub","output_rule":"GreedyArgmaxLowestIndex","host_selected_token":{},"matrix_proof_binds":"digest"}},"#,
                r#"{}{}"transcript_privacy_certified":false,"observed":{{"backend":"CpuReferenceGpuBackend","host_arch":"{}","#,
                r#""commit_us":{},"prove_us":{},"verify_us":{}}}}}"#),
            obm_bytes.len(), report.proof_bytes, stmt.model.r_rand, stmt.model.epochs_p, report.verified_queries,
            stmt.world_b_numerator, report.pq_qrom_bits, output_token, wal_json, audit_json, std::env::consts::ARCH, commit_us, prove_us, verify_us
        ),
        OutputFormat::Text => format!(
            concat!("Oboro (朧) Public Single-Matrix 12-M31 + Stele-U/PSC Demo\n",
                "Model cert (.obm): {} bytes (magic OBRM, odd r_rand={}, epochs_p={}) in {} us\n",
                "Proof (.obp): {} bytes (magic OBRO, 1.000x single weight scan, single-matrix fixture) in {} us\n",
                "The host selected token {} by lowest-index greedy argmax. The matrix proof binds the P-Pub digest.\n",
                "Verified: OK in {} us | {} paired Circle query draws | {:.2}-bit modeled World B bound for the declared numerator (k=0), transcript privacy uncertified\n",
                "Observed timings: local CPU reference implementation ({}){}{}"),
            obm_bytes.len(), stmt.model.r_rand, stmt.model.epochs_p, commit_us, report.proof_bytes, prove_us, output_token,
            verify_us,report.verified_queries,report.pq_qrom_bits,std::env::consts::ARCH,wal_text,audit_text
        ),
    };
    Ok(result)
}

fn output_paths<const N: usize>(
    paths: [Option<&Path>; N],
) -> Result<[Option<PathBuf>; N], CliFailure> {
    let mut resolved = std::array::from_fn(|_| None);
    #[cfg(unix)]
    let mut inodes = std::collections::HashSet::new();
    for (i, path) in paths.into_iter().enumerate() {
        let Some(path) = path else { continue };
        // Path::file_name strips trailing separators and "/.". Preserve directory-only syntax.
        let last = path
            .as_os_str()
            .as_encoded_bytes()
            .rsplit(|&b| std::path::is_separator(char::from(b)))
            .next();
        if matches!(last, Some(b"" | b"." | b"..")) {
            return Err(CliFailure::usage("artifact output requires a filename"));
        }
        let name = path
            .file_name()
            .ok_or_else(|| CliFailure::usage("artifact output requires a filename"))?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let dest = fs::canonicalize(parent).map_err(CliFailure::io)?.join(name);
        if resolved.iter().flatten().any(|other| other == &dest) {
            return Err(CliFailure::usage(
                "each artifact needs a distinct output path",
            ));
        }
        if fs::symlink_metadata(&dest).is_ok_and(|info| info.is_symlink()) {
            return Err(CliFailure::usage(
                "artifact output must name its destination directly",
            ));
        }
        let existing = output_metadata(&dest).map_err(CliFailure::io)?;
        #[cfg(unix)]
        if let Some(info) = existing {
            use std::os::unix::fs::MetadataExt;
            if !inodes.insert((info.dev(), info.ino())) {
                return Err(CliFailure::usage("artifact outputs refer to the same file"));
            }
        }
        #[cfg(not(unix))]
        let _ = existing;
        resolved[i] = Some(dest);
    }
    Ok(resolved)
}

/// Resolve name equivalence before creating a journal at a previously absent path.
fn check_journal_names(wal: &Path, artifacts: &[Option<PathBuf>]) -> Result<(), CliFailure> {
    if artifacts.iter().all(Option::is_none) {
        return Ok(());
    }
    let dir = StagingDirectory::create(wal.parent().expect("resolved journal parent"))
        .map_err(CliFailure::io)?;
    let _marker = PendingOutput::stage(wal, &[], &dir)?;
    for path in artifacts.iter().flatten() {
        let parent = path.parent().expect("resolved output parent");
        if dir.has_parent(parent).map_err(CliFailure::io)?
            && dir
                .path
                .join(path.file_name().expect("resolved output name"))
                .try_exists()
                .map_err(CliFailure::io)?
        {
            return Err(CliFailure::usage(
                "the epoch journal and artifact outputs must be distinct",
            ));
        }
    }
    Ok(())
}

pub(super) fn output_metadata(path: &Path) -> io::Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(info) if !info.file_type().is_file() => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a regular artifact output",
        )),
        Ok(info) if info.permissions().readonly() => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "read-only artifact output",
        )),
        Ok(info) => Ok(Some(info)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// A private staging directory on the destination filesystem. Reserving the exact
/// output basenames here lets that filesystem apply its own name-equivalence rules.
struct StagingDirectory {
    parent: PathBuf,
    path: PathBuf,
}

impl Drop for StagingDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.path);
    }
}

impl StagingDirectory {
    fn create(parent: &Path) -> io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".oboro-stage-{}-{id}", std::process::id()));
            match builder.create(&path) {
                Ok(()) => {
                    return Ok(Self {
                        parent: parent.to_owned(),
                        path,
                    })
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
    }

    fn has_parent(&self, parent: &Path) -> io::Result<bool> {
        if self.parent == parent {
            return Ok(true);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let a = fs::metadata(&self.parent)?;
            let b = fs::metadata(parent)?;
            Ok((a.dev(), a.ino()) == (b.dev(), b.ino()))
        }
        #[cfg(not(unix))]
        Ok(false)
    }
}

struct PendingOutput {
    temp: Option<PathBuf>,
    dest: PathBuf,
}

impl Drop for PendingOutput {
    fn drop(&mut self) {
        if let Some(temp) = self.temp.take() {
            let _ = fs::remove_file(temp);
        }
    }
}

impl PendingOutput {
    fn stage(dest: &Path, bytes: &[u8], dir: &StagingDirectory) -> Result<Self, CliFailure> {
        let existing = output_metadata(dest).map_err(CliFailure::io)?;
        let temp = dir
            .path
            .join(dest.file_name().expect("validated output basename"));
        let mut options = fs::OpenOptions::new();
        options.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = match options.open(&temp) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                return Err(CliFailure::usage(
                    "each artifact needs a distinct output path",
                ));
            }
            Err(error) => return Err(CliFailure::io(error)),
        };
        let staged = Self {
            temp: Some(temp),
            dest: dest.to_owned(),
        };
        file.write_all(bytes).map_err(CliFailure::io)?;
        if let Some(info) = existing {
            file.set_permissions(info.permissions())
                .map_err(CliFailure::io)?;
        }
        file.sync_all().map_err(CliFailure::io)?;
        Ok(staged)
    }

    fn publish(mut self) -> io::Result<()> {
        output_metadata(&self.dest)?;
        fs::rename(
            self.temp.as_ref().expect("unpublished artifact"),
            &self.dest,
        )?;
        self.temp = None;
        Ok(())
    }
}

/// Publish a complete assessment only if its destination is still free.
pub(crate) fn publish_new_report(path: &Path, bytes: &[u8]) -> Result<(), CliFailure> {
    let [resolved] = output_paths([Some(path)])?;
    let dest = resolved.expect("supplied output");
    if output_metadata(&dest).map_err(CliFailure::io)?.is_some() {
        return Err(CliFailure::io(io::ErrorKind::AlreadyExists.into()));
    }
    let dir = StagingDirectory::create(dest.parent().expect("resolved output parent"))
        .map_err(CliFailure::io)?;
    let staged = PendingOutput::stage(&dest, bytes, &dir)?;
    fs::hard_link(staged.temp.as_ref().expect("staged output"), &dest).map_err(CliFailure::io)
}

/// Stage all verified artifacts before replacing any destination. Each replacement
/// is atomic within its own directory. Publish the optional trusted statement last.
fn publish_outputs(paths: &[Option<PathBuf>; 3], contents: &[&[u8]; 3]) -> Result<(), CliFailure> {
    let mut dirs: Vec<StagingDirectory> = Vec::new();
    let mut staged = Vec::new(); // Drop staged files before their staging directories on errors.
    for (path, data) in paths.iter().zip(contents) {
        let Some(dest) = path else { continue };
        let parent = dest.parent().expect("resolved output parent");
        let mut staging_dir = None;
        for dir in &dirs {
            if dir.has_parent(parent).map_err(CliFailure::io)? {
                staging_dir = Some(dir);
                break;
            }
        }
        let dir = match staging_dir {
            Some(dir) => dir,
            None => {
                dirs.push(StagingDirectory::create(parent).map_err(CliFailure::io)?);
                dirs.last().expect("new staging directory")
            }
        };
        staged.push(PendingOutput::stage(dest, data, dir)?);
    }
    // A caller can name a directory we just created as one of its outputs.
    // Recheck the whole set before the first rename, then recheck each at publish.
    for artifact in &staged {
        output_metadata(&artifact.dest).map_err(CliFailure::io)?;
    }
    for artifact in staged {
        artifact.publish().map_err(CliFailure::io)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::MAIN_SEPARATOR;

    #[test]
    fn fresh_names_follow_the_destination_filesystem_with_normalized_parents() {
        let sandbox = StagingDirectory::create(&std::env::temp_dir()).unwrap();
        let root = &sandbox.path;
        fs::create_dir(root.join("nested")).unwrap();
        let first = root.join("Artifact");
        let second = root.join("nested/../artifact");
        // Query the destination filesystem, including case-sensitive APFS volumes.
        fs::write(root.join("Probe"), b"").unwrap();
        let names_alias = root.join("probe").exists();
        fs::remove_file(root.join("Probe")).unwrap();
        let paths = output_paths([Some(&first), Some(&second), None]).unwrap();
        let result = publish_outputs(&paths, &[b"manifest", b"proof", b""]);
        if names_alias {
            assert!(result
                .unwrap_err()
                .to_string()
                .contains("distinct output path"));
            assert!(!first.exists());
            assert!(!second.exists());
        } else {
            result.unwrap();
            assert_eq!(fs::read(&first).unwrap(), b"manifest");
            assert_eq!(fs::read(&second).unwrap(), b"proof");
            fs::remove_file(first).unwrap();
            fs::remove_file(second).unwrap();
        }
        fs::remove_dir(root.join("nested")).unwrap();
        assert_eq!(fs::read_dir(root).unwrap().count(), 0);
    }

    #[test]
    fn directory_only_output_syntax_preserves_an_existing_file() {
        let sandbox = StagingDirectory::create(&std::env::temp_dir()).unwrap();
        let file = sandbox.path.join("existing");
        fs::write(&file, b"preserve").unwrap();
        for suffix in [MAIN_SEPARATOR.to_string(), format!("{MAIN_SEPARATOR}.")] {
            let mut raw = file.as_os_str().to_owned();
            raw.push(suffix);
            assert!(output_paths([Some(Path::new(&raw)), None, None]).is_err());
            assert_eq!(fs::read(&file).unwrap(), b"preserve");
        }
        fs::remove_file(&file).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn hard_link_conflict_preserves_both_names_and_contents() {
        let sandbox = StagingDirectory::create(&std::env::temp_dir()).unwrap();
        let first = sandbox.path.join("one");
        let second = sandbox.path.join("two");
        fs::write(&first, b"preserve").unwrap();
        fs::hard_link(&first, &second).unwrap();
        let error = output_paths([Some(&first), None, Some(&second)]).unwrap_err();
        assert!(error.to_string().contains("same file"));
        for path in [first, second] {
            assert_eq!(fs::read(&path).unwrap(), b"preserve");
            fs::remove_file(path).unwrap();
        }
    }
}
