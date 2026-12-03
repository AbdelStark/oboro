//! Weight-pass rooflines and the current hardware promotion assessment.

use crate::args::{BenchBlueprint, CandidatePaths, OutputFormat};
use crate::CliFailure;
use oboro::cuda::promotion::{GateStatus, PromotionGate};
use oboro::cuda::GpuArchSpec;
use oboro::hardware_promotion::assess_hardware_promotion;
use std::fmt::Write as _;
use std::fs::File;
use std::path::Path;

pub(crate) fn roofline(
    blueprint: BenchBlueprint,
    batch: u32,
    seq_len: u32,
    format: OutputFormat,
) -> String {
    let (weight_bytes, layout) = match blueprint {
        BenchBlueprint::Llama8b => (oboro::llama3_1_8b().padded_m0_cells, "padded_m0"),
        BenchBlueprint::Maverick => (
            oboro::llama4_maverick_17b_128e().total_matrix_params,
            "all_matrix_weights",
        ),
    };
    let label = blueprint.label();
    let mut out = match format {
        OutputFormat::Json => format!(
            concat!(
                r#"{{"schema_version":1,"command":"bench","mode":"roofline","evidence_class":"DerivedRoofline","#,
                r#""measured_hardware_claims_permitted":false,"scope":"single_systematic_weight_gemv","#,
                r#""blueprint":"{}","weight_layout":"{}","weight_bytes":{},"batch_size":{},"requested_seq_len":{},"#,
                r#""sequence_dependent_work_included":false,"shared_ext12_vectors":1,"t_xfer_ms":null,"architectures":["#,
            ), label, layout, weight_bytes, batch, seq_len
        ),
        OutputFormat::Text => format!(
            "DerivedRoofline for {label}, one systematic weight GEMV ({layout}, {weight_bytes} bytes).\nBatch size {batch}, one shared Ext12 vector, requested sequence length {seq_len}. Sequence-dependent work and transfers are outside this estimate."
        ),
    };
    for (i, gpu) in [GpuArchSpec::h100_sxm5(), GpuArchSpec::b200_sxm()]
        .into_iter()
        .enumerate()
    {
        let estimate = gpu.estimate_single_pass_weight_gemv(weight_bytes, 1);
        let per_request = estimate.bottleneck_ms / f64::from(batch);
        match format {
            OutputFormat::Json => {
                if i != 0 {
                    out.push(',');
                }
                write!(
                    out,
                    concat!(
                        r#"{{"architecture":"{}","gpu":"{}","t_hbm_ms":{},"tensor_core_ms":{},"#,
                        r#""weight_pass_ms":{},"amortized_weight_pass_ms_per_request":{}}}"#,
                    ),
                    gpu.sm_arch,
                    gpu.name,
                    estimate.hbm_stream_ms,
                    estimate.tensor_core_ms,
                    estimate.bottleneck_ms,
                    per_request
                )
                .unwrap();
            }
            OutputFormat::Text => {
                write!(out, "\n{} modeled HBM {:.3} ms, Tensor Core {:.3} ms, weight pass {:.3} ms ({:.3} ms/request amortized).",
                    gpu.name, estimate.hbm_stream_ms, estimate.tensor_core_ms, estimate.bottleneck_ms, per_request).unwrap();
            }
        }
    }
    if format == OutputFormat::Json {
        out.push_str("]}");
    }
    out
}

fn status(status: GateStatus) -> &'static str {
    match status {
        GateStatus::Missing => "missing",
        GateStatus::Failed => "failed",
        GateStatus::Passed => "passed",
    }
}

pub(crate) fn measured(
    blueprint: Option<BenchBlueprint>,
    batch: Option<u32>,
    seq_len: Option<u32>,
    destination: Option<&Path>,
    candidate: Option<&CandidatePaths>,
) -> Result<String, CliFailure> {
    let attempt = if let Some(paths) = candidate {
        let expected = crate::command::load_expected(&paths.obm, &paths.statement)?;
        let file = File::open(&paths.proof).map_err(CliFailure::io)?;
        // The digest must cover even malformed bytes beyond an unrecognized header.
        let proof = crate::read_bounded_remainder(
            file,
            Vec::new(),
            oboro::VerifyPolicy::strict_v1().max_obp_bytes,
        )
        .map_err(|e| CliFailure::from_error(e.as_ref()))?;
        assess_hardware_promotion(Some((&expected, &proof)))
    } else {
        assess_hardware_promotion(None)
    }
    .map_err(CliFailure::typed)?;

    let gates = [
        ("spills", PromotionGate::Spills, attempt.gates.spills),
        (
            "gemv_bandwidth",
            PromotionGate::GemvBandwidth,
            attempt.gates.gemv_bandwidth,
        ),
        (
            "gkr_traffic",
            PromotionGate::GkrTraffic,
            attempt.gates.gkr_traffic,
        ),
        ("peak_hbm", PromotionGate::PeakHbm, attempt.gates.peak_hbm),
        (
            "cpu_replay",
            PromotionGate::CpuReplay,
            attempt.gates.cpu_replay,
        ),
    ];
    if let Some(path) = destination {
        let replay = attempt.replay.map_or_else(
            || "null".to_owned(),
            |r| {
                let code = r
                    .outcome
                    .err()
                    .map_or_else(|| "null".into(), |e| format!(r#""{e}""#));
                format!(
                    concat!(
                        r#"{{"policy":"strict_v1","candidate_proof_sha512":"{}","#,
                        r#""accepted":{},"error_code":{}}}"#,
                    ),
                    crate::digest_hex(&r.candidate_proof_sha512),
                    r.outcome.is_ok(),
                    code
                )
            },
        );
        let gate_json = gates
            .map(|(key, _, s)| format!(r#""{key}":"{}""#, status(s)))
            .join(",");
        let reasons = gates
            .iter()
            .filter_map(|(key, gate, _)| {
                attempt
                    .gates
                    .failure_reason(*gate)
                    .map(|reason| format!(r#""{key}":"{}""#, reason.as_str()))
            })
            .collect::<Vec<_>>()
            .join(",");
        let blueprint = blueprint.map_or_else(|| "null".into(), |v| format!(r#""{}""#, v.label()));
        let number = |n: Option<u32>| n.map_or_else(|| "null".into(), |v| v.to_string());
        let json = format!(
            concat!(
                r#"{{"schema_version":1,"command":"bench","mode":"measured-gpu","status":"refused","#,
                r#""error_code":"{}","promoted_report":null,"measured_hardware_claims_permitted":false,"#,
                r#""requested_workload":{{"blueprint":{},"batch_size":{},"seq_len":{}}},"#,
                r#""full_model_gpu_producer":"unavailable","gates":{{{}}},"gate_failure_reasons":{{{}}},"strict_candidate_replay":{},"#,
                r#""required_evidence":{{"spills":"zero ptxas spill bytes for the complete producer image","#,
                r#""gemv_bandwidth":"48-limb GEMV at R_tau <= 2048 sustains at least 70% of device peak HBM bandwidth","#,
                r#""gkr_traffic":"12-M31 fused BDT-GKR at k_skip=3 uses at most 200 measured HBM bytes per element","#,
                r#""peak_hbm":"end-to-end peaks within 32 GB and 40% of HBM on every device for the required workloads","#,
                r#""cpu_replay":"strict CPU verification of the same full-model GPU proof"}},"#,
                r#""spec15_qualification":"unestablished","same_run_provenance":"unestablished"}}"#,
                "\n",
            ),
            oboro::ErrorCode::CUDA_007,
            blueprint,
            number(batch),
            number(seq_len),
            gate_json,
            reasons,
            replay
        );
        crate::reports::publish_new_report(path, json.as_bytes())?;
    }
    let statuses = gates
        .map(|(key, _, s)| format!("{key}={}", status(s)))
        .join(", ");
    Err(CliFailure::promotion_refused(format!(
        "Hardware promotion refused. The full-model GPU producer is unavailable. {statuses}."
    )))
}
