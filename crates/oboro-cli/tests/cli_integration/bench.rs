use super::TestDir;
use std::fs;

const ASSESS: &[&str] = &[
    "bench",
    "--mode",
    "measured-gpu",
    "--hardware-promote",
    "--out-json",
    "assessment.json",
    "--format",
    "json",
];

#[test]
fn promotion_writes_a_refusal_once_with_all_five_gate_statuses() {
    let dir = TestDir::new();
    let result = dir.oboro(ASSESS);
    assert_eq!(result.status.code(), Some(5));
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8(result.stderr)
        .unwrap()
        .contains(r#""code":"OBR-CUDA-007""#));
    let path = dir.0.join("assessment.json");
    let report = fs::read_to_string(&path).unwrap();
    for field in [
        r#""schema_version":1"#,
        r#""status":"refused""#,
        r#""promoted_report":null"#,
        r#""measured_hardware_claims_permitted":false"#,
        r#""strict_candidate_replay":null"#,
        r#""gate_failure_reasons":{}"#,
    ] {
        assert!(report.contains(field), "{field}");
    }
    for gate in [
        "spills",
        "gemv_bandwidth",
        "gkr_traffic",
        "peak_hbm",
        "cpu_replay",
    ] {
        assert!(report.contains(&format!(r#""{gate}":"missing""#)), "{gate}");
    }
    fs::write(&path, "previous report").unwrap();
    let result = dir.oboro(ASSESS);
    assert_eq!(result.status.code(), Some(4));
    assert_eq!(fs::read_to_string(path).unwrap(), "previous report");
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
}

#[test]
fn promotion_replays_the_separately_anchored_candidate_in_strict_mode() {
    let dir = TestDir::new();
    let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus");
    for (source, name) in [
        ("fuzz_obp_decode/demo-proof", "proof.obp"),
        ("fuzz_obm_decode/demo-manifest", "trusted.obm"),
        (
            "fuzz_statement_json/demo-statement.json",
            "trusted-statement.json",
        ),
    ] {
        fs::copy(corpus.join(source), dir.0.join(name)).unwrap();
    }
    let args = [
        ASSESS,
        &[
            "--blueprint",
            "8b",
            "--batch",
            "64",
            "--seq-len",
            "131072",
            "--obm",
            "trusted.obm",
            "--statement",
            "trusted-statement.json",
            "--proof",
            "proof.obp",
        ],
    ]
    .concat();
    let report_path = dir.0.join("assessment.json");
    for candidate in [
        None,
        Some(b"unrecognized magic and a whole second block of bytes".as_slice()),
    ] {
        if let Some(bytes) = candidate {
            fs::write(dir.0.join("proof.obp"), bytes).unwrap();
        }
        let result = dir.oboro(&args);
        assert_eq!(result.status.code(), Some(5));
        let report = fs::read_to_string(&report_path).unwrap();
        assert!(report.contains(
            r#""requested_workload":{"blueprint":"8b","batch_size":64,"seq_len":131072}"#
        ));
        assert!(report.contains(r#""cpu_replay":"failed""#));
        assert!(
            report.contains(r#""gate_failure_reasons":{"cpu_replay":"strict_replay_rejected"}"#)
        );
        assert!(report.contains(r#""accepted":false"#));
        if candidate.is_none() {
            assert!(report.contains(r#""error_code":"OBR-VRFY-013""#));
        }
        let digest = oboro::core::sha512(&fs::read(dir.0.join("proof.obp")).unwrap());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert!(report.contains(&format!(r#""candidate_proof_sha512":"{hex}""#)));
        fs::remove_file(&report_path).unwrap();
    }
    // Check an oversized candidate by file extent before hashing or publishing.
    fs::File::create(dir.0.join("proof.obp"))
        .unwrap()
        .set_len(oboro::VerifyPolicy::strict_v1().max_obp_bytes as u64 + 1)
        .unwrap();
    let result = dir.oboro(&args);
    assert_eq!(result.status.code(), Some(3));
    assert!(String::from_utf8(result.stderr)
        .unwrap()
        .contains(r#""code":"OBR-WIRE-011""#));
    assert!(!report_path.exists());
    // A bad independent anchor is rejected before recording a candidate.
    fs::write(dir.0.join("trusted-statement.json"), b"{}").unwrap();
    let result = dir.oboro(&args);
    assert_eq!(result.status.code(), Some(4));
    assert!(String::from_utf8(result.stderr)
        .unwrap()
        .contains("OBR-PRVR-005"));
    assert!(!report_path.exists());
}

#[test]
fn roofline_reports_only_the_selected_systematic_weight_pass() {
    let dir = TestDir::new();
    for (blueprint, bytes, batch) in [
        ("8b", 8_858_370_048u64, "64"),
        ("maverick", 400_711_352_320, "1"),
    ] {
        let out = dir.oboro(&[
            "bench",
            "--mode",
            "roofline",
            "--blueprint",
            blueprint,
            "--batch",
            batch,
            "--seq-len",
            "8192",
        ]);
        assert!(out.status.success());
        let json = String::from_utf8(out.stdout).unwrap();
        for field in [
            r#""evidence_class":"DerivedRoofline""#,
            r#""measured_hardware_claims_permitted":false"#,
            r#""requested_seq_len":8192"#,
            r#""t_xfer_ms":null"#,
            r#""sequence_dependent_work_included":false"#,
            r#""architecture":"sm_90""#,
            r#""architecture":"sm_100""#,
        ] {
            assert!(json.contains(field), "{field}");
        }
        assert!(json.contains(&format!(r#""batch_size":{batch},"#)));
        assert!(json.contains(&format!(r#""weight_bytes":{bytes},"#)));
    }
    let out = dir.oboro(&[
        "bench",
        "--mode",
        "roofline",
        "--blueprint",
        "8b",
        "--format",
        "text",
    ]);
    assert!(out.status.success());
    assert!(out.stdout.starts_with(b"DerivedRoofline"));
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
}
