use super::TestDir;
use std::process::Output;

const OBORO: &str = env!("CARGO_BIN_EXE_oboro");
const PROVE: &str = env!("CARGO_BIN_EXE_oboro-prove");
const VERIFY: &str = env!("CARGO_BIN_EXE_oboro-verify");

fn report(output: Output) -> String {
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn help_version_and_usage_errors_come_from_each_installed_entry_point() {
    let dir = TestDir::new();
    for bin in [OBORO, PROVE, VERIFY] {
        assert!(report(dir.run(bin, &["--help"])).contains("Usage:"));
        assert!(report(dir.run(bin, &["--version"])).contains(env!("CARGO_PKG_VERSION")));
    }

    let mut cases: Vec<(&str, &[&str])> = vec![
        (OBORO, &["models", "--format"]),
        (OBORO, &["inspect", "--format", "json"]),
        (PROVE, &["--out"]),
        (PROVE, &["--regime", "m-stream", "--regime", "m-cached"]),
        (
            VERIFY,
            &["--public-fixture", "--obm", "model", "--proof", "proof"],
        ),
        (VERIFY, &["--help", "--unknown"]),
    ];
    for bin in [OBORO, PROVE, VERIFY] {
        cases.extend([(bin, &["--unknown"][..]), (bin, &["-z"][..])]);
    }
    for (bin, args) in cases {
        let out = dir.run(bin, args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert!(out.stderr.starts_with(b"OBR-CLI-001 "), "{args:?}");
    }
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 0);
}

#[test]
fn model_and_comparison_json_keep_the_public_counts_and_evidence_labels() {
    let dir = TestDir::new();
    for (command, members) in [
        (
            "models",
            &[
                r#""models":["#,
                r#""total_text_params":8030261248,"#,
                r#""total_matrix_params":400711352320,"#,
                r#""target_bits":360,"#,
            ][..],
        ),
        (
            "compare-flashprove",
            &[
                r#""evidence_class":"DerivedRoofline""#,
                r#""measured_hardware_claims_permitted":false"#,
                r#""field_conversion":"UNKNOWN_CONVERSION""#,
            ][..],
        ),
    ] {
        let json = report(dir.oboro(&[command, "--format", "json"]));
        assert!(json.trim().starts_with('{') && json.trim().ends_with('}'));
        assert!(json.contains(r#""schema_version":1"#));
        assert!(json.contains(&format!(r#""command":"{command}""#)));
        for member in members {
            assert!(json.contains(member), "{command} missing {member}");
        }
    }
}

#[cfg(unix)]
#[test]
fn demo_reports_local_cpu_measurements_without_writing_default_artifacts() {
    let dir = TestDir::new();
    let json = report(dir.oboro(&["demo", "--format", "json"]));
    for field in [
        r#""schema_version":1"#,
        r#""assurance":"public_fixture""#,
        r#""verified":true"#,
        r#""host_selected_token":3"#,
        r#""matrix_proof_binds":"digest""#,
        r#""transcript_privacy_certified":false"#,
        r#""backend":"CpuReferenceGpuBackend""#,
        r#""verified_queries":872"#,
    ] {
        assert!(json.contains(field), "missing {field}");
    }
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 0);
}

#[test]
fn checkpoint_inventory_read_errors_redact_paths() {
    let dir = TestDir::new();
    let path = "private-checkpoint-location";
    let out = dir.oboro(&["inspect-checkpoint", "--shard", path, "--format", "json"]);
    assert_eq!(out.status.code(), Some(4));
    assert!(out.stdout.is_empty());
    let error = String::from_utf8(out.stderr).unwrap();
    assert!(error.contains("OBR-PRVR-002"));
    assert!(!error.contains(path));
}
