mod support;
use support::TestDir;

#[path = "cli_integration/bench.rs"]
mod bench;

#[path = "cli_integration/commands.rs"]
mod commands;

#[cfg(unix)]
#[path = "cli_integration/demo_trace.rs"]
mod demo_trace;

// The fixture prover needs the Unix OS entropy source. Command parsing runs on every target.
#[cfg(unix)]
mod public_fixture {
    use super::TestDir;
    use oboro::pcs::wire::ObpProof;
    use std::{fs, process::Output};

    // Both entry points consume exactly the same files and verification policy.
    fn verifiers(
        dir: &TestDir,
        policy: &[&str],
        [model, proof, statement]: [&str; 3],
    ) -> [Output; 2] {
        let mut args = vec!["verify"];
        args.extend_from_slice(policy);
        args.extend([
            "--weights",
            model,
            "--proof",
            proof,
            "--statement",
            statement,
        ]);
        [
            dir.oboro(&args),
            dir.run(env!("CARGO_BIN_EXE_oboro-verify"), &args[1..]),
        ]
    }

    fn failure(output: Output, exit: i32) -> String {
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(exit), "{stderr}");
        assert!(output.stdout.is_empty());
        stderr
    }

    fn assert_confidential_rejection(output: Output) {
        let stderr = failure(output, 1);
        assert_eq!(
            stderr.split_whitespace().next(),
            Some("OBR-VRFY-013"),
            "{stderr}"
        );
    }

    fn assert_public_rejection(dir: &TestDir, paths: [&str; 3], exit: i32, code: &str) {
        for output in verifiers(dir, &["--public-fixture", "--format", "json"], paths) {
            let stderr = failure(output, exit);
            assert!(stderr.contains(&format!(r#""code":"{code}""#)), "{stderr}");
            assert!(
                stderr.contains(&format!(r#""exit_code":{exit}"#)),
                "{stderr}"
            );
        }
    }

    #[test]
    fn both_verifiers_require_explicit_public_fixture_verification() {
        let dir = TestDir::new();
        let paths = ["model.obm", "proof.obp", "expected.json"];

        // The confidentiality gate takes precedence even before the input files exist.
        for output in verifiers(&dir, &[], paths) {
            assert_confidential_rejection(output);
        }

        let proved = dir.run(
            env!("CARGO_BIN_EXE_oboro-prove"),
            &[
                "--weights",
                paths[0],
                "--out",
                paths[1],
                "--out-statement",
                paths[2],
            ],
        );
        assert_eq!(
            proved.status.code(),
            Some(0),
            "{}",
            String::from_utf8(proved.stderr).unwrap()
        );

        for output in verifiers(&dir, &["--strict-qrom-128"], paths) {
            assert_confidential_rejection(output);
        }
        for output in verifiers(&dir, &["--public-fixture", "--strict-qrom-128"], paths) {
            assert_eq!(
                output.status.code(),
                Some(0),
                "{}",
                String::from_utf8(output.stderr).unwrap()
            );
            assert!(String::from_utf8(output.stdout)
                .unwrap()
                .contains("VERIFIED"));
        }

        for i in 0..paths.len() {
            let mut missing = paths;
            missing[i] = "absent";
            assert_public_rejection(&dir, missing, 4, "OBR-PRVR-005");
        }

        let bytes = fs::read(dir.0.join(paths[1])).unwrap();
        let mut reserved = bytes.clone();
        reserved[7] = 1;
        fs::write(dir.0.join("reserved.obp"), reserved).unwrap();
        assert_public_rejection(
            &dir,
            [paths[0], "reserved.obp", paths[2]],
            3,
            "OBR-WIRE-006",
        );

        // A changed leaf salt has a canonical representation but fails authentication.
        let mut proof = ObpProof::from_obp_bytes(&bytes, true).unwrap();
        proof.openings.segments[0].leaf_salts[0][0] ^= 1;
        fs::write(dir.0.join("wrong-salt.obp"), proof.to_obp_bytes().unwrap()).unwrap();
        assert_public_rejection(
            &dir,
            [paths[0], "wrong-salt.obp", paths[2]],
            1,
            "OBR-PCS-005",
        );

        let expected = fs::read_to_string(dir.0.join(paths[2])).unwrap();
        let wrong_epoch = expected.replace(r#""epoch_index":0"#, r#""epoch_index":1"#);
        assert_ne!(expected, wrong_epoch);
        fs::write(dir.0.join("other-epoch.json"), wrong_epoch).unwrap();
        assert_public_rejection(
            &dir,
            [paths[0], paths[1], "other-epoch.json"],
            1,
            "OBR-VRFY-008",
        );

        // The expected statement still identifies the original model manifest.
        let bytes = fs::read(dir.0.join(paths[0])).unwrap();
        let mut cert = oboro::ObmCertificate::from_obm_bytes(&bytes).unwrap();
        cert.model_root[0] ^= 1;
        fs::write(dir.0.join("other-model.obm"), cert.to_obm_bytes().unwrap()).unwrap();
        assert_public_rejection(
            &dir,
            ["other-model.obm", paths[1], paths[2]],
            1,
            "OBR-VRFY-008",
        );

        let path = dir.0.clone();
        drop(dir);
        assert!(!path.try_exists().unwrap());
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn public_demo_publishes_only_after_local_epoch_opt_in_and_completion() {
    use oboro::{EpochStore, FsWalEpochStore, ObmCertificate};
    use std::fs;

    let dir = TestDir::new();
    let mut args = vec![
        "demo",
        "--init-epoch-store",
        "epochs.wal",
        "--out-obm",
        "model.obm",
        "--out-obp",
        "proof.obp",
        "--out-statement",
        "stmt.json",
        "--format",
        "json",
    ];
    let refusal = dir.oboro(&args);
    assert!(!refusal.status.success());
    assert!(String::from_utf8(refusal.stderr)
        .unwrap()
        .contains("OBR-EPCH-006"));
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
    args.push("--allow-local-epoch-wal");
    let proved = dir.oboro(&args);
    assert!(
        proved.status.success(),
        "{}",
        String::from_utf8_lossy(&proved.stderr)
    );
    assert!(String::from_utf8(proved.stdout)
        .unwrap()
        .contains(r#""vm_rollback_protected":false"#));
    let verify = dir.oboro(&[
        "verify",
        "--public-fixture",
        "--obm",
        "model.obm",
        "--proof",
        "proof.obp",
        "--statement",
        "stmt.json",
    ]);
    assert!(
        verify.status.success(),
        "{}",
        String::from_utf8_lossy(&verify.stderr)
    );

    let journal = dir.0.join("epochs.wal");
    let records = fs::read(&journal).unwrap();
    let retry = dir.oboro(&args);
    assert!(!retry.status.success());
    assert_eq!(fs::read(&journal).unwrap(), records);
    let cert = ObmCertificate::from_obm_bytes(&fs::read(dir.0.join("model.obm")).unwrap()).unwrap();
    let store = FsWalEpochStore::open(&journal).unwrap();
    assert_eq!(
        store
            .reserve_next_epoch(&cert.model_root, cert.epochs_p)
            .unwrap()
            .epoch_index,
        1
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn demo_rejects_journal_output_aliases() {
    let dir = TestDir::new();
    let result = dir.oboro(&[
        "demo",
        "--init-epoch-store",
        "epochs.wal",
        "--allow-local-epoch-wal",
        "--out-obp",
        "./epochs.wal",
    ]);
    assert!(!result.status.success());
    assert!(std::fs::read_dir(&dir.0).unwrap().next().is_none());
    // On a case-folding filesystem no new journal may occupy the proof's
    // requested output name after this failed invocation.
    std::fs::write(dir.0.join("Probe"), b"").unwrap();
    if dir.0.join("probe").exists() {
        let result = dir.oboro(&[
            "demo",
            "--init-epoch-store",
            "Journal",
            "--allow-local-epoch-wal",
            "--out-obp",
            "journal",
        ]);
        assert!(!result.status.success());
        assert!(!dir.0.join("Journal").exists());
    }
    let result = dir.oboro(&["demo", "--allow-local-epoch-wal"]);
    assert!(!result.status.success());
    assert!(String::from_utf8(result.stderr)
        .unwrap()
        .contains("OBR-CLI-001"));
}

#[test]
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn audited_public_demo_pins_its_terminal_checkpoint_and_proof_digest() {
    use oboro::core::observability::{verify_audit_chain, AuditChainError};
    use std::fs;
    use std::io::Cursor;
    let dir = TestDir::new();
    let args = [
        "demo",
        "--audit-log",
        "events.jsonl",
        "--init-epoch-store",
        "epochs.wal",
        "--allow-local-epoch-wal",
        "--out-obp",
        "proof.obp",
        "--format",
        "json",
    ];
    let result = dir.oboro(&args);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = String::from_utf8(result.stdout).unwrap();
    let journal = fs::read(dir.0.join("events.jsonl")).unwrap();
    let tip = verify_audit_chain(Cursor::new(&journal), None).unwrap();
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(tip.records, 2);
    assert!(report.contains(&format!(
        r#""audit_checkpoint":{{"records":2,"event_hash":"{}"}}"#,
        hex(&tip.event_hash)
    )));
    let events = std::str::from_utf8(&journal)
        .unwrap()
        .lines()
        .collect::<Vec<_>>();
    assert_eq!(events.len(), 2);
    assert!(events[0].contains(r#""kind":"EpochAllocated""#));
    assert!(events[1].contains(r#""kind":"EpochCommitted""#));
    let digest = oboro::core::sha512(&fs::read(dir.0.join("proof.obp")).unwrap());
    assert!(events[1].contains(&format!(r#""artifact_sha512":"{}""#, hex(&digest))));
    assert!(matches!(
        verify_audit_chain(Cursor::new(format!("{}\n", events[0])), Some(tip)),
        Err(AuditChainError::CheckpointMismatch)
    ));
}

#[test]
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn invalid_audit_setup_preserves_files_before_epoch_initialization() {
    use std::fs;
    let dir = TestDir::new();
    let orphan = dir.oboro(&["demo", "--audit-log", "events"]);
    assert_eq!(orphan.status.code(), Some(2));
    let common = [
        "demo",
        "--init-epoch-store",
        "wal",
        "--allow-local-epoch-wal",
        "--audit-log",
    ];
    let mut args = common.to_vec();
    args.push("wal");
    assert_eq!(dir.oboro(&args).status.code(), Some(2));
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
    fs::write(dir.0.join("events"), b"keep existing audit trail").unwrap();
    *args.last_mut().unwrap() = "events";
    assert_eq!(dir.oboro(&args).status.code(), Some(4));
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    assert_eq!(
        fs::read(dir.0.join("events")).unwrap(),
        b"keep existing audit trail"
    );
}
