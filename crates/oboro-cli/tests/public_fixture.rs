// The fixture prover uses the Unix OS entropy source.
#![cfg(unix)]

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct TestDir(PathBuf);

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn both_verifiers_require_explicit_public_fixture_verification() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path =
        std::env::temp_dir().join(format!("oboro-cli-fixture-{}-{nonce}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let dir = TestDir(path);
    let verifiers: [(&str, &[&str]); 2] = [
        (env!("CARGO_BIN_EXE_oboro"), &["verify"]),
        (env!("CARGO_BIN_EXE_oboro-verify"), &[]),
    ];
    let verify = |(bin, prefix): (&str, &[&str]), flags: &[&str]| {
        Command::new(bin)
            .current_dir(&dir.0)
            .args(prefix)
            .args(flags)
            .args([
                "--weights",
                "model.obm",
                "--proof",
                "proof.obp",
                "--statement",
                "expected.json",
            ])
            .output()
            .unwrap()
    };
    let expect_confidential_rejection = |result: Output| {
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{stderr}");
        assert_eq!(
            stderr.split_whitespace().next(),
            Some("OBR-VRFY-013"),
            "{stderr}"
        );
    };

    // Neither path exists yet. The confidentiality gate must win over the I/O error.
    for verifier in verifiers {
        expect_confidential_rejection(verify(verifier, &[]));
    }

    let result = Command::new(env!("CARGO_BIN_EXE_oboro-prove"))
        .current_dir(&dir.0)
        .args([
            "--weights",
            "model.obm",
            "--out",
            "proof.obp",
            "--out-statement",
            "expected.json",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );

    for verifier in verifiers {
        expect_confidential_rejection(verify(verifier, &["--strict-qrom-128"]));
        let result = verify(verifier, &["--public-fixture"]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(String::from_utf8_lossy(&result.stdout).contains("VERIFIED"));
    }

    // A valid external statement for another epoch is a binding failure on both aliases.
    let statement_path = dir.0.join("expected.json");
    let expected = fs::read_to_string(&statement_path).unwrap();
    let wrong = expected.replace(r#""epoch_index":0"#, r#""epoch_index":1"#);
    assert_ne!(expected, wrong);
    fs::write(&statement_path, wrong).unwrap();
    for verifier in verifiers {
        let rejected = verify(verifier, &["--public-fixture", "--format", "json"]);
        assert_eq!(rejected.status.code(), Some(1));
        assert!(rejected.stdout.is_empty());
        assert!(String::from_utf8_lossy(&rejected.stderr).contains(r#""code":"OBR-VRFY-008""#));
    }
    fs::write(statement_path, expected).unwrap();

    // Keep the certificate well-formed and change its commitment. Both public
    // verifiers must still authenticate the proof against the supplied model.
    let model_path = dir.0.join("model.obm");
    let mut certificate = fs::read(&model_path).unwrap();
    // RFC-0001 reference manifest, Section 1 source root.
    certificate[182] ^= 1;
    fs::write(model_path, certificate).unwrap();
    for verifier in verifiers {
        assert!(!verify(verifier, &["--public-fixture"]).status.success());
    }
}
