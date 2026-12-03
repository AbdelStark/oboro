mod support;
use support::TestDir;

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
