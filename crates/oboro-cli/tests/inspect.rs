use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("oboro-inspect-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn oboro(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_oboro"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn inspect_classifies_missing_truncated_and_malformed_inputs() {
    let dir = TestDir::new();
    let result = dir.oboro(&["inspect", "missing.obp"]);
    assert_eq!(result.status.code(), Some(4));
    for (magic, cap) in [(b"OBRO", 32 * 1024 * 1024), (b"OBRM", 2 * 1024 * 1024)] {
        let path = dir.0.join("oversized");
        fs::write(&path, magic).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(cap + 1)
            .unwrap();
        let result = dir.oboro(&["inspect", "oversized"]);
        assert_eq!(result.status.code(), Some(3));
        assert!(String::from_utf8_lossy(&result.stderr).contains("OBR-WIRE-011"));
    }
    let mut bad_header = *b"OBRO\x01\x01\x09\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    bad_header[7] = 0xff;
    let mut truncated = bad_header;
    truncated[7] = 0;
    truncated[8] = 1;
    for (bytes, code) in [
        (b"OBR".as_slice(), "OBR-WIRE-001"),
        (b"OTHER01234567890".as_slice(), "OBR-WIRE-002"),
        (&bad_header[..], "OBR-WIRE-006"),
        (&truncated[..], "OBR-WIRE-008"),
    ] {
        fs::write(dir.0.join("damaged"), bytes).unwrap();
        let result = dir.oboro(&["inspect", "damaged", "--json"]);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(3), "{stderr}");
        assert!(stderr.contains(code), "{stderr}");
        assert!(result.stdout.is_empty());
    }
}

// The demo prover uses the Unix OS entropy source.
#[cfg(unix)]
mod generated_files {
    use super::*;
    use oboro::core::wire::{IoDescriptors, MoeSubMode, PrivateRequestIo, PublicStatement};
    use oboro::pcs::wire::manifest::{CodewordShardEntry, CodewordShardMap, StorageRegime};
    use oboro::pcs::wire::{ObmCertificate, ObmDecodeMode, ObpProof, ProofStatement};

    fn success(output: Output) -> String {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }

    fn hex(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut out = String::with_capacity(2 * bytes.len());
        for byte in bytes {
            write!(out, "{byte:02x}").unwrap();
        }
        out
    }

    // All asserted values are numbers, booleans or ASCII strings without spaces.
    fn inspect_json(dir: &TestDir, path: &str) -> String {
        let text = success(dir.oboro(&["inspect", path, "--json"]));
        let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(compact.starts_with('{') && compact.ends_with('}'), "{text}");
        compact
    }

    fn member(json: &str, name: &str, literal: &str) {
        let key = format!("\"{name}\":");
        let (_, value) = json
            .split_once(&key)
            .unwrap_or_else(|| panic!("missing {key} in {json}"));
        let rest = value
            .strip_prefix(literal)
            .unwrap_or_else(|| panic!("expected {key}{literal}, got {value}"));
        assert!(rest.starts_with([',', '}']), "unexpected value for {name}");
    }

    fn check_summary(
        dir: &TestDir,
        path: &str,
        bytes: &[u8],
        digest: &str,
        section_count: usize,
    ) -> String {
        let magic = std::str::from_utf8(&bytes[..4]).unwrap();
        let text = success(dir.oboro(&["inspect", path]));
        assert!(text.contains(magic) && text.contains(digest), "{text}");
        for field in [
            "structural_only",
            "ExactCqis12M31WorldB",
            "M_CACHED",
            "ZK_TV0",
        ] {
            assert!(text.contains(field), "{text}");
        }
        assert!(!text.trim_start().starts_with('{'));
        let json = inspect_json(dir, path);
        member(&json, "schema_version", "1");
        member(&json, "validation", "\"structural_only\"");
        member(&json, "magic", &format!("\"{magic}\""));
        member(&json, "version", "1");
        member(&json, "profile", "\"ExactCqis12M31WorldB\"");
        member(&json, "profile_code", "1");
        member(&json, "bits", "9");
        member(&json, "m_cached", "true");
        member(&json, "b_sync", "false");
        member(&json, "active_moe", "false");
        member(&json, "zk_tv0", "true");
        member(&json, "payload_len", &(bytes.len() - 16).to_string());
        member(&json, "model_manifest_digest", &format!("\"{digest}\""));

        let mut pos = 16;
        let mut sections = Vec::new();
        for id in 0..section_count {
            assert_eq!(usize::from(bytes[pos]), id);
            let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            sections.push(format!("{{\"id\":{id},\"body_len\":{len}}}"));
            pos += 8 + len;
        }
        assert_eq!(pos, bytes.len());
        assert!(
            json.contains(&format!("\"sections\":[{}]", sections.join(","))),
            "{json}"
        );
        json
    }

    #[test]
    fn inspect_reports_demo_artifacts_by_magic_and_exposes_only_public_metadata() {
        let dir = TestDir::new();
        // Both normal files intentionally have the other artifact's extension.
        success(dir.oboro(&[
            "prove",
            "--weights",
            "model.obp",
            "--out",
            "proof.obm",
            "--out-statement",
            "expected.json",
        ]));
        let model_bytes = fs::read(dir.0.join("model.obp")).unwrap();
        let proof_bytes = fs::read(dir.0.join("proof.obm")).unwrap();
        let mut manifest =
            ObmCertificate::from_obm_bytes(&model_bytes, ObmDecodeMode::VerifierOnly).unwrap();
        let mut proof = ObpProof::from_obp_bytes(&proof_bytes, true).unwrap();
        let digest = hex(&oboro::core::sha512(&model_bytes));
        let model = check_summary(&dir, "model.obp", &model_bytes, &digest, 2);
        member(&model, "epochs_p", &manifest.blueprint.epochs_p.to_string());
        member(&model, "has_shard_map", "false");
        let matrix = check_summary(&dir, "proof.obm", &proof_bytes, &digest, 6);
        let ProofStatement::PublicMatrix(anchor) = &proof.statement else {
            panic!("expected public matrix demo");
        };
        member(&matrix, "statement_kind", "\"public_matrix\"");
        member(&matrix, "batch_size", "1");
        member(&matrix, "epoch_index", &anchor.epoch.to_string());
        member(&matrix, "moe_sub_mode", "\"DenseNone\"");
        member(&matrix, "io_mode", "null");
        member(
            &matrix,
            "public_io_digest",
            &format!("\"{}\"", hex(&anchor.public_io_digest)),
        );
        member(&matrix, "q44_segment_count", "2");

        // A changed leaf remains well-formed. Inspect reads its structure, while the
        // public verifier checks the opening against the committed root.
        proof.openings.segments[0].opened_columns[0][0] += oboro::M31::ONE;
        fs::write(dir.0.join("changed"), proof.to_obp_bytes().unwrap()).unwrap();
        member(
            &inspect_json(&dir, "changed"),
            "validation",
            "\"structural_only\"",
        );
        assert_eq!(
            dir.oboro(&[
                "verify",
                "--public-fixture",
                "--weights",
                "model.obp",
                "--proof",
                "changed",
                "--statement",
                "expected.json"
            ])
            .status
            .code(),
            Some(1)
        );

        let source = manifest.sources[0].source_id;
        manifest.shard_map = Some(CodewordShardMap {
            storage_regime: StorageRegime::Cached,
            shards: vec![CodewordShardEntry {
                shard_id: 0,
                source_id_start: source,
                source_id_end: source,
                byte_offset: 0,
                byte_len: 4096,
                sha512_checksum: [0xf5; 64],
                uri: "file:shards/host-only-canary".into(),
            }],
            epoch_ledger_uri: "file:epochs/ledger-only-canary".into(),
        });
        let attached = manifest.to_obm_bytes().unwrap();
        fs::write(dir.0.join("attached"), &attached).unwrap();
        let report = check_summary(&dir, "attached", &attached, &digest, 3);
        member(&report, "has_shard_map", "true");
        for output in [report, success(dir.oboro(&["inspect", "attached"]))] {
            for canary in ["host-only-canary", "ledger-only-canary", &"f5".repeat(64)] {
                assert!(!output.contains(canary));
            }
        }

        let io_root = [0x9a; 64];
        proof.statement = PublicStatement {
            session_id: [0x27; 32],
            trie_edge_id: [0; 32],
            e_epoch: 3,
            t_new: 1,
            t_ctx: 0,
            t_chk: 1,
            world_b_numerator: 1,
            model_manifest_digest: manifest.model_manifest_digest().unwrap(),
            ir_static_digest: [0; 64],
            lut_digest: [0; 64],
            rope_2d_root: [0; 64],
            kv_sys_root: [0; 64],
            kv_prev_root: [0; 64],
            kv_next_root: [0; 64],
            moe_sub_mode: MoeSubMode::DenseNone,
            io_descriptors: IoDescriptors::PZk(vec![PrivateRequestIo {
                io_commitment: io_root,
                padded_t_act: 128,
            }]),
        }
        .into();
        proof.openings.segments[0].leaf_salts[0] = [0xbd; 64];
        fs::write(dir.0.join("private"), proof.to_obp_bytes().unwrap()).unwrap();
        let report = inspect_json(&dir, "private");
        member(&report, "io_mode", "\"PZk\"");
        member(&report, "statement_kind", "\"inference\"");
        member(&report, "epoch_index", "3");
        assert!(report.contains("\"private_requests\":["));
        member(&report, "padded_t_act", "128");
        member(&report, "io_commitment", &format!("\"{}\"", hex(&io_root)));
        for output in [report, success(dir.oboro(&["inspect", "private"]))] {
            assert!(output.contains(&hex(&io_root)) && output.contains("128"));
            assert!(!output.contains(&"bd".repeat(64)));
        }
    }
}
