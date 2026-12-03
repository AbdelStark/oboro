use super::TestDir;
use std::fs;

const TRACE_PATH: &str = "local-serving-trace";

// Public fixture generated independently by integer matrix multiplication.
fn capture() -> Vec<u8> {
    let mut bytes = b"OBTR\x01\x01\x00\x00".to_vec();
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(32u32.to_le_bytes());
    for k in 0i16..32 {
        bytes.extend(((k % 16) * 257 - 4000).to_le_bytes());
    }
    for logit in [
        -447680i64, -6640, 91200, 1087360, 356480, -127680, -646640, -575680, -258000, -283520,
        589280, 721920, 114400, -246400, -642000, -447680,
    ] {
        bytes.extend(logit.to_le_bytes());
    }
    bytes.extend(3u32.to_le_bytes());
    bytes
}

fn demo(dir: &TestDir) -> std::process::Output {
    dir.oboro(&[
        "demo",
        "--trace",
        TRACE_PATH,
        "--out-obm",
        "out.obm",
        "--out-obp",
        "out.obp",
        "--out-statement",
        "stmt.json",
        "--format",
        "json",
    ])
}

#[test]
fn matching_trace_publishes_a_verifiable_public_fixture_with_the_same_io_binding() {
    let dir = TestDir::new();
    fs::write(dir.0.join(TRACE_PATH), capture()).unwrap();
    let result = demo(&dir);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8(result.stdout).unwrap();
    assert!(stdout.contains(r#""host_selected_token":3"#));
    let statement = fs::read(dir.0.join("stmt.json")).unwrap();
    let anchor = oboro::verifier::parse_public_matrix_anchor_json(&statement).unwrap();
    let digest: String = anchor
        .public_io_digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        digest,
        concat!(
            "35aaff3eddeac5fa0639b3356f3b161dbf6ebd526d07413a54da83df6b9f2707",
            "01fb5053a5dfe9d6e36a6ced8623f596d8e428fe7939d0c88a2ea572d87ccc63"
        )
    );
    let checked = dir.oboro(&[
        "verify",
        "--public-fixture",
        "--weights",
        "out.obm",
        "--proof",
        "out.obp",
        "--statement",
        "stmt.json",
    ]);
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    assert_eq!(fs::read(dir.0.join(TRACE_PATH)).unwrap(), capture());
}

fn assert_rejected(dir: &TestDir, code: &str, exit: i32) {
    let result = demo(dir);
    let diagnostic = String::from_utf8(result.stderr).unwrap();
    assert_eq!(result.status.code(), Some(exit), "{diagnostic}");
    assert!(
        diagnostic.contains(&format!(r#""code":"{code}""#)),
        "{diagnostic}"
    );
    assert!(!diagnostic.contains(TRACE_PATH));
    assert!(!diagnostic.contains("1087360"));
    assert!(result.stdout.is_empty());
    assert_eq!(fs::read(dir.0.join("out.obm")).unwrap(), b"preserve");
    for output in ["out.obp", "stmt.json"] {
        assert!(!dir.0.join(output).try_exists().unwrap());
    }
}

#[test]
fn malformed_missing_or_drifting_trace_leaves_outputs_untouched() {
    let dir = TestDir::new();
    fs::write(dir.0.join("out.obm"), b"preserve").unwrap();
    assert_rejected(&dir, "OBR-PRVR-005", 4);
    let path = dir.0.join(TRACE_PATH);
    let original = capture();
    for (offset, code, exit) in [
        (0, "OBR-WIRE-002", 3),
        (4, "OBR-WIRE-003", 3),
        (5, "OBR-PRVR-004", 1),
        (6, "OBR-WIRE-006", 3),
        (7, "OBR-WIRE-006", 3),
        (8, "OBR-PRVR-004", 1),
        (12, "OBR-PRVR-004", 1),
        (16, "OBR-PRVR-004", 1),
        (80, "OBR-PRVR-004", 1),
        (208, "OBR-PRVR-004", 1),
    ] {
        let mut bytes = original.clone();
        bytes[offset] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert_rejected(&dir, code, exit);
    }
    fs::write(&path, &original[..original.len() - 1]).unwrap();
    assert_rejected(&dir, "OBR-WIRE-008", 3);
    let mut oversized = original;
    oversized.push(0);
    fs::write(path, oversized).unwrap();
    assert_rejected(&dir, "OBR-WIRE-011", 3);
}

#[test]
fn trace_cannot_double_as_an_artifact_destination() {
    let dir = TestDir::new();
    let trace = dir.0.join(TRACE_PATH);
    fs::write(&trace, capture()).unwrap();
    fs::hard_link(&trace, dir.0.join("alias")).unwrap();
    for dest in [TRACE_PATH, "alias"] {
        let result = dir.oboro(&["demo", "--trace", TRACE_PATH, "--out-obp", dest]);
        assert_eq!(result.status.code(), Some(2));
        assert!(result.stderr.starts_with(b"OBR-CLI-001 "));
        assert_eq!(fs::read(&trace).unwrap(), capture());
    }
}
