//! Run from a checkout with `cargo run --release -p oboro-verifier --example measure_cpu -- fuzz/corpus`.
//! JSON Lines report monotonic wall-clock nanoseconds. Input loading, sparse fixture
//! construction and one warmup are excluded. The standalone segments use public test data.
mod segment;

use oboro_core::sha512;
use oboro_pcs::merkle_q44::merkle_sha512_backend;
use oboro_verifier::{
    bind_public_matrix_anchor, measure_public_fixture_verification,
    parse_public_matrix_anchor_json, verify_public_fixture_obp_bytes, ObmCertificate,
};
use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

const SAMPLES: usize = 7;

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(out, "{byte:02x}").unwrap();
    }
    out
}

fn fixture(corpus: &Path) {
    let read = |file| std::fs::read(corpus.join(file)).expect("read frozen public demo artifact");
    let proof = read("fuzz_obp_decode/demo-proof");
    let manifest = read("fuzz_obm_decode/demo-manifest");
    let json = read("fuzz_statement_json/demo-statement.json");
    let anchor = parse_public_matrix_anchor_json(&json).unwrap();
    let manifest_hash = hex(&sha512(&manifest));
    assert_eq!(manifest_hash, "001fef4c45e54eaa7601bf149a70ca31bc65e5b358150c3629ef77794d4683d94417defeda87a0baac7fc1cb9c61adf6f38ddc1ef7ab67380b4dc7ca25f47a34");
    let stmt =
        bind_public_matrix_anchor(anchor, ObmCertificate::from_obm_bytes(&manifest).unwrap())
            .unwrap();
    let expected = verify_public_fixture_obp_bytes(&stmt, &proof).unwrap();
    assert_eq!(expected.verified_queries, 872);
    assert_eq!(expected.proof_bytes, proof.len());
    println!(
        r#"{{"case":"public_fixture","proof_bytes":{},"proof_sha512":"{}","manifest_sha512":"{}","statement_json_sha512":"{}","verified_draws":{}}}"#,
        proof.len(),
        hex(&sha512(&proof)),
        manifest_hash,
        hex(&sha512(&json)),
        expected.verified_queries
    );
    for sample in 0..SAMPLES {
        let start = Instant::now();
        let report = verify_public_fixture_obp_bytes(&stmt, &proof).unwrap();
        let public_api = start.elapsed().as_nanos();
        assert_eq!(report, expected);
        // This second replay captures phase boundaries within the actual verifier.
        let (report, times) = measure_public_fixture_verification(&stmt, &proof).unwrap();
        assert_eq!(report, expected);
        println!(
            concat!(
                r#"{{"case":"public_fixture","sample":{},"public_api_ns":{},"preflight_and_decode_ns":{},"#,
                r#""transcript_and_sumcheck_ns":{},"merkle_ns":{},"column_checks_ns":{},"instrumented_total_ns":{}}}"#
            ),
            sample,
            public_api,
            times.preflight_and_decode.as_nanos(),
            times.transcript_and_sumcheck.as_nanos(),
            times.merkle.as_nanos(),
            times.column_checks.as_nanos(),
            times.total.as_nanos()
        );
    }
}

fn main() {
    let path = std::env::args_os()
        .nth(1)
        .expect("supply the fuzz/corpus directory");
    println!(
        r#"{{"merkle_backend":"{}","parallel_q44":{},"warmup_passes":1,"samples":{}}}"#,
        merkle_sha512_backend(),
        cfg!(feature = "parallel-q44"),
        SAMPLES
    );
    fixture(Path::new(&path));
    // The feature parallelizes multiple segments in the real proof. An isolated
    // segment has just one worker and is already covered by the two serial builds.
    if !cfg!(feature = "parallel-q44") {
        segment::run("narrow", 23, 1369, 1, segment::NARROW_ROOT);
        segment::run("wide", 19, 616, 33_792, segment::WIDE_ROOT);
    }
}
