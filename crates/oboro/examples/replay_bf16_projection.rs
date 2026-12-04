//! Replay an independently anchored public projection receipt without a checkpoint.
#[path = "support/projection_receipt.rs"]
mod projection_receipt;
use oboro::core::{sha512, WireLimits};
use oboro::public_bf16_projection::Bf16ProjectionAnchor;
use projection_receipt::{hex, standalone_context};
use std::error::Error;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

fn read_bounded(path: &Path, cap: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    let f = File::open(path)?;
    if f.metadata()?.len() > cap as u64 {
        return Err("file exceeds its byte budget".into());
    }
    let mut bytes = Vec::new();
    f.take(cap as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > cap {
        return Err("file exceeds its byte budget".into());
    }
    Ok(bytes)
}

fn bf16_vector(path: &Path, len: usize, cap: usize) -> Result<Vec<u16>, Box<dyn Error>> {
    let n = len
        .checked_mul(2)
        .filter(|&n| n <= cap)
        .ok_or("public vector exceeds byte budget")?;
    let bytes = read_bounded(path, n)?;
    if bytes.len() != n {
        return Err("BF16 vector has incorrect length".into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [anchor_path, expected_sha512, receipt_path, activation_path, output_path] =
        args.as_slice()
    else {
        return Err("expected anchor, trusted anchor SHA-512, receipt, activation and expected output paths".into());
    };
    let limits = WireLimits::default();
    let entry = read_bounded(anchor_path, limits.max_obm_bytes)?;
    let digest = hex(&sha512(&entry));
    if expected_sha512.to_str() != Some(digest.as_str()) {
        return Err("registration digest disagrees with trusted anchor".into());
    }
    let anchor = Bf16ProjectionAnchor::decode(&entry, &limits)?;
    let x = bf16_vector(activation_path, anchor.k, limits.max_obp_bytes)?;
    let expected = bf16_vector(output_path, anchor.rows, limits.max_obp_bytes)?;
    let receipt = read_bounded(receipt_path, limits.max_obp_bytes)?;
    let ctx = standalone_context(&entry, &x);
    let out = anchor.verify_receipt(&ctx, &x, &receipt, &limits)?;
    if expected != out {
        return Err("authenticated projection differs from expected serving output".into());
    }
    println!(
        r#"{{"schema_version":1,"kind":"verified_public_bf16_receipt","anchor_sha512":"{digest}","receipt_sha512":"{}","receipt_bytes":{},"outputs":{},"verified":true}}"#,
        hex(&sha512(&receipt)),
        receipt.len(),
        out.len()
    );
    Ok(())
}
