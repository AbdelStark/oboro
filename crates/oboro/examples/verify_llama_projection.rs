//! Authenticate the full layer-zero Q projection for a public BF16 activation.
#[path = "support/llama_bf16.rs"]
mod llama_bf16;
#[path = "support/llama_bf16_prefix.rs"]
mod llama_bf16_prefix;
#[path = "support/projection_receipt.rs"]
mod projection_receipt;

use llama_bf16_prefix::PublicRequest;
use oboro::public_bf16_prefix::PublicBf16PrefixProof;
use oboro::OboroErrorCode;

use llama_bf16::{salts, source_columns, source_words, TENSOR};
use oboro::core::secret::OsCsprng;
use oboro::core::{sha512, M31};
use oboro::cuda::CudaKernelBackend;
use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::pcs::{LigeritoLevelSpec, SaltedMerkleTree512};
use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicBf16Projection};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const DIM: usize = 4096;
const LOW_BITS: u32 = 6;
const Q: usize = 1800;
const SOURCE_SHA512: &str = "a8ea75bfb1165b01c0749cd29e663808871af36e5042ea97e27855cec5e28030fc367dbaba621f37eeb4e6bd4dceff4ea40de934324cae410c14d0d50f994783";

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn read_vector(path: &Path) -> Result<(Vec<u16>, String), Box<dyn Error>> {
    let mut bytes = vec![];
    File::open(path)?
        .take((2 * DIM + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() != 2 * DIM {
        return Err("expected exactly 4096 little-endian BF16 words".into());
    }
    let words = bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect();
    Ok((words, hex(&sha512(&bytes))))
}

fn pack_planes(raw: &[u16], grid: Bf16DigitGrid) -> Result<Vec<i8>, Box<dyn Error>> {
    let mut planes = vec![0; grid.len().next_power_of_two() * raw.len()];
    let mut digits = vec![0; grid.len()];
    for (index, &word) in raw.iter().enumerate() {
        grid.digits(word, &mut digits)?;
        for (i, &v) in digits.iter().enumerate() {
            planes[i * raw.len() + index] = v;
        }
    }
    Ok(planes)
}

fn level(level: u8, log_rows: u32, log_cols: u32) -> LigeritoLevelSpec {
    LigeritoLevelSpec {
        level,
        log_rows,
        log_cols,
        q_queries: Q,
        blowup_bits: 1,
        cap_depth: 6,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let (request, emit_dir, paths) = match args.as_slice() {
        [flag, ids, pos, tail @ ..] if flag == Path::new("--prefix") => {
            let request = PublicRequest::parse(
                ids.to_str().ok_or("invalid token list")?,
                pos.to_str().ok_or("invalid position")?,
            )?;
            (Some(request), None, tail)
        }
        [flag, dir, tail @ ..] if flag == Path::new("--emit") => (None, Some(dir), tail),
        other => (None, None, other),
    };
    let [input_path, serving_path, shards @ ..] = paths else {
        return Err(
            "expected activation.bf16, serving-output.bf16 and the four checkpoint shards".into(),
        );
    };
    let (activation, input_digest) = read_vector(input_path)?;
    let (served, serving_digest) = read_vector(serving_path)?;
    let (raw, digest) = source_words(shards, |word| word)?;
    if hex(&digest) != SOURCE_SHA512 {
        return Err("query projection differs from pinned checkpoint tensor".into());
    }
    let c = Bf16ProjectionContractions::from_operands(&raw, &activation)?;
    let mut serving_mismatches = 0usize;
    for ((w, &out), &capture) in raw.chunks_exact(DIM).zip(&c.output_bits).zip(&served) {
        if bf16_dot(w, &activation)?.bits != out {
            return Err(
                "digit contractions disagree with the independent exact BF16 oracle".into(),
            );
        }
        serving_mismatches += usize::from(out != capture);
    }
    let packed = pack_planes(&raw, c.weight_grid)?;
    let gpu = CudaKernelBackend::open(0)?;
    let mut rng = OsCsprng::new()?;
    let levels = vec![
        level(0, 6 + c.weight_grid.len().next_power_of_two().ilog2(), 18),
        level(1, 6, 12),
        level(2, 6, 6),
    ];
    let columns = source_columns(&gpu, levels[0].log_cols, &packed, |s| {
        M31::from_i64(i64::from(s))
    })?;
    let tree = SaltedMerkleTree512::build(1, &columns, salts(&mut rng, columns.len())?)?;
    let successor_salts = levels[1..]
        .iter()
        .map(|l| salts(&mut rng, 1 << (l.log_cols + l.blowup_bits)))
        .collect::<Result<Vec<_>, _>>()?;
    // The local registrar checked the pinned raw digest and every encoded cell.
    // The independent verifier receives this anchor without any weight access.
    let anchor = Bf16ProjectionAnchor {
        root: tree.root(),
        raw_sha512: digest,
        weight_grid: c.weight_grid,
        rows: DIM,
        k: DIM,
        low_output_bits: LOW_BITS,
        levels,
        source_ids: vec![1, 2, 3],
    };
    let claim = PublicBf16Projection {
        anchor: &anchor,
        activation: &activation,
        output_bits: &c.output_bits,
        pair_sums: &c.sums,
    };
    if let Some(dir) = emit_dir {
        if serving_mismatches != 0 {
            return Err("serving output differs from exact BF16 projection".into());
        }
        let limits = oboro::core::WireLimits::default();
        let entry = anchor.encode(&limits)?;
        let ctx = projection_receipt::standalone_context(&entry, &activation);
        let receipt = claim.prove_receipt(
            &ctx,
            &gpu,
            &packed,
            &tree,
            &columns,
            successor_salts,
            &limits,
        )?;
        drop((columns, tree, packed, raw));
        if anchor.verify_receipt(&ctx, &activation, &receipt, &limits)? != served {
            return Err("portable receipt does not authenticate the observed output".into());
        }
        fs::create_dir(dir)?;
        let store = |name, bytes: &[u8]| -> std::io::Result<()> {
            let path = dir.join(name);
            let mut f = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&path)?;
            let result = f.write_all(bytes).and_then(|_| f.sync_all());
            if result.is_err() {
                drop(f);
                let _ = fs::remove_file(path);
            }
            result
        };
        // A new directory prevents overwriting an earlier proof. Publish the
        // anchor after the complete receipt so a partial write cannot replay.
        if let Err(e) = store("receipt.bin", &receipt) {
            let _ = fs::remove_dir(dir);
            return Err(e.into());
        }
        if let Err(e) = store("anchor.bin", &entry) {
            let _ = fs::remove_file(dir.join("receipt.bin"));
            let _ = fs::remove_dir(dir);
            return Err(e.into());
        }
        println!(
            r#"{{"schema_version":1,"kind":"issued_public_bf16_receipt","anchor_sha512":"{}","receipt_sha512":"{}","receipt_bytes":{},"outputs":{},"verified":true}}"#,
            projection_receipt::hex(&sha512(&entry)),
            projection_receipt::hex(&sha512(&receipt)),
            receipt.len(),
            served.len()
        );
        return Ok(());
    }
    let proof = claim.prove(&gpu, &packed, &tree, &columns, successor_salts)?;
    drop((columns, tree, packed, raw));
    claim.verify(&proof)?;
    // An observed serving disagreement must fail even if the exact output proof passes.
    let captured = PublicBf16Projection {
        output_bits: &served,
        ..claim
    };
    let verified_serving = captured.verify(&proof).is_ok();
    if verified_serving != (serving_mismatches == 0) {
        return Err("serving replay disagrees with bitwise comparison".into());
    }
    let mut kind = "public_bf16_projection";
    let mut prefix = String::new();
    if let Some(request) = request {
        kind = "public_token_to_bf16_query";
        let (prefix_anchor, embedding, gamma) = request.register(shards, anchor, &gpu, &mut rng)?;
        let receipt = PublicBf16PrefixProof {
            embedding: &embedding.words,
            embedding_path: &embedding.path,
            gamma: &gamma,
            normalized: &activation,
            pair_sums: &c.sums,
            projection: &proof,
        };
        let checked = prefix_anchor.verify(&request.tokens, request.position, &served, &receipt);
        let rejection = match &checked {
            Ok(()) => "null".to_owned(),
            Err(err) => format!(r#""{}""#, err.code()),
        };
        let token = request.tokens[request.position];
        prefix = format!(
            r#","position":{},"token":{token},"embedding_sha512":"{}","gamma_sha512":"{}","epsilon_bits":{},"verified_prefix":{},"prefix_rejection_code":{rejection}"#,
            request.position,
            hex(&embedding.raw_sha512),
            hex(&prefix_anchor.gamma_sha512),
            prefix_anchor.epsilon_bits,
            checked.is_ok()
        );
    }
    let result: Vec<_> = c.output_bits.iter().flat_map(|x| x.to_le_bytes()).collect();
    let exact_digest = hex(&sha512(&result));
    println!(
        r#"{{"schema_version":1,"kind":"{kind}","tensor":"{TENSOR}","source_sha512":"{SOURCE_SHA512}","activation_sha512":"{input_digest}","exact_output_sha512":"{exact_digest}","serving_output_sha512":"{serving_digest}","outputs":{DIM},"terms_per_output":{DIM},"weight_digits":{},"activation_digits":{},"pair_sums":{},"source_codeword_cells":{},"levels":3,"queries_per_level":{Q},"verified_exact":true,"serving_mismatches":{serving_mismatches},"verified_serving":{verified_serving}{prefix}}}"#,
        c.weight_grid.len(),
        c.input_grid.len(),
        c.sums.len(),
        2 * DIM * DIM * c.weight_grid.len().next_power_of_two()
    );
    Ok(())
}
