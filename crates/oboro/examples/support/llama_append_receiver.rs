use super::*;
use std::time::Instant;

pub(super) fn run(args: &[String]) -> Result<()> {
    let [directory, registry_pin, session, prefix_pin, position, winner, logits, next_file] = args
    else {
        return Err("expected PUBLIC REGISTRY_PIN SESSION PREFIX_PIN POSITION CLAIM LOGITS_SHA512 NEXT_PREFIX_FILE".into());
    };
    let dir = Path::new(directory);
    check_directory(
        dir,
        &[
            ("registry.bin", false),
            ("prefix.bin", false),
            ("embedding.bin", false),
            ("receipts", true),
        ],
    )?;
    let started = Instant::now();
    let (registry, prefix, claim) = append_files::load(
        dir,
        registry_pin,
        session,
        prefix_pin,
        position,
        winner,
        logits,
    )?;
    let load_us = started.elapsed().as_micros();
    let started = Instant::now();
    let model = oboro::llama3_1_8b();
    let (words, path) = read_embedding_for(dir, model.d_model, model.vocab_size)?;
    let limits = WireLimits::default();
    let mut files = ReceiptFiles {
        dir: dir.join("receipts"),
        tiles: 0,
        bytes: 0,
        cap: limits.max_obp_bytes,
    };
    let (result, next) =
        registry.verify_append(prefix, claim, &words, &path, &mut files, &limits)?;
    let replay_us = started.elapsed().as_micros();
    let started = Instant::now();
    let bytes = next.encode();
    let digest = hex(&next.digest());
    atomic_publish::publish(Path::new(next_file), &bytes)?;
    let publish_us = started.elapsed().as_micros();
    let audits = block::block_audits(&result);
    println!(
        r#"{{"kind":"verified_public_llama31_bf16_append","registry_sha512":"{registry_pin}","session_sha512":"{session}","prefix_sha512":"{prefix_pin}","position":{},"input_token":{},"winner":{},"logits_sha512":"{}","blocks":[{audits}],"next_position":{},"next_prefix_sha512":"{digest}","next_prefix_bytes":{},"receipt_bytes":{},"tiles":{},"load_auth_us":{load_us},"replay_us":{replay_us},"publish_us":{publish_us},"interactive_soundness_bits":{},"verified":true}}"#,
        next.position() - 1,
        claim.input_token,
        result.token_id,
        hex(&words_sha512(&result.logits)),
        next.position(),
        bytes.len(),
        files.bytes,
        files.tiles,
        registry.append_interactive_bits()?,
    );
    Ok(())
}
