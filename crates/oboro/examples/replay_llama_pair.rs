//! CPU-only replay of a public two-token causal prefill against a pinned registry.
#[path = "support/llama_append_receiver.rs"]
mod append;
#[path = "support/append_files.rs"]
mod append_files;
#[path = "support/atomic_publish.rs"]
mod atomic_publish;
#[path = "support/llama_block_receiver.rs"]
mod block;
#[path = "support/public_files.rs"]
mod public_files;
#[path = "support/reply_parts.rs"]
mod reply_parts;
#[path = "support/sha512_pin.rs"]
mod sha512_pin;
#[path = "support/singleton_files.rs"]
mod singleton_files;
#[path = "support/singleton_receipts.rs"]
mod singleton_receipts;

use oboro::core::WireLimits;
use oboro::public_bf16_model::{ModelRegistry, MAX_REGISTRY_BYTES, PROJECTION_COUNT};
use public_files::read_bounded;
use singleton_files::{hex, read_embedding_for, words_sha512, Result};
use singleton_receipts::ReceiptFiles;
use std::path::Path;

// Transport accepts exactly the three top-level entries and both position
// directories. ReceiptFiles checks the individual filenames during replay.
fn check_directory(dir: &Path, expected: &[(&str, bool)]) -> Result<()> {
    let mut count = 0;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if !expected.iter().any(|&(name, is_dir)| {
            entry.file_name() == name
                && if is_dir {
                    kind.is_dir()
                } else {
                    kind.is_file()
                }
        }) {
            return Err("unexpected public pair package entry".into());
        }
        count += 1;
    }
    if count != expected.len() {
        return Err("incomplete public pair package".into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let Some((command, rest)) = args.split_first() {
        if command == "greedy-reply" {
            return block::greedy_reply(rest);
        }
        if command == "reply-group" {
            return block::reply_group(rest);
        }
        if matches!(
            command.as_str(),
            "reply" | "reply-parts" | "reply-indexed-parts"
        ) {
            return block::reply(rest, command);
        }
        if command == "generation" {
            return block::generation(rest, false);
        }
        if command == "generation-checkpoints" {
            return block::generation(rest, true);
        }
        if command == "append" {
            return append::run(rest);
        }
        if command == "block" {
            return block::run(rest, block::Format::Scalar);
        }
        if command == "block-joint" {
            return block::run(rest, block::Format::Joint);
        }
    }
    let [dir, pin, a, b, expected] = args.as_slice() else {
        return Err("expected PUBLIC REGISTRY_SHA512 TOKEN_0 TOKEN_1 EXPECTED_FINAL".into());
    };
    let tokens = [a.parse()?, b.parse()?];
    let expected = expected.parse()?;
    let dir = Path::new(dir);
    check_directory(dir, &[("registry.bin", false), ("0", true), ("1", true)])?;
    let dirs = [dir.join("0"), dir.join("1")];
    for pos in &dirs {
        check_directory(pos, &[("embedding.bin", false), ("receipts", true)])?;
    }
    let bytes = read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)?;
    let registry = ModelRegistry::decode(&bytes, sha512_pin::parse_digest(pin)?)?;
    let model = oboro::llama3_1_8b();
    let [first, second] = dirs
        .each_ref()
        .map(|pos| read_embedding_for(pos, model.d_model, model.vocab_size));
    let (a, path_a) = first?;
    let (b, path_b) = second?;
    let limits = WireLimits::default();
    let mut receipts = dirs.map(|dir| ReceiptFiles {
        dir: dir.join("receipts"),
        tiles: 0,
        bytes: 0,
        cap: limits.max_obp_bytes,
    });
    let results = registry.verify_pair(
        tokens,
        expected,
        [(&a, &path_a), (&b, &path_b)],
        &mut receipts,
        &limits,
    )?;
    let [logit_a, logit_b] = results.each_ref().map(|r| hex(&words_sha512(&r.logits)));
    println!(
        r#"{{"schema_version":1,"kind":"verified_public_llama31_bf16_pair","registry_sha512":"{pin}","input_tokens":{tokens:?},"token_id":{expected},"winners":{:?},"blocks_per_position":{:?},"projections_per_position":{PROJECTION_COUNT},"tiles_per_position":{:?},"receipt_bytes_per_position":{:?},"logits_per_position":{:?},"logits_sha512":["{logit_a}","{logit_b}"],"interactive_soundness_bits":{},"verified":true}}"#,
        results.each_ref().map(|r| r.token_id),
        results.each_ref().map(|r| r.blocks.len()),
        receipts.each_ref().map(|f| f.tiles),
        receipts.each_ref().map(|f| f.bytes),
        results.each_ref().map(|r| r.logits.len()),
        registry.pair_interactive_bits()?,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn checkpoint_publication_accepts_identical_retries_and_preserves_a_conflicting_head() {
        let parent =
            std::env::temp_dir().join(format!("oboro-append-retry-{}", std::process::id()));
        fs::create_dir(&parent).unwrap();
        let path = parent.join("8.bin");
        atomic_publish::publish(&path, b"authenticated A").unwrap();
        atomic_publish::publish(&path, b"authenticated A").unwrap();
        assert!(atomic_publish::publish(&path, b"authenticated B").is_err());
        assert_eq!(fs::read(&path).unwrap(), b"authenticated A");
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn both_canonical_position_directories_are_required() {
        let dir = std::env::temp_dir().join(format!("oboro-pair-package-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("registry.bin"), []).unwrap();
        fs::create_dir(dir.join("0")).unwrap();
        let layout = [("0", true), ("1", true), ("registry.bin", false)];
        assert!(check_directory(&dir, &layout).is_err());
        fs::write(dir.join("1"), []).unwrap();
        assert!(check_directory(&dir, &layout).is_err());
        fs::remove_file(dir.join("1")).unwrap();
        fs::create_dir(dir.join("1")).unwrap();
        check_directory(&dir, &layout).unwrap();
        fs::create_dir(dir.join("2")).unwrap();
        assert!(check_directory(&dir, &layout).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
