//! CPU-only replay of a public active-expert Maverick singleton.
#[path = "support/public_files.rs"]
mod public_files;
#[path = "support/singleton_files.rs"]
mod singleton_files;
#[path = "support/singleton_receipts.rs"]
mod singleton_receipts;
use oboro::core::{sha512, WireLimits};
use oboro::public_bf16_maverick_model::{
    MaverickActiveRegistry, MAX_REGISTRY_BYTES, PROJECTION_COUNT,
};
use public_files::read_bounded;
use singleton_files::{hex, read_embedding_for, words_sha512, Result};
use singleton_receipts::ReceiptFiles;
use std::path::PathBuf;

#[path = "support/sha512_pin.rs"]
mod sha512_pin;
use sha512_pin::parse_digest;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [dir, registry_pin, inventory_pin, token, claimed] = args.as_slice() else {
        return Err("expected public directory, pinned registry SHA-512, pinned raw inventory SHA-512, input token and claimed output token".into());
    };
    let dir = PathBuf::from(dir);
    let bytes = read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)?;
    let registry = MaverickActiveRegistry::decode(
        &bytes,
        parse_digest(registry_pin)?,
        parse_digest(inventory_pin)?,
    )?;
    let model = oboro::ir::llama4_maverick_17b_128e();
    let (row, path) = read_embedding_for(&dir, model.d_model, model.vocab_size)?;
    let limits = WireLimits::default();
    let mut files = ReceiptFiles {
        dir: dir.join("receipts"),
        tiles: 0,
        bytes: 0,
        cap: limits.max_obp_bytes,
    };
    let token: u32 = token.parse()?;
    let result = registry.verify(token, claimed.parse()?, &row, &path, &mut files, &limits)?;
    println!(
        r#"{{"schema_version":1,"kind":"verified_public_maverick_bf16_singleton","moe_mode":"MoeActiveTouch","registry_sha512":"{}","inventory_sha512":"{inventory_pin}","input_token":{token},"token_id":{},"blocks":{},"projections":{PROJECTION_COUNT},"tiles":{},"receipt_bytes":{},"experts":{:?},"logits":{},"logits_sha512":"{}","trace_sha512":"{}","interactive_soundness_bits":{},"verified":true}}"#,
        hex(&sha512(&bytes)),
        result.token_id,
        result.blocks.len(),
        files.tiles,
        files.bytes,
        result.experts,
        result.logits.len(),
        hex(&words_sha512(&result.logits)),
        hex(&result.trace_sha512),
        registry.interactive_bits()
    );
    Ok(())
}
