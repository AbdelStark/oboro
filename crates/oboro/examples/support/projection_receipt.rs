use oboro::core::{sha512, Sha512};
use oboro::public_bf16_projection::PublicProjectionContext;

pub(super) fn hex(digest: &[u8; 64]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// This standalone registry has one source at slot zero. A complete model
/// supplies its own registry and request digests, slot and output-row offset.
pub(super) fn standalone_context(anchor: &[u8], activation: &[u16]) -> PublicProjectionContext {
    let mut request = Sha512::new();
    request.update(b"OBORO-standalone-public-projection-input-v1");
    request.update(&(activation.len() as u64).to_le_bytes());
    for w in activation {
        request.update(&w.to_le_bytes());
    }
    PublicProjectionContext {
        registry_sha512: sha512(anchor),
        request_sha512: request.finalize(),
        source_slot: 0,
        output_row_offset: 0,
    }
}
