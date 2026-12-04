use crate::public_files::read_bounded;
use crate::sha512_pin::parse_digest;
use crate::singleton_files::Result;
use oboro::public_bf16_model::{
    AppendClaim, ModelRegistry, VerifiedPrefix, MAX_PREFIX_BYTES, MAX_REGISTRY_BYTES,
};
use std::path::Path;

pub(super) fn load(
    dir: &Path,
    registry_pin: &str,
    session: &str,
    prefix_pin: &str,
    position: &str,
    winner: &str,
    logits: &str,
) -> Result<(ModelRegistry, VerifiedPrefix, AppendClaim)> {
    let registry = ModelRegistry::decode(
        &read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        parse_digest(registry_pin)?,
    )?;
    let prefix = registry.restore_prefix(
        &read_bounded(&dir.join("prefix.bin"), MAX_PREFIX_BYTES)?,
        parse_digest(prefix_pin)?,
        parse_digest(session)?,
        0,
        position.parse()?,
    )?;
    let claim = AppendClaim {
        input_token: prefix.next_token(),
        expected_token: winner.parse()?,
        logits_sha512: parse_digest(logits)?,
    };
    Ok((registry, prefix, claim))
}
