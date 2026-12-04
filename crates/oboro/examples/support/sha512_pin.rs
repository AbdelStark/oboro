pub(super) fn parse_digest(value: &str) -> Result<[u8; 64], Box<dyn std::error::Error>> {
    if value.len() != 128
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("expected 128 lowercase SHA-512 hex digits".into());
    }
    let mut digest = [0; 64];
    for (i, b) in digest.iter_mut().enumerate() {
        *b = u8::from_str_radix(&value[2 * i..2 * i + 2], 16)?;
    }
    Ok(digest)
}
