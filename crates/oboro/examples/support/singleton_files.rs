use super::public_files::read_bounded;
use oboro::core::Sha512;
use oboro::pcs::MerkleAuthPath512;
use std::error::Error;
use std::path::Path;

pub(super) type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub(super) fn hex(digest: &[u8; 64]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub(super) fn words_sha512(words: &[u16]) -> [u8; 64] {
    let mut sha = Sha512::new();
    for word in words {
        sha.update(&word.to_le_bytes());
    }
    sha.finalize()
}

pub(super) fn receipt_name(slot: u32, offset: u32) -> String {
    format!("{slot:03}-{offset:06}.obpr")
}

// The fixed model determines the row width and authentication path depth.
pub(super) fn read_embedding_for(
    dir: &Path,
    width: usize,
    vocabulary: usize,
) -> Result<(Vec<u16>, MerkleAuthPath512)> {
    let depth = vocabulary.next_power_of_two().ilog2() as usize;
    let size = 4 + 2 * width + 64 * (1 + depth);
    let bytes = read_bounded(&dir.join("embedding.bin"), size)?;
    decode_embedding(&bytes, width, vocabulary)
}

pub(super) fn decode_embedding(
    bytes: &[u8],
    width: usize,
    vocabulary: usize,
) -> Result<(Vec<u16>, MerkleAuthPath512)> {
    let depth = vocabulary.next_power_of_two().ilog2() as usize;
    if bytes.len() != 4 + 2 * width + 64 * (1 + depth) {
        return Err("incorrect singleton embedding opening extent".into());
    }
    let leaf_index = u32::from_le_bytes(bytes[..4].try_into()?) as usize;
    let end = 4 + 2 * width;
    let words = bytes[4..end]
        .chunks_exact(2)
        .map(|w| u16::from_le_bytes([w[0], w[1]]))
        .collect();
    let path = MerkleAuthPath512 {
        leaf_index,
        salt: bytes[end..end + 64].try_into()?,
        siblings: bytes[end + 64..]
            .chunks_exact(64)
            .map(|s| s.try_into().expect("fixed digest width"))
            .collect(),
    };
    Ok((words, path))
}
