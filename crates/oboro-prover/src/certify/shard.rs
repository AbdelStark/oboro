use super::{scratch_bytes, ShardError, MAX_CHUNK_BYTES};
use oboro_core::Sha512;
use oboro_pcs::wire::manifest::CodewordShardEntry;
use std::io::{ErrorKind, Read, Seek, SeekFrom};

/// Check the exact Section 2 byte range on an already-open host shard.
///
/// The caller authorizes the handle, source association, range and expected
/// checksum independently. The verifier's manifest digest excludes Section 2.
/// This function checks the record checksum against `trusted_checksum`, seeks
/// the supplied handle directly, and hashes exactly `byte_len` bytes using at
/// most 64 KiB of read buffer. It never resolves the record's URI.
///
/// Success describes only the bytes observed during this read. A mutable
/// backing can change during or after the check. Using bytes later requires
/// immutable storage or authenticating the bytes used by the consumer.
/// The input cursor advances during the check and carries no authentication.
pub fn verify_shard_range<R: Read + Seek + ?Sized>(
    input: &mut R,
    record: &CodewordShardEntry,
    trusted_checksum: &[u8; 64],
) -> Result<(), ShardError> {
    if record.byte_len == 0 || record.byte_offset.checked_add(record.byte_len).is_none() {
        return Err(ShardError::Io(ErrorKind::InvalidInput));
    }
    if &record.sha512_checksum != trusted_checksum {
        return Err(ShardError::ShardChecksumMismatch);
    }
    let capacity = record.byte_len.min(MAX_CHUNK_BYTES as u64) as usize;
    let mut buffer = scratch_bytes(capacity)?;
    hash_blocks(input, record, trusted_checksum, &mut buffer, |_| {})
}

/// The observer and whole-shard hash consume exactly the same bytes. An index
/// built by the observer is usable only after the final digest comparison.
pub(super) fn hash_blocks<R: Read + Seek + ?Sized>(
    input: &mut R,
    record: &CodewordShardEntry,
    trusted_checksum: &[u8; 64],
    buffer: &mut [u8],
    mut observe: impl FnMut(&[u8]),
) -> Result<(), ShardError> {
    let position = input.seek(SeekFrom::Start(record.byte_offset))?;
    if position != record.byte_offset {
        return Err(ShardError::Io(ErrorKind::InvalidData));
    }
    let mut remaining = record.byte_len;
    let capacity = buffer.len();
    let mut hash = Sha512::new();
    while remaining > 0 {
        let count = remaining.min(capacity as u64) as usize;
        input.read_exact(&mut buffer[..count])?;
        hash.update(&buffer[..count]);
        observe(&buffer[..count]);
        remaining -= count as u64;
    }
    if &hash.finalize() != trusted_checksum {
        return Err(ShardError::ShardChecksumMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
