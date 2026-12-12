//! OS-seeded prover randomness for masks, randomizer tails, and Merkle salts.
//!
//! Each production source starts from 512 fresh OS bits. A 128-bit seed would
//! cap Grover preimage security at 64 bits. Secret byte buffers use the
//! workspace's audited volatile stores in `oboro-zeroize`.
#![cfg_attr(
    not(feature = "deterministic-test-rng"),
    doc = "\n\n```compile_fail\nuse oboro_core::secret::DeterministicTestRng;\n```"
)]
#![cfg_attr(
    feature = "deterministic-test-rng",
    doc = "\n\n```\nuse oboro_core::secret::DeterministicTestRng;\nlet _fixture = DeterministicTestRng::new([7; 64]);\n```"
)]

mod bulk;

use crate::sha512::{ScalarSha512, Sha512Compress};
use crate::{ErrorCode, ExtensionField, OboroErrorCode, Redacted, Sha512, M31, M31_PRIME};
use oboro_zeroize::zeroize_bytes;
use std::{fmt, io};

const BLOCK_BYTES: usize = 64;
const REKEY_BLOCKS: u128 = 16 * 1024 * 1024 / BLOCK_BYTES as u128;
const OUTPUT_DOMAIN: &[u8] = b"oboro:prover-entropy:v1:output";

/// A source failed to supply the required entropy.
#[non_exhaustive]
pub enum EntropyError {
    /// The OS operation failed; its underlying cause is available via `Error::source`.
    OsRngUnavailable { source: io::Error },
}

impl From<io::Error> for EntropyError {
    fn from(source: io::Error) -> Self {
        Self::OsRngUnavailable { source }
    }
}

impl fmt::Display for EntropyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("prover entropy unavailable")
    }
}

impl fmt::Debug for EntropyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OsRngUnavailable { source: <REDACTED> }")
    }
}

impl std::error::Error for EntropyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::OsRngUnavailable { source } => Some(source),
        }
    }
}

impl OboroErrorCode for EntropyError {
    fn code(&self) -> ErrorCode {
        ErrorCode::PRVR_001
    }
}

/// A byte stream for private prover randomness. On error callers must discard the result.
pub trait EntropySource {
    /// Fill the entire destination, propagating acquisition and reseed failures.
    fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError>;
}

// HMAC-SHA-512(key, domain || counter_le128). The key fits in a single pad.
// The deterministic fixture's rollover uses a separate domain.
fn keyed_block(key: &[u8; 64], domain: &[u8], counter: u128, out: &mut [u8; 64]) {
    let mut pad = Redacted::new([0x36; 128]);
    for (p, k) in pad.expose_secret_mut().iter_mut().zip(key) {
        *p ^= k;
    }
    let mut inner = Sha512::new();
    inner.update(pad.expose_secret());
    inner.update(domain);
    inner.update(&counter.to_le_bytes());
    let mut digest = Redacted::new([0; 64]);
    inner.finalize_into(digest.expose_secret_mut());

    for p in pad.expose_secret_mut() {
        *p ^= 0x36 ^ 0x5c;
    }
    let mut outer = Sha512::new();
    outer.update(pad.expose_secret());
    outer.update(digest.expose_secret());
    outer.finalize_into(out);
}

struct CounterStream {
    key: Redacted<[u8; 64]>,
    counter: u128,
    block: Redacted<[u8; BLOCK_BYTES]>,
    offset: usize,
}

impl CounterStream {
    // Allocate before seeding. Moving a source moves only this pointer.
    fn empty() -> Box<Self> {
        Box::new(Self {
            key: Redacted::new([0; 64]),
            counter: 0,
            block: Redacted::new([0; BLOCK_BYTES]),
            offset: BLOCK_BYTES,
        })
    }

    fn fill_with(
        &mut self,
        dst: &mut [u8],
        reseed: impl FnMut(&[u8; 64], &mut [u8; 64]) -> Result<(), EntropyError>,
    ) -> Result<(), EntropyError> {
        self.fill::<ScalarSha512>(dst, reseed, false)
    }

    fn fill<C: Sha512Compress>(
        &mut self,
        dst: &mut [u8],
        mut reseed: impl FnMut(&[u8; 64], &mut [u8; 64]) -> Result<(), EntropyError>,
        parallel: bool,
    ) -> Result<(), EntropyError> {
        if dst.is_empty() {
            return Ok(());
        }
        let mut written = 0;
        loop {
            // Rotate after consuming the last byte under this key, even when
            // that byte ends the request. Failed reseeds leave this barrier set.
            if self.counter == REKEY_BLOCKS && self.offset == BLOCK_BYTES {
                let mut next = Redacted::new([0; 64]);
                if let Err(error) = reseed(self.key.expose_secret(), next.expose_secret_mut()) {
                    zeroize_bytes(dst);
                    return Err(error);
                }
                // Preserve both owners' addresses so the old key is erased
                // here and the staging buffer is erased when its guard drops.
                zeroize_bytes(self.key.expose_secret_mut());
                self.key
                    .expose_secret_mut()
                    .copy_from_slice(next.expose_secret());
                self.counter = 0;
            }
            if written == dst.len() {
                return Ok(());
            }
            if self.offset == BLOCK_BYTES {
                if parallel {
                    let available = (REKEY_BLOCKS - self.counter) as usize * BLOCK_BYTES;
                    let bytes = available.min(dst.len() - written);
                    let count = bytes / bulk::GROUP * bulk::GROUP;
                    if count != 0 {
                        let start = self.counter;
                        self.counter += (count / BLOCK_BYTES) as u128;
                        let out = &mut dst[written..written + count];
                        if let Err(error) = bulk::fill::<C>(self.key.expose_secret(), start, out) {
                            zeroize_bytes(dst);
                            return Err(error.into());
                        }
                        written += count;
                        continue;
                    }
                }
                keyed_block(
                    self.key.expose_secret(),
                    OUTPUT_DOMAIN,
                    self.counter,
                    self.block.expose_secret_mut(),
                );
                self.counter += 1;
                self.offset = 0;
            }
            let count = (BLOCK_BYTES - self.offset).min(dst.len() - written);
            let take = &mut self.block.expose_secret_mut()[self.offset..self.offset + count];
            dst[written..written + count].copy_from_slice(take);
            zeroize_bytes(take);
            self.offset += count;
            written += count;
        }
    }
}

/// Per-epoch HMAC-SHA-512 counter generator, keyed by 64 fresh OS bytes.
/// It replaces the key with 64 fresh OS bytes after every 16 MiB of output.
/// Both the key and any buffered output are scrubbed on drop.
pub struct OsCsprng {
    stream: Box<CounterStream>,
}

impl OsCsprng {
    /// Read a fresh key from the operating system. Unix and macOS use `/dev/urandom`.
    /// Unsupported platforms and entropy acquisition failures return an error.
    pub fn new() -> Result<Self, EntropyError> {
        let mut stream = CounterStream::empty();
        os_seed(stream.key.expose_secret_mut())?;
        Ok(Self { stream })
    }
}

#[cfg(unix)]
fn os_seed(dst: &mut [u8; 64]) -> Result<(), EntropyError> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(dst)?;
    Ok(())
}

#[cfg(not(unix))]
fn os_seed(_: &mut [u8; 64]) -> Result<(), EntropyError> {
    Err(io::Error::from(io::ErrorKind::Unsupported).into())
}

impl EntropySource for OsCsprng {
    fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError> {
        self.stream.fill_with(dst, |_, next| os_seed(next))
    }
}

impl fmt::Debug for OsCsprng {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OsCsprng { <REDACTED> }")
    }
}

/// Reproducible stream for explicit test fixtures.
#[cfg(any(test, feature = "deterministic-test-rng"))]
pub struct DeterministicTestRng {
    stream: Box<CounterStream>,
}

#[cfg(any(test, feature = "deterministic-test-rng"))]
impl DeterministicTestRng {
    /// Construct a reproducible stream from a 64-byte fixture seed.
    pub fn new(mut seed: [u8; 64]) -> Self {
        let mut stream = CounterStream::empty();
        stream.key.expose_secret_mut().copy_from_slice(&seed);
        zeroize_bytes(&mut seed);
        Self { stream }
    }
}

#[cfg(any(test, feature = "deterministic-test-rng"))]
impl EntropySource for DeterministicTestRng {
    fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError> {
        self.stream.fill_with(dst, |old, next| {
            keyed_block(old, b"oboro:test-entropy:v1:rekey", REKEY_BLOCKS, next);
            Ok(())
        })
    }
}

#[cfg(any(test, feature = "deterministic-test-rng"))]
impl fmt::Debug for DeterministicTestRng {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DeterministicTestRng { <REDACTED> }")
    }
}

/// Sample exactly uniformly over M31. The all-ones 31-bit candidate is retried.
pub fn sample_uniform_m31(rng: &mut (impl EntropySource + ?Sized)) -> Result<M31, EntropyError> {
    let mut word = Redacted::new([0; 4]);
    loop {
        rng.fill_bytes(word.expose_secret_mut())?;
        let candidate = u32::from_le_bytes(*word.expose_secret()) & M31_PRIME;
        if let Some(value) = M31::from_canonical_checked(candidate) {
            return Ok(value);
        }
    }
}

/// Sample every tower coefficient independently over M31, in canonical wire order.
pub fn sample_uniform_ext<F: ExtensionField>(
    rng: &mut (impl EntropySource + ?Sized),
) -> Result<F, EntropyError> {
    let mut bytes = Redacted::new([0; 64]);
    let encoded = &mut bytes.expose_secret_mut()[..F::WIRE_BYTES];
    for limb in encoded.chunks_exact_mut(4) {
        limb.copy_from_slice(&sample_uniform_m31(rng)?.value().to_le_bytes());
    }
    Ok(F::read_le_bytes(encoded).expect("canonical limbs of the sealed extension field"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Ext12M31, Ext16M31};
    use std::error::Error;

    struct Words(std::vec::IntoIter<u32>);

    fn expected_block(key: &[u8; 64], counter: u128) -> [u8; 64] {
        let mut block = [0; 64];
        keyed_block(key, OUTPUT_DOMAIN, counter, &mut block);
        block
    }

    impl Words {
        fn from(words: impl IntoIterator<Item = u32>) -> Self {
            Self(words.into_iter().collect::<Vec<_>>().into_iter())
        }
    }

    impl EntropySource for Words {
        fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError> {
            assert_eq!(dst.len(), 4);
            let word = self
                .0
                .next()
                .ok_or(io::ErrorKind::UnexpectedEof)
                .map_err(io::Error::from)?;
            dst.copy_from_slice(&word.to_le_bytes());
            Ok(())
        }
    }

    #[test]
    fn rejection_masks_high_bit_and_preserves_every_valid_endpoint() {
        let mut words = Words::from([0x7fff_ffff, 42, 0xffff_ffff, 0x8000_0000, 0xffff_fffe]);
        assert_eq!(sample_uniform_m31(&mut words).unwrap(), M31::new(42));
        assert_eq!(sample_uniform_m31(&mut words).unwrap(), M31::ZERO);
        assert_eq!(
            sample_uniform_m31(&mut words).unwrap(),
            M31::new(M31_PRIME - 1)
        );
        assert!(sample_uniform_m31(&mut words).is_err());
    }

    #[test]
    fn extension_sampling_draws_independent_limbs_and_propagates_errors() {
        let mut words = Words::from((0..28).flat_map(|x| [M31_PRIME, x]));
        let short = sample_uniform_ext::<Ext12M31>(&mut words).unwrap();
        let long = sample_uniform_ext::<Ext16M31>(&mut words).unwrap();
        assert_eq!(
            short.to_m31_limbs(),
            std::array::from_fn(|i| M31::new(i as u32))
        );
        assert_eq!(
            long.to_m31_limbs(),
            std::array::from_fn(|i| M31::new(12 + i as u32))
        );
        assert!(sample_uniform_ext::<Ext16M31>(&mut Words::from(0..15)).is_err());
    }

    #[test]
    fn error_format_is_redacted_and_preserves_typed_cause() {
        let error = EntropyError::from(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "private_path",
        ));
        for shown in [format!("{error}"), format!("{error:?}")] {
            assert!(!shown.contains("private_path"));
        }
        let io = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(io.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(error.code(), ErrorCode::PRVR_001);
    }

    #[test]
    fn keyed_counter_vector_and_chunk_invariance() {
        let seed = std::array::from_fn(|i| i as u8);
        let mut whole = [0; 257];
        DeterministicTestRng::new(seed)
            .fill_bytes(&mut whole)
            .unwrap();
        // Independently computed with Python hmac.digest(..., "sha512").
        let hex: String = whole[..64].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            concat!(
                "5f6b87d2f85f5e77fd7345541b99177d4d2d33edc11fd4ae774136d17f99de0b",
                "556591e89d0b9f39bf2f362a298611d6c699fee6b374ce2fcb790dce5a9f336d"
            )
        );
        let mut chunked = [0; 257];
        let mut source = DeterministicTestRng::new(seed);
        for dst in chunked.chunks_mut(17) {
            source.fill_bytes(dst).unwrap();
        }
        assert_eq!(whole, chunked);
    }

    #[cfg(unix)]
    #[test]
    fn os_sources_are_independent_and_rekey_at_exactly_16_mib() {
        let mut source = OsCsprng::new().unwrap();
        let mut first = [0; 64];
        let mut second = [0; 64];
        source.fill_bytes(&mut first).unwrap();
        source.fill_bytes(&mut second).unwrap();
        assert_ne!(first, second);
        OsCsprng::new().unwrap().fill_bytes(&mut second).unwrap();
        assert_ne!(first, second);
        assert_eq!(format!("{source:?}"), "OsCsprng { <REDACTED> }");

        // Counter mode allows seeking to the final block of the epoch without
        // allocating or hashing the preceding 16 MiB in every test run.
        let original_key = Redacted::new(*source.stream.key.expose_secret());
        source.stream.counter = (16 * 1024 * 1024 / 64) - 1;
        source.fill_bytes(&mut first[..63]).unwrap();
        assert!(source.stream.key.expose_secret() == original_key.expose_secret());
        source.fill_bytes(&mut first[63..]).unwrap();
        assert!(source.stream.key.expose_secret() != original_key.expose_secret());
        assert_eq!(source.stream.counter, 0);
        assert!(source.stream.block.expose_secret() == &[0; 64]);
    }

    #[cfg(not(unix))]
    #[test]
    fn unsupported_os_returns_a_typed_error() {
        assert_eq!(OsCsprng::new().unwrap_err().code(), ErrorCode::PRVR_001);
    }

    #[cfg(all(unix, not(debug_assertions), not(miri)))]
    #[test]
    fn producing_16_mib_retires_the_os_key_on_the_final_byte() {
        let mut source = OsCsprng::new().unwrap();
        let original_key = Redacted::new(*source.stream.key.expose_secret());
        let mut chunk = Redacted::new([0; 8192]);
        let chunks_per_key = 16 * 1024 * 1024 / chunk.expose_secret().len();
        for _ in 1..chunks_per_key {
            source.fill_bytes(chunk.expose_secret_mut()).unwrap();
            assert!(source.stream.key.expose_secret() == original_key.expose_secret());
        }
        let (prefix, final_byte) = chunk.expose_secret_mut().split_at_mut(8191);
        source.fill_bytes(prefix).unwrap();
        assert!(source.stream.key.expose_secret() == original_key.expose_secret());
        source.fill_bytes(final_byte).unwrap();
        assert!(source.stream.key.expose_secret() != original_key.expose_secret());
        assert_eq!(source.stream.counter, 0);
    }

    #[test]
    fn a_single_request_spanning_two_keys_uses_both_in_order() {
        let mut stream = CounterStream::empty();
        stream.counter = REKEY_BLOCKS - 1;
        let mut both = [0; 128];
        let mut reseeds = 0;
        stream
            .fill_with(&mut both, |_, next| {
                reseeds += 1;
                *next = [2; 64];
                Ok(())
            })
            .unwrap();
        assert_eq!(reseeds, 1);
        assert_eq!(both[..64], expected_block(&[0; 64], REKEY_BLOCKS - 1));
        assert_eq!(both[64..], expected_block(&[2; 64], 0));
    }

    #[test]
    #[cfg(not(miri))]
    fn parallel_groups_match_independent_hmac_across_partials_and_rekey() {
        let mut stream = CounterStream::empty();
        *stream.key.expose_secret_mut() = std::array::from_fn(|i| i as u8);
        stream.counter = REKEY_BLOCKS - 8783;
        let mut output = vec![0; (8783 + 85) * BLOCK_BYTES - 7];
        let mut reseeds = 0;
        let mut rekey = |_: &[u8; 64], next: &mut [u8; 64]| {
            reseeds += 1;
            *next = [2; 64];
            Ok(())
        };
        let (prefix, rest) = output.split_at_mut(13);
        stream
            .fill::<ScalarSha512>(prefix, &mut rekey, true)
            .unwrap();
        stream.fill::<ScalarSha512>(rest, rekey, true).unwrap();
        assert_eq!(reseeds, 1);
        assert_eq!((stream.counter, stream.offset), (85, 57));
        // Python hashlib.sha512 over concatenated hmac.digest(..., "sha512") outputs.
        let digest: String = crate::sha512(&output)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            digest,
            concat!(
                "8ff9d7d626b869a6efffbd4d2497369a3c572b92b0b84338e88830206535479d",
                "21d0af1c9d523e8fb0759b25d5fceee8d10493b440d68e148c89e206fe6aee1a"
            )
        );
    }

    #[test]
    fn bulk_rekey_failure_scrubs_even_at_exact_epoch_end() {
        let mut stream = CounterStream::empty();
        stream.counter = REKEY_BLOCKS - 8;
        let mut dst = [99; 8 * BLOCK_BYTES];
        let fail = |_: &[u8; 64], _: &mut [u8; 64]| {
            Err(io::Error::from(io::ErrorKind::UnexpectedEof).into())
        };
        assert!(stream.fill::<ScalarSha512>(&mut dst, fail, true).is_err());
        assert_eq!(dst, [0; 8 * BLOCK_BYTES]);
        assert_eq!((stream.counter, stream.offset), (REKEY_BLOCKS, BLOCK_BYTES));
        assert!(stream.fill::<ScalarSha512>(&mut dst, fail, true).is_err());
        stream
            .fill::<ScalarSha512>(
                &mut dst,
                |_, next| {
                    *next = [3; 64];
                    Ok(())
                },
                true,
            )
            .unwrap();
        for (i, block) in dst.chunks_exact(BLOCK_BYTES).enumerate() {
            assert_eq!(block, expected_block(&[3; 64], i as u128));
        }
    }

    #[test]
    fn failed_reseed_scrubs_partial_output_and_requires_fresh_entropy() {
        let mut stream = CounterStream::empty();
        stream.counter = REKEY_BLOCKS - 1;
        let mut dst = [99; 65];
        let fail = |_: &[u8; 64], next: &mut [u8; 64]| -> Result<(), EntropyError> {
            next[0] = 77;
            Err(io::Error::from(io::ErrorKind::UnexpectedEof).into())
        };
        assert!(stream.fill_with(&mut dst, fail).is_err());
        assert_eq!(dst, [0; 65]);
        assert_eq!(stream.counter, REKEY_BLOCKS);
        assert_eq!(stream.offset, BLOCK_BYTES);
        assert!(stream.fill_with(&mut dst[..1], fail).is_err());
        stream
            .fill_with(&mut dst[..64], |_, next| {
                *next = [3; 64];
                Ok(())
            })
            .unwrap();
        assert_eq!(dst[..64], expected_block(&[3; 64], 0));
    }
}
