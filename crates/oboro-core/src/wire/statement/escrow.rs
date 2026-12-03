//! RFC-0004 §6 external escrow commitments for the P-ZK IO descriptor.

use super::{invalid, PrivateRequestIo, WireError, MAX_TOKENS};
use crate::{Redacted, Sha512};

/// Reserved word for each trailing padding slot in a private escrow preimage.
/// Active tokens must exclude this value.
pub const PZK_PAD_WORD: u32 = u32::MAX;

/// Returns the smallest default V1 bucket covering a nonempty active stream.
/// The buckets are 16, 64, 256, …, 1,048,576 tokens.
pub fn bucket_padded_t_act(active_count: usize) -> Result<u32, WireError> {
    if !(1..=MAX_TOKENS as usize).contains(&active_count) {
        return Err(invalid(
            "private IO token count outside the supported range",
        ));
    }
    let mut bucket = 16;
    while bucket < active_count as u32 {
        bucket *= 4;
    }
    Ok(bucket)
}

pub(super) fn validate_bucket(padded_t_act: u32) -> Result<(), WireError> {
    if bucket_padded_t_act(padded_t_act as usize)? != padded_t_act {
        return Err(invalid(
            "private IO length outside the default bucket schedule",
        ));
    }
    Ok(())
}

/// Salted SHA-512 commitment to one request's ordered stream of active token IDs.
///
/// The preimage concatenates the ASCII domain `OBORO-PZK-IO-V1:`, the 32-byte
/// session ID, the little-endian u16 request index, the little-endian u32 public
/// bucket, the 64-byte escrow salt, and exactly that many little-endian u32 words.
/// Active IDs occupy the prefix and [`PZK_PAD_WORD`] fills the suffix. The escrow
/// holder tracks the prompt/completion boundary separately.
pub struct IoCommitmentV1;

impl IoCommitmentV1 {
    /// Validates the request index, active token count, and reserved padding word.
    /// Returns the canonical bucket so a prover can check inputs before drawing a salt.
    pub fn validate_input(request_index: u16, active_tokens: &[u32]) -> Result<u32, WireError> {
        if request_index >= 64 {
            return Err(invalid(
                "private IO request index outside the supported batch",
            ));
        }
        let padded_t_act = bucket_padded_t_act(active_tokens.len())?;
        if active_tokens.contains(&PZK_PAD_WORD) {
            return Err(invalid(
                "private IO active token stream contains the padding word",
            ));
        }
        Ok(padded_t_act)
    }

    /// Computes the public P-ZK descriptor. The caller supplies a fresh secret
    /// salt per request and owns the active tokens, which must exclude the PAD word.
    /// The batch caller enumerates its requests in Section 0 order.
    pub fn commit(
        session_id: &[u8; 32],
        request_index: u16,
        salt_io: &[u8; 64],
        active_tokens: &[u32],
    ) -> Result<PrivateRequestIo, WireError> {
        let padded_t_act = Self::validate_input(request_index, active_tokens)?;
        let mut hash = Sha512::new();
        hash.update(b"OBORO-PZK-IO-V1:");
        hash.update(session_id);
        hash.update(&request_index.to_le_bytes());
        hash.update(&padded_t_act.to_le_bytes());
        hash.update(salt_io);
        let mut word = Redacted::new([0; 4]);
        let padded_tokens = active_tokens
            .iter()
            .copied()
            .chain(core::iter::repeat(PZK_PAD_WORD));
        for token in padded_tokens.take(padded_t_act as usize) {
            *word.expose_secret_mut() = token.to_le_bytes();
            hash.update(word.expose_secret());
        }
        let mut io_commitment = [0; 64];
        hash.finalize_into(&mut io_commitment);
        Ok(PrivateRequestIo {
            io_commitment,
            padded_t_act,
        })
    }

    /// Checks an escrow opening against a public descriptor. Malformed inputs
    /// return an error. A well-formed opening for a different descriptor returns
    /// `Ok(false)`. This client-side check requires the private salt and tokens.
    pub fn verify_preimage(
        expected: &PrivateRequestIo,
        session_id: &[u8; 32],
        request_index: u16,
        salt_io: &[u8; 64],
        active_tokens: &[u32],
    ) -> Result<bool, WireError> {
        validate_bucket(expected.padded_t_act)?;
        let actual = Self::commit(session_id, request_index, salt_io, active_tokens)?;
        let difference = actual
            .io_commitment
            .iter()
            .zip(&expected.io_commitment)
            .fold(0u8, |acc, (a, b)| acc | (a ^ b));
        Ok(actual.padded_t_act == expected.padded_t_act && difference == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_buckets_cover_each_boundary() {
        let mut first = 1;
        for bucket in [16, 64, 256, 1024, 4096, 16_384, 65_536, 262_144, 1_048_576] {
            assert_eq!(bucket_padded_t_act(first), Ok(bucket));
            assert_eq!(bucket_padded_t_act(bucket as usize - 1), Ok(bucket));
            assert_eq!(bucket_padded_t_act(bucket as usize), Ok(bucket));
            first = bucket as usize + 1;
        }
        for n in [0, first, usize::MAX] {
            assert!(bucket_padded_t_act(n).is_err());
        }
    }

    #[test]
    fn padded_and_fully_occupied_preimages_match_reference_sha512() {
        let session = core::array::from_fn(|i| i as u8);
        let salt = core::array::from_fn(|i| i as u8);
        // Independent hashlib.sha512 over the ASCII domain, session, struct.pack("<HI", 1, 16),
        // salt, and struct.pack("<16I", ...) for the 16 canonical token/PAD words.
        for (tokens, hex) in [
            (
                vec![0x0201, 0x10003, 0x1f011],
                concat!(
                    "ee2168c9ee3f1fab5edc38adcf2f1b4baa158df00ad3e3a51c45de36b9dfc97b",
                    "3aa8e29cf46be72df206b72d7da0864793acf95d474b83b6cd4b5bf851324706"
                ),
            ),
            (
                (256..272).collect(),
                concat!(
                    "aa048412b862deaa9f346b3d10f72266455af88af47d0270aa3afbbbd64e0ef6",
                    "9f6cb275b453bdacb5f59a0b8a23a0eb10c203a939b6f4e5e7449d26c4bb43e9"
                ),
            ),
        ] {
            let expected = PrivateRequestIo {
                io_commitment: core::array::from_fn(|i| {
                    u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()
                }),
                padded_t_act: 16,
            };
            assert_eq!(
                IoCommitmentV1::commit(&session, 1, &salt, &tokens),
                Ok(expected.clone())
            );
            assert_eq!(
                IoCommitmentV1::verify_preimage(&expected, &session, 1, &salt, &tokens),
                Ok(true)
            );
        }
    }

    #[test]
    fn opening_binds_context_token_order_digest_and_bucket() {
        let tokens = [9, 0, 7];
        let session = [5; 32];
        let salt = [6; 64];
        let descriptor = IoCommitmentV1::commit(&session, 63, &salt, &tokens).unwrap();
        let check = |expected: &PrivateRequestIo,
                     session: &[u8; 32],
                     b,
                     salt: &[u8; 64],
                     tokens: &[u32]| {
            IoCommitmentV1::verify_preimage(expected, session, b, salt, tokens)
        };
        assert_eq!(check(&descriptor, &[4; 32], 63, &salt, &tokens), Ok(false));
        assert_eq!(check(&descriptor, &session, 62, &salt, &tokens), Ok(false));
        assert_eq!(
            check(&descriptor, &session, 63, &[5; 64], &tokens),
            Ok(false)
        );
        for changed in [&[9, 1, 7][..], &[7, 0, 9], &[9, 0], &[9, 0, 7, 0]] {
            assert_eq!(check(&descriptor, &session, 63, &salt, changed), Ok(false));
        }
        let mut modified = descriptor.clone();
        modified.io_commitment[63] ^= 1;
        assert_eq!(check(&modified, &session, 63, &salt, &tokens), Ok(false));
        modified = descriptor;
        modified.padded_t_act = 64;
        assert_eq!(check(&modified, &session, 63, &salt, &tokens), Ok(false));
        modified.padded_t_act = 32;
        assert!(check(&modified, &session, 63, &salt, &tokens).is_err());
    }

    #[test]
    fn invalid_private_inputs_return_static_diagnostics() {
        assert_eq!(IoCommitmentV1::validate_input(63, &[0; 17]), Ok(64));
        for (index, tokens) in [(0, &[][..]), (0, &[7, PZK_PAD_WORD]), (64, &[7])] {
            let error = IoCommitmentV1::validate_input(index, tokens).unwrap_err();
            assert!(matches!(error, WireError::InvalidRegimeCombination { .. }));
            assert_eq!(
                IoCommitmentV1::commit(&[0; 32], index, &[0; 64], tokens),
                Err(error)
            );
        }
    }
}
