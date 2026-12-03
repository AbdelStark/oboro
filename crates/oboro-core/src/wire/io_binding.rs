//! Serving-bridge commitments to the public request or the client's private IO descriptor.

use super::{
    statement::MAX_TOKENS, CheckedOutputRule, IoCommitmentV1, PrivateRequestIo, WireCursor,
    WireError,
};
use crate::Sha512;

const PUBLIC_DOMAIN: &[u8] = b"OBORO-IO-PPUB-V1:";

/// Session, ordered request slot, and KV history from the independently expected statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicIoContext {
    pub session_id: [u8; 32],
    pub request_index: u16,
    pub trie_edge_id: [u8; 32],
    pub kv_sys_root: [u8; 64],
    pub kv_prev_root: [u8; 64],
    pub kv_next_root: [u8; 64],
}

/// The application fixes the output rule before generation. A public digest binds
/// the claimed IO; proving the checked output decisions requires the inference relation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoCommitmentMode {
    PublicAudit {
        prompt_tokens: Vec<u32>,
        output_tokens: Vec<u32>,
        /// Ordered, distinct zero-based offsets into `output_tokens`.
        checked_positions: Vec<u32>,
        output_rule: CheckedOutputRule,
    },
    /// The client-authorized token-source root and full rule are separate inputs
    /// to the V2 relation. The V1 escrow digest authenticates only the padded words.
    PrivateZk {
        client_io_commitment: [u8; 64],
        padded_t_act: u32,
        token_source_root: [u8; 64],
        output_rule: CheckedOutputRule,
    },
}

fn invalid(reason: &'static str) -> WireError {
    WireError::InvalidRegimeCombination { reason }
}

fn validate_public(
    context: &PublicIoContext,
    prompt_len: usize,
    output_len: usize,
    checked: impl ExactSizeIterator<Item = u32>,
) -> Result<(), WireError> {
    if context.request_index >= 64 {
        return Err(invalid(
            "public IO request index outside the supported batch",
        ));
    }
    let max = MAX_TOKENS as usize;
    if prompt_len > max || output_len > max - prompt_len {
        return Err(invalid(
            "public IO token stream exceeds the per-request bound",
        ));
    }
    if checked.len() == 0 || checked.len() > output_len {
        return Err(invalid("public IO requires checked output positions"));
    }
    let mut seen = vec![0u64; output_len.div_ceil(64)];
    for offset in checked {
        let index = offset as usize;
        if index >= output_len {
            return Err(invalid("checked position outside public output tokens"));
        }
        let bit = 1u64 << (index % 64);
        let word = &mut seen[index / 64];
        if *word & bit != 0 {
            return Err(invalid("duplicate checked public output position"));
        }
        *word |= bit;
    }
    Ok(())
}

// Counts are bounded to 2²⁰ or less before reserving any element storage.
fn word_slice<'a>(cur: &mut WireCursor<'a>, limit: usize) -> Result<&'a [u8], WireError> {
    let count = cur.read_count_bounded(limit, 4)?;
    cur.read_exact(count * 4)
}

fn words(bytes: &[u8]) -> impl ExactSizeIterator<Item = u32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().expect("four-byte public IO word")))
}

impl IoCommitmentMode {
    fn write_public_preimage(
        &self,
        context: &PublicIoContext,
        mut write: impl FnMut(&[u8]),
    ) -> Result<(), WireError> {
        let Self::PublicAudit {
            prompt_tokens,
            output_tokens,
            checked_positions,
            output_rule,
        } = self
        else {
            return Err(invalid("public IO preimage requires PublicAudit"));
        };
        validate_public(
            context,
            prompt_tokens.len(),
            output_tokens.len(),
            checked_positions.iter().copied(),
        )?;
        write(PUBLIC_DOMAIN);
        for words in [prompt_tokens, output_tokens, checked_positions] {
            write(&(words.len() as u32).to_le_bytes());
            for &word in words {
                write(&word.to_le_bytes());
            }
        }
        write(&output_rule.to_bytes());
        write(&context.session_id);
        write(&context.request_index.to_le_bytes());
        write(&context.trie_edge_id);
        write(&context.kv_sys_root);
        write(&context.kv_prev_root);
        write(&context.kv_next_root);
        Ok(())
    }

    /// Returns the canonical per-request P-Pub preimage. After the ASCII domain
    /// come the prompt, output, and checked-offset vectors (u32 LE counts and
    /// words), the complete tagged rule, session ID, u16 LE request index, trie
    /// edge, then the system, previous and next KV roots.
    ///
    /// The combined prompt and output may have at most 2²⁰ tokens. An output
    /// claim requires at least one check. The model profile supplies the
    /// vocabulary bound and the origin of output positions in the inference trace.
    pub fn encode_public_preimage(&self, context: &PublicIoContext) -> Result<Vec<u8>, WireError> {
        let mut bytes = Vec::new();
        self.write_public_preimage(context, |part| bytes.extend_from_slice(part))?;
        Ok(bytes)
    }

    /// Decodes exactly one complete public preimage, preserving the check order.
    pub fn decode_public_preimage(bytes: &[u8]) -> Result<(PublicIoContext, Self), WireError> {
        let mut cur = WireCursor::new(bytes);
        if cur.read_exact(PUBLIC_DOMAIN.len())? != PUBLIC_DOMAIN {
            return Err(invalid("unknown public IO commitment domain"));
        }
        let max = MAX_TOKENS as usize;
        let prompt = word_slice(&mut cur, max)?;
        let output = word_slice(&mut cur, max - prompt.len() / 4)?;
        let positions = word_slice(&mut cur, output.len() / 4)?;
        let output_rule = CheckedOutputRule::decode(&mut cur)?;
        let context = PublicIoContext {
            session_id: cur.read_array()?,
            request_index: cur.read_u16()?,
            trie_edge_id: cur.read_array()?,
            kv_sys_root: cur.read_digest512()?,
            kv_prev_root: cur.read_digest512()?,
            kv_next_root: cur.read_digest512()?,
        };
        cur.ensure_empty(None)?;
        // Check the whole framing and fixed-width suffix before allocating the
        // duplicate-check bitmap or any caller-sized vectors.
        validate_public(
            &context,
            prompt.len() / 4,
            output.len() / 4,
            words(positions),
        )?;
        Ok((
            context,
            Self::PublicAudit {
                prompt_tokens: words(prompt).collect(),
                output_tokens: words(output).collect(),
                checked_positions: words(positions).collect(),
                output_rule,
            },
        ))
    }

    /// Computes SHA-512 incrementally over the canonical public preimage.
    pub fn public_io_digest(&self, context: &PublicIoContext) -> Result<[u8; 64], WireError> {
        let mut hash = Sha512::new();
        self.write_public_preimage(context, |part| hash.update(part))?;
        Ok(hash.finalize())
    }

    /// Checks the client's V1 escrow digest and bucket using the private opening.
    /// The application authenticates the rule and token-source root independently
    /// and checks the V2 token-source opening against the observed request.
    pub fn verify_v1_escrow_preimage(
        &self,
        session_id: &[u8; 32],
        request_index: u16,
        salt_io: &[u8; 64],
        active_tokens: &[u32],
    ) -> Result<bool, WireError> {
        let Self::PrivateZk {
            client_io_commitment,
            padded_t_act,
            ..
        } = self
        else {
            return Err(invalid("V1 escrow preimage requires PrivateZk"));
        };
        let expected = PrivateRequestIo {
            io_commitment: *client_io_commitment,
            padded_t_act: *padded_t_act,
        };
        IoCommitmentV1::verify_preimage(
            &expected,
            session_id,
            request_index,
            salt_io,
            active_tokens,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> PublicIoContext {
        PublicIoContext {
            session_id: [1; 32],
            request_index: 63,
            trie_edge_id: [2; 32],
            kv_sys_root: [3; 64],
            kv_prev_root: [4; 64],
            kv_next_root: [5; 64],
        }
    }

    fn public(checked_positions: Vec<u32>, output_rule: CheckedOutputRule) -> IoCommitmentMode {
        IoCommitmentMode::PublicAudit {
            prompt_tokens: vec![11, 12],
            output_tokens: vec![13, 14, 15],
            checked_positions,
            output_rule,
        }
    }

    #[test]
    fn public_digest_binds_complete_stream_check_order_rule_and_lineage() {
        let context = context();
        let inverse = |seed, top_p, temperature| CheckedOutputRule::CanonicalInverseCdf {
            sampling_seed: [seed; 32],
            top_p_q16: top_p,
            temperature_q16: temperature,
        };
        let rule = inverse(7, 100, 200);
        let request = public(vec![2, 0], rule);
        let digest = request.public_io_digest(&context).unwrap();
        for alternate_rule in [
            CheckedOutputRule::GreedyArgmaxLowestIndex,
            inverse(8, 100, 200),
            inverse(7, 101, 200),
            inverse(7, 100, 201),
        ] {
            assert_ne!(
                public(vec![2, 0], alternate_rule)
                    .public_io_digest(&context)
                    .unwrap(),
                digest
            );
        }
        assert_ne!(
            public(vec![0, 2], rule).public_io_digest(&context).unwrap(),
            digest
        );
        for (prompt_tokens, output_tokens) in [
            (vec![10, 12], vec![13, 14, 15]), // changed prompt
            (vec![11, 12], vec![13, 42, 15]), // changed unchecked output
            (vec![11, 12], vec![13, 14, 42]), // changed checked output
            (vec![11], vec![12, 13, 14, 15]), // same stream, different boundary
        ] {
            let other = IoCommitmentMode::PublicAudit {
                prompt_tokens,
                output_tokens,
                checked_positions: vec![2, 0],
                output_rule: rule,
            };
            assert_ne!(other.public_io_digest(&context).unwrap(), digest);
        }
        for update in [
            (|c: &mut PublicIoContext| c.session_id[0] ^= 1) as fn(&mut PublicIoContext),
            |c| c.request_index -= 1,
            |c| c.trie_edge_id[0] ^= 1,
            |c| c.kv_sys_root[0] ^= 1,
            |c| c.kv_prev_root[0] ^= 1,
            |c| c.kv_next_root[0] ^= 1,
        ] {
            let mut other = context.clone();
            update(&mut other);
            assert_ne!(request.public_io_digest(&other).unwrap(), digest);
        }
    }

    #[test]
    fn rejects_invalid_counts_offsets_indices_and_public_framing() {
        let context = context();
        let rule = CheckedOutputRule::GreedyArgmaxLowestIndex;
        let max = MAX_TOKENS as usize;
        assert!(validate_public(&context, max - 1, 1, [0].into_iter()).is_ok());
        assert!(validate_public(&context, max, 1, [0].into_iter()).is_err());
        assert!(validate_public(&context, usize::MAX, 1, [0].into_iter()).is_err());
        for checked in [vec![], vec![0, 0], vec![3], vec![u32::MAX]] {
            assert!(public(checked, rule)
                .encode_public_preimage(&context)
                .is_err());
        }
        let request = public(vec![2, 0], rule);
        let mut bad_ctx = context.clone();
        bad_ctx.request_index = 64;
        assert!(request.public_io_digest(&bad_ctx).is_err());
        let mut bytes = request.encode_public_preimage(&context).unwrap();
        for end in 0..bytes.len() {
            assert!(IoCommitmentMode::decode_public_preimage(&bytes[..end]).is_err());
        }
        bytes.push(0);
        assert_eq!(
            IoCommitmentMode::decode_public_preimage(&bytes).unwrap_err(),
            WireError::TrailingPayloadBytes { remaining: 1 }
        );
        bytes.pop();
        let first = PUBLIC_DOMAIN.len();
        let checks = first + 12 + 16 + 4; // two prompt words, three output words, count
        bytes[checks..checks + 4].copy_from_slice(&0u32.to_le_bytes());
        assert!(IoCommitmentMode::decode_public_preimage(&bytes).is_err());
        bytes[..first].fill(0);
        assert!(IoCommitmentMode::decode_public_preimage(&bytes).is_err());
        let mut large = PUBLIC_DOMAIN.to_vec();
        large.extend_from_slice(&1u32.to_le_bytes());
        large.extend_from_slice(&11u32.to_le_bytes());
        large.extend_from_slice(&MAX_TOKENS.to_le_bytes());
        assert_eq!(
            IoCommitmentMode::decode_public_preimage(&large).unwrap_err(),
            WireError::VectorLengthExceeded {
                declared: max,
                max_allowed: max - 1
            }
        );
    }

    #[test]
    fn private_v1_check_delegates_to_escrow_and_leaves_v2_inputs_separate() {
        let session = [7; 32];
        let salt = [8; 64];
        let tokens = [10, 11, 12];
        let descriptor = IoCommitmentV1::commit(&session, 1, &salt, &tokens).unwrap();
        let rule = CheckedOutputRule::GreedyArgmaxLowestIndex;
        let private = |root, output_rule| IoCommitmentMode::PrivateZk {
            client_io_commitment: descriptor.io_commitment,
            padded_t_act: descriptor.padded_t_act,
            token_source_root: [root; 64],
            output_rule,
        };
        let request = private(1, rule);
        assert!(request
            .verify_v1_escrow_preimage(&session, 1, &salt, &tokens)
            .unwrap());
        for (session, index, salt, tokens) in [
            ([6; 32], 1, salt, tokens),
            (session, 0, salt, tokens),
            (session, 1, [6; 64], tokens),
            (session, 1, salt, [10, 12, 11]),
        ] {
            assert!(!request
                .verify_v1_escrow_preimage(&session, index, &salt, &tokens)
                .unwrap());
        }
        let other_v2 = private(
            2,
            CheckedOutputRule::CanonicalInverseCdf {
                sampling_seed: [0; 32],
                top_p_q16: 0,
                temperature_q16: 0,
            },
        );
        assert_ne!(request, other_v2);
        assert!(other_v2
            .verify_v1_escrow_preimage(&session, 1, &salt, &tokens)
            .unwrap());
        assert!(request.public_io_digest(&context()).is_err());
        assert!(public(vec![0], rule)
            .verify_v1_escrow_preimage(&session, 1, &salt, &tokens)
            .is_err());
    }
}
