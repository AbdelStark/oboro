//! Two-token causal prefill. Each position opens the same registered model
//! under a distinct request digest and consumes its own ordered receipt stream.

use super::*;
use crate::public_bf16_singleton::execute_pair;

/// SHA-512 of the fixed pair domain, the two ordered LE32 input tokens, and
/// a one-byte position. Both positions bind the complete public request.
pub fn pair_request_sha512(tokens: [u32; 2], position: usize) -> Result<[u8; 64], OboroError> {
    let vocabulary = crate::llama3_1_8b().vocab_size;
    if position >= 2 || tokens.iter().any(|&t| t as usize >= vocabulary) {
        return Err(invalid("invalid public two-token request or position"));
    }
    let mut sha = Sha512::new();
    sha.update(b"OBORO-llama31-two-token-prefill-request-v1");
    for token in tokens {
        sha.update(&token.to_le_bytes());
    }
    sha.update(&[position as u8]);
    Ok(sha.finalize())
}

impl ModelRegistry {
    pub fn pair_context(
        &self,
        tokens: [u32; 2],
        position: usize,
        slot: u32,
        offset: u32,
    ) -> Result<PublicProjectionContext, OboroError> {
        Ok(self.projection_context(pair_request_sha512(tokens, position)?, slot, offset))
    }

    /// Replay both positions with the authenticated first position's K/V
    /// available to the second. Compare the second full-vocabulary argmax
    /// with the independently supplied final token.
    pub fn verify_pair(
        &self,
        tokens: [u32; 2],
        expected_final: u32,
        embeddings: [(&[u16], &MerkleAuthPath512); 2],
        receipts: &mut [impl SingletonReceipts; 2],
        limits: &WireLimits,
    ) -> Result<[SingletonResult; 2], OboroError> {
        let shape = model_shape()?;
        if expected_final as usize >= shape.vocabulary_size {
            return Err(invalid("expected output token outside vocabulary"));
        }
        self.pair_interactive_bits()?;
        let [first_receipts, second_receipts] = receipts;
        let replay = |position: usize, stream| -> Result<_, OboroError> {
            let (embedding, path) = embeddings[position];
            self.check_embedding(&shape, tokens[position], embedding, path)?;
            Ok(Replay {
                registry: self,
                next_slot: 0,
                input_token: tokens[position],
                request_sha512: pair_request_sha512(tokens, position)?,
                embedding,
                receipts: stream,
                limits,
            })
        };
        let mut first = replay(0, first_receipts)?;
        let mut second = replay(1, second_receipts)?;
        let results = execute_pair(&shape, tokens, EPSILON_BITS, &mut first, &mut second)?;
        first.finish()?;
        second.finish()?;
        check_served_token(&results[1], expected_final)?;
        Ok(results)
    }
}
