//! One public token's layer-zero embedding, input RMSNorm, and pre-RoPE Q projection.
//! The caller registers the three weight roles together for the intended checkpoint.
//! The selected token determines the embedding. Equal token IDs give the same
//! local computation at any position before positional rotation and attention.

use crate::public_bf16_projection::{Bf16ProjectionAnchor, PublicBf16Projection};
use crate::{OboroError, PcsError};
use oboro_core::{Ext16M31, Sha512, M31};
use oboro_ir::native_fp::{verify_public_bf16_rmsnorm, MAX_NATIVE_DOT_LEN};
use oboro_pcs::interlevel::PublicRecursiveProof;
use oboro_pcs::{wire::VerifyError, MerkleAuthPath512, SaltedMerkleTree512};

/// Independently registered layer-zero sources. The embedding commitment has
/// one leaf per token ID, padded to a power of two, with one M31 cell per raw
/// BF16 word in hidden-coordinate order. Input RMSNorm gamma is identified by
/// the SHA-512 digest of its complete contiguous little-endian BF16 vector.
#[derive(Clone, Debug)]
pub struct Bf16PrefixAnchor {
    pub embedding_source_id: u32,
    pub embedding_root: [u8; 64],
    pub vocabulary_size: u32,
    pub gamma_sha512: [u8; 64],
    pub epsilon_bits: u32,
    pub query: Bf16ProjectionAnchor,
}

/// Clear intermediate rows and the projection receipt. A single normalized
/// slice supplies both the checked RMSNorm output and the projection input.
pub struct PublicBf16PrefixProof<'a> {
    pub embedding: &'a [u16],
    pub embedding_path: &'a MerkleAuthPath512,
    pub gamma: &'a [u16],
    pub normalized: &'a [u16],
    pub pair_sums: &'a [i32],
    pub projection: &'a PublicRecursiveProof<Ext16M31>,
}

impl Bf16PrefixAnchor {
    /// Verify the selected public position and each Q output in row order.
    /// The caller supplies the input request, selected position and expected
    /// serving output independently of the receipt.
    pub fn verify(
        &self,
        tokens: &[u32],
        position: usize,
        output_bits: &[u16],
        proof: &PublicBf16PrefixProof<'_>,
    ) -> Result<(), OboroError> {
        let &selected = tokens.get(position).ok_or(VerifyError::InvalidPolicy {
            reason: "selected token position is outside the public request",
        })?;
        if tokens.iter().any(|&token| token >= self.vocabulary_size)
            || proof.embedding_path.leaf_index != selected as usize
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "expected a physical embedding row for the selected token",
            }
            .into());
        }
        let width = self.query.k;
        if !(1..=MAX_NATIVE_DOT_LEN).contains(&width)
            || self.query.rows != width
            || self.query.source_ids.first() == Some(&self.embedding_source_id)
            || proof.embedding.len() != width
            || proof.gamma.len() != width
            || proof.normalized.len() != width
            || output_bits.len() != self.query.rows
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "inconsistent layer-zero source roles or row dimensions",
            }
            .into());
        }

        // selected < vocabulary_size, so the subtraction is defined. The
        // padded depth includes all public vocabulary entries, including the
        // one-leaf case where the authentication path is empty.
        let depth = u32::BITS - (self.vocabulary_size - 1).leading_zeros();
        let column: Vec<_> = proof
            .embedding
            .iter()
            .map(|&word| M31::new(u32::from(word)))
            .collect();
        SaltedMerkleTree512::verify_opening(
            &self.embedding_root,
            self.embedding_source_id,
            width as u32,
            depth,
            &column,
            proof.embedding_path,
        )
        .map_err(PcsError::from)?;

        let mut digest = Sha512::new();
        for word in proof.gamma {
            digest.update(&word.to_le_bytes());
        }
        if digest.finalize() != self.gamma_sha512 {
            return Err(VerifyError::HeaderMismatchWithStatement.into());
        }
        verify_public_bf16_rmsnorm(
            proof.embedding,
            proof.gamma,
            self.epsilon_bits,
            proof.normalized,
        )?;
        PublicBf16Projection {
            anchor: &self.query,
            activation: proof.normalized,
            output_bits,
            pair_sums: proof.pair_sums,
        }
        .verify(proof.projection)
    }
}
