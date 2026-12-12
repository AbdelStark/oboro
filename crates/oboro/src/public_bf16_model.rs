//! Public proof replay of the fixed Llama 3.1 8B Instruct singleton and two-token graphs.
//! An independent registrar authenticates salted roots against the pinned raw
//! checkpoint. The verifier pins the complete registry's SHA-512, checks each
//! embedding path and checks each projection receipt at its graph-supplied input.
//! All BF16 operands and receipts in this profile are public.

mod append;
mod block;
mod block_joint;
mod generation;
mod layout;
mod pair;
mod registry;
mod reply;
mod succinct_session;
use crate::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};
use crate::public_bf16_singleton::{
    execute_singleton, NormRole, ProjectionRole, SingletonResult, SingletonShape, SingletonSource,
};
use crate::{OboroError, PcsError, VerifyError};
pub use append::{AppendClaim, VerifiedPrefix, MAX_PREFIX_BYTES};
pub use block::{BlockInputs, MAX_BLOCK_INPUT_BYTES};
pub use block_joint::{JointBlockFiles, JointTileBytes};
pub use generation::{GenerationRequest, MAX_GENERATION_REQUEST_BYTES};
pub use layout::*;
use oboro_core::{Sha512, WireLimits, M31};
use oboro_pcs::{MerkleAuthPath512, SaltedMerkleTree512};
pub use pair::pair_request_sha512;
pub(crate) use registry::charge_registered_tiles;
pub use registry::{ModelRegistry, MAX_REGISTRY_BYTES};
pub use reply::{
    ReplyPrefix, ReplyRequest, SessionReply, MAX_REPLY_PREFIX_BYTES, MAX_REPLY_REQUEST_BYTES,
    REPLY_GROUP_POSITIONS,
};
pub use succinct_session::{SuccinctTileOpening, SuccinctTileOpenings};

fn invalid(reason: &'static str) -> OboroError {
    VerifyError::InvalidPolicy { reason }.into()
}

fn model_shape() -> Result<SingletonShape, OboroError> {
    Ok(SingletonShape::from_blueprint(&crate::llama3_1_8b())?)
}

/// Request for a single input token, batch one, position zero, empty KV cache.
pub fn request_sha512(input_token: u32) -> [u8; 64] {
    let mut hash = Sha512::new();
    hash.update(b"OBORO-llama31-singleton-request-v1");
    hash.update(&input_token.to_le_bytes());
    hash.finalize()
}

/// Sequential source of bounded OBPR frames. The enclosing reader checks its
/// length before allocating a frame and checks physical EOF in `finish`.
pub trait SingletonReceipts {
    fn next_tile(&mut self, slot: u32, offset: u32) -> Result<Vec<u8>, OboroError>;

    /// Sources with indexed extents should enforce this tighter bound before allocation.
    fn next_bounded_tile(
        &mut self,
        slot: u32,
        offset: u32,
        cap: usize,
    ) -> Result<Vec<u8>, OboroError> {
        let bytes = self.next_tile(slot, offset)?;
        if bytes.len() > cap {
            return Err(invalid("tile exceeds its expected extent"));
        }
        Ok(bytes)
    }

    fn finish(&mut self) -> Result<(), OboroError>;
}

impl ModelRegistry {
    pub fn context(&self, input_token: u32, slot: u32, offset: u32) -> PublicProjectionContext {
        self.projection_context(request_sha512(input_token), slot, offset)
    }

    fn projection_context(
        &self,
        request_sha512: [u8; 64],
        slot: u32,
        offset: u32,
    ) -> PublicProjectionContext {
        PublicProjectionContext {
            registry_sha512: self.digest(),
            request_sha512,
            source_slot: slot,
            output_row_offset: offset,
        }
    }

    fn registered_tile_context(
        &self,
        request_sha512: [u8; 64],
        slot: u32,
        offset: u32,
    ) -> Result<PublicProjectionContext, OboroError> {
        let mut start = 0;
        for tile in self.tiles(projection_role(slot as usize)?)? {
            if offset as usize == start {
                return Ok(self.projection_context(request_sha512, slot, offset));
            }
            start += tile.rows;
        }
        Err(invalid("invalid registered projection tile offset"))
    }

    fn check_embedding(
        &self,
        shape: &SingletonShape,
        token: u32,
        embedding: &[u16],
        path: &MerkleAuthPath512,
    ) -> Result<(), OboroError> {
        if token as usize >= shape.vocabulary_size
            || path.leaf_index != token as usize
            || embedding.len() != shape.width
        {
            return Err(invalid("embedding path does not match requested token row"));
        }
        let cells = embedding
            .iter()
            .map(|&word| M31::new(u32::from(word)))
            .collect::<Vec<_>>();
        SaltedMerkleTree512::verify_opening(
            &self.embedding_root(),
            EMBEDDING_SOURCE_ID,
            shape.width as u32,
            shape.vocabulary_size.next_power_of_two().ilog2(),
            &cells,
            path,
        )
        .map_err(PcsError::from)?;
        Ok(())
    }

    /// Check every layer and every output logit, and compare the resulting
    /// lowest-index finite argmax with the independent serving response.
    pub fn verify(
        &self,
        input_token: u32,
        expected_token: u32,
        embedding: &[u16],
        path: &MerkleAuthPath512,
        receipts: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<SingletonResult, OboroError> {
        let shape = model_shape()?;
        if expected_token as usize >= shape.vocabulary_size {
            return Err(invalid("expected output token outside vocabulary"));
        }
        self.check_embedding(&shape, input_token, embedding, path)?;
        let mut replay = Replay {
            registry: self,
            next_slot: 0,
            input_token,
            request_sha512: request_sha512(input_token),
            embedding,
            receipts,
            limits,
        };
        let result = execute_singleton(&shape, input_token, EPSILON_BITS, &mut replay)?;
        replay.finish()?;
        check_served_token(&result, expected_token)?;
        Ok(result)
    }
}

fn check_served_token(result: &SingletonResult, expected_token: u32) -> Result<(), OboroError> {
    if result.token_id != expected_token {
        return Err(invalid(
            "serving token differs from verified full-vocabulary argmax",
        ));
    }
    Ok(())
}

struct Replay<'a, R> {
    registry: &'a ModelRegistry,
    next_slot: usize,
    input_token: u32,
    request_sha512: [u8; 64],
    embedding: &'a [u16],
    receipts: &'a mut R,
    limits: &'a WireLimits,
}

impl<R: SingletonReceipts> Replay<'_, R> {
    fn finish(&mut self) -> Result<(), OboroError> {
        if self.next_slot != PROJECTION_COUNT {
            return Err(invalid("incomplete registered Llama projection sequence"));
        }
        self.receipts.finish()
    }
}

impl<R: SingletonReceipts> SingletonSource for Replay<'_, R> {
    type Error = OboroError;

    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
        if token != self.input_token {
            return Err(invalid("graph requested a different embedding token"));
        }
        Ok(self.embedding.to_vec())
    }

    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>, Self::Error> {
        Ok(self.registry.gamma(role)?.to_vec())
    }

    fn project(
        &mut self,
        role: ProjectionRole,
        input: &[u16],
        outputs: usize,
    ) -> Result<Vec<u16>, Self::Error> {
        let slot = projection_slot(role)?;
        if slot != self.next_slot {
            return Err(invalid("unexpected registered Llama projection role"));
        }
        let slot = slot as u32;
        if projection_shape(role)? != (outputs, input.len()) {
            return Err(invalid("graph dimensions disagree with registered model"));
        }
        let mut row = Vec::with_capacity(outputs);
        for tile in self.registry.tiles(role)? {
            let offset = row.len() as u32;
            let receipt = self.receipts.next_tile(slot, offset)?;
            let ctx = self
                .registry
                .projection_context(self.request_sha512, slot, offset);
            row.extend(tile.verify_receipt(&ctx, input, &receipt, self.limits)?);
        }
        self.next_slot += 1;
        Ok(row)
    }
}
