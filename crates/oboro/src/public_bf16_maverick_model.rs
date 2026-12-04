//! Public active-expert Llama 4 Maverick BF16 singleton replay. The model
//! registry fixes the complete physical checkpoint and the route-specific
//! salted projection roots. During graph replay all router logits are proved
//! and the derived top-one expert is checked before its matrices are used.

mod inventory;
mod layout;
mod registry;
pub use inventory::{MaverickRawInventory, INVENTORY_BYTES};
pub use layout::*;
pub use registry::{MaverickActiveRegistry, RegisteredProjection, MAX_REGISTRY_BYTES};

use crate::public_bf16_maverick::{
    execute_singleton, MaverickSource, NormRole, ProjectionRole, SingletonResult,
};
use crate::public_bf16_model::SingletonReceipts;
use crate::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};
use crate::{OboroError, PcsError, VerifyError};
use oboro_core::{Sha512, WireLimits, M31};
use oboro_ir::llama4_maverick_17b_128e;
use oboro_pcs::{MerkleAuthPath512, SaltedMerkleTree512};

fn invalid(reason: &'static str) -> OboroError {
    VerifyError::InvalidPolicy { reason }.into()
}

impl MaverickActiveRegistry {
    pub fn context(&self, token: u32, slot: u32, offset: u32) -> PublicProjectionContext {
        let mut request = Sha512::new();
        request.update(b"OBORO-llama4-maverick-MoeActiveTouch-singleton-request-v1");
        request.update(&token.to_le_bytes());
        PublicProjectionContext {
            registry_sha512: self.digest(),
            request_sha512: request.finalize(),
            source_slot: slot,
            output_row_offset: offset,
        }
    }
    pub fn verify(
        &self,
        input_token: u32,
        expected_token: u32,
        embedding: &[u16],
        path: &MerkleAuthPath512,
        receipts: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<SingletonResult, OboroError> {
        let model = llama4_maverick_17b_128e();
        if input_token as usize >= model.vocab_size || expected_token as usize >= model.vocab_size {
            return Err(invalid(
                "Maverick request or output token outside vocabulary",
            ));
        }
        if path.leaf_index != input_token as usize || embedding.len() != model.d_model {
            return Err(invalid("wrong Maverick embedding row or width"));
        }
        let cells = embedding
            .iter()
            .map(|&w| M31::new(u32::from(w)))
            .collect::<Vec<_>>();
        SaltedMerkleTree512::verify_opening(
            &self.embedding_root(),
            EMBEDDING_SOURCE_ID,
            model.d_model as u32,
            model.vocab_padded.ilog2(),
            &cells,
            path,
        )
        .map_err(PcsError::from)?;
        let mut source = Replay {
            registry: self,
            embedding,
            input_token,
            next_slot: 0,
            receipts,
            limits,
        };
        let result = execute_singleton(input_token, &mut source)?;
        if source.next_slot != PROJECTION_COUNT || result.experts.as_slice() != self.route() {
            return Err(invalid("incomplete or inconsistent Maverick route replay"));
        }
        source.receipts.finish()?;
        if result.token_id != expected_token {
            return Err(invalid(
                "Maverick serving token differs from verified full-vocabulary argmax",
            ));
        }
        Ok(result)
    }
}

struct Replay<'a, R> {
    registry: &'a MaverickActiveRegistry,
    embedding: &'a [u16],
    input_token: u32,
    next_slot: usize,
    receipts: &'a mut R,
    limits: &'a WireLimits,
}

impl<R: SingletonReceipts> MaverickSource for Replay<'_, R> {
    type Error = OboroError;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
        if token != self.input_token {
            return Err(invalid("wrong authenticated Maverick token"));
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
        if slot != self.next_slot || projection_shape(role)? != (outputs, input.len()) {
            return Err(invalid(
                "Maverick graph projection order or dimensions differ from registry",
            ));
        }
        let mut row = Vec::with_capacity(outputs);
        for tile in self.registry.tiles(role)? {
            let offset = row.len() as u32;
            let bytes = self.receipts.next_tile(slot as u32, offset)?;
            let ctx = self.registry.context(self.input_token, slot as u32, offset);
            row.extend(tile.verify_receipt(&ctx, input, &bytes, self.limits)?);
        }
        self.next_slot += 1;
        Ok(row)
    }
}

#[cfg(test)]
mod tests;
