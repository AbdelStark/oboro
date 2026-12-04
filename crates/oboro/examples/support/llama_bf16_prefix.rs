use super::hex;
use oboro::core::{secret::OsCsprng, sha512};
use oboro::cuda::GpuKernelBackend;
use oboro::ir::llama3_1_8b;
use oboro::prover::certify::{Llama31Bf16Checkpoint, PublicEmbeddingRow};
use oboro::public_bf16_prefix::Bf16PrefixAnchor;
use oboro::public_bf16_projection::Bf16ProjectionAnchor;
use std::error::Error;
use std::path::PathBuf;

// Verified against revision 4699cc75b550f9c6f3173fb80f4703b62d946aa5.
const EMBEDDING_SHA512: &str = "8be107a65dcd6d657a5ed37fc8c185d224e64f131634e255fcc9665f695ef5212bb183f639dba362fc593b33e0a0abe319a9bb186b0a2ad99df0f1dd534abb25";
const GAMMA_SHA512: &str = "ba8c02a3f6f36fab538fb7e37fcae81429ea211ff77fa4d78598b277e8066cf0e5513b34a0317b624c4e6e3b4a1aae483a3f9231e9ce4cd6d7a46d0c975a0fed";
const EPSILON_BITS: u32 = 0x3727c5ac; // binary32 encoding of the model's 1e-5
const EMBEDDING_ID: u32 = 4;

pub(super) struct PublicRequest {
    pub tokens: Vec<u32>,
    pub position: usize,
}

impl PublicRequest {
    pub fn parse(tokens: &str, position: &str) -> Result<Self, Box<dyn Error>> {
        let tokens: Vec<u32> = tokens
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let position = position.parse()?;
        let vocab = llama3_1_8b().vocab_size;
        if position >= tokens.len() || tokens.iter().any(|&t| t as usize >= vocab) {
            return Err("invalid selected position or vocabulary ID".into());
        }
        Ok(Self { tokens, position })
    }

    pub fn register(
        &self,
        shards: &[PathBuf],
        query: Bf16ProjectionAnchor,
        backend: &dyn GpuKernelBackend,
        entropy: &mut OsCsprng,
    ) -> Result<(Bf16PrefixAnchor, PublicEmbeddingRow, Vec<u16>), Box<dyn Error>> {
        let mut checkpoint = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
        let embedding = checkpoint.register_public_embedding_row(
            EMBEDDING_ID,
            self.tokens[self.position] as usize,
            backend,
            entropy,
        )?;
        if hex(&embedding.raw_sha512) != EMBEDDING_SHA512 {
            return Err("embedding tensor differs from pinned checkpoint".into());
        }
        let mut raw = Vec::new();
        checkpoint.stream_tensor("model.layers.0.input_layernorm.weight", |bytes| {
            raw.extend_from_slice(bytes);
            Ok(())
        })?;
        let gamma_sha512 = sha512(&raw);
        if raw.len() != 2 * llama3_1_8b().d_model || hex(&gamma_sha512) != GAMMA_SHA512 {
            return Err("first RMSNorm weight differs from pinned checkpoint".into());
        }
        let gamma = raw
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        let anchor = Bf16PrefixAnchor {
            embedding_source_id: EMBEDDING_ID,
            embedding_root: embedding.root,
            vocabulary_size: llama3_1_8b().vocab_size as u32,
            gamma_sha512,
            epsilon_bits: EPSILON_BITS,
            query,
        };
        Ok((anchor, embedding, gamma))
    }
}
