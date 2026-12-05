//! Public, verifier-authorized K/V checkpoints for the fixed 32-position Llama 3.1 graph.
//! The caller retains the current digest, epoch, session and next absolute position outside
//! the package. Advancing that pin atomically is the caller's responsibility.
use super::*;
use crate::public_bf16_singleton::{write_words, CausalSequence};
use oboro_core::{sha512, transcript::round_error_up, WireCursor};
use oboro_pcs::udr::require_policy3_security;

const HEADER: &[u8; 8] = b"OBKV\x01\0\0\0";
const FIXED_BYTES: usize = 8 + 4 * 4 + 4 * 64;
pub(super) const KV_BYTES_PER_POSITION: usize = 32 * 2 * 1024 * 2;
const fn encoded_len(positions: usize) -> usize {
    FIXED_BYTES + positions * (4 + KV_BYTES_PER_POSITION)
}
pub const MAX_PREFIX_BYTES: usize = encoded_len(32);

/// The input must equal the predecessor's greedy winner. Both expected fields
/// come from the verifier's independent serving-output authorization.
#[derive(Clone, Copy)]
pub struct AppendClaim {
    pub input_token: u32,
    pub expected_token: u32,
    pub logits_sha512: [u8; 64],
}

impl AppendClaim {
    /// Compare the actual full vocabulary and its greedy decision to the serving pins.
    pub fn check_output(&self, result: &SingletonResult) -> Result<(), OboroError> {
        check_served_token(result, self.expected_token)?;
        if result.logits.len() != crate::llama3_1_8b().vocab_size {
            return Err(invalid("wrong append vocabulary length"));
        }
        let mut h = Sha512::new();
        write_words(&mut h, &result.logits);
        if h.finalize() != self.logits_sha512 {
            return Err(invalid(
                "verified append vocabulary differs from independent pin",
            ));
        }
        Ok(())
    }
}

/// Only returned after complete graph verification or restoration under an
/// independently authorized digest. Contains the public rotated K and raw V.
pub struct VerifiedPrefix {
    graph: CausalSequence,
    registry: [u8; 64],
    session: [u8; 64],
    parent: [u8; 64],
    base_positions: usize,
    winner: u32,
    logits: [u8; 64],
    digest: [u8; 64],
}

impl VerifiedPrefix {
    pub fn position(&self) -> usize {
        self.graph.tokens().len()
    }
    pub fn next_token(&self) -> u32 {
        self.winner
    }
    pub fn digest(&self) -> [u8; 64] {
        self.digest
    }

    /// OBKV v1: epoch, next position, initial exported length and last winner
    /// (LE32), then registry, session, predecessor and last logits SHA-512.
    /// The ordered LE32 input tokens precede layer-major, position-major K/V.
    pub fn encode(&self) -> Vec<u8> {
        let n = self.position();
        let mut bytes = Vec::with_capacity(encoded_len(n));
        bytes.extend(HEADER);
        for x in [0, n as u32, self.base_positions as u32, self.winner] {
            bytes.extend(x.to_le_bytes());
        }
        for h in [&self.registry, &self.session, &self.parent, &self.logits] {
            bytes.extend(h);
        }
        for token in self.graph.tokens() {
            bytes.extend(token.to_le_bytes());
        }
        self.graph.encode_kv(&mut bytes);
        bytes
    }

    fn seal(mut self) -> Self {
        self.digest = sha512(&self.encode());
        self
    }

    fn append_digest(
        &self,
        registry: [u8; 64],
        claim: AppendClaim,
    ) -> Result<[u8; 64], OboroError> {
        if self.registry != registry
            || self.position() >= 32
            || claim.input_token != self.winner
            || claim.expected_token as usize >= crate::llama3_1_8b().vocab_size
        {
            return Err(invalid(
                "wrong append predecessor, position or greedy token",
            ));
        }
        let mut h = Sha512::new();
        h.update(b"OBORO-llama31-public-kv-append-v1");
        h.update(&self.registry);
        h.update(&self.session);
        h.update(&0u32.to_le_bytes());
        h.update(&self.digest);
        h.update(&(self.position() as u32).to_le_bytes());
        h.update(&claim.input_token.to_le_bytes());
        h.update(&claim.expected_token.to_le_bytes());
        h.update(&claim.logits_sha512);
        Ok(h.finalize())
    }
}

impl ModelRegistry {
    /// Reserve one complete 32-position joint generation and 32 adaptive
    /// full-model scalar appends, regardless of the actual exported length.
    pub fn append_interactive_bits(&self) -> Result<f64, OboroError> {
        let joint = self.joint_error(32, PROJECTION_COUNT)?;
        // Multiplication by this power of two is exact at the admitted magnitudes.
        let error = round_error_up(joint + 32.0 * self.interactive_error);
        require_policy3_security(error).map_err(VerifyError::from)?;
        Ok(-error.log2())
    }

    /// Export only after every projection, layer, full vocabulary digest, and greedy
    /// feedback link in the entire supplied generation have been checked.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_generation_prefixes(
        &self,
        request: &GenerationRequest,
        expected_winners: &[u32],
        expected_logits_sha512: &[[u8; 64]],
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
        session: [u8; 64],
        positions: &[usize],
    ) -> Result<(Vec<SingletonResult>, Vec<VerifiedPrefix>), OboroError> {
        if positions.is_empty()
            || positions.len() > 2
            || positions
                .iter()
                .any(|&p| !matches!(p, 8 | 16) || p > request.inputs().len())
            || positions.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(invalid(
                "unsupported or unordered checkpoint export positions",
            ));
        }
        self.append_interactive_bits()?;
        let (results, graph) = self.generation_graph(
            request,
            expected_winners,
            expected_logits_sha512,
            embeddings,
            source,
            limits,
        )?;
        let mut h = Sha512::new();
        h.update(b"OBORO-llama31-public-kv-origin-v1");
        h.update(&self.digest());
        h.update(&session);
        h.update(&request.digest());
        for (winner, logits) in expected_winners.iter().zip(expected_logits_sha512) {
            h.update(&winner.to_le_bytes());
            h.update(logits);
        }
        let parent = h.finalize();
        let mut prefixes = Vec::with_capacity(positions.len());
        for &n in positions {
            prefixes.push(
                VerifiedPrefix {
                    graph: graph.prefix(n)?,
                    registry: self.digest(),
                    session,
                    parent,
                    base_positions: n,
                    winner: results[n - 1].token_id,
                    logits: expected_logits_sha512[n - 1],
                    digest: [0; 64],
                }
                .seal(),
            );
        }
        Ok((results, prefixes))
    }

    /// Restore a bounded exact checkpoint only under the caller's current head pin.
    pub fn restore_prefix(
        &self,
        bytes: &[u8],
        pin: [u8; 64],
        session: [u8; 64],
        epoch: u32,
        position: usize,
    ) -> Result<VerifiedPrefix, OboroError> {
        if epoch != 0
            || !(8..=32).contains(&position)
            || bytes.len() != encoded_len(position)
            || sha512(bytes) != pin
        {
            return Err(invalid("wrong checkpoint authorization or size"));
        }
        let mut r = WireCursor::new(bytes);
        if r.read_exact(8)? != HEADER
            || r.read_u32()? != epoch
            || r.read_u32()? as usize != position
        {
            return Err(invalid("wrong checkpoint version, epoch or position"));
        }
        let base_positions = r.read_u32()? as usize;
        let winner = r.read_u32()?;
        let shape = model_shape()?;
        if !matches!(base_positions, 8 | 16)
            || base_positions > position
            || winner as usize >= shape.vocabulary_size
            || r.read_digest512()? != self.digest()
            || r.read_digest512()? != session
        {
            return Err(invalid(
                "wrong checkpoint model, session, length or greedy decision",
            ));
        }
        self.append_interactive_bits()?;
        let parent = r.read_digest512()?;
        let logits = r.read_digest512()?;
        let tokens = (0..position)
            .map(|_| r.read_u32())
            .collect::<Result<Vec<_>, _>>()?;
        if tokens[..2] != [128000, 9906] {
            return Err(invalid("wrong checkpoint prompt"));
        }
        let bytes = r.read_exact(KV_BYTES_PER_POSITION * position)?;
        r.ensure_empty(None)?;
        let graph = CausalSequence::from_prefix(&shape, EPSILON_BITS, tokens, bytes)?;
        Ok(VerifiedPrefix {
            graph,
            registry: self.digest(),
            session,
            parent,
            base_positions,
            winner,
            logits,
            digest: pin,
        })
    }

    pub fn append_context(
        &self,
        prefix: &VerifiedPrefix,
        claim: AppendClaim,
        slot: u32,
        offset: u32,
    ) -> Result<PublicProjectionContext, OboroError> {
        let request = prefix.append_digest(self.digest(), claim)?;
        self.registered_tile_context(request, slot, offset)
    }

    /// Consume the previous state. No successor escapes until the complete receipt
    /// stream, graph result and independently pinned full logits all agree.
    pub fn verify_append(
        &self,
        mut prefix: VerifiedPrefix,
        claim: AppendClaim,
        embedding: &[u16],
        path: &MerkleAuthPath512,
        receipts: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<(SingletonResult, VerifiedPrefix), OboroError> {
        let request_sha512 = prefix.append_digest(self.digest(), claim)?;
        self.append_interactive_bits()?;
        self.check_embedding(&model_shape()?, claim.input_token, embedding, path)?;
        let mut replay = Replay {
            registry: self,
            next_slot: 0,
            input_token: claim.input_token,
            request_sha512,
            embedding,
            receipts,
            limits,
        };
        let result = prefix.graph.append(claim.input_token, &mut replay)?;
        replay.finish()?;
        claim.check_output(&result)?;
        prefix.parent = prefix.digest;
        prefix.winner = result.token_id;
        prefix.logits = claim.logits_sha512;
        Ok((result, prefix.seal()))
    }
}
