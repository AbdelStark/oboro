//! Two-pass verification of the public joint projection cohorts. Every projection is authenticated over
//! provisional public inputs, which must match the later causal execution.
use super::*;
use crate::public_bf16_singleton::{execute_first_block, BlockAudit, CausalSequence};

type AcceptedGeneration = (Vec<SingletonResult>, CausalSequence);
use oboro_core::transcript::round_error_up;
use oboro_pcs::udr::require_policy3_security;

/// Verified byte counts for one OBPR v2 opening. The remaining 80 bytes
/// are its fixed 16-byte header and 64-byte context digest.
pub struct JointTileBytes {
    pub slot: u32,
    pub row_offset: u32,
    pub served: usize,
    pub diagonals: usize,
    pub recursive_body: usize,
}

/// Bounded source for a joint block. Each slot contains one complete
/// activation per position, followed by its registered OBPR v2 row tiles.
/// As with scalar receipts, the reader must reject any surplus package files.
pub trait JointBlockFiles: SingletonReceipts {
    fn activations(
        &mut self,
        slot: u32,
        positions: usize,
        width: usize,
    ) -> Result<Vec<Vec<u16>>, OboroError>;

    /// A tile can verify before its provisional input is accepted by the graph.
    fn verified_frame(&mut self, _bytes: JointTileBytes) {}

    /// Fill a fixed-size buffer with the served words during causal replay.
    /// The verifier binds the result to the earlier, fully opened claims.
    fn reread_reply_words(
        &mut self,
        slot: u32,
        offset: u32,
        layout: &crate::public_bf16_projection::ReplyWordLayout,
        output: &mut [u8],
    ) -> Result<(), OboroError> {
        let bytes = self.next_tile(slot, offset)?;
        layout.read_from(std::io::Cursor::new(&bytes), 0, bytes.len() as u64, output)
    }
}

pub(super) struct VerifiedProjection {
    pub(super) role: ProjectionRole,
    pub(super) input: Vec<u16>,
    pub(super) output: Vec<u16>,
}

impl VerifiedProjection {
    fn consume(
        self,
        role: ProjectionRole,
        graph_input: &[u16],
        outputs: usize,
    ) -> Result<Vec<u16>, OboroError> {
        if self.role != role || self.input != graph_input || self.output.len() != outputs {
            return Err(invalid(
                "joint activation differs from its graph predecessor",
            ));
        }
        Ok(self.output)
    }
}

struct PositionReplay<'a> {
    registry: &'a ModelRegistry,
    embedding: Option<(u32, &'a [u16])>,
    projections: std::vec::IntoIter<VerifiedProjection>,
}

impl SingletonSource for PositionReplay<'_> {
    type Error = OboroError;

    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
        match self.embedding {
            Some((expected, words)) if token == expected => Ok(words.to_vec()),
            _ => Err(invalid("missing joint graph embedding or unexpected token")),
        }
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
        let row = self
            .projections
            .next()
            .ok_or_else(|| invalid("missing joint graph role"))?;
        row.consume(role, input, outputs)
    }
    fn completed_block(&mut self, _: &BlockAudit) -> Result<(), Self::Error> {
        if self.embedding.is_none() && self.projections.len() != 0 {
            return Err(invalid("unconsumed joint graph projection"));
        }
        Ok(())
    }
}

impl BlockInputs {
    /// A v2 cohort binds the entire OBBI digest at its registered slot and
    /// output offset. Individual positions are ordered inside the tile.
    pub fn joint_context(
        &self,
        registry: &ModelRegistry,
        slot: u32,
        offset: u32,
    ) -> Result<PublicProjectionContext, OboroError> {
        if slot >= 7 {
            return Err(invalid("projection is outside layer zero"));
        }
        Ok(registry.projection_context(self.digest, slot, offset))
    }
}

impl ModelRegistry {
    /// Upward-rounded union bound over the complete registered layer-zero
    /// inventory, reserving all 38 possible BF16 activation digits per tile.
    pub fn first_block_joint_interactive_bits(&self, positions: usize) -> Result<f64, OboroError> {
        self.joint_interactive_bits(positions, 7)
    }

    fn joint_interactive_bits(&self, positions: usize, slots: usize) -> Result<f64, OboroError> {
        let error = self.joint_error(positions, slots)?;
        require_policy3_security(error).map_err(VerifyError::from)?;
        Ok(-error.log2())
    }

    pub(super) fn joint_error(&self, positions: usize, slots: usize) -> Result<f64, OboroError> {
        if !(1..=32).contains(&positions) {
            return Err(invalid("invalid joint block position count"));
        }
        let mut error = 0.0;
        for slot in 0..slots {
            for tile in self.tiles(projection_role(slot)?)? {
                error = round_error_up(error + tile.joint_interactive_error(positions)?);
            }
        }
        Ok(error)
    }

    /// Check every joint tile, then consume its exact rows at the matching
    /// graph role/position. Return audits only after all exit residuals match.
    pub fn verify_first_block_joint(
        &self,
        inputs: &BlockInputs,
        expected_residuals: [u8; 64],
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
    ) -> Result<Vec<BlockAudit>, OboroError> {
        let positions = inputs.tokens().len();
        self.first_block_joint_interactive_bits(positions)?;
        let graph = self.verify_joint_roles(inputs.digest, positions, 7, source, limits)?;
        let mut verified = graph.into_iter().enumerate();
        let results = execute_first_block(
            &model_shape()?,
            inputs.tokens(),
            EPSILON_BITS,
            &inputs.rows,
            |position| {
                let (index, rows) = verified
                    .next()
                    .ok_or_else(|| invalid("missing joint position"))?;
                if index != position {
                    return Err(invalid("unexpected joint position"));
                }
                Ok(PositionReplay {
                    registry: self,
                    embedding: None,
                    projections: rows.into_iter(),
                })
            },
        )?;
        block::check_residuals(results, positions, expected_residuals)
    }
    /// Upward-rounded whole-model bound for the fixed 8/32-position generation cohorts.
    pub fn generation_interactive_bits(&self, positions: usize) -> Result<f64, OboroError> {
        if !matches!(positions, 8 | 32) {
            return Err(invalid("unsupported generation cohort"));
        }
        self.joint_interactive_bits(positions, PROJECTION_COUNT)
    }

    /// Check the independently authorized logits and winners at every position
    /// and all greedy append links, including the final reply word.
    pub fn verify_generation(
        &self,
        request: &GenerationRequest,
        expected_winners: &[u32],
        expected_logits_sha512: &[[u8; 64]],
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
    ) -> Result<Vec<SingletonResult>, OboroError> {
        self.generation_graph(
            request,
            expected_winners,
            expected_logits_sha512,
            embeddings,
            source,
            limits,
        )
        .map(|(results, _)| results)
    }

    /// Verify the public token-only statement. The caller constructs the request from
    /// its own ordered prompt and claimed reply. Every full vocabulary head is
    /// computed from authenticated projections, then its actual argmax drives feedback.
    pub fn verify_greedy_reply(
        &self,
        request: &GenerationRequest,
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
    ) -> Result<Vec<SingletonResult>, OboroError> {
        self.replay_generation(request, embeddings, source, limits, None)
            .map(|(results, _)| results)
    }

    pub(super) fn generation_graph(
        &self,
        request: &GenerationRequest,
        expected_winners: &[u32],
        expected_logits_sha512: &[[u8; 64]],
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
    ) -> Result<AcceptedGeneration, OboroError> {
        self.replay_generation(
            request,
            embeddings,
            source,
            limits,
            Some((expected_winners, expected_logits_sha512)),
        )
    }

    fn replay_generation(
        &self,
        request: &GenerationRequest,
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
        serving_pins: Option<(&[u32], &[[u8; 64]])>,
    ) -> Result<AcceptedGeneration, OboroError> {
        let tokens = request.inputs();
        let positions = tokens.len();
        if positions > usize::from(limits.max_batch_size)
            || embeddings.len() != positions
            || serving_pins.is_some_and(|(_, logits)| logits.len() != positions)
        {
            return Err(invalid(
                "incomplete generation authorization or embedding set",
            ));
        }
        if let Some((winners, _)) = serving_pins {
            request.check_expected_winners(winners)?;
        }
        self.generation_interactive_bits(positions)?;
        let mut graph = CausalSequence::new(&model_shape()?, EPSILON_BITS)?;
        let results = self.append_joint_cohort(
            request.cohort_digest(self.digest()),
            &mut graph,
            tokens,
            embeddings,
            source,
            limits,
            |p, result| match serving_pins {
                Some((winners, logits)) => request.check_result(p, result, winners[p], logits[p]),
                None => request.check_feedback(p, result.token_id),
            },
        )?;
        Ok((results, graph))
    }

    /// Authenticate one joint cohort under `digest`, then append its positions to
    /// `graph` in order. `check` sees each result before the next position starts.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_joint_cohort(
        &self,
        digest: [u8; 64],
        graph: &mut CausalSequence,
        tokens: &[u32],
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
        check: impl FnMut(usize, &SingletonResult) -> Result<(), OboroError>,
    ) -> Result<Vec<SingletonResult>, OboroError> {
        if tokens.len() != embeddings.len() {
            return Err(invalid("incomplete cohort embedding set"));
        }
        let shape = model_shape()?;
        for (&token, (embedding, path)) in tokens.iter().zip(embeddings) {
            self.check_embedding(&shape, token, embedding, path)?;
        }
        let rows =
            self.verify_joint_roles(digest, tokens.len(), PROJECTION_COUNT, source, limits)?;
        self.append_verified(graph, tokens, embeddings, rows, check)
    }

    /// Append positions whose projections are authenticated over provisional inputs.
    /// The graph consumes each input only if it equals its own causal predecessor.
    pub(super) fn append_verified(
        &self,
        graph: &mut CausalSequence,
        tokens: &[u32],
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        rows: Vec<Vec<VerifiedProjection>>,
        mut check: impl FnMut(usize, &SingletonResult) -> Result<(), OboroError>,
    ) -> Result<Vec<SingletonResult>, OboroError> {
        let mut results = Vec::with_capacity(tokens.len());
        for (p, projections) in rows.into_iter().enumerate() {
            let mut replay = PositionReplay {
                registry: self,
                embedding: Some((tokens[p], &embeddings[p].0)),
                projections: projections.into_iter(),
            };
            let result = graph.append(tokens[p], &mut replay)?;
            if replay.projections.len() != 0 {
                return Err(invalid("unconsumed generation projection"));
            }
            check(p, &result)?;
            results.push(result);
        }
        Ok(results)
    }

    pub(super) fn append_reply_group(
        &self,
        graph: &mut CausalSequence,
        tokens: &[u32],
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        rows: Vec<Vec<VerifiedProjection>>,
        mut check: impl FnMut(usize, &SingletonResult) -> Result<(), OboroError>,
    ) -> Result<Vec<SingletonResult>, OboroError> {
        let workers = if cfg!(feature = "parallel-reply") {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
        } else {
            1
        };
        if workers == 1 || tokens.len() < 2 {
            return self.append_verified(graph, tokens, embeddings, rows, check);
        }
        if rows.len() != tokens.len() || embeddings.len() != tokens.len() {
            return Err(invalid("incomplete reply graph position group"));
        }
        let mut sources: Vec<_> = rows
            .into_iter()
            .zip(tokens)
            .zip(embeddings)
            .map(|((row, token), (embedding, _))| PositionReplay {
                registry: self,
                embedding: Some((*token, embedding)),
                projections: row.into_iter(),
            })
            .collect();
        graph.append_opened_group(
            tokens,
            &mut sources,
            |source, layer| {
                let role = |r| {
                    let slot = projection_slot(r)?;
                    let row = source
                        .projections
                        .as_slice()
                        .get(slot)
                        .ok_or_else(|| invalid("missing opened key or value"))?;
                    if row.role != r {
                        return Err(invalid("misordered opened key or value"));
                    }
                    Ok(row.output.as_slice())
                };
                Ok((
                    role(ProjectionRole::Key(layer))?,
                    role(ProjectionRole::Value(layer))?,
                ))
            },
            workers,
            |p, source, result| {
                if source.projections.len() != 0 {
                    return Err(invalid("unconsumed generation projection"));
                }
                check(p, result)
            },
        )
    }

    fn verify_joint_roles(
        &self,
        request_sha512: [u8; 64],
        positions: usize,
        slots: usize,
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
    ) -> Result<Vec<Vec<VerifiedProjection>>, OboroError> {
        let mut graph: Vec<Vec<VerifiedProjection>> =
            (0..positions).map(|_| Vec::with_capacity(slots)).collect();
        for slot in 0..slots {
            let role = projection_role(slot)?;
            let (rows, width) = projection_shape(role)?;
            let slot = slot as u32;
            let activations = source.activations(slot, positions, width)?;
            if activations.len() != positions || activations.iter().any(|a| a.len() != width) {
                return Err(invalid("wrong joint activation rows or width"));
            }
            let mut outputs: Vec<Vec<u16>> =
                (0..positions).map(|_| Vec::with_capacity(rows)).collect();
            let mut offset = 0;
            for tile in self.tiles(role)? {
                let context = self.projection_context(request_sha512, slot, offset as u32);
                let bytes = source.next_tile(slot, offset as u32)?;
                let verified = tile.verify_joint_receipt(&context, &activations, &bytes, limits)?;
                if verified.len() != positions || verified.iter().any(|r| r.len() != tile.rows) {
                    return Err(invalid("wrong joint output extent"));
                }
                let prefix = tile.joint_receipt_prefix_bytes(&activations)?;
                let served = tile.rows * positions * 2;
                let diagonals = prefix
                    .checked_sub(80 + served)
                    .ok_or_else(|| invalid("invalid joint numerical extent"))?;
                let recursive_body = bytes
                    .len()
                    .checked_sub(prefix)
                    .ok_or_else(|| invalid("invalid joint frame extent"))?;
                source.verified_frame(JointTileBytes {
                    slot,
                    row_offset: offset as u32,
                    served,
                    diagonals,
                    recursive_body,
                });
                for (row, words) in outputs.iter_mut().zip(verified) {
                    row.extend(words);
                }
                offset += tile.rows;
            }
            if offset != rows {
                return Err(invalid("incomplete joint tile coverage"));
            }
            for ((p, input), output) in graph.iter_mut().zip(activations).zip(outputs) {
                p.push(VerifiedProjection {
                    role,
                    input,
                    output,
                });
            }
        }
        source.finish()?;
        Ok(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_replay_consumes_the_exact_role_input_and_output_extent() {
        let q = ProjectionRole::Query(0);
        let row = || VerifiedProjection {
            role: q,
            input: vec![0x3f80, 0x8000],
            output: vec![0x4000],
        };
        assert_eq!(row().consume(q, &[0x3f80, 0x8000], 1).unwrap(), [0x4000]);
        assert!(row().consume(q, &[0x3f80, 0x0000], 1).is_err());
        assert!(row()
            .consume(ProjectionRole::Key(0), &[0x3f80, 0x8000], 1)
            .is_err());
        assert!(row().consume(q, &[0x3f80, 0x8000], 2).is_err());
    }
}
