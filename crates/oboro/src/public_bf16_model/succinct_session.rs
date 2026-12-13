//! Stage A two-pass succinct session verifier for Llama 3.1 8B (`OBRY` v2 + `OBRS` v2/v6 +
//! `OBPO` v3, RFC-0015 and RFC-0017–0020), eliminating per-output `OBPC` diagonal frames from session receipts.
//!
//! - **Pass 1 (Causal graph replay)**: Streams canonical `OBRY` v2 served BF16 outputs per
//!   `(reply, group, slot, tile)` with zero diagonal decoding, pins each frame's 4-run SHA-512
//!   digest (`obry_v2_frame_digest`), checks embeddings, shared projection inputs, and greedy
//!   token feedback across every group boundary.
//! - **Pass 2 (Succinct tile authentication)**: Walks all registered projection tiles, verifies
//!   every cohort's `OBRY` v2 digest against Pass-1 pins (blocking TOCTOU frame swaps), enforces
//!   the session-wide Policy 3 (`<= 2^-360`) union bound across all tiles, and verifies each
//!   tile's compact opening pair.

use super::*;
use crate::public_bf16_projection::obry_packed::{decode_obry_v2, obry_v2_frame_digest};
use crate::public_bf16_projection::succinct::windowed::{split_windowed_opening, WindowedBudget};
use crate::public_bf16_projection::succinct::{
    succinct_projection_interactive_error, SuccinctVerifyCohort,
};
use crate::public_bf16_projection::MAX_SESSION_REPLIES;
use crate::public_bf16_singleton::{ReplaySequence, ReplaySource};
use oboro_core::transcript::round_error_up;
use oboro_pcs::udr::require_policy3_security;
use oboro_pcs::LigeritoLevelSpec;

/// One registered tile's succinct Stage A opening pair (`OBRS` v2 + `OBPO` v3) and witness PCS
/// geometry for an entire session.
#[derive(Clone, Debug)]
pub struct SuccinctTileOpening {
    pub obrs: Vec<u8>,
    pub obpo: Vec<u8>,
    pub wit_levels: Vec<LigeritoLevelSpec>,
    pub wit_source_ids: Vec<u32>,
}

/// Sequential source of Stage A per-tile succinct openings (`OBRS` v2 + `OBPO` v3).
pub trait SuccinctTileOpenings {
    fn next_tile_opening(
        &mut self,
        slot: u32,
        offset: u32,
    ) -> Result<SuccinctTileOpening, OboroError>;
    fn finish(&mut self) -> Result<(), OboroError>;
}

impl ModelRegistry {
    /// Upward-rounded Policy 3 interactive soundness bits across all registered tiles of a Stage A
    /// succinct session, given each tile's witness PCS level schedule in `(slot, tile)` order.
    pub fn session_succinct_interactive_bits(
        &self,
        requests: &[&ReplyRequest],
        wit_schedules: &[&[LigeritoLevelSpec]],
    ) -> Result<f64, OboroError> {
        if !(1..=MAX_SESSION_REPLIES).contains(&requests.len()) {
            return Err(invalid("unsupported session reply count"));
        }
        let positions: usize = requests.iter().map(|r| r.inputs().len()).sum();
        let mut error = 0.0f64;
        let mut idx = 0usize;
        for slot in 0..PROJECTION_COUNT {
            for tile in self.tiles(projection_role(slot)?)? {
                let wit_levels = wit_schedules
                    .get(idx)
                    .ok_or_else(|| invalid("incomplete witness PCS schedule list"))?;
                let tile_err = succinct_projection_interactive_error(tile, positions, wit_levels)?;
                error = round_error_up(error + tile_err);
                idx += 1;
            }
        }
        if idx != wit_schedules.len() {
            return Err(invalid("extra witness PCS schedules supplied"));
        }
        require_policy3_security(error).map_err(VerifyError::from)?;
        Ok(-error.log2())
    }

    /// Two-pass RFC-0015 Stage A session verifier (`OBRY` v2 + `OBRS` v2 + `OBPO` v3).
    ///
    /// `open_obry(reply_idx, group_idx)` opens the canonical `OBRY` v2 served-output frames for one
    /// `<= 32`-position group and is called once per pass. `openings` yields one
    /// [`SuccinctTileOpening`] per registered projection tile across the entire session.
    /// No reply result escapes unless Pass 1, every Pass-1/Pass-2 `OBRY` v2 digest pin
    /// (`OBORO-OBRY-frame-v2`), the session-wide Policy 3 union bound (`<= 2^-360`), and every
    /// tile's `(OBRS v2, OBPO v3)` opening verify cleanly.
    pub fn verify_session_succinct<S: SingletonReceipts>(
        &self,
        replies: &[SessionReply],
        open_obry: impl FnMut(usize, usize) -> Result<S, Box<OboroError>>,
        openings: &mut impl SuccinctTileOpenings,
        limits: &WireLimits,
    ) -> Result<Vec<Vec<SingletonResult>>, OboroError> {
        let total_positions: usize = replies.iter().map(|r| r.0.inputs().len()).sum();
        let mut session_error = 0.0f64;
        let results = self.verify_served_session(
            replies,
            open_obry,
            limits,
            |slot, offset, tile, cohorts| {
                let opening = openings.next_tile_opening(slot, offset)?;
                let tile_err = succinct_projection_interactive_error(
                    tile,
                    total_positions,
                    &opening.wit_levels,
                )?;
                session_error = round_error_up(session_error + tile_err);
                require_policy3_security(session_error).map_err(VerifyError::from)?;

                tile.verify_session_succinct_tile(
                    cohorts,
                    replies.len(),
                    &opening.obrs,
                    &opening.obpo,
                    &opening.wit_levels,
                    &opening.wit_source_ids,
                    limits,
                )
            },
        )?;
        openings.finish()?;
        Ok(results)
    }

    /// Replay one public session from pinned served outputs. Each indexed
    /// opening must contain exactly an OBRS v6 and its bound OBPO v3.
    pub fn verify_windowed_session<S: SingletonReceipts>(
        &self,
        replies: &[SessionReply],
        open_obry: impl FnMut(usize, usize) -> Result<S, Box<OboroError>>,
        openings: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<(Vec<Vec<SingletonResult>>, WindowedBudget), OboroError> {
        let mut budget = WindowedBudget::default();
        let results = self.verify_served_session(
            replies,
            open_obry,
            limits,
            |slot, offset, tile, cohorts| {
                let bytes = openings.next_tile(slot, offset)?;
                let (r, p) = split_windowed_opening(&bytes, limits)?;
                budget.include(tile.verify_windowed_session_tile(
                    cohorts,
                    replies.len(),
                    r,
                    p,
                    limits,
                )?)
            },
        )?;
        openings.finish()?;
        Ok((results, budget))
    }

    fn verify_served_session<S: SingletonReceipts>(
        &self,
        replies: &[SessionReply],
        mut open_obry: impl FnMut(usize, usize) -> Result<S, Box<OboroError>>,
        limits: &WireLimits,
        mut verify_tile: impl FnMut(
            u32,
            u32,
            &Bf16ProjectionAnchor,
            &[SuccinctVerifyCohort<'_>],
        ) -> Result<(), OboroError>,
    ) -> Result<Vec<Vec<SingletonResult>>, OboroError> {
        let requests: Vec<&ReplyRequest> = replies.iter().map(|r| r.0).collect();
        if !(1..=MAX_SESSION_REPLIES).contains(&requests.len())
            || replies.iter().any(|(r, e)| e.len() != r.inputs().len())
            || REPLY_GROUP_POSITIONS > usize::from(limits.max_batch_size)
        {
            return Err(invalid("incomplete reply embedding set or batch limit"));
        }
        let shape = model_shape()?;
        for (request, embeddings) in replies {
            for (&token, (embedding, path)) in request.inputs().iter().zip(*embeddings) {
                self.check_embedding(&shape, token, embedding, path)?;
            }
        }
        let groups: Vec<(usize, usize, &[u32])> = requests
            .iter()
            .enumerate()
            .flat_map(|(b, r)| {
                r.inputs()
                    .chunks(REPLY_GROUP_POSITIONS)
                    .enumerate()
                    .map(move |(g, tokens)| (b, g, tokens))
            })
            .collect();

        let cap = limits.max_obp_bytes.min(32 << 20);
        // A canonical packed OBRY never exceeds the raw BF16 frame. The registry
        // bounds tile.rows and the request bounds each group to 32 positions.
        let read = |source: &mut S, slot, offset, positions, rows| {
            let bound = cap.min(16 + 2 * positions * rows);
            let bytes = source.next_bounded_tile(slot, offset, bound)?;
            if bytes.len() > bound {
                return Err(invalid("oversized served output"));
            }
            Ok(bytes)
        };

        // Pass 1: replay every reply strictly from OBRY v2 served outputs, pinning each frame's
        // 4-run SHA-512 digest to prevent Pass-1/Pass-2 TOCTOU frame substitution.
        let mut results = Vec::with_capacity(replies.len());
        let mut inputs: Vec<Vec<Vec<Vec<u16>>>> = Vec::with_capacity(groups.len());
        let mut pinned_digests: Vec<Vec<Vec<[u8; 64]>>> = Vec::with_capacity(groups.len());
        let decode_group = |mut source: S, positions: usize| {
            let mut decoded_slots: Vec<Vec<Vec<Vec<u16>>>> = Vec::with_capacity(PROJECTION_COUNT);
            let mut group_digests: Vec<Vec<[u8; 64]>> = Vec::with_capacity(PROJECTION_COUNT);
            for slot in 0..PROJECTION_COUNT {
                let mut offset = 0usize;
                let mut slot_tiles = Vec::new();
                let mut slot_digests = Vec::new();
                for tile in self.tiles(projection_role(slot)?)? {
                    let bytes = read(
                        &mut source,
                        slot as u32,
                        offset as u32,
                        positions,
                        tile.rows,
                    )?;
                    let served = decode_obry_v2(&bytes, positions, tile.rows, cap)?;
                    slot_digests.push(obry_v2_frame_digest(&bytes));
                    slot_tiles.push(served);
                    offset += tile.rows;
                }
                decoded_slots.push(slot_tiles);
                group_digests.push(slot_digests);
            }
            source.finish()?;
            Ok::<_, OboroError>((decoded_slots, group_digests))
        };

        // Open in request order. Keep sources on the caller's thread, even with
        // parallel replay, so an indexed reader need not be Send or Sync.
        let width = if cfg!(feature = "parallel-reply") {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(replies.len())
        } else {
            1
        };
        for (start, batch) in replies.chunks(width).enumerate() {
            let mut work = Vec::with_capacity(batch.len());
            let mut rounds = 0;
            for (i, &reply) in batch.iter().enumerate() {
                let mut queue = Vec::new();
                for (g, tokens) in reply.0.inputs().chunks(REPLY_GROUP_POSITIONS).enumerate() {
                    let source = open_obry(start * width + i, g).map_err(|e| *e)?;
                    queue.push((tokens, source));
                }
                rounds = rounds.max(queue.len());
                let state = ServedHistory {
                    reply,
                    graph: ReplaySequence::new(&shape, EPSILON_BITS)?,
                    results: Vec::with_capacity(reply.1.len()),
                    inputs: Vec::with_capacity(queue.len()),
                    digests: Vec::with_capacity(queue.len()),
                };
                work.push((state, queue.into_iter()));
            }
            // One group per history at a time, retaining only this round's decoded outputs.
            for _ in 0..rounds {
                std::thread::scope(|scope| {
                    let mut running = Vec::new();
                    for (state, queue) in &mut work {
                        let Some((tokens, source)) = queue.next() else {
                            continue;
                        };
                        let (slots, pins) = decode_group(source, tokens.len())?;
                        state.digests.push(pins);
                        if batch.len() == 1 {
                            state.append(self, tokens, &slots)?;
                        } else {
                            running.push(
                                std::thread::Builder::new().spawn_scoped(scope, move || {
                                    state.append(self, tokens, &slots)
                                })?,
                            );
                        }
                    }
                    for h in running {
                        h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                    }
                    Ok::<_, OboroError>(())
                })?;
            }
            for (state, _) in work {
                results.push(state.results);
                inputs.extend(state.inputs);
                pinned_digests.extend(state.digests);
            }
        }

        // Pass 2: re-stream OBRY v2 frames per tile, verify Pass-1 pinned digests, enforce
        // session-wide Policy 3 (<= 2^-360), and verify the two openings of each tile.
        let mut sources = groups
            .iter()
            .map(|&(b, g, _)| open_obry(b, g))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| *e)?;
        let mut shared_inputs: Vec<Vec<Vec<u16>>> = Vec::new();
        for slot in 0..PROJECTION_COUNT {
            let role = projection_role(slot)?;
            let rows = projection_shape(role)?.0;
            if activation_member(slot)? == slot {
                shared_inputs = inputs
                    .iter_mut()
                    .map(|g| std::mem::take(&mut g[slot]))
                    .collect();
            }
            let slot_u32 = slot as u32;
            let mut offset = 0usize;
            for (tile_index, tile) in self.tiles(role)?.iter().enumerate() {
                let mut contexts = Vec::with_capacity(groups.len());
                let mut obry_frames = Vec::with_capacity(groups.len());
                for (source, &(b, g, tokens)) in sources.iter_mut().zip(&groups) {
                    let context =
                        self.reply_group_context(requests[b], g, slot_u32, offset as u32)?;
                    let bytes = read(source, slot_u32, offset as u32, tokens.len(), tile.rows)?;
                    contexts.push(context);
                    obry_frames.push(bytes);
                }
                let verify_cohorts: Vec<SuccinctVerifyCohort<'_>> = contexts
                    .iter()
                    .zip(&shared_inputs)
                    .zip(&obry_frames)
                    .enumerate()
                    .map(|(i, ((&context, acts), obry))| SuccinctVerifyCohort {
                        context,
                        activations: acts,
                        obry,
                        pinned_obry_digest: pinned_digests[i][slot][tile_index],
                    })
                    .collect();
                verify_tile(slot_u32, offset as u32, tile, &verify_cohorts)?;
                offset += tile.rows;
            }
            if offset != rows {
                return Err(invalid("incomplete succinct tile coverage"));
            }
        }
        for source in &mut sources {
            source.finish()?;
        }
        Ok(results)
    }
}

struct ServedHistory<'a> {
    reply: SessionReply<'a>,
    graph: ReplaySequence,
    results: Vec<SingletonResult>,
    inputs: Vec<Vec<Vec<Vec<u16>>>>,
    digests: Vec<Vec<Vec<[u8; 64]>>>,
}

impl ServedHistory<'_> {
    fn append(
        &mut self,
        registry: &ModelRegistry,
        tokens: &[u32],
        decoded_slots: &[Vec<Vec<Vec<u16>>>],
    ) -> Result<(), OboroError> {
        let (request, embeddings) = self.reply;
        let mut taken = vec![Vec::new(); PROJECTION_COUNT];
        let start = self.results.len();
        for (p, &token) in tokens.iter().enumerate() {
            let mut replay = SuccinctServedReplay {
                registry,
                embedding: (token, &embeddings[start + p].0),
                decoded_slots,
                pos_in_group: p,
                inputs: &mut taken,
                slot: 0,
            };
            let result = self.graph.append(token, &mut replay)?;
            if replay.slot != PROJECTION_COUNT {
                return Err(invalid("unconsumed succinct replay projection"));
            }
            request.check_feedback(start + p, result.token_id)?;
            self.results.push(result);
        }
        self.inputs.push(taken);
        Ok(())
    }
}

struct SuccinctServedReplay<'a> {
    registry: &'a ModelRegistry,
    embedding: (u32, &'a [u16]),
    decoded_slots: &'a [Vec<Vec<Vec<u16>>>],
    pos_in_group: usize,
    inputs: &'a mut [Vec<Vec<u16>>],
    slot: usize,
}

impl ReplaySource for SuccinctServedReplay<'_> {}

impl SingletonSource for SuccinctServedReplay<'_> {
    type Error = OboroError;

    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
        match self.embedding {
            (expected, words) if token == expected => Ok(words.to_vec()),
            _ => Err(invalid("unexpected token at a replayed position")),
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
        let slot = self.slot;
        if slot == PROJECTION_COUNT || projection_role(slot)? != role {
            return Err(invalid("replayed succinct projection out of slot order"));
        }
        self.slot += 1;
        let member = activation_member(slot)?;
        if member == slot {
            self.inputs[slot].push(input.to_vec());
        } else if self.inputs[member].last().map(Vec::as_slice) != Some(input) {
            return Err(invalid(
                "shared succinct projection input differs from its member",
            ));
        }
        let mut words = Vec::with_capacity(outputs);
        for tile_positions in &self.decoded_slots[slot] {
            words.extend_from_slice(&tile_positions[self.pos_in_group]);
        }
        if words.len() != outputs {
            return Err(invalid("wrong succinct output extent"));
        }
        Ok(words)
    }
}
