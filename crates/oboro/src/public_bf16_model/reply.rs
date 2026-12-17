//! Public greedy replies longer than one joint cohort. The request fixes the ordered
//! prompt and reply. Consecutive groups of at most 32 positions each carry their own
//! joint receipts. A group is replayed on the K/V state accepted for every earlier
//! position, so attention and greedy feedback cross group boundaries unchanged.
//! A complete reply can instead open each registered tile once for all its groups.
mod indexed;
mod openings;
mod pipeline;
use crate::public_bf16_projection::slices::IndexedReader;
use indexed::IndexedSession;

use super::append::KV_BYTES_PER_POSITION;
use super::*;
use crate::public_bf16_projection::{
    raw_claims_frame_digest, ClaimsReader, SharedCohortActivations, CLAIMS_PACKED_VERSION,
    MAX_SESSION_REPLIES,
};
use crate::public_bf16_singleton::{CausalSequence, ReplaySequence, ReplaySource, ReplayStripe};
use oboro_core::{sha512, transcript::round_error_up, WireCursor};
use oboro_ir::native_fp::Bf16DigitGrid;
use oboro_pcs::udr::require_policy3_security;
use std::sync::Arc;

const REQUEST_HEADER: &[u8; 8] = b"OBRQ\x01\0\0\0";
const PREFIX_HEADER: &[u8; 8] = b"OBRK\x01\0\0\0";
const PREFIX_FIXED_BYTES: usize = 8 + 4 + 2 * 64;
const MAX_SIDE_TOKENS: usize = 512;
pub const REPLY_GROUP_POSITIONS: usize = 32;
pub const MAX_REPLY_REQUEST_BYTES: usize = 16 + 4 * 2 * MAX_SIDE_TOKENS;
/// The largest exported state precedes the last group of a 512 + 512 request.
pub const MAX_REPLY_PREFIX_BYTES: usize = PREFIX_FIXED_BYTES + 992 * KV_BYTES_PER_POSITION;

/// An ordered prompt of 1..=512 tokens and its complete greedy reply of 1..=512
/// tokens. The graph evaluates every token except the last predicted one.
pub struct ReplyRequest {
    prompt: usize,
    tokens: Vec<u32>,
}

impl ReplyRequest {
    pub fn new(prompt: &[u32], reply: &[u32]) -> Result<Self, OboroError> {
        let side = 1..=MAX_SIDE_TOKENS;
        if !side.contains(&prompt.len()) || !side.contains(&reply.len()) {
            return Err(invalid("unsupported prompt or reply length"));
        }
        let vocabulary = crate::llama3_1_8b().vocab_size;
        if prompt
            .iter()
            .chain(reply)
            .any(|&t| t as usize >= vocabulary)
        {
            return Err(invalid(
                "reply request contains a token outside the registered vocabulary",
            ));
        }
        Ok(Self {
            prompt: prompt.len(),
            tokens: [prompt, reply].concat(),
        })
    }

    pub fn inputs(&self) -> &[u32] {
        &self.tokens[..self.tokens.len() - 1]
    }

    pub fn reply(&self) -> &[u32] {
        &self.tokens[self.prompt..]
    }

    pub fn groups(&self) -> usize {
        self.inputs().len().div_ceil(REPLY_GROUP_POSITIONS)
    }

    /// OBRQ v1: prompt and reply counts (LE32), then every LE32 token in order.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16 + 4 * self.tokens.len());
        bytes.extend(REQUEST_HEADER);
        bytes.extend((self.prompt as u32).to_le_bytes());
        bytes.extend((self.reply().len() as u32).to_le_bytes());
        for token in &self.tokens {
            bytes.extend(token.to_le_bytes());
        }
        bytes
    }

    pub fn digest(&self) -> [u8; 64] {
        sha512(&self.encode())
    }

    pub fn decode(bytes: &[u8], pin: [u8; 64]) -> Result<Self, OboroError> {
        if bytes.len() > MAX_REPLY_REQUEST_BYTES || sha512(bytes) != pin {
            return Err(invalid("wrong reply request length or digest"));
        }
        let mut r = WireCursor::new(bytes);
        if r.read_exact(8)? != REQUEST_HEADER {
            return Err(invalid("invalid reply request header"));
        }
        let (prompt, reply) = (r.read_u32()? as usize, r.read_u32()? as usize);
        if prompt > MAX_SIDE_TOKENS || reply > MAX_SIDE_TOKENS {
            return Err(invalid("unsupported prompt or reply length"));
        }
        let tokens = (0..prompt + reply)
            .map(|_| r.read_u32())
            .collect::<Result<Vec<_>, _>>()?;
        r.ensure_empty(None)?;
        Self::new(&tokens[..prompt], &tokens[prompt..])
    }

    /// The request digest bound into every receipt of one group. Receipts of one
    /// group cannot serve another group, request or registry.
    pub fn group_sha512(
        &self,
        registry_sha512: [u8; 64],
        group: usize,
    ) -> Result<[u8; 64], OboroError> {
        if group >= self.groups() {
            return Err(invalid("reply group is outside the request"));
        }
        let mut hash = Sha512::new();
        hash.update(b"OBORO-llama31-linked-greedy-reply-group-v1");
        hash.update(&registry_sha512);
        hash.update(&self.digest());
        hash.update(&(group as u32).to_le_bytes());
        Ok(hash.finalize())
    }

    /// The caller supplies the prompt. From its last position onward, the full
    /// head's winner must equal the next requested word, in every group.
    pub(super) fn check_feedback(&self, position: usize, winner: u32) -> Result<(), OboroError> {
        if position >= self.inputs().len()
            || (position + 1 >= self.prompt && self.tokens[position + 1] != winner)
        {
            return Err(invalid("greedy token differs from the next reply word"));
        }
        Ok(())
    }
}

/// K/V state after a whole number of verified groups. Returned only by complete
/// verification of the preceding group or by restoration under the caller's pin.
pub struct ReplyPrefix {
    graph: CausalSequence,
    registry: [u8; 64],
    request: [u8; 64],
}

impl ReplyPrefix {
    /// The empty state before the first group.
    pub fn start(registry_sha512: [u8; 64], request: &ReplyRequest) -> Result<Self, OboroError> {
        Ok(Self {
            graph: CausalSequence::new(&model_shape()?, EPSILON_BITS)?,
            registry: registry_sha512,
            request: request.digest(),
        })
    }

    /// Restore a state this verifier exported earlier. `pin` is the SHA-512 it
    /// recorded for the exported bytes; nothing in the package can stand in for it.
    pub fn restore(
        registry_sha512: [u8; 64],
        request: &ReplyRequest,
        bytes: &[u8],
        pin: [u8; 64],
    ) -> Result<Self, OboroError> {
        if bytes.len() < PREFIX_FIXED_BYTES
            || bytes.len() > MAX_REPLY_PREFIX_BYTES
            || sha512(bytes) != pin
        {
            return Err(invalid("wrong reply prefix authorization or size"));
        }
        let mut r = WireCursor::new(bytes);
        if r.read_exact(8)? != PREFIX_HEADER {
            return Err(invalid("wrong reply prefix version"));
        }
        let position = r.read_u32()? as usize;
        if position == 0
            || position % REPLY_GROUP_POSITIONS != 0
            || position >= request.inputs().len()
            || r.read_digest512()? != registry_sha512
            || r.read_digest512()? != request.digest()
        {
            return Err(invalid("wrong reply prefix position, model or request"));
        }
        let kv = r.read_exact(KV_BYTES_PER_POSITION * position)?;
        r.ensure_empty(None)?;
        let tokens = request.inputs()[..position].to_vec();
        Ok(Self {
            graph: CausalSequence::from_prefix(&model_shape()?, EPSILON_BITS, tokens, kv)?,
            registry: registry_sha512,
            request: request.digest(),
        })
    }

    pub fn position(&self) -> usize {
        self.graph.tokens().len()
    }

    /// OBRK v1: next position (LE32), registry and request SHA-512, then
    /// layer-major, position-major rotated K and raw V. The request fixes the tokens.
    pub fn encode(&self) -> Vec<u8> {
        let n = self.position();
        let mut bytes = Vec::with_capacity(PREFIX_FIXED_BYTES + n * KV_BYTES_PER_POSITION);
        bytes.extend(PREFIX_HEADER);
        bytes.extend((n as u32).to_le_bytes());
        bytes.extend(self.registry);
        bytes.extend(self.request);
        self.graph.encode_kv(&mut bytes);
        bytes
    }
}

impl ModelRegistry {
    /// Upward-rounded union bound over every group of the request. Each group
    /// reserves the complete joint schedule for its position count.
    pub fn reply_interactive_bits(&self, request: &ReplyRequest) -> Result<f64, OboroError> {
        let positions = request.inputs().len();
        let mut error = 0.0;
        for start in (0..positions).step_by(REPLY_GROUP_POSITIONS) {
            let n = REPLY_GROUP_POSITIONS.min(positions - start);
            error = round_error_up(error + self.joint_error(n, PROJECTION_COUNT)?);
        }
        require_policy3_security(error).map_err(VerifyError::from)?;
        Ok(-error.log2())
    }

    pub fn reply_group_context(
        &self,
        request: &ReplyRequest,
        group: usize,
        slot: u32,
        offset: u32,
    ) -> Result<PublicProjectionContext, OboroError> {
        self.registered_tile_context(request.group_sha512(self.digest(), group)?, slot, offset)
    }

    /// Consume the state before a group and return the state after it. The group
    /// index is the state's position, so groups cannot be skipped or reordered.
    /// No successor escapes unless every receipt, graph input, and greedy link
    /// of the group agrees with the request.
    pub fn verify_reply_group(
        &self,
        request: &ReplyRequest,
        mut prefix: ReplyPrefix,
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        source: &mut impl JointBlockFiles,
        limits: &WireLimits,
    ) -> Result<(Vec<SingletonResult>, ReplyPrefix), OboroError> {
        let start = prefix.position();
        let tokens = request.inputs();
        if prefix.registry != self.digest()
            || prefix.request != request.digest()
            || start % REPLY_GROUP_POSITIONS != 0
            || start >= tokens.len()
        {
            return Err(invalid(
                "reply prefix does not precede a group of this request",
            ));
        }
        let tokens = &tokens[start..tokens.len().min(start + REPLY_GROUP_POSITIONS)];
        if tokens.len() > usize::from(limits.max_batch_size) {
            return Err(invalid("reply group exceeds the batch limit"));
        }
        self.reply_interactive_bits(request)?;
        let results = self.append_joint_cohort(
            request.group_sha512(self.digest(), start / REPLY_GROUP_POSITIONS)?,
            &mut prefix.graph,
            tokens,
            embeddings,
            source,
            limits,
            |p, result| request.check_feedback(start + p, result.token_id),
        )?;
        Ok((results, prefix))
    }
}

struct ReplayGroup<'a, S> {
    tokens: &'a [u32],
    source: S,
    entry: Option<(Vec<u8>, [u8; 64])>,
}

/// One reply of a session: its request and the embedding row of every input.
pub type SessionReply<'a> = (&'a ReplyRequest, &'a [(Vec<u16>, MerkleAuthPath512)]);

impl ModelRegistry {
    /// Upward-rounded union bound with one opening per registered tile for the
    /// whole request, reserving all 38 possible BF16 activation digits per tile.
    pub fn reply_wide_interactive_bits(&self, request: &ReplyRequest) -> Result<f64, OboroError> {
        self.session_interactive_bits(&[request])
    }

    /// The same bound for replies issued together. Each tile is opened once for
    /// every position of every reply, so the session is charged the 336 tiles once.
    pub fn session_interactive_bits(&self, requests: &[&ReplyRequest]) -> Result<f64, OboroError> {
        self.session_bound(requests, Bf16ProjectionAnchor::reply_interactive_error)
    }

    fn session_bound(
        &self,
        requests: &[&ReplyRequest],
        tile_error: impl Fn(&Bf16ProjectionAnchor, usize) -> Result<f64, OboroError>,
    ) -> Result<f64, OboroError> {
        if !(1..=MAX_SESSION_REPLIES).contains(&requests.len()) {
            return Err(invalid("unsupported session reply count"));
        }
        let positions = requests.iter().map(|r| r.inputs().len()).sum();
        let mut error = 0.0;
        for slot in 0..PROJECTION_COUNT {
            for tile in self.tiles(projection_role(slot)?)? {
                error = round_error_up(error + tile_error(tile, positions)?);
            }
        }
        require_policy3_security(error).map_err(VerifyError::from)?;
        Ok(-error.log2())
    }

    /// Verify a complete reply in which each registered tile is opened once for
    /// every position. A session of one reply.
    pub fn verify_reply<S: JointBlockFiles + Send>(
        &self,
        request: &ReplyRequest,
        embeddings: &[(Vec<u16>, MerkleAuthPath512)],
        mut open: impl FnMut(usize) -> Result<S, Box<OboroError>>,
        openings: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<Vec<SingletonResult>, OboroError> {
        let mut results =
            self.verify_session(&[(request, embeddings)], |_, g| open(g), openings, limits)?;
        Ok(results.pop().expect("one reply"))
    }

    /// Verify replies issued together, in which each registered tile is opened
    /// once for every position of every reply. `open(b, g)` reads the claims
    /// frames of group `g` of reply `b`. It is called once per pass. Its error is
    /// boxed to keep a caller's closure small. `openings` holds one opening per
    /// tile and nothing else. No reply is accepted unless all are.
    ///
    /// The receipt carries no projection inputs. The first pass replays each
    /// reply's graph, group by group: at every projection the graph's own input,
    /// computed from the embeddings and the words served before it, reads that
    /// position's diagonals from each tile's frame, and their single roundings are
    /// the words served. The second pass walks the tiles: it absorbs every group's
    /// claims over those same inputs, reply by reply, and checks the tile's
    /// opening. Key and Value take the Query input and Up the Gate input. With
    /// `parallel-reply` the replies replay side by side.
    pub fn verify_session<S: SingletonReceipts + Send>(
        &self,
        replies: &[SessionReply],
        open: impl FnMut(usize, usize) -> Result<S, Box<OboroError>>,
        openings: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<Vec<Vec<SingletonResult>>, OboroError> {
        self.verify_session_inner(replies, open, openings, limits, None)
            .map(|(results, _)| results)
    }

    fn verify_session_inner<S: SingletonReceipts + Send>(
        &self,
        replies: &[SessionReply],
        mut open: impl FnMut(usize, usize) -> Result<S, Box<OboroError>>,
        openings: &mut impl SingletonReceipts,
        limits: &WireLimits,
        indexed: Option<&IndexedSession<'_>>,
    ) -> Result<(Vec<Vec<SingletonResult>>, f64), OboroError> {
        let requests: Vec<_> = replies.iter().map(|r| r.0).collect();
        if requests.is_empty()
            || replies.iter().any(|(r, e)| e.len() != r.inputs().len())
            || REPLY_GROUP_POSITIONS > usize::from(limits.max_batch_size)
        {
            return Err(invalid("incomplete reply embedding set or batch limit"));
        }
        let bits = if indexed.is_some() {
            self.indexed_session_interactive_bits(&requests, limits)?
        } else {
            self.session_interactive_bits(&requests)?
        };
        let shape = model_shape()?;
        for (request, embeddings) in replies {
            for (&token, (embedding, path)) in request.inputs().iter().zip(*embeddings) {
                self.check_embedding(&shape, token, embedding, path)?;
            }
        }
        // Every group of every reply, in the order the openings absorb them.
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
        let parallelism = if cfg!(feature = "parallel-reply") && groups.len() > 1 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            1
        };

        // Histories are independent across replies. Each in-flight
        // indexed group retains its original 1 GiB claim budget.
        let workers = if indexed.is_some() {
            (parallelism / replies.len()).clamp(1, 3)
        } else {
            1
        };
        let mut work: Vec<Vec<_>> = replies.iter().map(|_| Vec::new()).collect();
        for &(b, g, tokens) in &groups {
            work[b].push(ReplayGroup {
                tokens,
                source: open(b, g).map_err(|e| *e)?,
                entry: None,
            });
        }
        let mut second_pass = || {
            groups
                .iter()
                .map(|&(b, g, _)| open(b, g))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| *e)
        };
        let entry = if let Some(session) = indexed {
            let mut sources = second_pass()?;
            let inputs =
                session.verify_entry(self, replies, &mut work, &mut sources, openings, limits)?;
            Some((sources, inputs))
        } else {
            None
        };
        let replay = |b: usize, groups| {
            self.replay_reply(&shape, replies[b], groups, limits, indexed, workers)
        };
        let replayed: Vec<_> = if parallelism == 1 || work.len() == 1 {
            work.into_iter()
                .enumerate()
                .map(|(b, groups)| replay(b, groups))
                .collect::<Result<_, _>>()?
        } else {
            std::thread::scope(|scope| {
                let replay = &replay;
                let running = work
                    .into_iter()
                    .enumerate()
                    .map(|(b, groups)| {
                        std::thread::Builder::new().spawn_scoped(scope, move || replay(b, groups))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                // Every reply finishes before the session answers, and none is accepted alone.
                let done: Vec<_> = running
                    .into_iter()
                    .map(|r| r.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect();
                done.into_iter().collect::<Result<Vec<_>, OboroError>>()
            })?
        };
        let mut results = Vec::with_capacity(replayed.len());
        // By group in absorption order, then by slot: the input of every position,
        // and by group, slot, tile: the SHA-512 frame digest checked in pass 1.
        let mut inputs: Vec<Vec<Vec<Vec<u16>>>> = Vec::with_capacity(groups.len());
        let mut frame_digests: Vec<Vec<Vec<[u8; 64]>>> = Vec::with_capacity(groups.len());
        for (reply_results, reply_inputs, reply_digests) in replayed {
            results.push(reply_results);
            inputs.extend(reply_inputs);
            frame_digests.extend(reply_digests);
        }

        let mut sources = if let Some((sources, expected)) = entry {
            indexed::check_entry_inputs(&expected, &inputs)?;
            sources
        } else {
            second_pass()?
        };
        let registry_digest = self.digest();
        let group_digests: Vec<[u8; 64]> = groups
            .iter()
            .map(|&(b, g, _)| requests[b].group_sha512(registry_digest, g))
            .collect::<Result<Vec<_>, _>>()?;
        let batch = replies.len();
        // Each indexed opening already folds cohorts on up to four threads.
        let parallelism = if indexed.is_some() {
            1 + (parallelism - 1) / 4
        } else {
            parallelism
        };
        openings::verify(parallelism, batch, |jobs| {
            let mut shared: Option<Arc<SharedCohortActivations>> = None;
            for slot in 0..PROJECTION_COUNT {
                let role = projection_role(slot)?;
                let rows = projection_shape(role)?.0;
                // Key, Value and Up keep the inputs, digit grids, and row digests
                // their member's slot computed once.
                if activation_member(slot)? == slot {
                    let slot_inputs: Vec<Vec<Vec<u16>>> = inputs
                        .iter_mut()
                        .map(|g| std::mem::take(&mut g[slot]))
                        .collect();
                    shared = Some(Arc::new(SharedCohortActivations::new(slot_inputs)?));
                }
                if slot == 0 && indexed.is_some() {
                    continue;
                }
                let shared_acts = shared.as_ref().expect("member slot precedes dependents");
                let slot_index = slot;
                let slot = slot as u32;
                let input_bytes: usize = shared_acts
                    .activations
                    .iter()
                    .flatten()
                    .map(|row| row.len() * 2)
                    .sum();
                let max_dx = shared_acts
                    .grids
                    .iter()
                    .flatten()
                    .map(|g| g.len())
                    .max()
                    .unwrap_or(1);
                let mut offset = 0;
                for (tile_index, tile) in self.tiles(role)?.iter().enumerate() {
                    let mut frames = Vec::with_capacity(groups.len());
                    let mut packed_bytes = 0usize;
                    let mut all_v3 = true;
                    let check_inline = parallelism == 1 && indexed.is_none();
                    let mut remaining = None;
                    for (i, (source, &group_sha512)) in
                        sources.iter_mut().zip(&group_digests).enumerate()
                    {
                        let context =
                            self.registered_tile_context(group_sha512, slot, offset as u32)?;
                        let (_, group, tokens) = groups[i];
                        if group == 0 {
                            remaining = indexed.map(|_| indexed::CLAIM_BYTES);
                        }
                        let bytes = indexed::read_claims(
                            source,
                            slot,
                            offset as u32,
                            tokens.len(),
                            tile.rows,
                            limits,
                            &mut remaining,
                        )?;
                        let digest = frame_digests[i][slot_index][tile_index];
                        if check_inline && raw_claims_frame_digest(&bytes) != digest {
                            return Err(invalid("claims frame changed between replay and opening"));
                        }
                        packed_bytes = packed_bytes
                            .checked_add(bytes.len())
                            .ok_or_else(|| invalid("claims payload size overflow"))?;
                        all_v3 &= bytes.get(4) == Some(&CLAIMS_PACKED_VERSION);
                        frames.push((context, bytes, digest));
                    }
                    let opening = match openings.next_bounded_tile(
                        slot,
                        offset as u32,
                        limits.max_obp_bytes.min(32 << 20),
                    ) {
                        Ok(opening) => opening,
                        Err(open_err) => {
                            if !check_inline {
                                for (_, bytes, digest) in &frames {
                                    if raw_claims_frame_digest(bytes) != *digest {
                                        return Err(invalid(
                                            "claims frame changed between replay and opening",
                                        ));
                                    }
                                }
                            }
                            return Err(open_err);
                        }
                    };
                    let dw = tile.weight_grid.len();
                    let decode_bytes = if indexed.is_some() {
                        // u16 ranks, up to two u16 ID slots per live row
                        // including vector slack, and the provisional words.
                        let positions: usize = shared_acts.activations.iter().map(Vec::len).sum();
                        8 * tile.rows * positions + (32 << 20)
                    } else if all_v3 {
                        // Streaming OBPC v3 decodes one position at a time into one scratch buffer.
                        4 * tile.rows * (dw + max_dx - 1)
                    } else {
                        shared_acts
                            .grids
                            .iter()
                            .flatten()
                            .map(|g| 4 * tile.rows * (dw + g.len() - 1))
                            .sum()
                    };
                    let retained = packed_bytes
                        .checked_add(input_bytes + decode_bytes + opening.len())
                        .ok_or_else(|| invalid("retained opening size overflow"))?;
                    let tile_shared = Arc::clone(shared_acts);
                    jobs.submit(retained, move || {
                        if let Some(session) = indexed {
                            return session.verify_frames(
                                (slot_index, tile_index),
                                &tile_shared.activations,
                                &frames,
                                &opening,
                                limits,
                            );
                        }
                        // The replay derived the served words from these claims and inputs;
                        // worker verifies TOCTOU digests (when parallel), decodes frames,
                        // checks bounds, and verifies the recursive opening concurrently.
                        tile.verify_reply_opening_from_frames(
                            &tile_shared,
                            &frames,
                            batch,
                            &opening,
                            limits,
                            check_inline,
                        )
                    })?;
                    offset += tile.rows;
                }
                if offset != rows {
                    return Err(invalid("incomplete joint tile coverage"));
                }
            }
            Ok(())
        })?;
        openings.finish()?;
        for source in &mut sources {
            source.finish()?;
        }
        Ok((results, bits))
    }

    /// Replay one reply's groups in order on its own empty history. Every
    /// projection serves the single roundings of the diagonals its tiles' frames
    /// claim for that position over the graph's own input. Returns the reply's
    /// results and, by group and slot, the input every position took; Key, Value
    /// and Up record none, as they must take their member's.
    #[allow(clippy::type_complexity)]
    fn replay_reply<S: SingletonReceipts + Send>(
        &self,
        shape: &SingletonShape,
        (request, embeddings): SessionReply,
        groups: Vec<ReplayGroup<'_, S>>,
        limits: &WireLimits,
        indexed: Option<&IndexedSession<'_>>,
        workers: usize,
    ) -> Result<
        (
            Vec<SingletonResult>,
            Vec<Vec<Vec<Vec<u16>>>>,
            Vec<Vec<Vec<[u8; 64]>>>,
        ),
        OboroError,
    > {
        let mut graph = ReplaySequence::new(shape, EPSILON_BITS)?;
        let checked = pipeline::groups(groups, &mut graph, workers, |g, group, mut mode| {
            let ReplayGroup {
                tokens,
                mut source,
                mut entry,
            } = group;
            let mut frames = Vec::with_capacity(PROJECTION_COUNT);
            let mut group_digests = Vec::with_capacity(PROJECTION_COUNT);
            let mut remaining = indexed.map(|_| indexed::CLAIM_BYTES);
            for slot in 0..PROJECTION_COUNT {
                let (mut offset, mut tiles, mut slot_digests) = (0, Vec::new(), Vec::new());
                for tile in self.tiles(projection_role(slot)?)? {
                    let (bytes, digest) = if slot == 0 && indexed.is_some() {
                        let frame = entry
                            .take()
                            .ok_or_else(|| invalid("missing verified entry"))?;
                        remaining = Some(indexed::CLAIM_BYTES - frame.0.len());
                        frame
                    } else {
                        let bytes = indexed::read_claims(
                            &mut source,
                            slot as u32,
                            offset as u32,
                            tokens.len(),
                            tile.rows,
                            limits,
                            &mut remaining,
                        )?;
                        let digest = raw_claims_frame_digest(&bytes);
                        (bytes, digest)
                    };
                    slot_digests.push(digest);
                    tiles.push((tile, bytes));
                    offset += tile.rows;
                }
                frames.push(tiles);
                group_digests.push(slot_digests);
            }
            source.finish()?;
            let mut readers = frames
                .iter()
                .enumerate()
                .map(|(slot, tiles)| {
                    tiles
                        .iter()
                        .enumerate()
                        .map(|(i, (tile, bytes))| match indexed {
                            Some(session) => session.slots[slot][i]
                                .indexed_reader(bytes, limits)
                                .map(Reader::Indexed),
                            None => tile
                                .claims_reader(bytes, limits)
                                .map(|r| Reader::Complete(tile, r)),
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut taken = vec![Vec::new(); PROJECTION_COUNT];
            let start = g * REPLY_GROUP_POSITIONS;
            let mut rows: Vec<_> = tokens.iter().map(|_| None).collect();
            let mut results = Vec::with_capacity(tokens.len());
            let chunk = match &mode {
                pipeline::Mode::Serial(_) => shape.layers,
                pipeline::Mode::Pipeline(..) => ReplayStripe::LAYERS,
            };
            for first in (0..shape.layers).step_by(chunk) {
                let mut stripe = match &mode {
                    pipeline::Mode::Serial(_) => None,
                    pipeline::Mode::Pipeline(previous, _) => {
                        Some(pipeline::receive(previous, shape, first)?)
                    }
                };
                let slot = projection_slot(ProjectionRole::Query(first))?;
                for (p, &token) in tokens.iter().enumerate() {
                    let mut replay = DerivedReplay {
                        registry: self,
                        embedding: (token, &embeddings[start + p].0),
                        readers: &mut readers,
                        inputs: &mut taken,
                        slot,
                        cached_grid: None,
                        limits,
                    };
                    let result = match (&mut mode, &mut stripe) {
                        (pipeline::Mode::Serial(seq), _) => Some(seq.append(token, &mut replay)?),
                        (_, Some(graph)) => graph.advance(
                            &request.inputs()[..start + p],
                            token,
                            &mut replay,
                            &mut rows[p],
                        )?,
                        _ => return Err(invalid("missing replay history")),
                    };
                    if let Some(result) = result {
                        if replay.slot != PROJECTION_COUNT {
                            return Err(invalid("unconsumed generation projection"));
                        }
                        request.check_feedback(start + p, result.token_id)?;
                        results.push(result);
                    } else if replay.slot != projection_slot(ProjectionRole::Query(first + chunk))?
                    {
                        return Err(invalid("incomplete generation layer stripe"));
                    }
                }
                if let (pipeline::Mode::Pipeline(_, Some(tx)), Some(stripe)) = (&mode, stripe) {
                    // A disconnected successor has already failed. Its join
                    // supplies that error without masking it as a send error.
                    let _ = tx.send(stripe);
                }
            }
            if results.len() != tokens.len() {
                return Err(invalid("missing replay results"));
            }
            for reader in readers.into_iter().flatten() {
                match reader {
                    Reader::Complete(tile, r) => tile.finish_claims(r)?,
                    Reader::Indexed(r) => r.finish()?,
                }
            }
            Ok((results, taken, group_digests))
        })?;
        let mut results = Vec::with_capacity(embeddings.len());
        let mut inputs = Vec::with_capacity(checked.len());
        let mut digests = Vec::with_capacity(checked.len());
        for (group_results, taken, group_digests) in checked {
            results.extend(group_results);
            inputs.push(taken);
            digests.push(group_digests);
        }
        Ok((results, inputs, digests))
    }
}

enum Reader<'a> {
    Complete(&'a Bf16ProjectionAnchor, ClaimsReader<'a>),
    Indexed(IndexedReader<'a>),
}

/// One position's projections, served from its group's claims frames over the
/// inputs the graph computes. Each slot reads the position's diagonals once.
struct DerivedReplay<'a, 'b, 'c> {
    registry: &'a ModelRegistry,
    embedding: (u32, &'a [u16]),
    readers: &'c mut [Vec<Reader<'b>>],
    inputs: &'c mut [Vec<Vec<u16>>],
    slot: usize,
    cached_grid: Option<(usize, Bf16DigitGrid)>,
    limits: &'a WireLimits,
}

impl ReplaySource for DerivedReplay<'_, '_, '_> {}

impl SingletonSource for DerivedReplay<'_, '_, '_> {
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
            return Err(invalid("replayed projection out of slot order"));
        }
        self.slot += 1;
        let member = activation_member(slot)?;
        if member == slot {
            self.inputs[slot].push(input.to_vec());
        } else if self.inputs[member].last().map(Vec::as_slice) != Some(input) {
            return Err(invalid("shared projection input differs from its member"));
        }
        let grid = match self.cached_grid {
            Some((cached_member, grid)) if cached_member == member => grid,
            _ => {
                let grid = Bf16DigitGrid::from_words(input)?;
                self.cached_grid = Some((member, grid));
                grid
            }
        };
        let mut words = Vec::with_capacity(outputs);
        for reader in &mut self.readers[slot] {
            words.extend(match reader {
                Reader::Complete(tile, r) => {
                    tile.read_position_with_grid(r, input, grid, self.limits)?
                }
                Reader::Indexed(r) => r.read(input)?,
            });
        }
        if words.len() != outputs {
            return Err(invalid("wrong joint output extent"));
        }
        Ok(words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_feedback_is_checked_on_both_sides_of_every_group_boundary() {
        let prompt = [5, 6, 7];
        let reply: Vec<u32> = (100..170).collect();
        let request = ReplyRequest::new(&prompt, &reply).unwrap();
        assert_eq!((request.inputs().len(), request.groups()), (72, 3));
        request.check_feedback(0, 99).unwrap(); // the caller supplies the prompt
        request.check_feedback(1, 99).unwrap();
        for p in 2..72 {
            // Position p predicts reply word p - 2, including at 31|32 and 63|64.
            request.check_feedback(p, reply[p - 2]).unwrap();
            assert!(request.check_feedback(p, reply[p - 2] + 1).is_err());
        }
        assert!(request.check_feedback(72, reply[69]).is_err());
    }
}
