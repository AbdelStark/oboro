//! Public greedy replies longer than one joint cohort. The request fixes the ordered
//! prompt and reply. Consecutive groups of at most 32 positions each carry their own
//! joint receipts. A group is replayed on the K/V state accepted for every earlier
//! position, so attention and greedy feedback cross group boundaries unchanged.
//! A complete reply can instead open each registered tile once for all its groups.
mod openings;

use super::append::KV_BYTES_PER_POSITION;
use super::block_joint::VerifiedProjection;
use super::*;
use crate::public_bf16_projection::ReplyClaims;
use crate::public_bf16_singleton::CausalSequence;
use oboro_core::{sha512, transcript::round_error_up, WireCursor};
use oboro_pcs::udr::require_policy3_security;
use std::sync::{Arc, Mutex};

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
    fn check_feedback(&self, position: usize, winner: u32) -> Result<(), OboroError> {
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

fn hash_words(hash: &mut Sha512, rows: &[Vec<u16>]) {
    for row in rows {
        crate::public_bf16_singleton::write_words(hash, row);
    }
}

fn activations(
    source: &mut impl JointBlockFiles,
    slot: u32,
    positions: usize,
    width: usize,
) -> Result<Vec<Vec<u16>>, OboroError> {
    let rows = source.activations(slot, positions, width)?;
    if rows.len() != positions || rows.iter().any(|a| a.len() != width) {
        return Err(invalid("wrong joint activation rows or width"));
    }
    Ok(rows)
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
        let positions = requests.iter().map(|r| r.inputs().len()).sum();
        let mut error = 0.0;
        for slot in 0..PROJECTION_COUNT {
            for tile in self.tiles(projection_role(slot)?)? {
                error = round_error_up(error + tile.reply_interactive_error(positions)?);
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
    /// once for every position of every reply. `open(b, g)` reads group `g` of
    /// reply `b`: its activations and claims frames. It is called once per pass.
    /// Its error is boxed to keep a caller's closure small. `openings` holds one
    /// opening per tile and nothing else. No reply is accepted unless all are.
    ///
    /// The first pass walks the tiles: it absorbs every group's claims over the
    /// provisional inputs, reply by reply, checks the tile's opening, derives
    /// the served words from the diagonals and records one digest of the inputs
    /// per group and input member. Key and Value read the Query member and Up
    /// reads the Gate member. The second pass walks each reply's groups: it reads
    /// the same inputs back under those digests and replays the graph on the
    /// derived words, accepting an input only if it equals its own causal
    /// predecessor. With `parallel-reply` the replies replay side by side.
    pub fn verify_session<S: JointBlockFiles + Send>(
        &self,
        replies: &[SessionReply],
        mut open: impl FnMut(usize, usize) -> Result<S, Box<OboroError>>,
        openings: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<Vec<Vec<SingletonResult>>, OboroError> {
        let requests: Vec<_> = replies.iter().map(|r| r.0).collect();
        if requests.is_empty()
            || replies.iter().any(|(r, e)| e.len() != r.inputs().len())
            || REPLY_GROUP_POSITIONS > usize::from(limits.max_batch_size)
        {
            return Err(invalid("incomplete reply embedding set or batch limit"));
        }
        self.session_interactive_bits(&requests)?;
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

        let mut sources = groups
            .iter()
            .map(|&(b, g, _)| open(b, g))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| *e)?;
        // One digest of the inputs per group and member, and the served words the
        // openings derive, by group and slot, each position holding all its rows.
        let mut links: Vec<Vec<[u8; 64]>> = (0..groups.len())
            .map(|_| Vec::with_capacity(ACTIVATION_MEMBERS))
            .collect();
        let served: Vec<Vec<Mutex<Vec<Vec<u16>>>>> = groups
            .iter()
            .map(|&(_, _, tokens)| {
                (0..PROJECTION_COUNT)
                    .map(|slot| {
                        let rows = projection_shape(projection_role(slot)?)?.0;
                        Ok(Mutex::new(vec![vec![0; rows]; tokens.len()]))
                    })
                    .collect::<Result<_, OboroError>>()
            })
            .collect::<Result<_, _>>()?;
        let parallelism = if cfg!(feature = "parallel-reply") && groups.len() > 1 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            1
        };
        let batch = replies.len();
        openings::verify(parallelism, batch, |jobs| {
            let mut inputs = Arc::new(Vec::new());
            for slot in 0..PROJECTION_COUNT {
                let role = projection_role(slot)?;
                let (rows, width) = projection_shape(role)?;
                let slot_index = slot;
                // Key, Value and Up keep the input their member's slot just read.
                if activation_member(slot)? == slot {
                    let mut read = Vec::with_capacity(groups.len());
                    for (source, (_, _, tokens)) in sources.iter_mut().zip(&groups) {
                        let x = activations(source, slot as u32, tokens.len(), width)?;
                        let mut hash = Sha512::new();
                        hash_words(&mut hash, &x);
                        read.push(x);
                        links[read.len() - 1].push(hash.finalize());
                    }
                    inputs = Arc::new(read);
                }
                let slot = slot as u32;
                let input_bytes: usize = inputs.iter().flatten().map(|row| row.len() * 2).sum();
                let mut offset = 0;
                for tile in self.tiles(role)? {
                    let mut claims = Vec::with_capacity(groups.len());
                    let mut retained = input_bytes;
                    for (i, (source, &(b, g, _))) in sources.iter_mut().zip(&groups).enumerate() {
                        let context =
                            self.reply_group_context(requests[b], g, slot, offset as u32)?;
                        let bytes = source.next_tile(slot, offset as u32)?;
                        let sums = tile.read_cohort_claims(&inputs[i], &bytes, limits)?;
                        retained += sums.iter().map(|row| row.len() * 4).sum::<usize>()
                            + inputs[i].len() * tile.rows * 2;
                        claims.push((context, sums));
                    }
                    let opening = openings.next_tile(slot, offset as u32)?;
                    let tile_inputs = Arc::clone(&inputs);
                    let served = &served;
                    let rows_here = offset..offset + tile.rows;
                    jobs.submit(retained + opening.len(), move || {
                        let cohorts: Vec<_> = claims
                            .iter()
                            .zip(tile_inputs.iter())
                            .map(|((context, sums), x)| ReplyClaims {
                                context: *context,
                                activations: x,
                                diagonals: sums,
                            })
                            .collect();
                        let words = tile.verify_reply_opening_with_workers(
                            &cohorts, batch, &opening, limits, 1,
                        )?;
                        for (group, words) in served.iter().zip(words) {
                            let mut cell = group[slot_index].lock().expect("served words");
                            for (row, words) in cell.iter_mut().zip(words) {
                                row[rows_here.clone()].copy_from_slice(&words);
                            }
                        }
                        Ok(())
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
        drop(sources);

        // Each reply replays its own graph from its own empty history, so the
        // replies are independent here and take one thread each.
        let mut work: Vec<Vec<_>> = replies.iter().map(|_| Vec::new()).collect();
        for ((&(b, g, group), links), served) in groups.iter().zip(&links).zip(served) {
            let served: Vec<_> = served
                .into_iter()
                .map(|cell| cell.into_inner().expect("served words"))
                .collect();
            work[b].push((g, group, links, served, open(b, g).map_err(|e| *e)?));
        }
        type Group<'g, S> = (usize, &'g [u32], &'g Vec<[u8; 64]>, Vec<Vec<Vec<u16>>>, S);
        let replay = |b: usize, groups: Vec<Group<'_, S>>| {
            let (request, embeddings) = replies[b];
            let mut results = Vec::with_capacity(embeddings.len());
            let mut graph = CausalSequence::new(&shape, EPSILON_BITS)?;
            for (g, group, links, served, mut source) in groups {
                let mut positions: Vec<Vec<VerifiedProjection>> = (0..group.len())
                    .map(|_| Vec::with_capacity(PROJECTION_COUNT))
                    .collect();
                let (mut links, mut x) = (links.iter(), Vec::new());
                for (slot, outputs) in served.into_iter().enumerate() {
                    let role = projection_role(slot)?;
                    if activation_member(slot)? == slot {
                        let width = projection_shape(role)?.1;
                        x = activations(&mut source, slot as u32, group.len(), width)?;
                        let mut hash = Sha512::new();
                        hash_words(&mut hash, &x);
                        if links.next() != Some(&hash.finalize()) {
                            return Err(invalid("reply inputs differ from their opened claims"));
                        }
                    }
                    for ((p, input), output) in positions.iter_mut().zip(x.clone()).zip(outputs) {
                        p.push(VerifiedProjection {
                            role,
                            input,
                            output,
                        });
                    }
                }
                // The opening pass already required every frame of this group once.
                drop(source);
                let start = g * REPLY_GROUP_POSITIONS;
                results.extend(self.append_verified(
                    &mut graph,
                    group,
                    &embeddings[start..start + group.len()],
                    positions,
                    |p, result| request.check_feedback(start + p, result.token_id),
                )?);
            }
            Ok::<_, OboroError>(results)
        };
        if parallelism == 1 || work.len() == 1 {
            return work
                .into_iter()
                .enumerate()
                .map(|(b, groups)| replay(b, groups))
                .collect();
        }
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
            done.into_iter().collect()
        })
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
