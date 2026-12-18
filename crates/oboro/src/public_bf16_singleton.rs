//! Public dense Llama arithmetic for full-depth causal sequences and
//! first-block prefixes of up to 32 positions, with batch one and empty initial KV.
//! The caller registers the model and supplies each requested projection.
//! The source authenticates projection provenance and PCS openings.

pub(crate) mod arithmetic;
mod pair;
use arithmetic::{add, finite_row, lowest_argmax, multiply, norm, silu};
use oboro_core::Sha512;
use oboro_ir::native_fp::{NativeFpError, MAX_NATIVE_DOT_LEN};
use oboro_ir::{LayerKind, ModelBlueprint};
#[cfg(feature = "proving")]
pub use pair::project_cpu;
use pair::Position;
pub use pair::{execute_first_block, execute_pair, CausalSequence};
pub(crate) use pair::{ReplaySequence, ReplaySource, ReplayStripe};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SingletonShape {
    pub layers: usize,
    pub width: usize,
    pub ffn_width: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub vocabulary_size: usize,
}

impl SingletonShape {
    pub fn from_blueprint(model: &ModelBlueprint) -> Result<Self, NativeFpError> {
        if model.num_layers == 0
            || model.dense_layers != model.num_layers
            || model.moe_layers != 0
            || model.nope_layers != 0
            || model.irope_layers != 0
        {
            return Err(NativeFpError::Shape);
        }
        let LayerKind::Dense { d_ff } = model.layer_kind(0) else {
            return Err(NativeFpError::Shape);
        };
        let shape = Self {
            layers: model.num_layers,
            width: model.d_model,
            ffn_width: d_ff,
            query_heads: model.n_heads_q,
            kv_heads: model.n_heads_kv,
            head_width: model.d_head,
            vocabulary_size: model.vocab_size,
        };
        shape.validate()?;
        Ok(shape)
    }

    fn validate(&self) -> Result<(), NativeFpError> {
        if self.layers == 0
            || !(1..=MAX_NATIVE_DOT_LEN).contains(&self.width)
            || !(1..=MAX_NATIVE_DOT_LEN).contains(&self.ffn_width)
            || self.head_width == 0
            || self.head_width % 2 != 0
            || self.query_heads.checked_mul(self.head_width) != Some(self.width)
            || self.kv_heads == 0
            || self.query_heads % self.kv_heads != 0
            || self.vocabulary_size == 0
            || u32::try_from(self.vocabulary_size).is_err()
        {
            return Err(NativeFpError::Shape);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormRole {
    Input(usize),
    PostAttention(usize),
    Final,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionRole {
    Query(usize),
    Key(usize),
    Value(usize),
    AttentionOutput(usize),
    Gate(usize),
    Up(usize),
    Down(usize),
    Head,
}

/// Sources implement the registered matrix operation with an exact real dot
/// rounded once per output. Each call receives the graph's actual input row.
pub trait SingletonSource {
    type Error: From<NativeFpError>;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error>;
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>, Self::Error>;
    fn project(
        &mut self,
        role: ProjectionRole,
        input: &[u16],
        outputs: usize,
    ) -> Result<Vec<u16>, Self::Error>;
    fn completed_block(&mut self, _audit: &BlockAudit) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockAudit {
    pub layer: usize,
    /// Domain-separated digest of configuration and ordered, length-prefixed intermediate rows.
    pub trace_sha512: [u8; 64],
    /// SHA-512 of the block's outgoing residual stream as little-endian BF16 words.
    pub state_sha512: [u8; 64],
}
pub struct SingletonResult {
    pub token_id: u32,
    pub logits: Vec<u16>,
    pub blocks: Vec<BlockAudit>,
}

/// One encoding for streaming SHA-512 and for replay's four independent byte strings.
pub(crate) trait TraceSink {
    fn absorb(&mut self, data: &[u8]);
}

impl TraceSink for Sha512 {
    fn absorb(&mut self, data: &[u8]) {
        self.update_with::<crate::PublicWordCompressor>(data);
    }
}

impl TraceSink for Vec<u8> {
    fn absorb(&mut self, data: &[u8]) {
        self.extend_from_slice(data);
    }
}

pub(crate) fn write_words(h: &mut impl TraceSink, words: &[u16]) {
    let mut buffer = [0u8; 4096];
    for chunk in words.chunks(buffer.len() / 2) {
        for (pair, &word) in buffer.chunks_exact_mut(2).zip(chunk) {
            pair.copy_from_slice(&word.to_le_bytes());
        }
        h.absorb(&buffer[..chunk.len() * 2]);
    }
}

pub(crate) fn trace_row(h: &mut impl TraceSink, role: &[u8], words: &[u16]) {
    h.absorb(&(role.len() as u64).to_le_bytes());
    h.absorb(role);
    h.absorb(&(words.len() as u64).to_le_bytes());
    write_words(h, words);
}

fn project<S: SingletonSource>(
    source: &mut S,
    role: ProjectionRole,
    input: &[u16],
    outputs: usize,
) -> Result<Vec<u16>, S::Error> {
    let out = source.project(role, input, outputs)?;
    finite_row(&out, outputs)?;
    Ok(out)
}

fn block<S: SingletonSource>(
    shape: &SingletonShape,
    token: u32,
    layer: usize,
    epsilon: u32,
    state: &[u16],
    source: &mut S,
    position: &mut Position<'_>,
) -> Result<(Vec<u16>, BlockAudit), S::Error> {
    let mut trace = Sha512::new();
    let step = Step {
        shape,
        token,
        epsilon,
    };
    let (next, state_sha512) = block_rows(step, layer, state, source, position, &mut trace)?;
    let audit = BlockAudit {
        layer,
        trace_sha512: trace.finalize(),
        state_sha512,
    };
    Ok((next, audit))
}

#[derive(Clone, Copy)]
struct Step<'a> {
    shape: &'a SingletonShape,
    token: u32,
    epsilon: u32,
}

fn block_rows<S: SingletonSource>(
    Step {
        shape,
        token,
        epsilon,
    }: Step<'_>,
    layer: usize,
    state: &[u16],
    source: &mut S,
    position: &mut Position<'_>,
    trace: &mut impl TraceSink,
) -> Result<(Vec<u16>, [u8; 64]), S::Error> {
    position.trace_domain(trace);
    trace.absorb(&token.to_le_bytes());
    trace.absorb(&epsilon.to_le_bytes());
    for x in [
        shape.layers,
        shape.width,
        shape.ffn_width,
        shape.query_heads,
        shape.kv_heads,
        shape.head_width,
        shape.vocabulary_size,
        layer,
    ] {
        trace.absorb(&(x as u64).to_le_bytes());
    }
    let gamma = source.norm(NormRole::Input(layer))?;
    let x = norm(state, &gamma, epsilon)?;
    trace_row(trace, b"residual-in", state);
    trace_row(trace, b"input-norm-gamma", &gamma);
    trace_row(trace, b"input-norm", &x);

    let kv_width = shape.kv_heads * shape.head_width;
    let q = project(source, ProjectionRole::Query(layer), &x, shape.width)?;
    let k = project(source, ProjectionRole::Key(layer), &x, kv_width)?;
    let v = project(source, ProjectionRole::Value(layer), &x, kv_width)?;
    let context = position.attend(shape, layer, &q, k, v, trace)?;

    let o = project(
        source,
        ProjectionRole::AttentionOutput(layer),
        &context,
        shape.width,
    )?;
    let residual = add(state, &o)?;
    let post_gamma = source.norm(NormRole::PostAttention(layer))?;
    let post = norm(&residual, &post_gamma, epsilon)?;
    let gate = project(source, ProjectionRole::Gate(layer), &post, shape.ffn_width)?;
    let up = project(source, ProjectionRole::Up(layer), &post, shape.ffn_width)?;
    let activated = silu(&gate)?;
    let product = multiply(&activated, &up)?;
    let down = project(source, ProjectionRole::Down(layer), &product, shape.width)?;
    let next = add(&residual, &down)?;
    for (role, row) in [
        (b"attention-output".as_slice(), &o),
        (b"attention-residual", &residual),
        (b"post-norm-gamma", &post_gamma),
        (b"post-norm", &post),
        (b"gate", &gate),
        (b"up", &up),
        (b"silu", &activated),
        (b"swiglu-product", &product),
        (b"down", &down),
        (b"residual-out", &next),
    ] {
        trace_row(trace, role, row);
    }
    let mut state_hash = Sha512::new();
    write_words(&mut state_hash, &next);
    Ok((next, state_hash.finalize()))
}

/// Execute the fixed one-token dense graph and return the lowest index
/// attaining the largest finite output logit. Both signed zeroes compare equal.
pub fn execute_singleton<S: SingletonSource>(
    shape: &SingletonShape,
    token: u32,
    epsilon_bits: u32,
    source: &mut S,
) -> Result<SingletonResult, S::Error> {
    execute(
        shape,
        token,
        epsilon_bits,
        source,
        &mut Position::Singleton,
        None,
    )
}

fn execute<S: SingletonSource>(
    shape: &SingletonShape,
    token: u32,
    epsilon_bits: u32,
    source: &mut S,
    position: &mut Position<'_>,
    traces: Option<&mut [Vec<u8>; 4]>,
) -> Result<SingletonResult, S::Error> {
    let step = Step {
        shape,
        token,
        epsilon: epsilon_bits,
    };
    ReplayRow::start(step, source)?
        .layers(step, shape.layers, source, position, traces)?
        .finish(step, source)
}

pub(crate) struct ReplayRow {
    state: Vec<u16>,
    blocks: Vec<BlockAudit>,
    token: u32,
}

impl ReplayRow {
    fn start<S: SingletonSource>(
        Step {
            shape,
            token,
            epsilon: epsilon_bits,
        }: Step<'_>,
        source: &mut S,
    ) -> Result<Self, S::Error> {
        shape.validate()?;
        if token as usize >= shape.vocabulary_size {
            return Err(NativeFpError::Shape.into());
        }
        let eps = f32::from_bits(epsilon_bits);
        if !eps.is_finite() || eps <= 0.0 {
            return Err(NativeFpError::InvalidEncoding.into());
        }
        let state = source.embedding(token)?;
        finite_row(&state, shape.width)?;
        Ok(Self {
            state,
            blocks: Vec::new(),
            token,
        })
    }

    fn layers<S: SingletonSource>(
        self,
        step: Step<'_>,
        end: usize,
        source: &mut S,
        position: &mut Position<'_>,
        traces: Option<&mut [Vec<u8>; 4]>,
    ) -> Result<Self, S::Error> {
        let Step {
            shape,
            token,
            epsilon: epsilon_bits,
        } = step;
        let Self {
            mut state,
            mut blocks,
            ..
        } = self;
        if let Some(traces) = traces {
            // Only the two internal replay sources opt in. Their next projection
            // depends on the state, never on a block audit. Keep that state chain
            // sequential and hash only complete, separately framed traces together.
            while end - blocks.len() >= 4 {
                let first = blocks.len();
                let mut state_hashes = [[0; 64]; 4];
                for (i, trace) in traces.iter_mut().enumerate() {
                    trace.clear();
                    (state, state_hashes[i]) =
                        block_rows(step, first + i, &state, source, position, trace)?;
                }
                let digests = oboro_core::sha512::sha512_four_with::<crate::PublicWordCompressor>(
                    traces.each_ref().map(Vec::as_slice),
                );
                for (trace_sha512, state_sha512) in digests.into_iter().zip(state_hashes) {
                    let audit = BlockAudit {
                        layer: blocks.len(),
                        trace_sha512,
                        state_sha512,
                    };
                    source.completed_block(&audit)?;
                    blocks.push(audit);
                }
            }
        }
        for layer in blocks.len()..end {
            let (next, audit) = block(shape, token, layer, epsilon_bits, &state, source, position)?;
            source.completed_block(&audit)?;
            blocks.push(audit);
            state = next;
        }
        Ok(Self {
            state,
            blocks,
            token,
        })
    }

    fn finish<S: SingletonSource>(
        self,
        Step {
            shape,
            epsilon: epsilon_bits,
            ..
        }: Step<'_>,
        source: &mut S,
    ) -> Result<SingletonResult, S::Error> {
        let Self { state, blocks, .. } = self;
        let gamma = source.norm(NormRole::Final)?;
        let final_state = norm(&state, &gamma, epsilon_bits)?;
        let logits = project(
            source,
            ProjectionRole::Head,
            &final_state,
            shape.vocabulary_size,
        )?;
        let winner = lowest_argmax(&logits);
        Ok(SingletonResult {
            token_id: winner as u32,
            logits,
            blocks,
        })
    }
}

#[cfg(test)]
mod tests;
