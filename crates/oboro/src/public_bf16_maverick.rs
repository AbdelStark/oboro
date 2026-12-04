//! Public, text-only Llama 4 Maverick BF16 graph for one token at position zero
//! with an empty KV cache. Source implementations authenticate the requested
//! embedding, gains and logical matrices. Routing choices are public.
//!
//! The graph follows Transformers v4.52.4's Maverick operator order. Oboro
//! defines the arithmetic: projections round an exact real dot once to BF16,
//! the unit RMS normalization is checked using its exact one-ULP enclosure,
//! and finite SiLU and sigmoid use the lower magnitude in their registered
//! half-ULP acceptance sets. Products and additions round to BF16 at each
//! operator boundary. Tied routing and vocabulary logits select the lowest ID.
//! These choices make public replay independent of PyTorch reduction order and
//! its unspecified top-k tie handling.

use crate::public_bf16_singleton::arithmetic::{
    add, attention, finite_row, lowest_argmax, multiply, norm, product, silu,
};
use crate::public_bf16_singleton::{trace_row, write_words};
use oboro_core::Sha512;
use oboro_ir::native_fp::{Bf16Unary, NativeFpError};
use oboro_ir::{llama4_maverick_17b_128e, LayerKind};

pub use crate::public_bf16_singleton::NormRole;

/// Positive binary32 epsilon in the registered BF16 checkpoint configuration.
pub const EPSILON_BITS: u32 = 0x3727_c5ac;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FfnMatrix {
    Gate,
    Up,
    Down,
}

impl FfnMatrix {
    fn name(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionRole {
    Query(usize),
    Key(usize),
    Value(usize),
    AttentionOutput(usize),
    Dense(usize, FfnMatrix),
    Router(usize),
    Shared(usize, FfnMatrix),
    Routed(usize, u8, FfnMatrix),
    Head,
}

impl ProjectionRole {
    /// Ordinary row-major checkpoint tensor; routed roles select a slice of a
    /// packed input-major bank through the checkpoint's expert accessor.
    pub fn tensor_name(self) -> Option<String> {
        use ProjectionRole::*;
        let (layer, suffix) = match self {
            Query(l) => (l, "self_attn.q_proj.weight"),
            Key(l) => (l, "self_attn.k_proj.weight"),
            Value(l) => (l, "self_attn.v_proj.weight"),
            AttentionOutput(l) => (l, "self_attn.o_proj.weight"),
            Router(l) => (l, "feed_forward.router.weight"),
            Dense(l, m) => {
                return Some(format!(
                    "language_model.model.layers.{l}.feed_forward.{}.weight",
                    m.name()
                ))
            }
            Shared(l, m) => {
                return Some(format!(
                    "language_model.model.layers.{l}.feed_forward.shared_expert.{}.weight",
                    m.name()
                ))
            }
            Routed(..) => return None,
            Head => return Some("language_model.lm_head.weight".into()),
        };
        Some(format!("language_model.model.layers.{layer}.{suffix}"))
    }
}

pub fn norm_name(role: NormRole) -> String {
    format!(
        "language_model.{}",
        crate::public_bf16_model::norm_name(role)
    )
}

/// Implementations bind each response to the exact role (including expert ID)
/// and actual input row. A projection returns finite BF16 outputs in row order.
pub trait MaverickSource {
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
    /// Selected routed expert in a MoE block.
    pub expert: Option<u8>,
    pub trace_sha512: [u8; 64],
    /// SHA-512 of the block's output BF16 residual as little-endian words.
    pub state_sha512: [u8; 64],
}

pub struct SingletonResult {
    pub token_id: u32,
    pub logits: Vec<u16>,
    pub blocks: Vec<BlockAudit>,
    /// Active-touch route, in increasing odd-layer order.
    pub experts: Vec<u8>,
    /// Commits in order to the block traces, final normalization, all head
    /// logits and the selected output token. All of these data are public.
    pub trace_sha512: [u8; 64],
}

struct Shape {
    layers: usize,
    width: usize,
    dense_width: usize,
    expert_width: usize,
    experts: usize,
    query_heads: usize,
    kv_heads: usize,
    head_width: usize,
    vocab: usize,
}

impl Shape {
    fn maverick() -> Result<Self, NativeFpError> {
        let m = llama4_maverick_17b_128e();
        let LayerKind::Dense { d_ff } = m.layer_kind(0) else {
            return Err(NativeFpError::Shape);
        };
        let LayerKind::MoE {
            num_routed_experts,
            num_shared_experts: 1,
            top_k: 1,
            d_expert,
        } = m.layer_kind(1)
        else {
            return Err(NativeFpError::Shape);
        };
        Ok(Self {
            layers: m.num_layers,
            width: m.d_model,
            dense_width: d_ff,
            expert_width: d_expert,
            experts: num_routed_experts,
            query_heads: m.n_heads_q,
            kv_heads: m.n_heads_kv,
            head_width: m.d_head,
            vocab: m.vocab_size,
        })
    }
}

/// Execute all 48 blocks, the final RMSNorm and the complete 202048-logit head.
pub fn execute_singleton<S: MaverickSource>(
    token: u32,
    source: &mut S,
) -> Result<SingletonResult, S::Error> {
    execute(&Shape::maverick()?, token, source)
}

fn project<S: MaverickSource>(
    source: &mut S,
    role: ProjectionRole,
    x: &[u16],
    rows: usize,
) -> Result<Vec<u16>, S::Error> {
    let y = source.project(role, x, rows)?;
    finite_row(&y, rows)?;
    Ok(y)
}

/// Maverick casts the normalized vector to BF16 before multiplying by the
/// learned BF16 gain. Keep the two rounding boundaries visible to replay.
fn normalize<S: MaverickSource>(
    source: &mut S,
    role: NormRole,
    x: &[u16],
    trace: &mut Sha512,
) -> Result<Vec<u16>, S::Error> {
    let gains = source.norm(role)?;
    finite_row(&gains, x.len())?;
    let unit = norm(x, &vec![0x3f80; x.len()], EPSILON_BITS)?;
    let scaled = multiply(&unit, &gains)?;
    trace_row(trace, b"norm-gain", &gains);
    trace_row(trace, b"norm-unit", &unit);
    trace_row(trace, b"norm-out", &scaled);
    Ok(scaled)
}

fn ffn<S: MaverickSource>(
    source: &mut S,
    role: impl Fn(FfnMatrix) -> ProjectionRole,
    x: &[u16],
    hidden: usize,
    trace: &mut Sha512,
) -> Result<Vec<u16>, S::Error> {
    let gate = project(source, role(FfnMatrix::Gate), x, hidden)?;
    let up = project(source, role(FfnMatrix::Up), x, hidden)?;
    let activated = silu(&gate)?;
    let merged = multiply(&activated, &up)?;
    let down = project(source, role(FfnMatrix::Down), &merged, x.len())?;
    for (name, row) in [
        (b"gate".as_slice(), &gate),
        (b"up", &up),
        (b"silu", &activated),
        (b"product", &merged),
        (b"down", &down),
    ] {
        trace_row(trace, name, row);
    }
    Ok(down)
}

fn moe<S: MaverickSource>(
    shape: &Shape,
    layer: usize,
    source: &mut S,
    x: &[u16],
    trace: &mut Sha512,
) -> Result<(Vec<u16>, u8), S::Error> {
    let logits = project(source, ProjectionRole::Router(layer), x, shape.experts)?;
    let winner = lowest_argmax(&logits);
    let id = u8::try_from(winner).map_err(|_| NativeFpError::Shape)?;
    let (score, _) = Bf16Unary::Sigmoid
        .accepted_magnitudes(logits[winner])?
        .ok_or(NativeFpError::EnclosureMismatch)?;
    let routed_x = x
        .iter()
        .map(|&w| product(w, score))
        .collect::<Result<Vec<_>, _>>()?;
    trace_row(trace, b"router-logits", &logits);
    trace_row(trace, b"router-winner", &[u16::from(id)]);
    trace_row(trace, b"router-sigmoid", &[score]);
    trace_row(trace, b"routed-input", &routed_x);
    let routed = ffn(
        source,
        |m| ProjectionRole::Routed(layer, id, m),
        &routed_x,
        shape.expert_width,
        trace,
    )?;
    trace_row(trace, b"shared-input", x);
    let shared = ffn(
        source,
        |m| ProjectionRole::Shared(layer, m),
        x,
        shape.expert_width,
        trace,
    )?;
    let output = add(&shared, &routed)?;
    Ok((output, id))
}

fn block<S: MaverickSource>(
    s: &Shape,
    layer: usize,
    token: u32,
    state: &[u16],
    source: &mut S,
) -> Result<(Vec<u16>, BlockAudit), S::Error> {
    use ProjectionRole::*;
    let mut trace = Sha512::new();
    trace.update(b"OBORO-public-maverick-bf16-singleton-block-v1");
    trace.update(&token.to_le_bytes());
    trace.update(&EPSILON_BITS.to_le_bytes());
    for v in [
        s.layers,
        s.width,
        s.dense_width,
        s.expert_width,
        s.experts,
        s.query_heads,
        s.kv_heads,
        s.head_width,
        s.vocab,
        layer,
    ] {
        trace.update(&(v as u64).to_le_bytes());
    }
    // Local iRoPE has cos(0)=1 and sin(0)=0. Global NoPE (layers 3,7,...)
    // has temperature 1 + .1 ln(1 + floor((0+1)/8192)) = 1. Both attend to
    // the single token, repeating each 128-wide KV head for five query heads.
    let use_rope = layer % 4 != 3;
    trace_row(&mut trace, b"irope", &[u16::from(use_rope)]);
    trace_row(&mut trace, b"residual-in", state);
    let x = normalize(source, NormRole::Input(layer), state, &mut trace)?;
    let kv = s.kv_heads * s.head_width;
    let q = project(source, Query(layer), &x, s.width)?;
    let k = project(source, Key(layer), &x, kv)?;
    let v = project(source, Value(layer), &x, kv)?;
    let (scores, context) = attention(s.query_heads, s.kv_heads, s.head_width, &q, &k, &v)?;
    let o = project(source, AttentionOutput(layer), &context, s.width)?;
    let residual = add(state, &o)?;
    for (name, row) in [
        (b"query".as_slice(), &q),
        (b"key", &k),
        (b"value", &v),
        (b"scaled-score", &scores),
        (b"attention-context", &context),
        (b"attention-output", &o),
        (b"attention-residual", &residual),
    ] {
        trace_row(&mut trace, name, row);
    }
    let post = normalize(
        source,
        NormRole::PostAttention(layer),
        &residual,
        &mut trace,
    )?;
    let (out, expert) = if layer % 2 == 0 {
        (
            ffn(
                source,
                |m| Dense(layer, m),
                &post,
                s.dense_width,
                &mut trace,
            )?,
            None,
        )
    } else {
        let (y, id) = moe(s, layer, source, &post, &mut trace)?;
        (y, Some(id))
    };
    let next = add(&residual, &out)?;
    trace_row(&mut trace, b"ffn-output", &out);
    trace_row(&mut trace, b"residual-out", &next);
    let mut hash = Sha512::new();
    write_words(&mut hash, &next);
    Ok((
        next,
        BlockAudit {
            layer,
            expert,
            trace_sha512: trace.finalize(),
            state_sha512: hash.finalize(),
        },
    ))
}

fn execute<S: MaverickSource>(
    shape: &Shape,
    token: u32,
    source: &mut S,
) -> Result<SingletonResult, S::Error> {
    if token as usize >= shape.vocab {
        return Err(NativeFpError::Shape.into());
    }
    let mut state = source.embedding(token)?;
    finite_row(&state, shape.width)?;
    let mut blocks = Vec::with_capacity(shape.layers);
    let mut experts = Vec::with_capacity(shape.layers / 2);
    for layer in 0..shape.layers {
        let (next, audit) = block(shape, layer, token, &state, source)?;
        if let Some(id) = audit.expert {
            experts.push(id);
        }
        source.completed_block(&audit)?;
        blocks.push(audit);
        state = next;
    }
    let mut trace = Sha512::new();
    trace.update(b"OBORO-public-maverick-bf16-singleton-v1");
    trace.update(&token.to_le_bytes());
    trace.update(&(blocks.len() as u64).to_le_bytes());
    for block in &blocks {
        trace.update(&block.trace_sha512);
    }
    let x = normalize(source, NormRole::Final, &state, &mut trace)?;
    let logits = project(source, ProjectionRole::Head, &x, shape.vocab)?;
    let token_id = lowest_argmax(&logits) as u32;
    trace_row(&mut trace, b"logits", &logits);
    trace.update(&token_id.to_le_bytes());
    Ok(SingletonResult {
        trace_sha512: trace.finalize(),
        token_id,
        logits,
        blocks,
        experts,
    })
}

#[cfg(test)]
mod tests;
