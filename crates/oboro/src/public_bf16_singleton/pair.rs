//! Public causal attention with Llama 3.1 8B rotary coefficients.

#[cfg(test)]
use super::arithmetic::product;
use super::arithmetic::{attention, nearest, scaled_score, widened};
use super::TraceSink;
use super::{
    block, execute, finite_row, trace_row, BlockAudit, SingletonResult, SingletonShape,
    SingletonSource,
};
use oboro_ir::native_fp::{bf16_dot, normalize_bf16_exp_terms, Bf16Unary, NativeFpError};

const HEAD: usize = 128;
const HALF: usize = HEAD / 2;
const POSITIONS: usize = 32;
/// Absolute positions a causal sequence can hold: the extent of the rotary table.
pub const MAX_SEQUENCE_POSITIONS: usize = 1024;
// Each position stores cos[0..64], sin[0..64] as little-endian BF16 words.
// The first 32 rows equal rope-positions-0-31.bin, which the scripts still read.
const COEFFICIENTS: &[u8; MAX_SEQUENCE_POSITIONS * HEAD * 2] =
    include_bytes!("rope-positions-0-1023.bin");

#[derive(Clone)]
pub(super) struct KeyValue {
    key: Vec<u16>,
    value: Vec<u16>,
}

/// Per-layer authenticated K/V history stored head-major for contiguous GQA
/// attention scans, paired with exact pre-widened `f32` copies and the
/// pre-encoded `prior-key`/`prior-value` trace byte stream.
#[derive(Clone)]
pub(super) struct LayerKv {
    keys: Vec<Vec<u16>>,
    values: Vec<Vec<u16>>,
    keys_f32: Vec<Vec<f32>>,
    values_f32: Vec<Vec<f32>>,
    trace_bytes: Vec<u8>,
    len: usize,
}

impl LayerKv {
    fn new(kv_heads: usize) -> Self {
        Self {
            keys: vec![Vec::new(); kv_heads],
            values: vec![Vec::new(); kv_heads],
            keys_f32: vec![Vec::new(); kv_heads],
            values_f32: vec![Vec::new(); kv_heads],
            trace_bytes: Vec::new(),
            len: 0,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.len
    }

    fn push(&mut self, kv: &KeyValue) {
        let kv_heads = self.keys.len();
        debug_assert_eq!(kv.key.len(), kv_heads * HEAD);
        debug_assert_eq!(kv.value.len(), kv_heads * HEAD);
        for h in 0..kv_heads {
            let ks = &kv.key[h * HEAD..(h + 1) * HEAD];
            let vs = &kv.value[h * HEAD..(h + 1) * HEAD];
            self.keys[h].extend_from_slice(ks);
            self.values[h].extend_from_slice(vs);
            self.keys_f32[h].extend(ks.iter().map(|&w| f32::from_bits(u32::from(w) << 16)));
            self.values_f32[h].extend(vs.iter().map(|&w| f32::from_bits(u32::from(w) << 16)));
        }
        trace_row(&mut self.trace_bytes, b"prior-key", &kv.key);
        trace_row(&mut self.trace_bytes, b"prior-value", &kv.value);
        self.len += 1;
    }

    fn prefix(&self, len: usize) -> Self {
        let words = len * HEAD;
        let kv_width = self.keys.len() * HEAD;
        let trace_per_pos = (8 + b"prior-key".len() + 8 + 2 * kv_width)
            + (8 + b"prior-value".len() + 8 + 2 * kv_width);
        Self {
            keys: self.keys.iter().map(|k| k[..words].to_vec()).collect(),
            values: self.values.iter().map(|v| v[..words].to_vec()).collect(),
            keys_f32: self.keys_f32.iter().map(|k| k[..words].to_vec()).collect(),
            values_f32: self
                .values_f32
                .iter()
                .map(|v| v[..words].to_vec())
                .collect(),
            trace_bytes: self.trace_bytes[..len * trace_per_pos].to_vec(),
            len,
        }
    }
}

pub(super) enum Position<'a> {
    Singleton,
    FirstBlock {
        prior_tokens: &'a [u32],
        history: &'a mut Vec<KeyValue>,
    },
    Prefix(&'a mut Vec<KeyValue>),
    Second {
        token_zero: u32,
        prefix: &'a [KeyValue],
    },
    Sequence {
        prior_tokens: &'a [u32],
        history: &'a [LayerKv],
        pending: &'a mut Vec<KeyValue>,
    },
}

impl Position<'_> {
    pub(super) fn trace_domain(&self, trace: &mut impl TraceSink) {
        let tokens = match self {
            Self::Second { token_zero, .. } => std::slice::from_ref(token_zero),
            Self::FirstBlock { prior_tokens, .. } | Self::Sequence { prior_tokens, .. } => {
                prior_tokens
            }
            _ => &[],
        };
        match tokens {
            [] => trace.absorb(b"OBORO-public-singleton-bf16-block-v1"),
            [first] => {
                trace.absorb(b"OBORO-public-bf16-pair-block-v1");
                trace.absorb(&first.to_le_bytes());
            }
            prefix => {
                trace.absorb(b"OBORO-public-bf16-first-block-prefix-v1");
                trace.absorb(&(prefix.len() as u64).to_le_bytes());
                for token in prefix {
                    trace.absorb(&token.to_le_bytes());
                }
            }
        }
    }

    pub(super) fn attend(
        &mut self,
        shape: &SingletonShape,
        layer: usize,
        query: &[u16],
        key: Vec<u16>,
        value: Vec<u16>,
        trace: &mut impl TraceSink,
    ) -> Result<Vec<u16>, NativeFpError> {
        trace_row(trace, b"query", query);
        trace_row(trace, b"key", &key);
        trace_row(trace, b"value", &value);
        let (context, current) = match self {
            Self::Sequence { history, .. } if history[layer].len > 0 => {
                let prior = &history[layer];
                trace.absorb(&prior.trace_bytes);
                let rotated_query = rotate(query, prior.len)?;
                let current = KeyValue {
                    key: rotate(&key, prior.len)?,
                    value,
                };
                trace_row(trace, b"rotated-query", &rotated_query);
                trace_row(trace, b"rotated-key", &current.key);
                let result = causal_attention_cached(shape, &rotated_query, prior, &current)?;
                trace_row(trace, b"scaled-score", &result.scores);
                trace_row(trace, b"attention-probability", &result.probabilities);
                (result.context, current)
            }
            _ => {
                let prior: &[KeyValue] = match self {
                    Self::Second { prefix, .. } => std::slice::from_ref(&prefix[layer]),
                    Self::FirstBlock { history, .. } => history,
                    _ => &[],
                };
                if prior.is_empty() {
                    let (scores, context) = attention(
                        shape.query_heads,
                        shape.kv_heads,
                        shape.head_width,
                        query,
                        &key,
                        &value,
                    )?;
                    trace_row(trace, b"scaled-score", &scores);
                    (context, KeyValue { key, value })
                } else {
                    for earlier in prior {
                        trace_row(trace, b"prior-key", &earlier.key);
                        trace_row(trace, b"prior-value", &earlier.value);
                    }
                    let rotated_query = rotate(query, prior.len())?;
                    let current = KeyValue {
                        key: rotate(&key, prior.len())?,
                        value,
                    };
                    trace_row(trace, b"rotated-query", &rotated_query);
                    trace_row(trace, b"rotated-key", &current.key);
                    let result = causal_attention(shape, &rotated_query, prior, &current)?;
                    trace_row(trace, b"scaled-score", &result.scores);
                    trace_row(trace, b"attention-probability", &result.probabilities);
                    (result.context, current)
                }
            }
        };
        match self {
            Self::Prefix(cache) | Self::FirstBlock { history: cache, .. } => cache.push(current),
            Self::Sequence { pending, .. } => pending.push(current),
            _ => {}
        }
        trace_row(trace, b"attention-context", &context);
        Ok(context)
    }
}

/// Complete dense graphs from empty history, with 128-lane Llama RoPE and at
/// most 1,024 positions. Each layer retains only its own authenticated K/V rows.
/// Callers bound the length they admit; the 32-position cohorts keep their own caps.
pub struct CausalSequence {
    shape: SingletonShape,
    epsilon_bits: u32,
    tokens: Vec<u32>,
    history: Vec<LayerKv>,
}

impl CausalSequence {
    pub fn new(shape: &SingletonShape, epsilon_bits: u32) -> Result<Self, NativeFpError> {
        shape.validate()?;
        if shape.head_width != HEAD || shape.layers > 32 {
            return Err(NativeFpError::Shape);
        }
        let epsilon = f32::from_bits(epsilon_bits);
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(NativeFpError::InvalidEncoding);
        }
        Ok(Self {
            shape: *shape,
            epsilon_bits,
            tokens: Vec::new(),
            history: (0..shape.layers)
                .map(|_| LayerKv::new(shape.kv_heads))
                .collect(),
        })
    }

    pub(crate) fn prefix(&self, len: usize) -> Result<Self, NativeFpError> {
        if len == 0 || len > self.tokens.len() {
            return Err(NativeFpError::Shape);
        }
        Ok(Self {
            shape: self.shape,
            epsilon_bits: self.epsilon_bits,
            tokens: self.tokens[..len].to_vec(),
            history: self.history.iter().map(|layer| layer.prefix(len)).collect(),
        })
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Layer-major, then position, then rotated key followed by unrotated value.
    pub(crate) fn encode_kv(&self, bytes: &mut Vec<u8>) {
        for layer in &self.history {
            for t in 0..layer.len {
                let start = t * HEAD;
                let end = start + HEAD;
                for head_k in &layer.keys {
                    for &word in &head_k[start..end] {
                        bytes.extend(word.to_le_bytes());
                    }
                }
                for head_v in &layer.values {
                    for &word in &head_v[start..end] {
                        bytes.extend(word.to_le_bytes());
                    }
                }
            }
        }
    }

    pub(crate) fn from_prefix(
        shape: &SingletonShape,
        epsilon_bits: u32,
        tokens: Vec<u32>,
        kv_bytes: &[u8],
    ) -> Result<Self, NativeFpError> {
        let mut sequence = Self::new(shape, epsilon_bits)?;
        let positions = tokens.len();
        if !(1..=MAX_SEQUENCE_POSITIONS).contains(&positions)
            || tokens.iter().any(|&t| t as usize >= shape.vocabulary_size)
        {
            return Err(NativeFpError::Shape);
        }
        // shape.validate() caps head_width * query_heads and kv_heads <= query_heads.
        let width = shape.kv_heads * shape.head_width;
        if kv_bytes.len() != 4 * width * positions * shape.layers {
            return Err(NativeFpError::Shape);
        }
        let mut rows = kv_bytes.chunks_exact(2 * width);
        let mut next = || -> Result<Vec<u16>, NativeFpError> {
            let bytes = rows.next().ok_or(NativeFpError::Shape)?;
            let words: Vec<_> = bytes
                .chunks_exact(2)
                .map(|w| u16::from_le_bytes([w[0], w[1]]))
                .collect();
            finite_row(&words, width)?;
            Ok(words)
        };
        for layer in &mut sequence.history {
            for _ in 0..positions {
                let kv = KeyValue {
                    key: next()?,
                    value: next()?,
                };
                layer.push(&kv);
            }
        }
        sequence.tokens = tokens;
        Ok(sequence)
    }

    /// Append exactly one position. Publish the new per-layer cache and token
    /// only after the complete graph, including its vocabulary head, succeeds.
    pub fn append<S: SingletonSource>(
        &mut self,
        token: u32,
        source: &mut S,
    ) -> Result<SingletonResult, S::Error> {
        self.append_inner(token, source, None)
    }

    fn append_inner<S: SingletonSource>(
        &mut self,
        token: u32,
        source: &mut S,
        traces: Option<&mut [Vec<u8>; 4]>,
    ) -> Result<SingletonResult, S::Error> {
        if self.tokens.len() == MAX_SEQUENCE_POSITIONS {
            return Err(NativeFpError::Shape.into());
        }
        let mut pending = Vec::with_capacity(self.shape.layers);
        let result = execute(
            &self.shape,
            token,
            self.epsilon_bits,
            source,
            &mut Position::Sequence {
                prior_tokens: &self.tokens,
                history: &self.history,
                pending: &mut pending,
            },
            traces,
        )?;
        if pending.len() != self.history.len() {
            return Err(NativeFpError::Shape.into());
        }
        for (history, current) in self.history.iter_mut().zip(&pending) {
            history.push(current);
        }
        self.tokens.push(token);
        Ok(result)
    }
}

/// Internal sources which can process four layers before receiving their
/// ordered audit callbacks. External SingletonSource implementations always
/// receive the audit immediately after each layer.
pub(crate) trait ReplaySource: SingletonSource {}

pub(crate) struct ReplaySequence {
    graph: CausalSequence,
    traces: Option<[Vec<u8>; 4]>,
}

impl ReplaySequence {
    pub(crate) fn new(shape: &SingletonShape, epsilon_bits: u32) -> Result<Self, NativeFpError> {
        let graph = CausalSequence::new(shape, epsilon_bits)?;
        #[cfg(feature = "simd-sha512")]
        let four = matches!(
            crate::PublicWordCompressor::backend(),
            oboro_sha512_simd::Sha512Backend::Avx2
        );
        #[cfg(not(feature = "simd-sha512"))]
        let four = false;
        Ok(Self {
            graph,
            traces: four.then(Default::default),
        })
    }

    pub(crate) fn append<S: ReplaySource>(
        &mut self,
        token: u32,
        source: &mut S,
    ) -> Result<SingletonResult, S::Error> {
        self.graph.append_inner(token, source, self.traces.as_mut())
    }
}

/// Four consecutive layers. Only the group owning this value can
/// advance these K/V histories, and a failed group drops the pipeline.
pub(crate) struct ReplayStripe {
    first: usize,
    replay: ReplaySequence,
}

impl ReplayStripe {
    pub(crate) const LAYERS: usize = 4;

    pub(crate) fn new(
        shape: &SingletonShape,
        epsilon: u32,
        first: usize,
    ) -> Result<Self, NativeFpError> {
        if first >= shape.layers || first % Self::LAYERS != 0 {
            return Err(NativeFpError::Shape);
        }
        Ok(Self {
            first,
            replay: ReplaySequence::new(shape, epsilon)?,
        })
    }

    pub(crate) fn advance<S: ReplaySource>(
        &mut self,
        prior: &[u32],
        token: u32,
        source: &mut S,
        row: &mut Option<super::ReplayRow>,
    ) -> Result<Option<SingletonResult>, S::Error> {
        let graph = &mut self.replay.graph;
        if graph.tokens != prior || prior.len() >= MAX_SEQUENCE_POSITIONS {
            return Err(NativeFpError::Shape.into());
        }
        let step = super::Step {
            shape: &graph.shape,
            token,
            epsilon: graph.epsilon_bits,
        };
        let current = match row.take() {
            None if self.first == 0 => super::ReplayRow::start(step, source)?,
            Some(r) if r.blocks.len() == self.first && r.token == token => r,
            _ => return Err(NativeFpError::Shape.into()),
        };
        let end = (self.first + Self::LAYERS).min(graph.shape.layers);
        let mut pending = Vec::with_capacity(end - self.first);
        let next = current.layers(
            step,
            end,
            source,
            &mut Position::Sequence {
                prior_tokens: prior,
                history: &graph.history,
                pending: &mut pending,
            },
            self.replay.traces.as_mut(),
        )?;
        if pending.len() != end - self.first {
            return Err(NativeFpError::Shape.into());
        }
        let result = if end == graph.shape.layers {
            Some(next.finish(step, source)?)
        } else {
            *row = Some(next);
            None
        };
        for (history, current) in graph.history[self.first..end].iter_mut().zip(&pending) {
            history.push(current);
        }
        graph.tokens.push(token);
        Ok(result)
    }
}

/// Execute the complete position-zero graph first. Its per-layer key/value
/// projection outputs are the only history supplied to the second graph. Each
/// source must authenticate the same registered model, the ordered token pair,
/// and its own position. The result at index one predicts the next token.
///
/// This version fixes 128-lane heads and the released Llama 3.1 8B RoPE scale.
/// Position one uses BF16 multiplies and adds with half-split rotary pairing.
/// It rounds each exact dot once, scales the BF16 score by 1/sqrt(128), then
/// applies stable two-key softmax and a single-rounded probability/value dot.
pub fn execute_pair<S: SingletonSource>(
    shape: &SingletonShape,
    tokens: [u32; 2],
    epsilon_bits: u32,
    first: &mut S,
    second: &mut S,
) -> Result<[SingletonResult; 2], S::Error> {
    if shape.head_width != HEAD || tokens[1] as usize >= shape.vocabulary_size {
        return Err(NativeFpError::Shape.into());
    }
    let mut prefix = Vec::new();
    let a = execute(
        shape,
        tokens[0],
        epsilon_bits,
        first,
        &mut Position::Prefix(&mut prefix),
        None,
    )?;
    let b = execute(
        shape,
        tokens[1],
        epsilon_bits,
        second,
        &mut Position::Second {
            token_zero: tokens[0],
            prefix: &prefix,
        },
        None,
    )?;
    Ok([a, b])
}

/// Execute only layer zero of a 1..=32 position prefix with empty initial KV.
/// The caller supplies and binds the residual inputs. Each position's source
/// provides input/post-attention norms and all seven projection outputs.
/// Results contain the outgoing residual and audit for each position in order.
pub fn execute_first_block<S: SingletonSource>(
    shape: &SingletonShape,
    tokens: &[u32],
    epsilon_bits: u32,
    residual_inputs: &[Vec<u16>],
    mut make_source: impl FnMut(usize) -> Result<S, S::Error>,
) -> Result<Vec<(Vec<u16>, BlockAudit)>, S::Error> {
    shape.validate()?;
    if shape.head_width != HEAD
        || !(1..=POSITIONS).contains(&tokens.len())
        || tokens.len() != residual_inputs.len()
        || tokens.iter().any(|&t| t as usize >= shape.vocabulary_size)
    {
        return Err(NativeFpError::Shape.into());
    }
    let eps = f32::from_bits(epsilon_bits);
    if !eps.is_finite() || eps <= 0.0 {
        return Err(NativeFpError::InvalidEncoding.into());
    }
    let mut history = Vec::with_capacity(tokens.len());
    let mut results = Vec::with_capacity(tokens.len());
    for (p, (&token, state)) in tokens.iter().zip(residual_inputs).enumerate() {
        finite_row(state, shape.width)?;
        let mut source = make_source(p)?;
        let mut position = Position::FirstBlock {
            prior_tokens: &tokens[..p],
            history: &mut history,
        };
        let result = block(
            shape,
            token,
            0,
            epsilon_bits,
            state,
            &mut source,
            &mut position,
        )?;
        source.completed_block(&result.1)?;
        results.push(result);
    }
    Ok(results)
}

fn coefficient(position: usize, lane: usize) -> u16 {
    let index = position * HEAD + lane;
    u16::from_le_bytes([COEFFICIENTS[2 * index], COEFFICIENTS[2 * index + 1]])
}

/// The half-split rotation applies four rounded products and two rounded
/// sums independently per pair, matching unfused BF16 elementwise operations.
fn rotate(words: &[u16], position: usize) -> Result<Vec<u16>, NativeFpError> {
    let mut cos_f = [0.0f64; HALF];
    let mut sin_f = [0.0f64; HALF];
    for i in 0..HALF {
        cos_f[i] = widened(coefficient(position, i));
        sin_f[i] = widened(coefficient(position, i + HALF));
    }
    let mut rotated = Vec::with_capacity(words.len());
    for head in words.chunks_exact(HEAD) {
        let mut y = [0; HEAD];
        for i in 0..HALF {
            let (a, b) = (head[i], head[i + HALF]);
            let (af, bf, neg_bf) = (widened(a), widened(b), widened(b ^ 0x8000));
            let (c, s) = (cos_f[i], sin_f[i]);
            y[i] = nearest(widened(nearest(af * c)?) + widened(nearest(neg_bf * s)?))?;
            y[i + HALF] = nearest(widened(nearest(bf * c)?) + widened(nearest(af * s)?))?;
        }
        rotated.extend_from_slice(&y);
    }
    Ok(rotated)
}

/// Subtract the largest score (one exponential equals 1). For shifts down
/// to -128, take the smallest admitted magnitude for the BF16-rounded shift.
fn softmax(scores: &[u16]) -> Result<Vec<u16>, NativeFpError> {
    let max = scores
        .iter()
        .map(|&w| widened(w))
        .reduce(f64::max)
        .ok_or(NativeFpError::Shape)?;
    let mut terms = Vec::with_capacity(scores.len());
    for &w in scores {
        let shift = widened(w) - max;
        let e = if shift == 0.0 {
            0x3f80
        } else if shift <= -128.0 {
            0
        } else {
            Bf16Unary::Exp
                .accepted_magnitudes(nearest(shift)?)?
                .ok_or(NativeFpError::EnclosureMismatch)?
                .0
        };
        terms.push(e);
    }
    normalize_bf16_exp_terms(&mut terms)?;
    Ok(terms)
}

struct CausalAttention {
    scores: Vec<u16>,
    probabilities: Vec<u16>,
    context: Vec<u16>,
}

#[inline]
fn scaled_table() -> &'static [u16] {
    static SCALED: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    SCALED.get_or_init(|| (0..=0x7f7f).map(|w| scaled_score(w, HEAD)).collect())
}

// BF16 products are exact in binary64, even for subnormals. For n <= 16384
// additions the usual forward error is at most gamma_n * sum(abs(products)),
// gamma_n = n*u/(1-n*u), u = 2^-53. Four times n*EPSILON also covers
// rounding the mass and the two endpoints. Midpoints can use the integer dot.
#[inline]
fn certified_word(sum: f64, mass: f64, terms: usize) -> Option<u16> {
    if mass == 0.0 {
        return Some(0);
    }
    let margin = (4.0 * terms as f64 * f64::EPSILON) * mass;
    let lower = nearest(sum - margin).ok()?;
    let upper = nearest(sum + margin).ok()?;
    (lower == upper).then_some(lower)
}

/// Single-rounded public BF16 matrix-vector product for CPU capture.
/// Use the same enclosure as attention. Unresolved cells (including
/// cancellations and midpoints) go through the exact integer oracle.
#[cfg(feature = "proving")]
pub fn project_cpu(weights: &[u16], input: &[u16]) -> Result<Vec<u16>, NativeFpError> {
    let k = input.len();
    if !(1..=super::MAX_NATIVE_DOT_LEN).contains(&k) || weights.is_empty() || weights.len() % k != 0
    {
        return Err(NativeFpError::Shape);
    }
    finite_row(input, k)?;
    let x: Vec<_> = input.iter().copied().map(widened).collect();
    weights
        .chunks_exact(k)
        .map(|row| {
            let exact = || bf16_dot(row, input).map(|d| d.bits);
            if k % 8 != 0 {
                return exact();
            }
            let mut sums = [0.0; 8];
            let mut mass = [0.0; 8];
            for (w, v) in row.chunks_exact(8).zip(x.chunks_exact(8)) {
                for j in 0..8 {
                    let t = widened(w[j]) * v[j];
                    sums[j] += t;
                    mass[j] += t.abs();
                }
            }
            // Non-finite weights also force exact() and its typed rejection.
            certified_word(sums.iter().sum(), mass.iter().sum(), k).map_or_else(exact, Ok)
        })
        .collect()
}

fn score_dot(query: &[u16], key: &[u16]) -> Result<u16, NativeFpError> {
    if query.len() != HEAD || key.len() != HEAD {
        return Err(NativeFpError::Shape);
    }
    let mut sums = [0.0; 4];
    let mut masses = [0.0; 4];
    for (q, k) in query.chunks_exact(4).zip(key.chunks_exact(4)) {
        for lane in 0..4 {
            let term = widened(q[lane]) * widened(k[lane]);
            sums[lane] += term;
            masses[lane] += term.abs();
        }
    }
    certified_word(sums.iter().sum(), masses.iter().sum(), HEAD)
        .map_or_else(|| bf16_dot(query, key).map(|d| d.bits), Ok)
}

/// Evaluate 4 GQA query heads against one 128-lane key vector simultaneously,
/// keeping all 8 SIMD accumulators live in registers with one pass over `k`.
#[inline]
fn dot4_f64_f32(q: &[[f64; HEAD]; 4], q_abs: &[[f64; HEAD]; 4], k: &[f32]) -> ([f64; 4], [f64; 4]) {
    let mut s0 = [0.0f64; 4];
    let mut m0 = [0.0f64; 4];
    let mut s1 = [0.0f64; 4];
    let mut m1 = [0.0f64; 4];
    let mut s2 = [0.0f64; 4];
    let mut m2 = [0.0f64; 4];
    let mut s3 = [0.0f64; 4];
    let mut m3 = [0.0f64; 4];
    let (q0, q1, q2, q3) = (&q[0], &q[1], &q[2], &q[3]);
    let (a0, a1, a2, a3) = (&q_abs[0], &q_abs[1], &q_abs[2], &q_abs[3]);
    for j in (0..HEAD).step_by(4) {
        let kv = [
            f64::from(k[j]),
            f64::from(k[j + 1]),
            f64::from(k[j + 2]),
            f64::from(k[j + 3]),
        ];
        let ka = [kv[0].abs(), kv[1].abs(), kv[2].abs(), kv[3].abs()];
        for lane in 0..4 {
            let idx = j + lane;
            s0[lane] += q0[idx] * kv[lane];
            m0[lane] += a0[idx] * ka[lane];
            s1[lane] += q1[idx] * kv[lane];
            m1[lane] += a1[idx] * ka[lane];
            s2[lane] += q2[idx] * kv[lane];
            m2[lane] += a2[idx] * ka[lane];
            s3[lane] += q3[idx] * kv[lane];
            m3[lane] += a3[idx] * ka[lane];
        }
    }
    (
        [
            (s0[0] + s0[1]) + (s0[2] + s0[3]),
            (s1[0] + s1[1]) + (s1[2] + s1[3]),
            (s2[0] + s2[1]) + (s2[2] + s2[3]),
            (s3[0] + s3[1]) + (s3[2] + s3[3]),
        ],
        [
            (m0[0] + m0[1]) + (m0[2] + m0[3]),
            (m1[0] + m1[1]) + (m1[2] + m1[3]),
            (m2[0] + m2[1]) + (m2[2] + m2[3]),
            (m3[0] + m3[1]) + (m3[2] + m3[3]),
        ],
    )
}

#[inline]
fn dot1_f64_f32(q: &[f64; HEAD], q_abs: &[f64; HEAD], k: &[f32]) -> (f64, f64) {
    let mut s = [0.0f64; 4];
    let mut m = [0.0f64; 4];
    for j in (0..HEAD).step_by(4) {
        for lane in 0..4 {
            let idx = j + lane;
            let kv = f64::from(k[idx]);
            s[lane] += q[idx] * kv;
            m[lane] += q_abs[idx] * kv.abs();
        }
    }
    ((s[0] + s[1]) + (s[2] + s[3]), (m[0] + m[1]) + (m[2] + m[3]))
}

fn causal_attention_cached(
    shape: &SingletonShape,
    query: &[u16],
    prior: &LayerKv,
    current: &KeyValue,
) -> Result<CausalAttention, NativeFpError> {
    let prior_len = prior.len;
    let n = prior_len + 1;
    let mut scores = Vec::with_capacity(n * shape.query_heads);
    let mut probabilities = Vec::with_capacity(n * shape.query_heads);
    let mut context = Vec::with_capacity(shape.width);
    let group = shape.query_heads / shape.kv_heads;
    let scaled = scaled_table();
    let mut values = Vec::with_capacity(n);

    for kv_head in 0..shape.kv_heads {
        let k_prior_f32 = &prior.keys_f32[kv_head];
        let v_prior_f32 = &prior.values_f32[kv_head];
        let k_prior_u16 = &prior.keys[kv_head];
        let v_prior_u16 = &prior.values[kv_head];
        let cur_k_u16 = &current.key[kv_head * HEAD..(kv_head + 1) * HEAD];
        let cur_v_u16 = &current.value[kv_head * HEAD..(kv_head + 1) * HEAD];
        let cur_k_f32: [f32; HEAD] =
            std::array::from_fn(|j| f32::from_bits(u32::from(cur_k_u16[j]) << 16));
        let cur_v_f64: [f64; HEAD] = std::array::from_fn(|j| widened(cur_v_u16[j]));
        let cur_v_abs: [f64; HEAD] = std::array::from_fn(|j| cur_v_f64[j].abs());
        let q_base = kv_head * group;

        if group == 4 {
            let q_u16: [&[u16]; 4] = std::array::from_fn(|g| {
                let start = (q_base + g) * HEAD;
                &query[start..start + HEAD]
            });
            let q_f64: [[f64; HEAD]; 4] =
                std::array::from_fn(|g| std::array::from_fn(|j| widened(q_u16[g][j])));
            let q_abs: [[f64; HEAD]; 4] =
                std::array::from_fn(|g| std::array::from_fn(|j| q_f64[g][j].abs()));

            let mut head_scores: [Vec<u16>; 4] = std::array::from_fn(|_| Vec::with_capacity(n));
            for (t, k_chunk) in k_prior_f32.chunks_exact(HEAD).enumerate() {
                let (sums, masses) = dot4_f64_f32(&q_f64, &q_abs, k_chunk);
                for g in 0..4 {
                    let dot = match certified_word(sums[g], masses[g], HEAD) {
                        Some(w) => w,
                        None => bf16_dot(q_u16[g], &k_prior_u16[t * HEAD..(t + 1) * HEAD])?.bits,
                    };
                    head_scores[g].push((dot & 0x8000) | scaled[usize::from(dot & 0x7fff)]);
                }
            }
            let (sums, masses) = dot4_f64_f32(&q_f64, &q_abs, &cur_k_f32);
            for g in 0..4 {
                let dot = match certified_word(sums[g], masses[g], HEAD) {
                    Some(w) => w,
                    None => bf16_dot(q_u16[g], cur_k_u16)?.bits,
                };
                head_scores[g].push((dot & 0x8000) | scaled[usize::from(dot & 0x7fff)]);
            }

            let head_probs = [
                softmax(&head_scores[0])?,
                softmax(&head_scores[1])?,
                softmax(&head_scores[2])?,
                softmax(&head_scores[3])?,
            ];

            let mut sums = [[0.0f64; HEAD]; 4];
            let mut masses = [[0.0f64; HEAD]; 4];
            let mut v_f64 = [0.0f64; HEAD];
            let mut v_abs = [0.0f64; HEAD];
            for (t, v_chunk) in v_prior_f32.chunks_exact(HEAD).enumerate() {
                let p0 = head_probs[0][t];
                let p1 = head_probs[1][t];
                let p2 = head_probs[2][t];
                let p3 = head_probs[3][t];
                if (p0 | p1 | p2 | p3) == 0 {
                    continue;
                }
                for lane in 0..HEAD {
                    let v = f64::from(v_chunk[lane]);
                    v_f64[lane] = v;
                    v_abs[lane] = v.abs();
                }
                for (g, &prob) in [p0, p1, p2, p3].iter().enumerate() {
                    if prob != 0 {
                        let w = widened(prob);
                        let wa = w.abs();
                        let s_row = &mut sums[g];
                        let m_row = &mut masses[g];
                        for lane in 0..HEAD {
                            s_row[lane] += w * v_f64[lane];
                            m_row[lane] += wa * v_abs[lane];
                        }
                    }
                }
            }
            for g in 0..4 {
                let prob = head_probs[g][prior_len];
                if prob != 0 {
                    let w = widened(prob);
                    let wa = w.abs();
                    let s_row = &mut sums[g];
                    let m_row = &mut masses[g];
                    for lane in 0..HEAD {
                        s_row[lane] += w * cur_v_f64[lane];
                        m_row[lane] += wa * cur_v_abs[lane];
                    }
                }
            }

            for g in 0..4 {
                scores.extend_from_slice(&head_scores[g]);
                probabilities.extend_from_slice(&head_probs[g]);
                for lane in 0..HEAD {
                    let word = match certified_word(sums[g][lane], masses[g][lane], n) {
                        Some(w) => w,
                        None => {
                            values.clear();
                            for t in 0..prior_len {
                                values.push(v_prior_u16[t * HEAD + lane]);
                            }
                            values.push(cur_v_u16[lane]);
                            bf16_dot(&head_probs[g], &values)?.bits
                        }
                    };
                    context.push(word);
                }
            }
        } else {
            for g in 0..group {
                let start = (q_base + g) * HEAD;
                let q_u16 = &query[start..start + HEAD];
                let q_f64: [f64; HEAD] = std::array::from_fn(|j| widened(q_u16[j]));
                let q_abs: [f64; HEAD] = std::array::from_fn(|j| q_f64[j].abs());
                let score_start = scores.len();
                for (t, k_chunk) in k_prior_f32.chunks_exact(HEAD).enumerate() {
                    let (sum, mass) = dot1_f64_f32(&q_f64, &q_abs, k_chunk);
                    let dot = match certified_word(sum, mass, HEAD) {
                        Some(w) => w,
                        None => bf16_dot(q_u16, &k_prior_u16[t * HEAD..(t + 1) * HEAD])?.bits,
                    };
                    scores.push((dot & 0x8000) | scaled[usize::from(dot & 0x7fff)]);
                }
                let (sum, mass) = dot1_f64_f32(&q_f64, &q_abs, &cur_k_f32);
                let dot = match certified_word(sum, mass, HEAD) {
                    Some(w) => w,
                    None => bf16_dot(q_u16, cur_k_u16)?.bits,
                };
                scores.push((dot & 0x8000) | scaled[usize::from(dot & 0x7fff)]);

                let p = softmax(&scores[score_start..])?;
                let mut sums = [0.0f64; HEAD];
                let mut masses = [0.0f64; HEAD];
                for (&prob, v_chunk) in p[..prior_len].iter().zip(v_prior_f32.chunks_exact(HEAD)) {
                    if prob == 0 {
                        continue;
                    }
                    let w = widened(prob);
                    let wa = w.abs();
                    for lane in 0..HEAD {
                        let v = f64::from(v_chunk[lane]);
                        sums[lane] += w * v;
                        masses[lane] += wa * v.abs();
                    }
                }
                if p[prior_len] != 0 {
                    let w = widened(p[prior_len]);
                    let wa = w.abs();
                    for lane in 0..HEAD {
                        sums[lane] += w * cur_v_f64[lane];
                        masses[lane] += wa * cur_v_abs[lane];
                    }
                }
                for lane in 0..HEAD {
                    let word = match certified_word(sums[lane], masses[lane], n) {
                        Some(w) => w,
                        None => {
                            values.clear();
                            for t in 0..prior_len {
                                values.push(v_prior_u16[t * HEAD + lane]);
                            }
                            values.push(cur_v_u16[lane]);
                            bf16_dot(&p, &values)?.bits
                        }
                    };
                    context.push(word);
                }
                probabilities.extend_from_slice(&p);
            }
        }
    }
    Ok(CausalAttention {
        scores,
        probabilities,
        context,
    })
}

fn causal_attention(
    shape: &SingletonShape,
    query: &[u16],
    prior: &[KeyValue],
    current: &KeyValue,
) -> Result<CausalAttention, NativeFpError> {
    let n = prior.len() + 1;
    let mut scores = Vec::with_capacity(n * shape.query_heads);
    let mut probabilities = Vec::with_capacity(n * shape.query_heads);
    let mut context = Vec::with_capacity(shape.width);
    let group = shape.query_heads / shape.kv_heads;
    let history = || prior.iter().chain(std::iter::once(current));
    let mut values = Vec::new();
    let scaled = scaled_table();
    for (head, q) in query.chunks_exact(HEAD).enumerate() {
        let i = (head / group) * HEAD;
        for kv in history() {
            let dot = score_dot(q, &kv.key[i..i + HEAD])?;
            scores.push((dot & 0x8000) | scaled[usize::from(dot & 0x7fff)]);
        }
        let p = softmax(&scores[scores.len() - n..])?;
        let mut sums = [0.0; HEAD];
        let mut masses = [0.0; HEAD];
        for (&prob, kv) in p.iter().zip(history()) {
            let weight = widened(prob);
            for (lane, &word) in kv.value[i..i + HEAD].iter().enumerate() {
                let term = weight * widened(word);
                sums[lane] += term;
                masses[lane] += term.abs();
            }
        }
        for lane in 0..HEAD {
            let word = match certified_word(sums[lane], masses[lane], n) {
                Some(word) => word,
                None => {
                    values.clear();
                    values.extend(history().map(|kv| kv.value[i + lane]));
                    bf16_dot(&p, &values)?.bits
                }
            };
            context.push(word);
        }
        probabilities.extend_from_slice(&p);
    }
    Ok(CausalAttention {
        scores,
        probabilities,
        context,
    })
}

#[cfg(test)]
mod tests;
