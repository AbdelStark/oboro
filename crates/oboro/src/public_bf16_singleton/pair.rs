//! Public causal attention with Llama 3.1 8B rotary coefficients.

use super::arithmetic::{attention, nearest, product, scaled_score, widened};
use super::{
    block, execute, finite_row, trace_row, BlockAudit, SingletonResult, SingletonShape,
    SingletonSource,
};
use oboro_core::Sha512;
use oboro_ir::native_fp::{bf16_dot, normalize_bf16_exp_terms, Bf16Unary, NativeFpError};

mod prior_trace;
pub(crate) use prior_trace::PriorTraceWorker;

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
        history: &'a [Vec<KeyValue>],
        pending: &'a mut Vec<KeyValue>,
        trace_worker: Option<&'a mut PriorTraceWorker>,
        framed: Option<&'a mut prior_trace::FramedHistory>,
    },
}

impl Position<'_> {
    pub(super) fn trace_domain(&self, trace: &mut Sha512) {
        let tokens = match self {
            Self::Second { token_zero, .. } => std::slice::from_ref(token_zero),
            Self::FirstBlock { prior_tokens, .. } | Self::Sequence { prior_tokens, .. } => {
                prior_tokens
            }
            _ => &[],
        };
        match tokens {
            [] => trace.update(b"OBORO-public-singleton-bf16-block-v1"),
            [first] => {
                trace.update(b"OBORO-public-bf16-pair-block-v1");
                trace.update(&first.to_le_bytes());
            }
            prefix => {
                trace.update(b"OBORO-public-bf16-first-block-prefix-v1");
                trace.update(&(prefix.len() as u64).to_le_bytes());
                for token in prefix {
                    trace.update(&token.to_le_bytes());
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
        trace: &mut Sha512,
    ) -> Result<Vec<u16>, NativeFpError> {
        trace_row(trace, b"query", query);
        trace_row(trace, b"key", &key);
        trace_row(trace, b"value", &value);
        let (prior, worker, framed): (&[KeyValue], _, _) = match self {
            Self::Second { prefix, .. } => (std::slice::from_ref(&prefix[layer]), None, None),
            Self::FirstBlock { history, .. } => (history, None, None),
            Self::Sequence {
                history,
                trace_worker,
                framed,
                ..
            } => (
                &history[layer],
                trace_worker.as_deref_mut(),
                framed.as_deref_mut().map(|cache| &mut cache.layers[layer]),
            ),
            _ => (&[], None, None),
        };
        let (context, current) = if prior.is_empty() {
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
            let (rotated_query, current, result) =
                prior_trace::with_prior(worker, framed, trace, prior, || {
                    let rotated_query = rotate(query, prior.len())?;
                    let current = KeyValue {
                        key: rotate(&key, prior.len())?,
                        value,
                    };
                    let result = causal_attention(shape, &rotated_query, prior, &current)?;
                    Ok((rotated_query, current, result))
                })?;
            trace_row(trace, b"rotated-query", &rotated_query);
            trace_row(trace, b"rotated-key", &current.key);
            trace_row(trace, b"scaled-score", &result.scores);
            trace_row(trace, b"attention-probability", &result.probabilities);
            (result.context, current)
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
    history: Vec<Vec<KeyValue>>,
    framed: Option<prior_trace::FramedHistory>,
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
            framed: None,
            history: (0..shape.layers).map(|_| Vec::new()).collect(),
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
            framed: None,
            history: self
                .history
                .iter()
                .map(|layer| layer[..len].to_vec())
                .collect(),
        })
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Layer-major, then position, then rotated key followed by unrotated value.
    pub(crate) fn encode_kv(&self, bytes: &mut Vec<u8>) {
        for layer in &self.history {
            for kv in layer {
                for &word in kv.key.iter().chain(&kv.value) {
                    bytes.extend(word.to_le_bytes());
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
                layer.push(KeyValue {
                    key: next()?,
                    value: next()?,
                });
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
        self.append_with_trace(token, source, None)
    }

    pub(crate) fn append_with_trace<S: SingletonSource>(
        &mut self,
        token: u32,
        source: &mut S,
        trace_worker: Option<&mut PriorTraceWorker>,
    ) -> Result<SingletonResult, S::Error> {
        if self.tokens.len() == MAX_SEQUENCE_POSITIONS {
            return Err(NativeFpError::Shape.into());
        }
        if self.framed.is_none() {
            if let Some(worker) = &trace_worker {
                self.framed =
                    prior_trace::FramedHistory::from_history(&self.history, worker.capacity);
            }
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
                trace_worker,
                framed: self.framed.as_mut(),
            },
        );
        let result = match result {
            Ok(output) => output,
            Err(error) => {
                self.framed = None;
                return Err(error);
            }
        };
        if pending.len() != self.history.len() {
            return Err(NativeFpError::Shape.into());
        }
        // Publish the derived bytes only after the vocabulary head succeeds.
        // On capacity exhaustion discard the entire derived cache. The numeric
        // history below remains authoritative for every later reconstruction.
        if self
            .framed
            .as_mut()
            .is_some_and(|cache| cache.append(&pending).is_none())
        {
            self.framed = None;
        }
        for (history, current) in self.history.iter_mut().zip(pending) {
            history.push(current);
        }
        self.tokens.push(token);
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
    let mut rotated = Vec::with_capacity(words.len());
    for head in words.chunks_exact(HEAD) {
        let mut y = [0; HEAD];
        for i in 0..HALF {
            let (a, b) = (head[i], head[i + HALF]);
            let (cos, sin) = (coefficient(position, i), coefficient(position, i + HALF));
            y[i] = nearest(widened(product(a, cos)?) + widened(product(b ^ 0x8000, sin)?))?;
            y[i + HALF] = nearest(widened(product(b, cos)?) + widened(product(a, sin)?))?;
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

// BF16 products are exact in binary64, even for subnormals. For n <= 1024
// additions the usual forward error is at most gamma_n * sum(abs(products)),
// gamma_n = n*u/(1-n*u), u = 2^-53. Four times n*EPSILON also covers
// rounding the mass and the two endpoints. Midpoints can use the integer dot.
fn certified_word(sum: f64, mass: f64, terms: usize) -> Option<u16> {
    if mass == 0.0 {
        return Some(0);
    }
    let margin = (4.0 * terms as f64 * f64::EPSILON) * mass;
    let lower = nearest(sum - margin).ok()?;
    let upper = nearest(sum + margin).ok()?;
    (lower == upper).then_some(lower)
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
    static SCALED: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    let scaled = SCALED.get_or_init(|| (0..=0x7f7f).map(|w| scaled_score(w, HEAD)).collect());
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
