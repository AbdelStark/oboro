//! Public causal attention for exactly two positions in Llama 3.1 8B.

use super::arithmetic::{attention, nearest, product, scaled_score, widened};
use super::{execute, trace_row, SingletonResult, SingletonShape, SingletonSource};
use oboro_core::Sha512;
use oboro_ir::native_fp::{bf16_dot, Bf16Unary, NativeFpError};

const HEAD: usize = 128;
const HALF: usize = HEAD / 2;
// Little-endian BF16 cos[0..64], sin[0..64]. The checked-in generator
// scripts/generate-llama31-rope-pair.py encloses their exact real values.
const COEFFICIENTS: &[u8; HEAD * 2] = include_bytes!("rope-position-one.bin");

pub(super) struct KeyValue {
    key: Vec<u16>,
    value: Vec<u16>,
}

pub(super) enum Position<'a> {
    Singleton,
    Prefix(&'a mut Vec<KeyValue>),
    Second {
        token_zero: u32,
        prefix: &'a [KeyValue],
    },
}

impl Position<'_> {
    pub(super) fn trace_domain(&self, trace: &mut Sha512) {
        if let Self::Second { token_zero, .. } = self {
            trace.update(b"OBORO-public-bf16-pair-block-v1");
            trace.update(&token_zero.to_le_bytes());
        } else {
            trace.update(b"OBORO-public-singleton-bf16-block-v1");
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
        let context = if let Self::Second { prefix, .. } = self {
            let prior = &prefix[layer];
            trace_row(trace, b"prior-key", &prior.key);
            trace_row(trace, b"prior-value", &prior.value);
            let rotated_query = rotate(query)?;
            let rotated_key = rotate(&key)?;
            trace_row(trace, b"rotated-query", &rotated_query);
            trace_row(trace, b"rotated-key", &rotated_key);
            let pair = two_key_attention(shape, &rotated_query, &rotated_key, &value, prior)?;
            trace_row(trace, b"scaled-score", &pair.scores);
            trace_row(trace, b"attention-probability", &pair.probabilities);
            pair.context
        } else {
            let (scores, context) = attention(
                shape.query_heads,
                shape.kv_heads,
                shape.head_width,
                query,
                &key,
                &value,
            )?;
            trace_row(trace, b"scaled-score", &scores);
            if let Self::Prefix(cache) = self {
                cache.push(KeyValue { key, value });
            }
            context
        };
        trace_row(trace, b"attention-context", &context);
        Ok(context)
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

fn coefficient(index: usize) -> u16 {
    u16::from_le_bytes([COEFFICIENTS[2 * index], COEFFICIENTS[2 * index + 1]])
}

/// The half-split rotation applies four rounded products and two rounded
/// sums independently per pair, matching unfused BF16 elementwise operations.
fn rotate(words: &[u16]) -> Result<Vec<u16>, NativeFpError> {
    let mut rotated = Vec::with_capacity(words.len());
    for head in words.chunks_exact(HEAD) {
        let mut y = [0; HEAD];
        for i in 0..HALF {
            let (a, b) = (head[i], head[i + HALF]);
            let (cos, sin) = (coefficient(i), coefficient(i + HALF));
            y[i] = nearest(widened(product(a, cos)?) + widened(product(b ^ 0x8000, sin)?))?;
            y[i + HALF] = nearest(widened(product(b, cos)?) + widened(product(a, sin)?))?;
        }
        rotated.extend_from_slice(&y);
    }
    Ok(rotated)
}

/// RNE(n/(1+e)), with 0<=e<=1 and n in {e,1}. Test the adjacent BF16
/// midpoints against the exact rational by cross multiplication. Whenever
/// m<=n<=2m, Sterbenz's lemma makes n-m exact; m*e has at most 17
/// significant bits and exponent at least -267. Both are exact in binary64.
fn probability(n: f64, e: f64) -> u16 {
    let mut lo = 0;
    let mut hi = 0x3f80;
    while lo < hi {
        let k = lo + (hi - lo) / 2;
        let m = (widened(k) + widened(k + 1)) * 0.5;
        let above = if n > 2.0 * m {
            true
        } else if n < m {
            false
        } else {
            let d = n - m;
            let rhs = m * e;
            d > rhs || (d == rhs && k & 1 != 0)
        };
        if above {
            lo = k + 1;
        } else {
            hi = k;
        }
    }
    lo
}

/// Subtract the largest score and round the shift to BF16. The maximum term
/// contributes exp(0)=1. Use the smallest admitted magnitude for exp(shift)
/// and round each probability independently from its exact dyadic ratio. For
/// shifts <= -128 even the real exponential is below half the least subnormal.
fn softmax(scores: [u16; 2]) -> Result<[u16; 2], NativeFpError> {
    let a = widened(scores[0]);
    let b = widened(scores[1]);
    let shift = -(a - b).abs();
    let e = if shift <= -128.0 {
        0
    } else {
        Bf16Unary::Exp
            .accepted_magnitudes(nearest(shift)?)?
            .ok_or(NativeFpError::EnclosureMismatch)?
            .0
    };
    let e = widened(e);
    let (smaller, larger) = (probability(e, e), probability(1.0, e));
    Ok(if a < b {
        [smaller, larger]
    } else {
        [larger, smaller]
    })
}

struct TwoKeyAttention {
    scores: Vec<u16>,
    probabilities: Vec<u16>,
    context: Vec<u16>,
}

fn two_key_attention(
    shape: &SingletonShape,
    query: &[u16],
    key: &[u16],
    value: &[u16],
    prior: &KeyValue,
) -> Result<TwoKeyAttention, NativeFpError> {
    let mut scores = Vec::with_capacity(2 * shape.query_heads);
    let mut probabilities = Vec::with_capacity(2 * shape.query_heads);
    let mut context = Vec::with_capacity(shape.width);
    let group = shape.query_heads / shape.kv_heads;
    for (head, q) in query.chunks_exact(HEAD).enumerate() {
        let i = (head / group) * HEAD;
        let range = i..i + HEAD;
        let s = [
            scaled_score(bf16_dot(q, &prior.key[range.clone()])?.bits, HEAD),
            scaled_score(bf16_dot(q, &key[range.clone()])?.bits, HEAD),
        ];
        let p = softmax(s)?;
        scores.extend_from_slice(&s);
        probabilities.extend_from_slice(&p);
        for (&old, &new) in prior.value[range.clone()].iter().zip(&value[range]) {
            context.push(bf16_dot(&p, &[old, new])?.bits);
        }
    }
    Ok(TwoKeyAttention {
        scores,
        probabilities,
        context,
    })
}

#[cfg(test)]
mod tests;
