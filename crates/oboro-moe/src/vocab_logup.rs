//! Public MSB-split vocabulary pushforwards from RFC-0006 §5.

use crate::pushforward::visit_basis;
use crate::{MoeError, Vocabulary};
use oboro_core::{
    ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags, Sha512, Transcript512, M31,
};

const CHUNK: usize = 1 << 16;
const MAX_TOKENS: usize = 1 << 20;

fn validate_tokens(
    vocabulary: Vocabulary,
    tokens: &[u32],
    point: &[Ext12M31],
) -> Result<(), MoeError> {
    if !(1..=MAX_TOKENS).contains(&tokens.len())
        || point.len() != tokens.len().next_power_of_two().ilog2() as usize
    {
        return Err(MoeError::InvalidPushforwardGeometry);
    }
    // On the last high chunk this leaves exactly 62,720 or 5,440 valid low indices.
    if tokens
        .iter()
        .any(|&token| token >= vocabulary.size() as u32)
    {
        return Err(MoeError::TokenOutOfVocabulary);
    }
    Ok(())
}

/// Compute the chunk-major table `m[v] = Σ_{t : token[t] = v} eq(token_point, t)`.
/// Coordinates run from low to high bits. Only supplied token positions contribute,
/// including for non-power-of-two windows. Padded vocabulary entries are zero.
pub fn public_vocab_multiplicities(
    vocabulary: Vocabulary,
    tokens: &[u32],
    token_point: &[Ext12M31],
) -> Result<Vec<Ext12M31>, MoeError> {
    validate_tokens(vocabulary, tokens, token_point)?;
    let mut values = vec![Ext12M31::ZERO; vocabulary.padded()];
    visit_basis(token_point, 0, tokens.len(), Ext12M31::ONE, &mut |t, eq| {
        values[tokens[t] as usize] += eq;
    });
    Ok(values)
}

/// For each high chunk h independently, check
/// `Σ_{t : high(token[t]) = h} eq(token_point,t)/(α − low(token[t])) = Σ_u m[h,u]/(α − u)`.
///
/// The caller supplies public token IDs, a public point and all padded 2¹⁶-entry
/// chunks in order. A standalone transcript binds those inputs before drawing a
/// shared α. The arithmetic takes O(T + padded vocabulary size) time and O(2¹⁶)
/// scratch space. It checks clear data, without producing a GKR or PCS proof.
pub fn check_public_vocab_logup(
    vocabulary: Vocabulary,
    tokens: &[u32],
    token_point: &[Ext12M31],
    claimed: &[Ext12M31],
) -> Result<(), MoeError> {
    if claimed.len() != vocabulary.padded() {
        return Err(MoeError::InvalidPushforwardGeometry);
    }
    validate_tokens(vocabulary, tokens, token_point)?;
    if claimed[vocabulary.size()..]
        .iter()
        .any(|&m| m != Ext12M31::ZERO)
    {
        return Err(MoeError::PushforwardResidueMismatch);
    }
    let alpha = lookup_challenge(vocabulary, tokens, token_point, claimed)?;
    let inverses = low_inverses(alpha, tokens, claimed)?;
    let mut token_sums = vec![Ext12M31::ZERO; claimed.len() / CHUNK];
    visit_basis(token_point, 0, tokens.len(), Ext12M31::ONE, &mut |t, eq| {
        let token = tokens[t] as usize;
        token_sums[token / CHUNK] += eq * inverses[token % CHUNK];
    });
    for (chunk, expected) in claimed.chunks_exact(CHUNK).zip(token_sums) {
        let mut sum = Ext12M31::ZERO;
        for (&m, &inverse) in chunk.iter().zip(&inverses) {
            if m != Ext12M31::ZERO {
                sum += m * inverse;
            }
        }
        if sum != expected {
            return Err(MoeError::PushforwardResidueMismatch);
        }
    }
    Ok(())
}

fn lookup_challenge(
    vocabulary: Vocabulary,
    tokens: &[u32],
    point: &[Ext12M31],
    claimed: &[Ext12M31],
) -> Result<Ext12M31, MoeError> {
    let mut inputs = Sha512::new();
    inputs.update(b"OBRO-public-vocab-inputs-v1");
    inputs.update(&(vocabulary.size() as u32).to_le_bytes());
    inputs.update(&(tokens.len() as u32).to_le_bytes());
    for token in tokens {
        inputs.update(&token.to_le_bytes());
    }
    for r in point {
        inputs.update(&r.to_le_bytes());
    }

    let mut stack = Sha512::new();
    stack.update(b"OBRO-public-vocab-multiplicity-stack-v1");
    let mut roots = Vec::with_capacity(claimed.len() / CHUNK);
    for (high, chunk) in claimed.chunks_exact(CHUNK).enumerate() {
        let mut hash = Sha512::new();
        hash.update(b"OBRO-public-vocab-sparse16-chunk-v1");
        hash.update(&[high as u8]);
        // Each fixed-width record encodes its low index and nonzero value.
        // Omitted positions in this public 2¹⁶-entry chunk are uniquely zero.
        for (low, m) in chunk.iter().enumerate() {
            if *m != Ext12M31::ZERO {
                hash.update(&(low as u16).to_le_bytes());
                hash.update(&m.to_le_bytes());
            }
        }
        let root = hash.finalize();
        stack.update(&root);
        roots.push(root);
    }
    let mut tr = Transcript512::new(b"OBRO-public-vocab-MSB-logup-v1");
    let flags = RegimeFlags::from_bits_checked(0).expect("known clear public flags");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 0);
    tr.absorb_wire_header(&header.encode())?;
    tr.absorb_phase1_root(b"public_tokens_and_point", &inputs.finalize())?;
    tr.begin_lookup_phase(&stack.finalize(), roots.len())?;
    for root in &roots {
        tr.absorb_phase2_lookup_root(b"ordered_public_chunk", root)?;
    }
    Ok(tr.squeeze_lookup_challenge(b"alpha")?)
}

// Batch-invert the union of occupied low indices. All chunks use the same α.
fn low_inverses(
    alpha: Ext12M31,
    tokens: &[u32],
    claimed: &[Ext12M31],
) -> Result<Vec<Ext12M31>, MoeError> {
    let limbs = alpha.to_m31_limbs();
    if limbs[0].value() < CHUNK as u32 && limbs[1..].iter().all(|&x| x == M31::ZERO) {
        return Err(MoeError::VocabLookupPole);
    }
    let mut used = vec![false; CHUNK];
    for &token in tokens {
        used[token as usize % CHUNK] = true;
    }
    for chunk in claimed.chunks_exact(CHUNK) {
        for (flag, &m) in used.iter_mut().zip(chunk) {
            *flag |= m != Ext12M31::ZERO;
        }
    }
    let mut inverses = vec![Ext12M31::ZERO; CHUNK];
    let mut product = Ext12M31::ONE;
    for (low, &occupied) in used.iter().enumerate() {
        if occupied {
            inverses[low] = product;
            product *= alpha - Ext12M31::from_i64(low as i64);
        }
    }
    let mut inverse_product = product.inv().ok_or(MoeError::VocabLookupPole)?;
    for (low, &occupied) in used.iter().enumerate().rev() {
        if occupied {
            inverses[low] *= inverse_product;
            inverse_product *= alpha - Ext12M31::from_i64(low as i64);
        }
    }
    Ok(inverses)
}

#[cfg(test)]
mod tests;
