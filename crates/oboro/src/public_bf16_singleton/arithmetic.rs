use oboro_ir::native_fp::{bf16_dot, verify_public_bf16_rmsnorm, Bf16Unary, NativeFpError};

pub(crate) fn finite_row(row: &[u16], expected: usize) -> Result<(), NativeFpError> {
    if row.len() != expected {
        return Err(NativeFpError::Shape);
    }
    if row.iter().any(|w| w & 0x7f80 == 0x7f80) {
        return Err(NativeFpError::NonFinite);
    }
    Ok(())
}

#[inline]
pub(super) fn widened(word: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(word) << 16))
}

/// Round directly to BF16, comparing the original binary64 value to an exact
/// BF16 midpoint. For values in normal BF16 range (`2^-126 <= |value| < 2^128`),
/// the top 7 binary64 mantissa bits give the floor BF16 encoding and the low 45
/// bits give the exact sub-ULP fraction with midpoint `2^44`.
#[inline]
pub(super) fn nearest(value: f64) -> Result<u16, NativeFpError> {
    let bits = value.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as u32;
    if (897..=1150).contains(&exp) {
        let sign = ((bits >> 48) & 0x8000) as u16;
        let lo = (((exp - 896) as u16) << 7) | (((bits >> 45) & 0x7f) as u16);
        let rem = bits & ((1u64 << 45) - 1);
        const HALF: u64 = 1u64 << 44;
        let up = rem > HALF || (rem == HALF && (lo & 1) != 0);
        let mag = lo + u16::from(up);
        if mag == 0x7f80 {
            return Err(NativeFpError::Overflow);
        }
        return Ok(sign | mag);
    }
    nearest_slow(value)
}

#[cold]
fn nearest_slow(value: f64) -> Result<u16, NativeFpError> {
    if !value.is_finite() {
        return Err(NativeFpError::NonFinite);
    }
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    let x = value.abs();
    let max = widened(0x7f7f);
    if x >= max {
        if x >= max + (max - widened(0x7f7e)) * 0.5 {
            return Err(NativeFpError::Overflow);
        }
        return Ok(sign | 0x7f7f);
    }
    let mut lo = ((x as f32).to_bits() >> 16) as u16;
    if widened(lo) > x {
        lo -= 1;
    }
    let midpoint = (widened(lo) + widened(lo + 1)) * 0.5;
    let up = x > midpoint || (x == midpoint && lo & 1 != 0);
    Ok(sign | (lo + u16::from(up)))
}

pub(crate) fn norm(x: &[u16], gamma: &[u16], epsilon_bits: u32) -> Result<Vec<u16>, NativeFpError> {
    finite_row(gamma, x.len())?;
    // Squared finite BF16 values and their sum over at most 16384 terms fit
    // binary64's exponent range. The exact integer enclosure checks the candidate.
    let squares = x.iter().fold(0.0, |sum, &w| {
        let v = widened(w);
        sum + v * v
    });
    let denominator = (squares / (x.len() as f64) + f64::from(f32::from_bits(epsilon_bits))).sqrt();
    let out = x
        .iter()
        .zip(gamma)
        .map(|(&w, &g)| {
            // At the finite format boundary, max BF16 can still satisfy the
            // allowed one-ULP enclosure. The exact check below decides it.
            let value = (widened(w) * widened(g)) / denominator;
            let max = widened(0x7f7f);
            nearest(value.clamp(-max, max))
        })
        .collect::<Result<Vec<_>, _>>()?;
    verify_public_bf16_rmsnorm(x, gamma, epsilon_bits, &out)?;
    Ok(out)
}

pub(crate) fn silu(input: &[u16]) -> Result<Vec<u16>, NativeFpError> {
    input
        .iter()
        .map(|&x| {
            let (lo, _) = Bf16Unary::Silu
                .accepted_magnitudes(x)?
                .ok_or(NativeFpError::EnclosureMismatch)?;
            Ok((x & 0x8000) | lo)
        })
        .collect()
}

pub(crate) fn product(x: u16, y: u16) -> Result<u16, NativeFpError> {
    nearest(widened(x) * widened(y))
}

pub(crate) fn multiply(a: &[u16], b: &[u16]) -> Result<Vec<u16>, NativeFpError> {
    a.iter().zip(b).map(|(&x, &y)| product(x, y)).collect()
}

pub(crate) fn add(a: &[u16], b: &[u16]) -> Result<Vec<u16>, NativeFpError> {
    // When two BF16 addends span more than a binary64 significand, the smaller
    // is far below half a BF16 ULP of the exactly representable larger operand.
    a.iter()
        .zip(b)
        .map(|(&x, &y)| nearest(widened(x) + widened(y)))
        .collect()
}

/// Compare d times the exact squared midpoints with score². BF16 significands
/// are at most 8 bits and the head width at most 2^14, so these binary64
/// comparisons are exact, even for the least BF16 subnormal.
pub(super) fn scaled_score(score: u16, width: usize) -> u16 {
    let x = widened(score);
    let square = x * x;
    let d = width as f64;
    let mut lo = 0u16;
    let mut hi = score & 0x7fff;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let boundary = (widened(mid) + widened(mid + 1)) * 0.5;
        let threshold = d * (boundary * boundary);
        if square > threshold || (square == threshold && mid & 1 != 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    (score & 0x8000) | lo
}

pub(crate) fn attention(
    query_heads: usize,
    kv_heads: usize,
    head_width: usize,
    q: &[u16],
    k: &[u16],
    v: &[u16],
) -> Result<(Vec<u16>, Vec<u16>), NativeFpError> {
    if kv_heads == 0
        || query_heads == 0
        || query_heads % kv_heads != 0
        || head_width == 0
        || query_heads.checked_mul(head_width) != Some(q.len())
        || kv_heads.checked_mul(head_width) != Some(k.len())
        || k.len() != v.len()
    {
        return Err(NativeFpError::Shape);
    }
    let group = query_heads / kv_heads;
    let mut scores = Vec::with_capacity(query_heads);
    let mut context = Vec::with_capacity(q.len());
    // At position zero the RoPE transformation is the identity. With no KV
    // history there is exactly one finite logit per head; its softmax is 1.
    for (head, query) in q.chunks_exact(head_width).enumerate() {
        let start = (head / group) * head_width;
        let end = start + head_width;
        let dot = bf16_dot(query, &k[start..end])?.bits;
        scores.push(scaled_score(dot, head_width));
        context.extend_from_slice(&v[start..end]);
    }
    Ok((scores, context))
}

/// The row has already been checked finite and nonempty. Equal signed zeroes
/// compare equal. Retaining the first winner implements the public tie rule.
pub(crate) fn lowest_argmax(row: &[u16]) -> usize {
    let mut winner = 0;
    let mut best = f32::from_bits(u32::from(row[0]) << 16);
    for (i, &word) in row.iter().enumerate().skip(1) {
        let v = f32::from_bits(u32::from(word) << 16);
        if v > best {
            best = v;
            winner = i;
        }
    }
    winner
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_bit_fast_path_matches_slow_reference_across_every_bf16_midpoint() {
        for mag in 0u16..=0x7f7f {
            let val = widened(mag);
            for sign in [1.0f64, -1.0f64] {
                let signed = sign * val;
                assert_eq!(nearest(signed), nearest_slow(signed), "exact {mag:#06x}");
            }
            if mag < 0x7f7f {
                let mid = (val + widened(mag + 1)) * 0.5;
                for bits in [
                    mid.to_bits().saturating_sub(1),
                    mid.to_bits(),
                    mid.to_bits().saturating_add(1),
                ] {
                    let pos = f64::from_bits(bits);
                    assert_eq!(nearest(pos), nearest_slow(pos), "pos mid {mag:#06x}");
                    assert_eq!(nearest(-pos), nearest_slow(-pos), "neg mid {mag:#06x}");
                }
            }
        }
        // Overflow boundary around max BF16 + half ULP, subnormal boundary, and special values.
        let max = widened(0x7f7f);
        let half_top = (max - widened(0x7f7e)) * 0.5;
        let ovf = max + half_top;
        for v in [
            0.0,
            -0.0,
            f64::from_bits(widened(0x0080).to_bits() - 1),
            widened(0x0080),
            f64::from_bits(ovf.to_bits() - 1),
            ovf,
            f64::from_bits(ovf.to_bits() + 1),
            -f64::from_bits(ovf.to_bits() - 1),
            -ovf,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            assert_eq!(nearest(v), nearest_slow(v), "special {v:?}");
        }
    }
}
