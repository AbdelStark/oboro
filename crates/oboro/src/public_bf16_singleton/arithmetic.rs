use super::SingletonShape;
use oboro_ir::native_fp::{bf16_dot, verify_public_bf16_rmsnorm, Bf16Unary, NativeFpError};

pub(super) fn finite_row(row: &[u16], expected: usize) -> Result<(), NativeFpError> {
    if row.len() != expected {
        return Err(NativeFpError::Shape);
    }
    if row.iter().any(|w| w & 0x7f80 == 0x7f80) {
        return Err(NativeFpError::NonFinite);
    }
    Ok(())
}

pub(super) fn widened(word: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(word) << 16))
}

/// Round directly to BF16, comparing the original binary64 value to an exact
/// BF16 midpoint. The binary32 cast locates the interval and can cross its
/// lower endpoint, so it is corrected before deciding either side or a tie.
fn nearest(value: f64) -> Result<u16, NativeFpError> {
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

pub(super) fn norm(x: &[u16], gamma: &[u16], epsilon_bits: u32) -> Result<Vec<u16>, NativeFpError> {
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

pub(super) fn silu(input: &[u16]) -> Result<Vec<u16>, NativeFpError> {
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

pub(super) fn multiply(a: &[u16], b: &[u16]) -> Result<Vec<u16>, NativeFpError> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| nearest(widened(x) * widened(y)))
        .collect()
}

pub(super) fn add(a: &[u16], b: &[u16]) -> Result<Vec<u16>, NativeFpError> {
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
fn scaled_score(score: u16, width: usize) -> u16 {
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

pub(super) fn attention(
    s: &SingletonShape,
    q: &[u16],
    k: &[u16],
    v: &[u16],
) -> Result<(Vec<u16>, Vec<u16>), NativeFpError> {
    let group = s.query_heads / s.kv_heads;
    let mut scores = Vec::with_capacity(s.query_heads);
    let mut context = Vec::with_capacity(s.width);
    // At position zero the RoPE transformation is the identity. With no KV
    // history there is exactly one finite logit per head; its softmax is 1.
    for (head, query) in q.chunks_exact(s.head_width).enumerate() {
        let start = (head / group) * s.head_width;
        let end = start + s.head_width;
        let dot = bf16_dot(query, &k[start..end])?.bits;
        scores.push(scaled_score(dot, s.head_width));
        context.extend_from_slice(&v[start..end]);
    }
    Ok((scores, context))
}
