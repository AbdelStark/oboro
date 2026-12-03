//! Offline numerical diagnostics for one explicitly public BF16 projection.

use super::{
    bf16_dot_profiled, Bf16TieZonePlan, Bf16TieZonePolicy, NativeFpError, MAX_NATIVE_DOT_LEN,
};

/// Observed CPU counts over all outputs of one clear projection. Fallback
/// capacity is selected for this projection; these counts do not describe an
/// inference proof, its soundness budget, or hardware timing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PublicBf16ProjectionProfile {
    pub input_rows: usize,
    pub weight_rows: usize,
    pub reduction_width: usize,
    pub outputs: usize,
    pub exact_midpoints: usize,
    pub interval_fallbacks: usize,
    pub plan: Bf16TieZonePlan,
}

/// Evaluate every dot product of a row-major T×K activation matrix and a
/// row-major J×K weight matrix. Returns aggregate counts once all T×J finite
/// results have been evaluated. Inputs and per-output events stay out of the
/// report. Use this offline API only with public rows.
pub fn profile_public_bf16_projection(
    activations: &[u16],
    weights: &[u16],
    k: usize,
    policy: Bf16TieZonePolicy,
) -> Result<PublicBf16ProjectionProfile, NativeFpError> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k)
        || activations.is_empty()
        || weights.is_empty()
        || activations.len() % k != 0
        || weights.len() % k != 0
    {
        return Err(NativeFpError::Shape);
    }
    let input_rows = activations.len() / k;
    let weight_rows = weights.len() / k;
    let outputs = input_rows
        .checked_mul(weight_rows)
        .ok_or(NativeFpError::Shape)?;
    let mut exact_midpoints = 0;
    let mut interval_fallbacks = 0;
    for x in activations.chunks_exact(k) {
        for w in weights.chunks_exact(k) {
            let (dot, midpoint) = bf16_dot_profiled(x, w)?;
            exact_midpoints += usize::from(midpoint);
            interval_fallbacks += usize::from(dot.used_fallback);
        }
    }
    Ok(PublicBf16ProjectionProfile {
        input_rows,
        weight_rows,
        reduction_width: k,
        outputs,
        exact_midpoints,
        interval_fallbacks,
        plan: policy.plan(outputs, interval_fallbacks)?,
    })
}

#[cfg(test)]
mod tests;
