use super::{temperature_bucket, temperature_for_bucket, MAX_CONTEXT};
use crate::MoeError;
use oboro_core::M31_PRIME;

/// Offline query-projection coefficients for the public position buckets on NoPE layers.
/// Each integer represents a multiplier divided by 2^shift. The registered IR pins the
/// integers and shift along with the model's arithmetic and output rounding rules.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NopeQueryScales {
    tokens: usize,
    shift: u8,
    multipliers: Vec<u32>,
}

fn bucket_count(tokens: usize, shift: u8) -> Result<usize, MoeError> {
    if !(1..=MAX_CONTEXT).contains(&tokens) || shift >= 31 {
        return Err(MoeError::InvalidNopeScale);
    }
    Ok(temperature_bucket(tokens - 1) + 1)
}

impl NopeQueryScales {
    /// Generate candidate public coefficients once for a host calibration at the given
    /// binary precision. Round the combined scale to nearest, with ties away from zero.
    /// This uses host binary64 math. Register the resulting integers before exact replay.
    pub fn compile(tokens: usize, base_scale: f64, shift: u8) -> Result<Self, MoeError> {
        let count = bucket_count(tokens, shift)?;
        if !base_scale.is_finite() || base_scale < 0.0 {
            return Err(MoeError::InvalidNopeScale);
        }
        let unit = f64::from(1u32 << shift);
        let mut multipliers = Vec::with_capacity(count);
        for bucket in 0..count {
            let coefficient = (base_scale * temperature_for_bucket(bucket) * unit).round();
            if !coefficient.is_finite() || coefficient >= f64::from(M31_PRIME) {
                return Err(MoeError::InvalidNopeScale);
            }
            multipliers.push(coefficient as u32);
        }
        Ok(Self {
            tokens,
            shift,
            multipliers,
        })
    }

    /// Load the exact independently registered integers without evaluating a logarithm.
    pub fn from_registered(
        tokens: usize,
        multipliers: &[u32],
        shift: u8,
    ) -> Result<Self, MoeError> {
        if multipliers.len() != bucket_count(tokens, shift)?
            || multipliers.iter().any(|&v| v >= M31_PRIME)
        {
            return Err(MoeError::InvalidNopeScale);
        }
        Ok(Self {
            tokens,
            shift,
            multipliers: multipliers.to_vec(),
        })
    }

    pub fn shift(&self) -> u8 {
        self.shift
    }

    pub fn multipliers(&self) -> &[u32] {
        &self.multipliers
    }

    /// Resolve the temperature operand at a real Maverick layer and token.
    /// The 36 rotary layers use their ordinary Q projection.
    pub fn for_layer(&self, layer: usize, token: usize) -> Result<Option<u32>, MoeError> {
        if layer >= 48 || token >= self.tokens {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        Ok((!super::maverick_uses_irope(layer))
            .then(|| self.multipliers[temperature_bucket(token)]))
    }

    /// The public position selects an immediate in the query projection schedule.
    pub fn multiplier_at(&self, token: usize) -> Result<u32, MoeError> {
        if token >= self.tokens {
            return Err(MoeError::InvalidNopeScale);
        }
        Ok(self.multipliers[temperature_bucket(token)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_nope_chunk_temperature;

    #[test]
    fn calibration_combines_before_rounding_and_exact_replay_uses_registered_integers() {
        let plan = NopeQueryScales::compile(16_384, 11.25 / 16.0, 4).unwrap();
        assert_eq!(plan.multipliers(), &[11, 12, 12]);
        assert_eq!(plan.shift(), 4);
        assert_eq!(
            NopeQueryScales::compile(1, 1.5, 0)
                .unwrap()
                .multiplier_at(0),
            Ok(2)
        );
        let imported = NopeQueryScales::from_registered(16_384, &[11, 12, 13], 4).unwrap();
        assert_eq!(imported.multiplier_at(16_383), Ok(13));
        assert_eq!(
            imported.multiplier_at(16_384),
            Err(MoeError::InvalidNopeScale)
        );
        assert!(compute_nope_chunk_temperature(usize::MAX).is_finite());
        for layer in 0..48 {
            assert_eq!(
                imported.for_layer(layer, 16_383),
                Ok((layer % 4 == 3).then_some(13))
            );
        }
        assert!(imported.for_layer(48, 0).is_err());
        assert!(imported.for_layer(0, 16_384).is_err());
    }

    #[test]
    fn malformed_host_coefficients_and_shifts_fail_closed() {
        for scale in [
            f64::NAN,
            f64::INFINITY,
            -0.5,
            f64::MAX,
            f64::from(M31_PRIME),
        ] {
            assert_eq!(
                NopeQueryScales::compile(1, scale, 0),
                Err(MoeError::InvalidNopeScale)
            );
        }
        for (tokens, shift) in [(0, 0), (1, 31), (usize::MAX, 0)] {
            assert!(NopeQueryScales::from_registered(tokens, &[1], shift).is_err());
        }
        assert!(NopeQueryScales::from_registered(8192, &[1], 0).is_err());
        assert!(NopeQueryScales::from_registered(1, &[M31_PRIME], 3).is_err());
    }
}
