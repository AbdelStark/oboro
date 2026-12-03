//! Canonical request policy bytes shared by RFC-0001, RFC-0004 and RFC-0014.

use super::{WireCursor, WireError};

/// A public output rule fixed by the caller before serving the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckedOutputRule {
    /// Select the lowest token index attaining the maximum logit.
    GreedyArgmaxLowestIndex,
    /// Sample by inverse CDF with the request's public seed and Q16 parameters.
    CanonicalInverseCdf {
        sampling_seed: [u8; 32],
        top_p_q16: u16,
        temperature_q16: u16,
    },
}

impl CheckedOutputRule {
    /// Append one tagged rule in request order. The inverse-CDF payload is the
    /// 32 seed bytes followed by top-p and temperature, both little-endian u16.
    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::GreedyArgmaxLowestIndex => out.push(0x01),
            Self::CanonicalInverseCdf {
                sampling_seed,
                top_p_q16,
                temperature_q16,
            } => {
                out.push(0x02);
                out.extend_from_slice(sampling_seed);
                out.extend_from_slice(&top_p_q16.to_le_bytes());
                out.extend_from_slice(&temperature_q16.to_le_bytes());
            }
        }
    }

    /// Return the canonical bytes to bind for one request.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(37);
        self.encode(&mut bytes);
        bytes
    }

    /// Read one tagged rule, leaving any subsequent rules in the cursor.
    pub fn decode(cursor: &mut WireCursor<'_>) -> Result<Self, WireError> {
        match cursor.read_u8()? {
            0x01 => Ok(Self::GreedyArgmaxLowestIndex),
            0x02 => Ok(Self::CanonicalInverseCdf {
                sampling_seed: cursor.read_array()?,
                top_p_q16: cursor.read_u16()?,
                temperature_q16: cursor.read_u16()?,
            }),
            _ => Err(WireError::InvalidRegimeCombination {
                reason: "unknown checked output rule",
            }),
        }
    }

    /// Read exactly one rule from a standalone byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        let mut cursor = WireCursor::new(bytes);
        let rule = Self::decode(&mut cursor)?;
        cursor.ensure_empty(None)?;
        Ok(rule)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INVERSE: [u8; 37] = [
        0x02, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
        0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c,
        0x1d, 0x1e, 0x1f, 0x34, 0x12, 0xcd, 0xab,
    ];

    fn inverse_rule() -> CheckedOutputRule {
        CheckedOutputRule::CanonicalInverseCdf {
            sampling_seed: std::array::from_fn(|i| i as u8),
            top_p_q16: 0x1234,
            temperature_q16: 0xabcd,
        }
    }

    #[test]
    fn golden_rules_are_self_delimiting_and_append_in_order() {
        let greedy = CheckedOutputRule::GreedyArgmaxLowestIndex;
        let inverse = inverse_rule();
        assert_eq!(greedy.to_bytes(), [0x01]);
        assert_eq!(inverse.to_bytes(), INVERSE);
        assert_eq!(CheckedOutputRule::from_bytes(&[0x01]), Ok(greedy));
        assert_eq!(CheckedOutputRule::from_bytes(&INVERSE), Ok(inverse));

        let mut bytes = vec![0x01];
        inverse.encode(&mut bytes);
        greedy.encode(&mut bytes);
        let mut cursor = WireCursor::new(&bytes);
        for expected in [greedy, inverse, greedy] {
            assert_eq!(CheckedOutputRule::decode(&mut cursor), Ok(expected));
        }
        assert_eq!(cursor.remaining(), 0);
    }

    #[test]
    fn unknown_tags_short_rules_and_trailing_bytes_are_rejected() {
        for tag in (0..=u8::MAX).filter(|tag| !matches!(tag, 1 | 2)) {
            assert!(matches!(
                CheckedOutputRule::from_bytes(&[tag]),
                Err(WireError::InvalidRegimeCombination { .. })
            ));
        }
        for end in 0..INVERSE.len() {
            assert!(matches!(
                CheckedOutputRule::from_bytes(&INVERSE[..end]),
                Err(WireError::UnexpectedEof { .. })
            ));
        }
        for bytes in [&[0x01][..], &INVERSE[..]] {
            let mut trailing = bytes.to_vec();
            trailing.push(0x01);
            assert_eq!(
                CheckedOutputRule::from_bytes(&trailing),
                Err(WireError::TrailingPayloadBytes { remaining: 1 })
            );
        }
    }

    #[test]
    fn every_inverse_cdf_parameter_bit_changes_the_bound_bytes() {
        let original = inverse_rule();
        for index in 1..INVERSE.len() {
            for bit in 0..8 {
                let mut changed = INVERSE;
                changed[index] ^= 1 << bit;
                let decoded = CheckedOutputRule::from_bytes(&changed).unwrap();
                assert_ne!(decoded, original);
                assert_eq!(decoded.to_bytes(), changed);
            }
        }
        for (top_p_q16, temperature_q16) in
            [(0, 0), (0, u16::MAX), (u16::MAX, 0), (u16::MAX, u16::MAX)]
        {
            let rule = CheckedOutputRule::CanonicalInverseCdf {
                sampling_seed: [0; 32],
                top_p_q16,
                temperature_q16,
            };
            assert_eq!(CheckedOutputRule::from_bytes(&rule.to_bytes()), Ok(rule));
        }
    }
}
