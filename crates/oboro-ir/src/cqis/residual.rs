use crate::IrError;
use oboro_core::{check_integer_span, Sha512};

const MIN: i32 = -(1 << 23);
const MAX: i32 = (1 << 23) - 1;

/// Registered physical lane types across a segment boundary.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResidualPacking {
    Low16High8,
    Low8High16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CarriedResidual2Limb {
    Low16High8 { low: u16, high: i8 },
    Low8High16 { low: u8, high: i16 },
}

impl std::fmt::Debug for CarriedResidual2Limb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CarriedResidual2Limb([REDACTED])")
    }
}

impl ResidualPacking {
    pub fn encode(self, value: i32) -> Result<CarriedResidual2Limb, IrError> {
        if !(MIN..=MAX).contains(&value) {
            return Err(IrError::InvalidCqis {
                reason: "residual outside signed int24",
            });
        }
        let [lo, mid, hi, _] = value.to_le_bytes();
        Ok(match self {
            Self::Low16High8 => CarriedResidual2Limb::Low16High8 {
                low: u16::from_le_bytes([lo, mid]),
                high: hi as i8,
            },
            Self::Low8High16 => CarriedResidual2Limb::Low8High16 {
                low: lo,
                high: i16::from_le_bytes([mid, hi]),
            },
        })
    }
}

impl CarriedResidual2Limb {
    pub fn packing(self) -> ResidualPacking {
        match self {
            Self::Low16High8 { .. } => ResidualPacking::Low16High8,
            Self::Low8High16 { .. } => ResidualPacking::Low8High16,
        }
    }
    pub fn value(self) -> i32 {
        match self {
            Self::Low16High8 { low, high } => i32::from(low) + 65_536 * i32::from(high),
            Self::Low8High16 { low, high } => i32::from(low) + 256 * i32::from(high),
        }
    }
    /// Signed high byte used for RMSNorm. The 16+8 layout directly aliases the
    /// high limb. With 8+16, the signed high byte comes from the high limb's upper byte.
    pub fn rmsnorm_high_byte(self) -> i8 {
        match self {
            Self::Low16High8 { high, .. } => high,
            Self::Low8High16 { high, .. } => high.to_le_bytes()[1] as i8,
        }
    }
    /// Virtual two's-complement byte, evaluated on demand with its signed source.
    pub fn virtual_twos(self) -> u8 {
        let x2 = i16::from(self.rmsnorm_high_byte());
        (x2 + 256 * i16::from(x2 < 0)) as u8
    }
}

/// Public identity of a segment boundary. The receiver supplies its own expected
/// descriptor and digest for the entire previous output in canonical token-major order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidualBoundary {
    pub model_manifest_digest: [u8; 64],
    pub ir_static_digest: [u8; 64],
    pub lut_digest: [u8; 64],
    pub session_id: [u8; 32],
    pub edge_id: [u8; 32],
    pub epoch: u64,
    pub boundary_layer: u16,
    pub first_token: u32,
    pub tokens: u32,
    pub width: u16,
    pub packing: ResidualPacking,
}

impl ResidualBoundary {
    /// Hash actual public source rows with their context. The same boundary ID
    /// is shared by the preceding layer output and the next layer input.
    pub fn public_digest(&self, rows: &[CarriedResidual2Limb]) -> Result<[u8; 64], IrError> {
        let cells = u64::from(self.width) * u64::from(self.tokens);
        if self.width == 0
            || self.tokens == 0
            || self
                .first_token
                .checked_add(self.tokens)
                .map_or(true, |end| end > 1 << 20)
            || cells != rows.len() as u64
        {
            return Err(IrError::InvalidCqis {
                reason: "invalid residual tile geometry",
            });
        }
        // Each candidate and authorized value is in signed int24. Their equality
        // has maximum absolute residual 2^24-1. The high-byte identity costs <=511.
        check_integer_span(i128::from(MAX) - i128::from(MIN))
            .and_then(|_| check_integer_span(511))
            .map_err(|_| IrError::InvalidCqis {
                reason: "residual reconstruction exceeds M31 span",
            })?;
        let mut h = Sha512::new();
        h.update(b"OBRO-public-exact-cqis/residual-boundary-v1");
        h.update(&self.model_manifest_digest);
        h.update(&self.ir_static_digest);
        h.update(&self.lut_digest);
        h.update(&self.session_id);
        h.update(&self.edge_id);
        h.update(&self.epoch.to_le_bytes());
        h.update(&self.boundary_layer.to_le_bytes());
        h.update(&self.first_token.to_le_bytes());
        h.update(&self.tokens.to_le_bytes());
        h.update(&self.width.to_le_bytes());
        h.update(&[match self.packing {
            ResidualPacking::Low16High8 => 1,
            ResidualPacking::Low8High16 => 2,
        }]);
        for row in rows {
            if row.packing() != self.packing {
                return Err(IrError::InvalidCqis {
                    reason: "residual packing differs from registered layout",
                });
            }
            h.update(&row.value().to_le_bytes()[..3]);
        }
        Ok(h.finalize())
    }

    pub fn verify_input(
        &self,
        previous_output: &[u8; 64],
        input: &[CarriedResidual2Limb],
    ) -> Result<(), IrError> {
        if self.public_digest(input)? != *previous_output {
            return Err(IrError::InvalidCqis {
                reason: "residual boundary digest mismatch",
            });
        }
        Ok(())
    }
}
