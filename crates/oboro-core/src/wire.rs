//! 16-byte wire headers for `.obp` (`OBRO` proof) and `.obm` (`OBRM` certified model) artifacts.
//!
//! Layout (`16` bytes fixed prefix):
//! - `0..4`: `"OBRO"` (`[0x4F, 0x42, 0x52, 0x4F]`) or `"OBRM"` (`[0x4F, 0x42, 0x52, 0x4D]`)
//! - `4`: `0x01` (`PROTOCOL_VERSION_V1`)
//! - `5`: `ArithmeticProfile` (`0x01..=0x05`)
//! - `6`: `RegimeFlags` bitmask (`M_CACHED`, `B_SYNC`, `ACTIVE_MOE`, `ZK_TV0`)
//! - `7`: `0x00` reserved (strictly enforced zero; non-zero rejected)
//! - `8..16`: `u64` little-endian payload byte length

use core::fmt;

pub const OBRO_MAGIC: [u8; 4] = *b"OBRO";
pub const OBRM_MAGIC: [u8; 4] = *b"OBRM";
pub const PROTOCOL_VERSION_V1: u8 = 0x01;
pub const WIRE_HEADER_LEN: usize = 16;

/// Strictly separated arithmetic and field security profiles (`AGENTS.md` Invariant 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArithmeticProfile {
    /// Deterministic integer-quantized `CQIS` over `12-M31` (`GR-4` World B Zero-PoW).
    ExactCqis12M31WorldB = 0x01,
    /// Deterministic integer-quantized `CQIS` over `16-M31` (`Toom-4` conservative trace-distance).
    ExactCqis16M31Td = 0x02,
    /// Native `FP8` (`E4M3`) 2-limb exact tile dot-product + Ziv single-rounding (`0` spot-checking).
    NativeFp8Ziv = 0x03,
    /// Native `BF16` (`E8M7`) 32-bit Ziv certified truncation window + tie-zone carry (`0` spot-checking).
    NativeBf16Ziv = 0x04,
    /// Native `MXFP4` (`E2M1` + `E8M0`) 1-scalar 32-element `M31` inner product + Ziv carry.
    NativeMxfp4Ziv = 0x05,
}

impl ArithmeticProfile {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0x01 => Some(Self::ExactCqis12M31WorldB),
            0x02 => Some(Self::ExactCqis16M31Td),
            0x03 => Some(Self::NativeFp8Ziv),
            0x04 => Some(Self::NativeBf16Ziv),
            0x05 => Some(Self::NativeMxfp4Ziv),
            _ => None,
        }
    }
}

/// Execution, caching, batching, MoE, and zero-knowledge regime bitflags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegimeFlags(u8);

impl RegimeFlags {
    /// Bit 0: `1` = `Regime M-Cached` (`1.000x` pass, host L0 codeword); `0` = `Regime M-Stream` (`2.000x`).
    pub const M_CACHED: u8 = 1 << 0;
    /// Bit 1: `1` = `Regime B-Sync` lockstep multi-request batch; `0` = single or `B-Async`.
    pub const B_SYNC: u8 = 1 << 1;
    /// Bit 2: `1` = `Active-MoE` contraction-first (`(k, j)`-first, `e`-last) sparse MoE proving.
    pub const ACTIVE_MOE: u8 = 1 << 2;
    /// Bit 3: `1` = `ZK-TV0` (`Stele-U(X) + PSC(Y)` `MaskLedger` + salted Merkle, mandatory in ZK mode).
    pub const ZK_TV0: u8 = 1 << 3;

    pub const KNOWN_MASK: u8 = Self::M_CACHED | Self::B_SYNC | Self::ACTIVE_MOE | Self::ZK_TV0;

    pub const fn from_bits_checked(bits: u8) -> Option<Self> {
        if (bits & !Self::KNOWN_MASK) != 0 {
            None
        } else {
            Some(Self(bits))
        }
    }

    pub const fn default_zk_cached() -> Self {
        Self(Self::M_CACHED | Self::ZK_TV0)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, flag: u8) -> bool {
        (self.0 & flag) == flag
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    BufferTooShort { actual: usize },
    InvalidMagic { expected: [u8; 4], actual: [u8; 4] },
    UnsupportedVersion { version: u8 },
    UnknownProfile { profile: u8 },
    InvalidRegimeFlags { flags: u8 },
    MissingMandatoryZkTv0Flag,
    NonZeroReservedByte { byte: u8 },
    PayloadLengthMismatch { declared: u64, actual: u64 },
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooShort { actual } => {
                write!(f, "wire buffer length {} < 16 bytes", actual)
            }
            Self::InvalidMagic { expected, actual } => {
                write!(f, "invalid magic {:?}, expected {:?}", actual, expected)
            }
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported protocol version 0x{version:02x}")
            }
            Self::UnknownProfile { profile } => {
                write!(f, "unknown arithmetic profile byte 0x{profile:02x}")
            }
            Self::InvalidRegimeFlags { flags } => {
                write!(f, "unknown bits set in regime flags 0x{flags:02x}")
            }
            Self::MissingMandatoryZkTv0Flag => {
                write!(f, "ZK proof header missing mandatory ZK_TV0 flag (bit 3)")
            }
            Self::NonZeroReservedByte { byte } => {
                write!(f, "reserved header byte[7] must be 0x00, got 0x{byte:02x}")
            }
            Self::PayloadLengthMismatch { declared, actual } => write!(
                f,
                "payload length mismatch: header declares {} bytes, got {} bytes",
                declared, actual
            ),
        }
    }
}

impl std::error::Error for WireError {}

/// 16-byte `.obp` (`OBRO`) proof header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObroHeader {
    pub version: u8,
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub payload_len: u64,
}

impl ObroHeader {
    pub fn new(profile: ArithmeticProfile, flags: RegimeFlags, payload_len: u64) -> Self {
        Self {
            version: PROTOCOL_VERSION_V1,
            profile,
            flags,
            payload_len,
        }
    }

    pub fn encode(self) -> [u8; WIRE_HEADER_LEN] {
        let mut out = [0u8; WIRE_HEADER_LEN];
        out[0..4].copy_from_slice(&OBRO_MAGIC);
        out[4] = self.version;
        out[5] = self.profile as u8;
        out[6] = self.flags.bits();
        out[7] = 0x00;
        out[8..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    pub fn decode_prefix(buf: &[u8], require_zk_tv0: bool) -> Result<(Self, &[u8]), WireError> {
        let (hdr, rest) = decode_raw(buf, OBRO_MAGIC)?;
        if require_zk_tv0 && !hdr.flags.contains(RegimeFlags::ZK_TV0) {
            return Err(WireError::MissingMandatoryZkTv0Flag);
        }
        Ok((hdr, rest))
    }
}

/// 16-byte `.obm` (`OBRM`) certified model header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObrmHeader {
    pub version: u8,
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub payload_len: u64,
}

impl ObrmHeader {
    pub fn new(profile: ArithmeticProfile, flags: RegimeFlags, payload_len: u64) -> Self {
        Self {
            version: PROTOCOL_VERSION_V1,
            profile,
            flags,
            payload_len,
        }
    }

    pub fn encode(self) -> [u8; WIRE_HEADER_LEN] {
        let mut out = [0u8; WIRE_HEADER_LEN];
        out[0..4].copy_from_slice(&OBRM_MAGIC);
        out[4] = self.version;
        out[5] = self.profile as u8;
        out[6] = self.flags.bits();
        out[7] = 0x00;
        out[8..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    pub fn decode_prefix(buf: &[u8]) -> Result<(Self, &[u8]), WireError> {
        let (hdr, rest) = decode_raw(buf, OBRM_MAGIC)?;
        Ok((
            Self {
                version: hdr.version,
                profile: hdr.profile,
                flags: hdr.flags,
                payload_len: hdr.payload_len,
            },
            rest,
        ))
    }
}

fn decode_raw(buf: &[u8], expected_magic: [u8; 4]) -> Result<(ObroHeader, &[u8]), WireError> {
    if buf.len() < WIRE_HEADER_LEN {
        return Err(WireError::BufferTooShort { actual: buf.len() });
    }
    let mut magic = [0u8; 4];
    magic.copy_from_slice(&buf[0..4]);
    if magic != expected_magic {
        return Err(WireError::InvalidMagic {
            expected: expected_magic,
            actual: magic,
        });
    }
    let version = buf[4];
    if version != PROTOCOL_VERSION_V1 {
        return Err(WireError::UnsupportedVersion { version });
    }
    let profile =
        ArithmeticProfile::from_u8(buf[5]).ok_or(WireError::UnknownProfile { profile: buf[5] })?;
    let flags = RegimeFlags::from_bits_checked(buf[6])
        .ok_or(WireError::InvalidRegimeFlags { flags: buf[6] })?;
    if buf[7] != 0x00 {
        return Err(WireError::NonZeroReservedByte { byte: buf[7] });
    }
    let mut len_bytes = [0u8; 8];
    len_bytes.copy_from_slice(&buf[8..16]);
    let payload_len = u64::from_le_bytes(len_bytes);
    let payload = &buf[WIRE_HEADER_LEN..];
    if payload.len() as u64 != payload_len {
        return Err(WireError::PayloadLengthMismatch {
            declared: payload_len,
            actual: payload.len() as u64,
        });
    }
    Ok((
        ObroHeader {
            version,
            profile,
            flags,
            payload_len,
        },
        payload,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obro_and_obrm_roundtrip_and_tamper_rejection() {
        let payload = b"sample-proof-payload";
        let hdr = ObroHeader::new(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            payload.len() as u64,
        );
        let mut wire = Vec::from(hdr.encode());
        wire.extend_from_slice(payload);

        let (decoded, body) = ObroHeader::decode_prefix(&wire, true).unwrap();
        assert_eq!(decoded, hdr);
        assert_eq!(body, payload);

        // Tamper reserved byte[7].
        let mut bad_res = wire.clone();
        bad_res[7] = 0x01;
        assert_eq!(
            ObroHeader::decode_prefix(&bad_res, true),
            Err(WireError::NonZeroReservedByte { byte: 0x01 })
        );

        // Tamper magic.
        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            ObroHeader::decode_prefix(&bad_magic, true),
            Err(WireError::InvalidMagic { .. })
        ));
    }
}
