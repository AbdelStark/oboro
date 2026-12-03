//! Conformance checks against the RFC-0001 byte layout, starting with independently built bytes.

use oboro_core::wire::{ArithmeticProfile, ObrmHeader, ObroHeader, WireCursor, WireError};
use oboro_core::ExtScalar;

#[derive(Clone, Copy, Debug)]
enum Artifact {
    Proof,
    Manifest,
}

impl Artifact {
    fn magic(self) -> [u8; 4] {
        match self {
            Self::Proof => *b"OBRO",
            Self::Manifest => *b"OBRM",
        }
    }

    fn header(self) -> [u8; 16] {
        let mut header = [0; 16];
        header[..4].copy_from_slice(&self.magic());
        header[4..7].copy_from_slice(&[1, 1, 9]);
        header
    }

    fn decode(self, bytes: &[u8], require_zk: bool) -> Result<([u8; 16], &[u8]), WireError> {
        match self {
            Self::Proof => {
                let (header, body) = ObroHeader::decode_prefix(bytes, require_zk)?;
                Ok((header.encode(), body))
            }
            Self::Manifest => {
                let (header, body) = ObrmHeader::decode_prefix(bytes)?;
                Ok((header.encode(), body))
            }
        }
    }
}

#[test]
fn header_round_trips_every_defined_profile_and_flag_combination() {
    let payload: Vec<u8> = (0..258).map(|i| (i % 251) as u8).collect();
    for kind in [Artifact::Proof, Artifact::Manifest] {
        let mut bytes = kind.header().to_vec();
        // 0x0102 distinguishes little-endian lengths from a one-byte count.
        bytes[8..16].copy_from_slice(&258u64.to_le_bytes());
        bytes.extend_from_slice(&payload);
        for profile in 1..=5 {
            bytes[5] = profile;
            for flags in 0..=0x0f {
                bytes[6] = flags;
                let (header, body) = kind.decode(&bytes, false).unwrap();
                assert_eq!(header, bytes[..16]);
                assert_eq!(body, payload);
                let strict = kind.decode(&bytes, true);
                if matches!(kind, Artifact::Proof) && flags & 8 == 0 {
                    assert_eq!(strict, Err(WireError::MissingMandatoryZkTv0Flag));
                } else {
                    assert_eq!(strict, Ok((header, body)));
                }
            }
        }
    }
}

#[test]
fn both_header_decoders_reject_every_undefined_field_value() {
    for kind in [Artifact::Proof, Artifact::Manifest] {
        let valid = kind.header();
        // Vary one field at a time to assert its own typed rejection reason.
        for value in 0..=u8::MAX {
            let rejected = [
                (
                    4,
                    value != 1,
                    WireError::UnsupportedVersion { version: value },
                ),
                (
                    5,
                    !(1..=5).contains(&value),
                    WireError::UnknownProfile { profile: value },
                ),
                (
                    6,
                    value & 0xf0 != 0,
                    WireError::InvalidRegimeFlags { flags: value },
                ),
                (
                    7,
                    value != 0,
                    WireError::NonZeroReservedByte { byte: value },
                ),
            ];
            for (offset, invalid, error) in rejected {
                if invalid {
                    let mut bytes = valid;
                    bytes[offset] = value;
                    assert_eq!(
                        kind.decode(&bytes, true),
                        Err(error),
                        "{kind:?} byte {offset}"
                    );
                }
            }
        }
        let other_magic = match kind {
            Artifact::Proof => *b"OBRM",
            Artifact::Manifest => *b"OBRO",
        };
        let mut bytes = valid;
        bytes[..4].copy_from_slice(&other_magic);
        assert_eq!(
            kind.decode(&bytes, true),
            Err(WireError::InvalidMagic {
                expected: kind.magic(),
                actual: other_magic
            })
        );
    }
}

#[test]
fn both_header_decoders_require_a_complete_header_and_exact_u64_length() {
    for kind in [Artifact::Proof, Artifact::Manifest] {
        let header = kind.header();
        for actual in 0..16 {
            assert_eq!(
                kind.decode(&header[..actual], true),
                Err(WireError::BufferTooShort { actual })
            );
        }
        let mut bytes = header.to_vec();
        bytes.extend([11, 22]);
        for declared in [1u64, 3, 1 << 32, u64::MAX] {
            bytes[8..16].copy_from_slice(&declared.to_le_bytes());
            assert_eq!(
                kind.decode(&bytes, true),
                Err(WireError::PayloadLengthMismatch {
                    declared,
                    actual: 2
                })
            );
        }
    }
}

#[test]
fn scalar_decoding_enforces_canonical_m31_at_every_limb() {
    for (profile, width) in [
        (ArithmeticProfile::ExactCqis12M31WorldB, 48),
        (ArithmeticProfile::ExactCqis16M31Td, 64),
    ] {
        let mut bytes = Vec::new();
        for i in 0..width / 4 {
            bytes.extend_from_slice(&(0x7fff_fffeu32 - i as u32).to_le_bytes());
        }
        let mut cursor = WireCursor::new(&bytes);
        match cursor.read_ext_scalar(profile).unwrap() {
            ExtScalar::Ext12(x) => assert_eq!(x.to_le_bytes().as_slice(), bytes),
            ExtScalar::Ext16(x) => assert_eq!(x.to_le_bytes().as_slice(), bytes),
        }
        assert_eq!(cursor.remaining(), 0);
        assert_eq!(
            WireCursor::new(&bytes[..width - 1]).read_ext_scalar(profile),
            Err(WireError::ProfileScalarWidthMismatch {
                expected: width,
                remaining: width - 1,
            })
        );
        for limb in 0..width / 4 {
            for raw in [0x7fff_ffffu32, 0x8000_0000] {
                let mut invalid = bytes.clone();
                invalid[limb * 4..limb * 4 + 4].copy_from_slice(&raw.to_le_bytes());
                assert_eq!(
                    WireCursor::new(&invalid).read_ext_scalar(profile),
                    Err(WireError::NonCanonicalM31 { raw }),
                    "{profile:?} limb {limb}"
                );
            }
        }
    }
}

#[test]
fn zero_width_vector_elements_are_rejected_even_for_an_empty_sequence() {
    let bytes = 0u32.to_le_bytes();
    assert_eq!(
        WireCursor::new(&bytes)
            .read_vec_bounded::<u8>(0, 0, |_| panic!("unexpected element decode")),
        Err(WireError::ZeroElementWidth)
    );
    assert_eq!(
        WireCursor::new(&bytes).read_vec_bounded(0, 1, WireCursor::read_u8),
        Ok(Vec::new())
    );
}
