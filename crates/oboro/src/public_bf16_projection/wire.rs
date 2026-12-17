//! Portable public projection records. All integers and field limbs are little-endian.
//! Each frame begins with four magic bytes, version 1, three zero bytes and payload length u64.
//! The caller authenticates the OBPA descriptor through its registry. An OBPR
//! receipt derives vector lengths from that anchor and the supplied activation.
//! Its final field is the canonical recursive PCS proof.

use super::*;
use oboro_core::{WireCursor, WireError};
use oboro_pcs::interlevel::{validate_recursive_geometry, validate_recursive_geometry_compact};
use oboro_pcs::wire::MAX_U1_LOG_COLS;
use oboro_pcs::CompactL0Layout;

const ANCHOR: [u8; 4] = *b"OBPA";
pub(super) const RECEIPT: [u8; 4] = *b"OBPR";
pub(super) const HEADER_BYTES: usize = 16;
pub(super) const TAG_BYTES: usize = 64;
const LEVEL_BYTES: usize = 11;

/// Caller-authorized registry, request, model source slot and start row of a
/// contiguous projection tile. The receipt binds every field before any challenge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublicProjectionContext {
    pub registry_sha512: [u8; 64],
    pub request_sha512: [u8; 64],
    pub source_slot: u32,
    pub output_row_offset: u32,
}

pub(super) fn invalid(reason: &'static str) -> OboroError {
    VerifyError::MalformedPayload { reason }.into()
}

pub(super) fn check_size(size: usize, cap: usize) -> Result<(), WireError> {
    if size > cap {
        return Err(WireError::PayloadExceedsMaxSize {
            declared: size as u64,
            max_allowed: cap,
        });
    }
    Ok(())
}

/// For a checked frame, only transmitted bytes count toward the minimum
/// body extent. Each restored Q44 segment must fit after the frame overhead.
pub(super) fn compact_budgets(
    limits: &WireLimits,
    cap: usize,
    frame: &[u8],
    body: &[u8],
) -> (WireLimits, WireLimits) {
    let mut wire = *limits;
    wire.max_obp_bytes = body.len();
    let mut restored = *limits;
    restored.max_obp_bytes = cap - (frame.len() - body.len());
    (wire, restored)
}

pub(super) fn begin_frame(
    magic: [u8; 4],
    version: u8,
    payload: usize,
    cap: usize,
) -> Result<Vec<u8>, OboroError> {
    begin_frame_into(Vec::new(), magic, version, payload, cap)
}

pub(super) fn begin_frame_into(
    mut out: Vec<u8>,
    magic: [u8; 4],
    version: u8,
    payload: usize,
    cap: usize,
) -> Result<Vec<u8>, OboroError> {
    let size = payload
        .checked_add(HEADER_BYTES)
        .ok_or_else(|| invalid("projection frame size overflow"))?;
    check_size(size, cap)?;
    out.clear();
    out.try_reserve_exact(size)
        .map_err(|_| invalid("projection frame allocation failed"))?;
    out.extend(magic);
    out.extend([version, 0, 0, 0]);
    out.extend((payload as u64).to_le_bytes());
    Ok(out)
}

pub(super) fn open_frame(
    bytes: &[u8],
    magic: [u8; 4],
    expected_version: u8,
    cap: usize,
) -> Result<WireCursor<'_>, OboroError> {
    check_size(bytes.len(), cap)?;
    let mut r = WireCursor::new(bytes);
    let actual = r.read_exact(4)?.try_into().expect("four bytes");
    if actual != magic {
        return Err(WireError::InvalidMagic {
            expected: magic,
            actual,
        }
        .into());
    }
    let version = r.read_u8()?;
    if version != expected_version {
        return Err(WireError::UnsupportedVersion { version }.into());
    }
    for &byte in r.read_exact(3)? {
        if byte != 0 {
            return Err(WireError::NonZeroReservedByte { byte }.into());
        }
    }
    let declared = r.read_u64()?;
    if declared != r.remaining() as u64 {
        return Err(WireError::PayloadLengthMismatch {
            declared,
            actual: r.remaining() as u64,
        }
        .into());
    }
    Ok(r)
}

impl Bf16ProjectionAnchor {
    /// Public, non-blinded L0 row occupancy derived solely from the authenticated
    /// projection anchor dimensions `(rows, low_output_bits, weight_grid)`.
    pub fn compact_l0_layout(&self) -> Result<CompactL0Layout, OboroError> {
        let row_bits = self.row_bits()?;
        let first = self
            .levels
            .first()
            .ok_or_else(|| invalid("missing recursive projection levels"))?;
        let active_rows = 1u32
            .checked_shl(first.log_rows)
            .ok_or_else(|| invalid("projection level-zero row count overflow"))?;
        let high_stride = 1usize << (row_bits - self.low_output_bits);
        let low_stride = 1usize << self.low_output_bits;
        let occupied_high = self.rows.div_ceil(low_stride);
        let layout = CompactL0Layout {
            logical_digits: self.weight_grid.len(),
            high_stride,
            occupied_high,
        };
        layout.validate(active_rows)?;
        Ok(layout)
    }

    pub(super) fn validate_portable_compact(
        &self,
        limits: &WireLimits,
    ) -> Result<CompactL0Layout, OboroError> {
        let layout = self.compact_l0_layout()?;
        if self.levels[0].log_cols > u32::from(MAX_U1_LOG_COLS) {
            return Err(invalid("portable projection exceeds verifier column limit"));
        }
        validate_recursive_geometry_compact::<F>(
            &self.levels,
            &self.source_ids,
            SourceKind::M31,
            Some(layout),
            limits,
        )?;
        Ok(layout)
    }

    /// Validate the shape before constructing any verification tables. With
    /// MAX_U1_LOG_COLS=20 the largest initial Ext16 weight vector is 64 MiB.
    /// The m=18 registration geometry uses 16 MiB for that vector.
    pub(super) fn validate_portable(&self, limits: &WireLimits) -> Result<(), OboroError> {
        self.row_bits()?;
        if self.levels[0].log_cols > u32::from(MAX_U1_LOG_COLS) {
            return Err(invalid("portable projection exceeds verifier column limit"));
        }
        Ok(validate_recursive_geometry::<F>(
            &self.levels,
            &self.source_ids,
            SourceKind::M31,
            limits,
        )?)
    }

    // Called after geometry validation, which bounds all compact integer fields.
    fn write_canonical_payload(&self, p: &mut Vec<u8>) {
        p.extend(self.root);
        p.extend(self.raw_sha512);
        p.extend((self.rows as u64).to_le_bytes());
        p.extend((self.k as u64).to_le_bytes());
        p.extend(self.low_output_bits.to_le_bytes());
        p.extend(self.weight_grid.exponent().to_le_bytes());
        p.push(self.weight_grid.len() as u8);
        p.push(self.levels.len() as u8);
        for (l, id) in self.levels.iter().zip(&self.source_ids) {
            p.extend(id.to_le_bytes());
            p.extend([
                l.level,
                l.log_rows as u8,
                l.log_cols as u8,
                l.blowup_bits as u8,
                l.cap_depth as u8,
            ]);
            p.extend((l.q_queries as u16).to_le_bytes());
        }
    }

    pub(super) fn canonical_payload(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(154 + LEVEL_BYTES * self.levels.len());
        self.write_canonical_payload(&mut p);
        p
    }

    /// Encode a public source descriptor under the complete manifest byte limit.
    pub fn encode(&self, limits: &WireLimits) -> Result<Vec<u8>, OboroError> {
        self.validate_portable(limits)?;
        let payload_len = 154 + LEVEL_BYTES * self.levels.len();
        let mut out = begin_frame(ANCHOR, 1, payload_len, limits.max_obm_bytes)?;
        self.write_canonical_payload(&mut out);
        Ok(out)
    }

    /// Parse and validate a descriptor. The caller authenticates its identity
    /// and conversion from the complete raw checkpoint through the registry.
    pub fn decode(bytes: &[u8], limits: &WireLimits) -> Result<Self, OboroError> {
        let mut r = open_frame(bytes, ANCHOR, 1, limits.max_obm_bytes)?;
        let root = r.read_digest512()?;
        let raw_sha512 = r.read_digest512()?;
        let rows = usize::try_from(r.read_u64()?)
            .map_err(|_| invalid("projection row count exceeds host size"))?;
        let k = usize::try_from(r.read_u64()?)
            .map_err(|_| invalid("projection width exceeds host size"))?;
        let low_output_bits = r.read_u32()?;
        let exponent = r.read_u32()? as i32;
        let weight_grid = Bf16DigitGrid::from_descriptor(exponent, usize::from(r.read_u8()?))?;
        let count = usize::from(r.read_u8()?);
        if !(2..=9).contains(&count) || r.remaining() != count * LEVEL_BYTES {
            return Err(invalid("incorrect portable projection level extent"));
        }
        let mut source_ids = Vec::with_capacity(count);
        let mut levels = Vec::with_capacity(count);
        for _ in 0..count {
            source_ids.push(r.read_u32()?);
            levels.push(LigeritoLevelSpec {
                level: r.read_u8()?,
                log_rows: u32::from(r.read_u8()?),
                log_cols: u32::from(r.read_u8()?),
                blowup_bits: u32::from(r.read_u8()?),
                cap_depth: u32::from(r.read_u8()?),
                q_queries: usize::from(r.read_u16()?),
            });
        }
        let a = Self {
            root,
            raw_sha512,
            weight_grid,
            rows,
            k,
            low_output_bits,
            levels,
            source_ids,
        };
        a.validate_portable(limits)?;
        Ok(a)
    }

    fn binding(&self, context: &PublicProjectionContext, activation: &[u16]) -> [u8; TAG_BYTES] {
        let mut h = Sha512::new();
        h.update(b"OBORO-public-projection-registry-request-v1");
        h.update(&context.registry_sha512);
        h.update(&context.request_sha512);
        h.update(&context.source_slot.to_le_bytes());
        h.update(&context.output_row_offset.to_le_bytes());
        h.update(&oboro_core::sha512(&self.canonical_payload()));
        h.update(&digest(activation.iter().map(|w| w.to_le_bytes())));
        h.finalize()
    }

    /// Verify one complete receipt using an independently authenticated
    /// registry anchor and the application's current activation. Return
    /// the authenticated tile in ascending output-row order.
    pub fn verify_receipt(
        &self,
        context: &PublicProjectionContext,
        activation: &[u16],
        bytes: &[u8],
        limits: &WireLimits,
    ) -> Result<Vec<u16>, OboroError> {
        let mut r = open_frame(bytes, RECEIPT, 1, limits.max_obp_bytes)?;
        self.validate_portable(limits)?;
        if activation.len() != self.k {
            return Err(invalid("incorrect portable activation width"));
        }
        let binding = self.binding(context, activation);
        if r.read_digest512()? != binding {
            return Err(invalid("public projection binding mismatch"));
        }
        let dx = Bf16DigitGrid::from_words(activation)?.len();
        let output_bytes = self
            .rows
            .checked_mul(2)
            .ok_or_else(|| invalid("projection output length overflow"))?;
        let sum_bytes = self
            .rows
            .checked_mul(4 * dx * self.weight_grid.len())
            .ok_or_else(|| invalid("projection sum table length overflow"))?;
        // Establish both public vectors' actual byte extents before allocating
        // either. The recursive verifier checks the entire remaining slice.
        let output_bytes = r.read_exact(output_bytes)?;
        let sum_bytes = r.read_exact(sum_bytes)?;
        let body = r.read_exact(r.remaining())?;
        if body.is_empty() {
            return Err(invalid("empty recursive projection body"));
        }
        let outputs: Vec<_> = output_bytes
            .chunks_exact(2)
            .map(|w| u16::from_le_bytes([w[0], w[1]]))
            .collect();
        let sums: Vec<_> = sum_bytes
            .chunks_exact(4)
            .map(|w| i32::from_le_bytes(w.try_into().expect("four bytes")))
            .collect();
        let statement = PublicBf16Projection {
            anchor: self,
            activation,
            output_bits: &outputs,
            pair_sums: &sums,
        };
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = statement.prepare(Some(&binding))?;
        let nested = WireLimits {
            max_obp_bytes: body.len(),
            ..*limits
        };
        self.claim(&rows, &columns, value)
            .verify_encoded(&mut transcript, body, &nested)?;
        Ok(outputs)
    }
}

#[cfg(feature = "proving")]
impl PublicBf16Projection<'_> {
    /// Generate a transferable public receipt bound to this registry and
    /// request. The total byte cap includes the header, public claims and PCS body.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_receipt(
        &self,
        context: &PublicProjectionContext,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        self.prove_receipt_with_encoding_hook(
            context,
            backend,
            packed_weights,
            tree,
            columns,
            successor_salts,
            limits,
            || {},
        )
    }

    /// The public scalar benchmark uses this hook to time OBPR encoding after
    /// the authenticated opening completes. It receives no proof data.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_receipt_with_encoding_hook(
        &self,
        context: &PublicProjectionContext,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
        start_encoding: impl FnOnce(),
    ) -> Result<Vec<u8>, OboroError> {
        self.anchor.validate_portable(limits)?;
        let prefix = self
            .output_bits
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(HEADER_BYTES + TAG_BYTES))
            .and_then(|n| n.checked_add(self.pair_sums.len().checked_mul(4)?))
            .ok_or_else(|| invalid("projection receipt size overflow"))?;
        check_size(prefix, limits.max_obp_bytes)?;
        let binding = self.anchor.binding(context, self.activation);
        let proof = self.open_bound(
            Some(&binding),
            backend,
            packed_weights,
            tree,
            columns,
            successor_salts,
        )?;
        start_encoding();
        let nested = WireLimits {
            max_obp_bytes: limits.max_obp_bytes - prefix,
            ..*limits
        };
        let body = proof.encode(
            &self.anchor.levels,
            &self.anchor.source_ids,
            SourceKind::M31,
            &nested,
        )?;
        let mut out = begin_frame(
            RECEIPT,
            1,
            prefix - HEADER_BYTES + body.len(),
            limits.max_obp_bytes,
        )?;
        out.extend(binding);
        for w in self.output_bits {
            out.extend(w.to_le_bytes());
        }
        for n in self.pair_sums {
            out.extend(n.to_le_bytes());
        }
        out.extend(body);
        Ok(out)
    }
}
