//! Canonical RFC-0001 model manifests. The registration proof is opaque here.
//! Successful decoding establishes its framing and leaves its verification to the model loader.

use std::collections::BTreeSet;

use oboro_core::sha512;
use oboro_core::wire::{
    ArithmeticProfile, ObrmHeader, RegimeFlags, WireCursor, WireError, WireLimits, WIRE_HEADER_LEN,
};

const ENVELOPE_BYTES: usize = 8;
const BLUEPRINT_BYTES: usize = 126;
// Three u32 dimensions plus the ID, two u16 indices and the SHA-512 root.
const SOURCE_BYTES: usize = 84;
const REG_PROOF_LIMIT: usize = 2 * 1024 * 1024;
const MAX_SHARDS: usize = 4096;
const MAX_SHARD_URI: usize = 512;
const MAX_EPOCH_URI: usize = 1024;
// Includes the u16 URI length, excluding the URI itself.
const MIN_SHARD_BYTES: usize = 3 * 4 + 2 * 8 + 64 + 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObmDecodeMode {
    VerifierOnly,
    ProverFull,
}

/// Section 0 in RFC-0001 field order. The model ID is 1 (8B), 2 (Maverick), or
/// 0xffff (custom geometry). An unused transformer dimension may be zero in a custom fixture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelBlueprintDescriptor {
    pub model_id: u32,
    pub num_layers: u16,
    pub d_model: u32,
    pub d_ff_dense: u32,
    pub d_ff_expert: u32,
    pub num_routed_experts: u16,
    pub num_shared_experts: u16,
    pub num_q_heads: u16,
    pub num_kv_heads: u16,
    pub head_dim: u16,
    pub vocab_size: u32,
    pub vocab_padded: u32,
    pub irope_chunk_size: u32,
    pub num_sources: u32,
    pub uniform_log_cols_m0: u8,
    pub blowup_bits: u8,
    pub epochs_p: u32,
    pub r_rand: u32,
    pub q_cert: u32,
    pub q_open: u32,
    pub ir_static_digest: [u8; 64],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceDescriptorWire {
    pub source_id: u32,
    /// 0xffff for a source outside the layer stack.
    pub layer_idx: u16,
    /// 0xffff for a non-routed source.
    pub expert_idx: u16,
    pub rows_data: u32,
    pub rows_mask: u32,
    pub cols_msg: u32,
    pub root: [u8; 64],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StorageRegime {
    Stream = 0,
    Cached = 1,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodewordShardEntry {
    pub shard_id: u32,
    /// Inclusive source IDs. A shard of a single source repeats its ID at both ends.
    pub source_id_start: u32,
    pub source_id_end: u32,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub sha512_checksum: [u8; 64],
    pub uri: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodewordShardMap {
    pub storage_regime: StorageRegime,
    pub shards: Vec<CodewordShardEntry>,
    pub epoch_ledger_uri: String,
}

/// Structurally decoded manifest with an opaque registration proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObmCertificate {
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub blueprint: ModelBlueprintDescriptor,
    pub sources: Vec<SourceDescriptorWire>,
    pub reg_proof_bytes: Vec<u8>,
    pub shard_map: Option<CodewordShardMap>,
}

fn invalid(reason: &'static str) -> WireError {
    WireError::InvalidRegimeCombination { reason }
}

fn bound(len: usize, max: usize) -> Result<(), WireError> {
    if len > max {
        return Err(WireError::VectorLengthExceeded {
            declared: len,
            max_allowed: max,
        });
    }
    Ok(())
}

impl ModelBlueprintDescriptor {
    fn decode(c: &mut WireCursor<'_>) -> Result<Self, WireError> {
        Ok(Self {
            model_id: c.read_u32()?,
            num_layers: c.read_u16()?,
            d_model: c.read_u32()?,
            d_ff_dense: c.read_u32()?,
            d_ff_expert: c.read_u32()?,
            num_routed_experts: c.read_u16()?,
            num_shared_experts: c.read_u16()?,
            num_q_heads: c.read_u16()?,
            num_kv_heads: c.read_u16()?,
            head_dim: c.read_u16()?,
            vocab_size: c.read_u32()?,
            vocab_padded: c.read_u32()?,
            irope_chunk_size: c.read_u32()?,
            num_sources: c.read_u32()?,
            uniform_log_cols_m0: c.read_u8()?,
            blowup_bits: c.read_u8()?,
            epochs_p: c.read_u32()?,
            r_rand: c.read_u32()?,
            q_cert: c.read_u32()?,
            q_open: c.read_u32()?,
            ir_static_digest: c.read_digest512()?,
        })
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.model_id.to_le_bytes());
        out.extend_from_slice(&self.num_layers.to_le_bytes());
        for v in [self.d_model, self.d_ff_dense, self.d_ff_expert] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            self.num_routed_experts,
            self.num_shared_experts,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            self.vocab_size,
            self.vocab_padded,
            self.irope_chunk_size,
            self.num_sources,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&[self.uniform_log_cols_m0, self.blowup_bits]);
        for v in [self.epochs_p, self.r_rand, self.q_cert, self.q_open] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.ir_static_digest);
    }

    fn validate(&self, flags: RegimeFlags, limits: &WireLimits) -> Result<(), WireError> {
        if self.r_rand & 1 == 0 {
            return Err(WireError::EvenCircleTail {
                r_rand: self.r_rand,
            });
        }
        bound(self.num_sources as usize, limits.max_sources as usize)?;
        if self.num_sources == 0 || self.q_open == 0 || self.epochs_p == 0 {
            return Err(invalid(
                "model manifest needs sources, online queries and epochs",
            ));
        }
        if self.uniform_log_cols_m0 > 22 || !matches!(self.blowup_bits, 1 | 2) {
            return Err(invalid("unsupported uniform column width or Circle blowup"));
        }
        if self.model_id == 1 && flags.contains(RegimeFlags::ACTIVE_MOE) {
            return Err(invalid(
                "dense Llama 3.1 8B manifest cannot select active MoE",
            ));
        }
        let dimensions = [
            u32::from(self.num_layers),
            self.d_model,
            self.d_ff_dense,
            self.d_ff_expert,
            u32::from(self.num_routed_experts),
            u32::from(self.num_shared_experts),
            u32::from(self.num_q_heads),
            u32::from(self.num_kv_heads),
            u32::from(self.head_dim),
            self.vocab_size,
            self.vocab_padded,
            self.irope_chunk_size,
        ];
        let expected = match self.model_id {
            1 if self.num_sources == 226 => {
                [32, 4096, 14336, 0, 0, 0, 32, 8, 128, 128256, 131072, 0]
            }
            2 if self.num_sources <= 9578 => [
                48, 5120, 16384, 8192, 128, 1, 40, 8, 128, 202048, 262144, 8192,
            ],
            0xffff => return Ok(()),
            _ => {
                return Err(invalid(
                    "unknown model ID or invalid named model source count",
                ))
            }
        };
        if dimensions != expected || self.uniform_log_cols_m0 != 18 {
            return Err(invalid("named model dimensions do not match RFC-0001"));
        }
        Ok(())
    }
}

impl SourceDescriptorWire {
    fn decode(c: &mut WireCursor<'_>) -> Result<Self, WireError> {
        Ok(Self {
            source_id: c.read_u32()?,
            layer_idx: c.read_u16()?,
            expert_idx: c.read_u16()?,
            rows_data: c.read_u32()?,
            rows_mask: c.read_u32()?,
            cols_msg: c.read_u32()?,
            root: c.read_digest512()?,
        })
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.source_id.to_le_bytes());
        out.extend_from_slice(&self.layer_idx.to_le_bytes());
        out.extend_from_slice(&self.expert_idx.to_le_bytes());
        for v in [self.rows_data, self.rows_mask, self.cols_msg] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.root);
    }
}

fn validate_sources(
    blueprint: &ModelBlueprintDescriptor,
    profile: ArithmeticProfile,
    sources: &[SourceDescriptorWire],
    limits: &WireLimits,
) -> Result<BTreeSet<u32>, WireError> {
    if sources.len() != blueprint.num_sources as usize {
        return Err(invalid("source table length differs from blueprint"));
    }
    let degree: u64 = if profile == ArithmeticProfile::ExactCqis16M31Td {
        16
    } else {
        12
    };
    let mask_rows = (u64::from(blueprint.epochs_p) + 1) * degree;
    let capacity = 1u64 << blueprint.uniform_log_cols_m0;
    let mut ids = BTreeSet::new();
    for s in sources {
        if !ids.insert(s.source_id) {
            return Err(invalid("duplicate manifest source ID"));
        }
        if (s.layer_idx != u16::MAX && s.layer_idx >= blueprint.num_layers)
            || (s.expert_idx != u16::MAX
                && (s.layer_idx == u16::MAX || s.expert_idx >= blueprint.num_routed_experts))
        {
            return Err(invalid("source layer or expert index outside blueprint"));
        }
        if s.rows_data == 0
            || s.cols_msg == 0
            || u64::from(s.rows_mask) != mask_rows
            || u64::from(s.rows_data) + mask_rows > u64::from(limits.max_active_rows)
            || u64::from(s.cols_msg) + u64::from(blueprint.r_rand) > capacity
        {
            return Err(invalid(
                "source coefficient, tail or mask row dimensions outside manifest geometry",
            ));
        }
    }
    Ok(ids)
}

impl CodewordShardMap {
    fn decode(c: &mut WireCursor<'_>) -> Result<Self, WireError> {
        let storage_regime = match c.read_u8()? {
            0 => StorageRegime::Stream,
            1 => StorageRegime::Cached,
            _ => return Err(invalid("unknown shard map storage regime")),
        };
        let shards = c.read_vec_bounded(MAX_SHARDS, MIN_SHARD_BYTES, |c| {
            Ok(CodewordShardEntry {
                shard_id: c.read_u32()?,
                source_id_start: c.read_u32()?,
                source_id_end: c.read_u32()?,
                byte_offset: c.read_u64()?,
                byte_len: c.read_u64()?,
                sha512_checksum: c.read_digest512()?,
                uri: c.read_uri(MAX_SHARD_URI)?.to_owned(),
            })
        })?;
        let epoch_ledger_uri = c.read_uri(MAX_EPOCH_URI)?.to_owned();
        Ok(Self {
            storage_regime,
            shards,
            epoch_ledger_uri,
        })
    }

    fn validate(&self, flags: RegimeFlags, sources: &BTreeSet<u32>) -> Result<(), WireError> {
        bound(self.shards.len(), MAX_SHARDS)?;
        let cached = self.storage_regime == StorageRegime::Cached;
        if cached != flags.contains(RegimeFlags::M_CACHED) || cached == self.shards.is_empty() {
            return Err(invalid("shard list and storage regime disagree"));
        }
        let mut ids = BTreeSet::new();
        for shard in &self.shards {
            if !ids.insert(shard.shard_id) {
                return Err(invalid("duplicate shard ID"));
            }
            if shard.source_id_start > shard.source_id_end
                || !sources.contains(&shard.source_id_start)
                || !sources.contains(&shard.source_id_end)
            {
                return Err(invalid("shard source bounds outside manifest"));
            }
            if shard.byte_len == 0 || shard.byte_offset.checked_add(shard.byte_len).is_none() {
                return Err(invalid("invalid shard byte range"));
            }
        }
        Ok(())
    }

    fn wire_size(&self) -> Result<usize, WireError> {
        oboro_core::wire::validate_uri(&self.epoch_ledger_uri, MAX_EPOCH_URI)?;
        let mut len = 1 + 4 + 2 + self.epoch_ledger_uri.len();
        for shard in &self.shards {
            oboro_core::wire::validate_uri(&shard.uri, MAX_SHARD_URI)?;
            len += MIN_SHARD_BYTES + shard.uri.len();
        }
        Ok(len)
    }

    fn encode(&self, out: &mut Vec<u8>) {
        fn uri(out: &mut Vec<u8>, uri: &str) {
            out.extend_from_slice(&(uri.len() as u16).to_le_bytes());
            out.extend_from_slice(uri.as_bytes());
        }
        out.push(self.storage_regime as u8);
        out.extend_from_slice(&(self.shards.len() as u32).to_le_bytes());
        for shard in &self.shards {
            for id in [shard.shard_id, shard.source_id_start, shard.source_id_end] {
                out.extend_from_slice(&id.to_le_bytes());
            }
            out.extend_from_slice(&shard.byte_offset.to_le_bytes());
            out.extend_from_slice(&shard.byte_len.to_le_bytes());
            out.extend_from_slice(&shard.sha512_checksum);
            uri(out, &shard.uri);
        }
        uri(out, &self.epoch_ledger_uri);
    }
}

impl ObmCertificate {
    /// Decode structurally valid v1 sections. Verification of the registration proof is separate.
    pub fn from_obm_bytes(bytes: &[u8], mode: ObmDecodeMode) -> Result<Self, WireError> {
        Self::from_obm_bytes_with_limits(bytes, mode, &WireLimits::default())
    }

    pub fn from_obm_bytes_with_limits(
        bytes: &[u8],
        mode: ObmDecodeMode,
        limits: &WireLimits,
    ) -> Result<Self, WireError> {
        Self::decode_with_blueprint_check(bytes, mode, limits, |_| Ok(()))
    }

    /// The reference projection checks its query count and tail before generic
    /// model validation, retaining its typed PCS errors without a second parse.
    pub(super) fn decode_with_blueprint_check<E: From<WireError>>(
        bytes: &[u8],
        mode: ObmDecodeMode,
        limits: &WireLimits,
        check: impl FnOnce(&ModelBlueprintDescriptor) -> Result<(), E>,
    ) -> Result<Self, E> {
        let (header, payload) = ObrmHeader::decode_prefix_with_limits(bytes, limits)?;
        let mut payload = WireCursor::new(payload);
        let (_, mut b) = payload.read_section(0)?;
        let blueprint = ModelBlueprintDescriptor::decode(&mut b)?;
        b.ensure_empty(Some(0))?;
        check(&blueprint)?;
        blueprint.validate(header.flags, limits)?;

        let (_, mut table) = payload.read_section(1)?;
        let n_sources = table.read_count_bounded(limits.max_sources as usize, SOURCE_BYTES)?;
        if n_sources != blueprint.num_sources as usize {
            return Err(invalid("source table length differs from blueprint").into());
        }
        let mut sources = Vec::with_capacity(n_sources);
        for _ in 0..n_sources {
            sources.push(SourceDescriptorWire::decode(&mut table)?);
        }
        let ids = validate_sources(&blueprint, header.profile, &sources, limits)?;
        let reg_len = table.read_count_bounded(REG_PROOF_LIMIT, 1)?;
        let reg_proof_bytes = table.read_exact(reg_len)?.to_vec();
        table.ensure_empty(Some(1))?;

        let shard_map = if mode == ObmDecodeMode::ProverFull && payload.remaining() != 0 {
            let (_, mut s) = payload.read_section(2)?;
            let map = CodewordShardMap::decode(&mut s)?;
            s.ensure_empty(Some(2))?;
            map.validate(header.flags, &ids)?;
            Some(map)
        } else {
            None
        };
        // In verifier mode any attachment is rejected without parsing prover-host URIs.
        payload.ensure_empty(None)?;
        Ok(Self {
            profile: header.profile,
            flags: header.flags,
            blueprint,
            sources,
            reg_proof_bytes,
            shard_map,
        })
    }

    /// Encode all attached sections, including prover-local shard metadata when present.
    pub fn to_obm_bytes(&self) -> Result<Vec<u8>, WireError> {
        self.to_obm_bytes_with_limits(&WireLimits::default())
    }

    pub fn to_obm_bytes_with_limits(&self, limits: &WireLimits) -> Result<Vec<u8>, WireError> {
        self.encode(self.shard_map.as_ref(), limits)
    }

    /// Encode the header and verifier-visible sections with their own exact payload length.
    pub fn to_verifier_obm_bytes(&self) -> Result<Vec<u8>, WireError> {
        self.to_verifier_obm_bytes_with_limits(&WireLimits::default())
    }

    pub fn to_verifier_obm_bytes_with_limits(
        &self,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, WireError> {
        self.encode(None, limits)
    }

    /// Hash precisely the verifier artifact, including both section envelopes.
    pub fn model_manifest_digest(&self) -> Result<[u8; 64], WireError> {
        self.model_manifest_digest_with_limits(&WireLimits::default())
    }

    pub fn model_manifest_digest_with_limits(
        &self,
        limits: &WireLimits,
    ) -> Result<[u8; 64], WireError> {
        Ok(sha512(&self.to_verifier_obm_bytes_with_limits(limits)?))
    }

    fn encode(
        &self,
        map: Option<&CodewordShardMap>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, WireError> {
        self.blueprint.validate(self.flags, limits)?;
        bound(self.reg_proof_bytes.len(), REG_PROOF_LIMIT)?;
        if self.sources.len() != self.blueprint.num_sources as usize {
            return Err(invalid("source table length differs from blueprint"));
        }
        // The descriptor stores at most u32::MAX sources. Widen before sizing
        // their fixed-width records so preflight also works on 32-bit hosts.
        let table_bytes = 8
            + u64::from(self.blueprint.num_sources) * SOURCE_BYTES as u64
            + self.reg_proof_bytes.len() as u64;
        if table_bytes > u64::from(u32::MAX) {
            return Err(invalid("source table exceeds v1 section width"));
        }
        let mut total =
            (WIRE_HEADER_LEN + 2 * ENVELOPE_BYTES + BLUEPRINT_BYTES) as u64 + table_bytes;
        let check_size = |total: u64| {
            if total > limits.max_obm_bytes as u64 {
                Err(WireError::PayloadExceedsMaxSize {
                    declared: total,
                    max_allowed: limits.max_obm_bytes,
                })
            } else {
                Ok(())
            }
        };
        check_size(total)?;
        let ids = validate_sources(&self.blueprint, self.profile, &self.sources, limits)?;
        let shard_len = match map {
            Some(m) => {
                m.validate(self.flags, &ids)?;
                let len = m.wire_size()?;
                total += (ENVELOPE_BYTES + len) as u64;
                check_size(total)?;
                len
            }
            None => 0,
        };

        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(
            &ObrmHeader::new(self.profile, self.flags, total - WIRE_HEADER_LEN as u64).encode(),
        );
        fn section(out: &mut Vec<u8>, id: u8, len: u32) {
            out.extend_from_slice(&[id, 0, 0, 0]);
            out.extend_from_slice(&len.to_le_bytes());
        }
        section(&mut out, 0, BLUEPRINT_BYTES as u32);
        self.blueprint.encode(&mut out);
        section(&mut out, 1, table_bytes as u32);
        out.extend_from_slice(&self.blueprint.num_sources.to_le_bytes());
        for source in &self.sources {
            source.encode(&mut out);
        }
        out.extend_from_slice(&(self.reg_proof_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.reg_proof_bytes);
        if let Some(map) = map {
            section(&mut out, 2, shard_len as u32);
            map.encode(&mut out);
        }
        debug_assert_eq!(out.len(), total as usize);
        Ok(out)
    }
}
