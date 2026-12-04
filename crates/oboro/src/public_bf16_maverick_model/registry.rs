//! OBMR v1: magic, version, MoeActiveTouch, two zeroes, LE64 payload length.
//! The payload contains the complete OBMI ledger; 24 expert IDs; embedding
//! raw SHA-512 and salted root; 97 full LE16 gain rows; then 433 projections
//! in graph order, each (physical SHA-512, logical SHA-512, LE32 exponent,
//! one digit-count byte, salted roots for all inferred tiles).

use super::*;
use crate::public_bf16_model::charge_registered_tiles;
use oboro_core::{sha512, wire::MoeSubMode, Sha512, WireCursor};
use oboro_ir::{llama4_maverick_17b_128e, native_fp::Bf16DigitGrid};
use oboro_pcs::udr::require_policy3_security;

pub const MAX_REGISTRY_BYTES: usize = 4 << 20;
const HEADER: [u8; 8] = [
    b'O',
    b'B',
    b'M',
    b'R',
    1,
    MoeSubMode::MoeActiveTouch as u8,
    0,
    0,
];

/// For routed projections, registration derives the logical output-major
/// words and all encoded tiles from this authenticated physical expert slab.
#[derive(Clone, Debug)]
pub struct RegisteredProjection {
    pub physical_sha512: [u8; 64],
    pub tiles: Vec<Bf16ProjectionAnchor>,
}

pub struct MaverickActiveRegistry {
    inventory: Vec<u8>,
    route: [u8; 24],
    embedding_raw: [u8; 64],
    embedding_root: [u8; 64],
    norms: Vec<Vec<u16>>,
    projections: Vec<RegisteredProjection>,
    digest: [u8; 64],
    interactive_error: f64,
}

impl MaverickActiveRegistry {
    /// The registrar authenticates each raw-to-logical conversion and each
    /// salted codeword root. The independent physical ledger covers all 128
    /// experts of every routed layer regardless of this registry's route.
    pub fn seal(
        inventory: &[u8],
        expected_inventory: [u8; 64],
        route: [u8; 24],
        embedding_raw: [u8; 64],
        embedding_root: [u8; 64],
        norms: Vec<Vec<u16>>,
        projections: Vec<RegisteredProjection>,
    ) -> Result<Self, OboroError> {
        Self::admit(
            MaverickRawInventory::decode(inventory, expected_inventory)?,
            route,
            embedding_raw,
            embedding_root,
            norms,
            projections,
        )
    }

    fn admit(
        inventory: MaverickRawInventory<'_>,
        route: [u8; 24],
        embedding_raw: [u8; 64],
        embedding_root: [u8; 64],
        norms: Vec<Vec<u16>>,
        projections: Vec<RegisteredProjection>,
    ) -> Result<Self, OboroError> {
        let width = llama4_maverick_17b_128e().d_model;
        if route.iter().any(|&e| e >= 128)
            || norms.len() != NORM_COUNT
            || projections.len() != PROJECTION_COUNT
        {
            return Err(invalid("incomplete or invalid Maverick active registry"));
        }
        if inventory.embedding()? != embedding_raw {
            return Err(invalid("Maverick embedding differs from raw inventory"));
        }
        for (i, row) in norms.iter().enumerate() {
            if row.len() != width || row.iter().any(|&w| w & 0x7f80 == 0x7f80) {
                return Err(invalid("invalid Maverick norm row"));
            }
            let mut raw = Sha512::new();
            for w in row {
                raw.update(&w.to_le_bytes());
            }
            if raw.finalize() != inventory.norm(norm_role(i)?)? {
                return Err(invalid("Maverick norm differs from raw inventory"));
            }
        }
        let mut interactive_error = 0.0;
        for (slot, p) in projections.iter().enumerate() {
            let role = projection_role(slot, &route)?;
            if p.physical_sha512 != inventory.projection(role)? {
                return Err(invalid(
                    "Maverick projection differs from physical source inventory",
                ));
            }
            let first = p
                .tiles
                .first()
                .ok_or_else(|| invalid("missing Maverick projection tiles"))?;
            if !matches!(role, ProjectionRole::Routed(..)) && first.raw_sha512 != p.physical_sha512
            {
                return Err(invalid(
                    "ordinary Maverick logical and physical digests differ",
                ));
            }
            let templates = tile_templates(role, first.weight_grid, first.raw_sha512)?;
            charge_registered_tiles(&mut interactive_error, &p.tiles, &templates)?;
        }
        require_policy3_security(interactive_error).map_err(VerifyError::from)?;
        let mut registry = Self {
            inventory: inventory.bytes.to_vec(),
            route,
            embedding_raw,
            embedding_root,
            norms,
            projections,
            digest: [0; 64],
            interactive_error,
        };
        registry.digest = sha512(&registry.encode()?);
        Ok(registry)
    }

    pub fn route(&self) -> &[u8; 24] {
        &self.route
    }
    pub fn digest(&self) -> [u8; 64] {
        self.digest
    }
    pub fn embedding_root(&self) -> [u8; 64] {
        self.embedding_root
    }
    pub fn gamma(&self, role: NormRole) -> Result<&[u16], OboroError> {
        Ok(&self.norms[norm_slot(role)?])
    }
    pub fn interactive_bits(&self) -> f64 {
        -self.interactive_error.log2()
    }
    fn source(&self, role: ProjectionRole) -> Result<&RegisteredProjection, OboroError> {
        let slot = projection_slot(role)?;
        if projection_role(slot, &self.route)? != role {
            return Err(invalid(
                "graph-selected Maverick expert differs from registered route",
            ));
        }
        Ok(&self.projections[slot])
    }

    pub fn tiles(&self, role: ProjectionRole) -> Result<&[Bf16ProjectionAnchor], OboroError> {
        Ok(&self.source(role)?.tiles)
    }

    pub fn physical_sha512(&self, role: ProjectionRole) -> Result<[u8; 64], OboroError> {
        Ok(self.source(role)?.physical_sha512)
    }

    pub fn encode(&self) -> Result<Vec<u8>, OboroError> {
        let mut out = Vec::new();
        out.extend(HEADER);
        out.extend([0; 8]);
        out.extend(&self.inventory);
        out.extend(self.route);
        out.extend(self.embedding_raw);
        out.extend(self.embedding_root);
        for row in &self.norms {
            for w in row {
                out.extend(w.to_le_bytes());
            }
        }
        for p in &self.projections {
            let first = &p.tiles[0];
            out.extend(p.physical_sha512);
            out.extend(first.raw_sha512);
            out.extend(first.weight_grid.exponent().to_le_bytes());
            out.push(first.weight_grid.len() as u8);
            for tile in &p.tiles {
                out.extend(tile.root);
            }
        }
        if out.len() > MAX_REGISTRY_BYTES {
            return Err(invalid("Maverick registry exceeds byte limit"));
        }
        let len = (out.len() - 16) as u64;
        out[8..16].copy_from_slice(&len.to_le_bytes());
        Ok(out)
    }

    /// The caller independently authenticates both the route-specific salted
    /// registry and the route-independent physical inventory from the audit.
    pub fn decode(
        bytes: &[u8],
        expected_registry: [u8; 64],
        expected_inventory: [u8; 64],
    ) -> Result<Self, OboroError> {
        if bytes.len() > MAX_REGISTRY_BYTES || sha512(bytes) != expected_registry {
            return Err(invalid("oversized or unauthorized Maverick registry"));
        }
        let mut r = WireCursor::new(bytes);
        if r.read_exact(8)? != HEADER || r.read_u64()? != r.remaining() as u64 {
            return Err(invalid(
                "invalid Maverick public ActiveTouch registry header",
            ));
        }
        let inventory =
            MaverickRawInventory::decode(r.read_exact(INVENTORY_BYTES)?, expected_inventory)?;
        let route = r.read_exact(24)?.try_into().expect("24 expert IDs");
        let raw = r.read_digest512()?;
        let root = r.read_digest512()?;
        let width = llama4_maverick_17b_128e().d_model;
        let norms = r
            .read_exact(2 * width * NORM_COUNT)?
            .chunks_exact(2 * width)
            .map(|row| {
                row.chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect()
            })
            .collect();
        let mut projections = Vec::with_capacity(PROJECTION_COUNT);
        for slot in 0..PROJECTION_COUNT {
            let physical_sha512 = r.read_digest512()?;
            let logical_sha512 = r.read_digest512()?;
            let grid =
                Bf16DigitGrid::from_descriptor(r.read_u32()? as i32, usize::from(r.read_u8()?))?;
            let mut tiles = tile_templates(projection_role(slot, &route)?, grid, logical_sha512)?;
            for tile in &mut tiles {
                tile.root = r.read_digest512()?;
            }
            projections.push(RegisteredProjection {
                physical_sha512,
                tiles,
            });
        }
        r.ensure_empty(None)?;
        Self::admit(inventory, route, raw, root, norms, projections)
    }
}
