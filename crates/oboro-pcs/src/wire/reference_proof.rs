//! Exact six-section representation of the public single-matrix relation.

use super::anchor::MATRIX_ANCHOR_FLAG;
use super::sections::{
    BlindedIop, CoupledU1RowWire, PcsLevelRootWire, Phase1Roots, Phase2Roots, RecursivePcs,
    SumcheckBlockWire,
};
use super::{
    hash_u1_rows, single_matrix_cap_depth, supports_single_matrix_mode, ObpProof, ProofStatement,
    Q44DeduplicatedProof, SingleMatrixProof, VerifyError, MAX_U1_LOG_COLS, MODEL_MERKLE_SOURCE_ID,
    WITNESS_COMMITTED_ROWS, WITNESS_MERKLE_SOURCE_ID,
};
use oboro_core::{
    Ext12M31, ExtScalar, ObroHeader, WireCursor, WireError, WireLimits, PROTOCOL_VERSION_V1,
};

fn invalid(reason: &'static str) -> VerifyError {
    VerifyError::MalformedPayload { reason }
}

fn check_header(header: &ObroHeader) -> Result<(), VerifyError> {
    if header.version != PROTOCOL_VERSION_V1 {
        return Err(WireError::UnsupportedVersion {
            version: header.version,
        }
        .into());
    }
    if !supports_single_matrix_mode(header.profile, header.flags) {
        return Err(invalid("unsupported public matrix proof profile or flags"));
    }
    Ok(())
}

/// Inspect only the envelopes and the Q44 count before allocating any proof records.
fn check_matrix_envelopes(payload: &[u8]) -> Result<(), VerifyError> {
    let mut sections = WireCursor::new(payload);
    let (kind, _) = sections.read_section_allowing_flags(0, MATRIX_ANCHOR_FLAG)?;
    if kind != MATRIX_ANCHOR_FLAG {
        return Err(invalid("expected public matrix statement anchor"));
    }
    for id in 1..5 {
        sections.read_section(id)?;
    }
    let (_, mut openings) = sections.read_section(5)?;
    if openings.read_u32()? != 2 {
        return Err(invalid("expected one model and one witness Q44 segment"));
    }
    sections.ensure_empty(None)?;
    Ok(())
}

fn opening_depth(openings: &Q44DeduplicatedProof) -> Result<u8, VerifyError> {
    let [model, witness] = openings.segments.as_slice() else {
        return Err(invalid("expected one model and one witness Q44 segment"));
    };
    let depth = model.tree_depth;
    if model.source_id != MODEL_MERKLE_SOURCE_ID
        || witness.source_id != WITNESS_MERKLE_SOURCE_ID
        || witness.active_rows != WITNESS_COMMITTED_ROWS as u32
    {
        return Err(invalid(
            "unexpected public matrix opening source or witness height",
        ));
    }
    // Both tables open the same query multiset on the same Circle domain.
    // The verifier independently derives the indices and authenticates each root.
    if depth != witness.tree_depth
        || model.cap_depth != single_matrix_cap_depth(depth)
        || model.cap_depth != witness.cap_depth
        || model.frontier_bitmap != witness.frontier_bitmap
        || model.leaf_salts.len() != witness.leaf_salts.len()
        || model.dedup_siblings.len() != witness.dedup_siblings.len()
    {
        return Err(invalid("model and witness Q44 segment geometry differs"));
    }
    Ok(depth)
}

fn ext12(value: ExtScalar) -> Result<Ext12M31, VerifyError> {
    match value {
        ExtScalar::Ext12(value) => Ok(value),
        ExtScalar::Ext16(_) => Err(invalid("public matrix relation requires 12-M31 scalars")),
    }
}

fn scalar_array<const N: usize>(values: &[ExtScalar]) -> Result<[Ext12M31; N], VerifyError> {
    if values.len() != N {
        return Err(invalid("unexpected public matrix scalar count"));
    }
    let mut out = [Ext12M31::ZERO; N];
    for (dst, &src) in out.iter_mut().zip(values) {
        *dst = ext12(src)?;
    }
    Ok(out)
}

impl SingleMatrixProof {
    /// Encode the fixed public matrix relation in the RFC-0001 container.
    /// The envelope writer computes its payload length from the final Q44 records.
    pub fn to_obp_bytes(&self) -> Result<Vec<u8>, VerifyError> {
        check_header(&self.header)?;
        let depth = opening_depth(&self.openings)?;
        let limits = WireLimits::default();
        let rounds = self.sumcheck_rounds.len();
        if rounds > usize::from(limits.max_sumcheck_rounds) {
            return Err(invalid("too many public matrix sumcheck rounds"));
        }
        let rows = [&self.u1_d0, &self.u1_d1, &self.u1_model, &self.u1_u];
        let width = rows[0].len();
        let log_cols = width.trailing_zeros();
        if !width.is_power_of_two()
            || log_cols > u32::from(MAX_U1_LOG_COLS)
            || log_cols >= u32::from(depth)
            || rows.iter().any(|row| row.len() != width)
        {
            return Err(invalid("inconsistent public matrix coupled row widths"));
        }

        // Check the typed allocations before copying them into the generic
        // container. Its encoder additionally budgets every header and count.
        let mut bytes_to_copy = 4 * width as u64 * 48 + rounds as u64 * 3 * 48;
        for segment in &self.openings.segments {
            bytes_to_copy += segment.structural_bytes(&limits)? as u64;
        }
        if bytes_to_copy > limits.max_obp_bytes as u64 {
            return Err(WireError::PayloadExceedsMaxSize {
                declared: bytes_to_copy,
                max_allowed: limits.max_obp_bytes,
            }
            .into());
        }

        let u1_root = hash_u1_rows(rows[0], rows[1], rows[2], rows[3]);
        // Tags are relative to the custom matrix relation: 0=d0, 1=d1,
        // 2=folded model and 3=masked U. They are distinct from Merkle source IDs.
        let coupled_u1_rows = rows
            .into_iter()
            .enumerate()
            .map(|(i, row)| CoupledU1RowWire {
                source_tag: i as u32,
                log_cols_c: log_cols as u8,
                row: row.iter().copied().map(ExtScalar::Ext12).collect(),
            })
            .collect();
        let block = SumcheckBlockWire {
            block_id: 0,
            degree: 2,
            num_rounds: rounds as u8,
            round_evaluations: self
                .sumcheck_rounds
                .iter()
                .flatten()
                .copied()
                .map(ExtScalar::Ext12)
                .collect(),
            psc_evaluations: self.psc_y_poly.map(ExtScalar::Ext12).to_vec(),
            delta_ood: ExtScalar::Ext12(self.delta_ood),
        };
        let container = ObpProof {
            profile: self.header.profile,
            flags: self.header.flags,
            statement: ProofStatement::PublicMatrix(self.anchor.clone()),
            phase1: Phase1Roots {
                wit_roots: vec![self.wit_root],
                ..Default::default()
            },
            phase2: Phase2Roots::default(),
            iop: BlindedIop {
                // Both mask families live in the same physically committed witness table.
                stele_u_commitments: vec![self.wit_root],
                psc_commitments: vec![self.wit_root],
                virtual_digit_claims: self.digit_claims.map(ExtScalar::Ext12).to_vec(),
                sumcheck_blocks: vec![block],
                ..Default::default()
            },
            pcs: RecursivePcs {
                level_roots: vec![PcsLevelRootWire {
                    level_idx: 0,
                    tree_depth: depth,
                    root: u1_root,
                }],
                coupled_u1_rows,
            },
            openings: self.openings.clone(),
        };
        container.to_obp_bytes()
    }

    /// Check the exact projection before exposing typed fields. The online
    /// verifier subsequently replays the transcript and authenticates both openings.
    pub fn from_obp_bytes(bytes: &[u8], require_zk_tv0: bool) -> Result<Self, VerifyError> {
        let (header, payload) = ObroHeader::decode_prefix(bytes, require_zk_tv0)?;
        check_header(&header)?;
        check_matrix_envelopes(payload)?;
        let container = ObpProof::from_obp_bytes(bytes, require_zk_tv0)?;
        let ProofStatement::PublicMatrix(anchor) = container.statement else {
            return Err(invalid("expected public matrix statement anchor"));
        };
        let [wit_root] = container.phase1.wit_roots.as_slice() else {
            return Err(invalid("expected one public matrix witness root"));
        };
        let wit_root = *wit_root;
        if !container.phase1.kv_delta_roots.is_empty()
            || !container.phase1.rolling_weight_roots.is_empty()
            || container.phase2 != Phase2Roots::default()
        {
            return Err(invalid(
                "unexpected KV, rolling or lookup roots in public matrix proof",
            ));
        }
        let iop = container.iop;
        if iop.stele_u_commitments != [wit_root] || iop.psc_commitments != [wit_root] {
            return Err(invalid(
                "public matrix mask commitments differ from the witness root",
            ));
        }
        // The generic Section 3 codec already rejected any nonempty BDT-GKR record.
        let digit_claims = scalar_array(&iop.virtual_digit_claims)?;
        let [block] = iop.sumcheck_blocks.as_slice() else {
            return Err(invalid("expected one public matrix sumcheck block"));
        };
        if block.block_id != 0
            || block.degree != 2
            || block.round_evaluations.len() != usize::from(block.num_rounds) * 3
        {
            return Err(invalid("unexpected public matrix sumcheck block"));
        }
        let sumcheck_rounds = block
            .round_evaluations
            .chunks_exact(3)
            .map(scalar_array)
            .collect::<Result<_, _>>()?;
        let psc_y_poly = scalar_array(&block.psc_evaluations)?;
        let delta_ood = ext12(block.delta_ood)?;

        let depth = opening_depth(&container.openings)?;
        let [level] = container.pcs.level_roots.as_slice() else {
            return Err(invalid("expected one public matrix PCS level"));
        };
        if level.level_idx != 0 || level.tree_depth != depth {
            return Err(invalid("public matrix level disagrees with opening depth"));
        }
        let wire_rows: [CoupledU1RowWire; 4] = container
            .pcs
            .coupled_u1_rows
            .try_into()
            .map_err(|_| invalid("expected four public matrix coupled rows"))?;
        let log_cols = wire_rows[0].log_cols_c;
        if log_cols > MAX_U1_LOG_COLS || log_cols >= depth {
            return Err(invalid("inconsistent public matrix coupled row widths"));
        }
        let mut rows: [Vec<Ext12M31>; 4] = Default::default();
        for (i, (dst, row)) in rows.iter_mut().zip(wire_rows).enumerate() {
            if row.source_tag != i as u32 || row.log_cols_c != log_cols {
                return Err(invalid("unexpected public matrix coupled row tag or width"));
            }
            // The generic Section 4 codec checked row.len() == 1 << log_cols_c.
            *dst = row.row.into_iter().map(ext12).collect::<Result<_, _>>()?;
        }
        let [u1_d0, u1_d1, u1_model, u1_u] = rows;
        if level.root != hash_u1_rows(&u1_d0, &u1_d1, &u1_model, &u1_u) {
            return Err(invalid(
                "public matrix PCS barrier differs from coupled row digest",
            ));
        }
        Ok(Self {
            header,
            anchor,
            wit_root,
            digit_claims,
            sumcheck_rounds,
            psc_y_poly,
            delta_ood,
            u1_d0,
            u1_d1,
            u1_model,
            u1_u,
            openings: container.openings,
        })
    }
}

#[cfg(test)]
mod tests;
