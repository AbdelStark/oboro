//! Typed bodies of RFC-0001 proof sections 1–4. Section 0 uses
//! [`oboro_core::wire::PublicStatement`] for inference. Decoding establishes wire structure only.
//! The verifier binds the claim schedule, rotation, roots and coupled rows
//! to its trusted manifest, compiled relation, and Fiat–Shamir transcript.

use super::anchor::SectionContext;
#[cfg(test)]
use oboro_core::wire::PublicStatement;
use oboro_core::wire::{MoeSubMode, WireCursor, WireError, WireLimits};
use oboro_core::{ArithmeticProfile, Ext12M31, Ext16M31, ExtScalar, ObroHeader};
use std::collections::HashSet;

type Digest = [u8; 64];

fn invalid(reason: &'static str) -> WireError {
    WireError::InvalidRegimeCombination { reason }
}

fn bounded(len: usize, cap: usize) -> Result<(), WireError> {
    if len > cap {
        return Err(WireError::VectorLengthExceeded {
            declared: len,
            max_allowed: cap,
        });
    }
    Ok(())
}

fn unique(ids: impl Iterator<Item = u32>, reason: &'static str) -> Result<(), WireError> {
    let mut seen = HashSet::new();
    for id in ids {
        if !seen.insert(id) {
            return Err(invalid(reason));
        }
    }
    Ok(())
}

fn scalar_width(profile: ArithmeticProfile) -> usize {
    match profile {
        ArithmeticProfile::ExactCqis16M31Td => 64,
        ArithmeticProfile::ExactCqis12M31WorldB
        | ArithmeticProfile::NativeFp8Ziv
        | ArithmeticProfile::NativeBf16Ziv
        | ArithmeticProfile::NativeMxfp4Ziv => 48,
    }
}

/// Apply the byte budget before each append, including for large typed rows.
struct BodyWriter {
    out: Vec<u8>,
    limit: usize,
    profile: ArithmeticProfile,
}

impl BodyWriter {
    fn new(header: &ObroHeader, limits: &WireLimits) -> Self {
        Self {
            out: Vec::new(),
            limit: limits.max_obp_bytes,
            profile: header.profile,
        }
    }

    fn put(&mut self, data: &[u8]) -> Result<(), WireError> {
        let declared = self.out.len().saturating_add(data.len());
        if declared > self.limit {
            return Err(WireError::PayloadExceedsMaxSize {
                declared: declared as u64,
                max_allowed: self.limit,
            });
        }
        self.out.extend_from_slice(data);
        Ok(())
    }

    fn count(&mut self, len: usize, cap: usize) -> Result<(), WireError> {
        bounded(len, cap.min(u32::MAX as usize))?;
        self.put(&(len as u32).to_le_bytes())
    }

    fn digests(&mut self, values: &[Digest], cap: usize) -> Result<(), WireError> {
        self.count(values.len(), cap)?;
        for digest in values {
            self.put(digest)?;
        }
        Ok(())
    }

    fn scalar(&mut self, value: ExtScalar) -> Result<(), WireError> {
        let expected = scalar_width(self.profile);
        match value {
            ExtScalar::Ext12(value) if expected == 48 => self.put(&value.to_le_bytes()),
            ExtScalar::Ext16(value) if expected == 64 => self.put(&value.to_le_bytes()),
            ExtScalar::Ext12(_) => Err(WireError::ProfileScalarWidthMismatch {
                expected,
                remaining: 48,
            }),
            ExtScalar::Ext16(_) => Err(WireError::ProfileScalarWidthMismatch {
                expected,
                remaining: 64,
            }),
        }
    }

    fn scalars(&mut self, values: &[ExtScalar]) -> Result<(), WireError> {
        for &value in values {
            self.scalar(value)?;
        }
        Ok(())
    }
}

fn read_digests(body: &mut WireCursor<'_>, cap: usize) -> Result<Vec<Digest>, WireError> {
    body.read_vec_bounded(cap, 64, WireCursor::read_digest512)
}

/// Published record of a rolling source commitment. Its binding challenge
/// and the cross-commitment relation must be checked by the verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollingRootBinding {
    pub source_id: u32,
    pub root: Digest,
    pub w_bind: ExtScalar,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Phase1Roots {
    pub wit_roots: Vec<Digest>,
    pub kv_delta_roots: Vec<Digest>,
    pub rolling_weight_roots: Vec<RollingRootBinding>,
}

impl Phase1Roots {
    /// Check rotation presence against the actual window in the bound manifest.
    /// Expected source IDs and cross-commitment proofs require the source table.
    pub fn validate_rolling_epoch(&self, epoch: u64, epochs_p: u32) -> Result<(), WireError> {
        if epochs_p == 0 || (epoch < u64::from(epochs_p)) != self.rolling_weight_roots.is_empty() {
            return Err(invalid(
                "rolling roots disagree with the certified epoch window",
            ));
        }
        Ok(())
    }

    fn validate(&self, statement: &impl SectionContext) -> Result<(), WireError> {
        if self.wit_roots.len() != statement.batch_size() {
            return Err(invalid(
                "phase-1 witness root count differs from batch size",
            ));
        }
        if statement.epoch() == 0 && !self.rolling_weight_roots.is_empty() {
            return Err(invalid("epoch zero cannot carry rolling roots"));
        }
        // RFC-0003 §5 excludes both degenerate values. A verifier still has
        // to reproduce w_bind after absorbing the root and binding mask rows.
        for binding in &self.rolling_weight_roots {
            let degenerate = match binding.w_bind {
                ExtScalar::Ext12(x) => x == Ext12M31::ZERO || x == Ext12M31::ONE,
                ExtScalar::Ext16(x) => x == Ext16M31::ZERO || x == Ext16M31::ONE,
            };
            if degenerate {
                return Err(invalid(
                    "rolling binding challenge must differ from zero and one",
                ));
            }
        }
        unique(
            self.rolling_weight_roots.iter().map(|r| r.source_id),
            "duplicate rolling root source",
        )
    }

    pub(super) fn encode_section_body(
        &self,
        header: &ObroHeader,
        statement: &impl SectionContext,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, WireError> {
        bounded(self.rolling_weight_roots.len(), limits.max_sources as usize)?;
        self.validate(statement)?;
        let mut w = BodyWriter::new(header, limits);
        w.digests(&self.wit_roots, usize::from(limits.max_batch_size.min(64)))?;
        w.digests(&self.kv_delta_roots, 64)?;
        w.count(self.rolling_weight_roots.len(), limits.max_sources as usize)?;
        for r in &self.rolling_weight_roots {
            w.put(&r.source_id.to_le_bytes())?;
            w.put(&r.root)?;
            w.scalar(r.w_bind)?;
        }
        Ok(w.out)
    }

    pub(super) fn decode_section_body(
        mut body: WireCursor<'_>,
        header: &ObroHeader,
        statement: &impl SectionContext,
        limits: &WireLimits,
    ) -> Result<Self, WireError> {
        let wit_roots = read_digests(
            &mut body,
            statement
                .batch_size()
                .min(usize::from(limits.max_batch_size.min(64))),
        )?;
        let kv_delta_roots = read_digests(&mut body, 64)?;
        let rolling_weight_roots = body.read_vec_bounded(
            limits.max_sources as usize,
            68 + scalar_width(header.profile),
            |r| {
                Ok(RollingRootBinding {
                    source_id: r.read_u32()?,
                    root: r.read_digest512()?,
                    w_bind: r.read_ext_scalar(header.profile)?,
                })
            },
        )?;
        body.ensure_empty(Some(1))?;
        let section = Self {
            wit_roots,
            kv_delta_roots,
            rolling_weight_roots,
        };
        section.validate(statement)?;
        Ok(section)
    }
}

/// Epoch-shared roots, each bound before the lookup and batch challenges.
/// The selected lookup lowering determines the expected root tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Phase2Roots {
    pub mu_stack_roots: Vec<Digest>,
    pub vocab_pushforward_roots: Vec<Digest>,
    pub moe_pushforward_roots: Vec<Digest>,
}

impl Phase2Roots {
    fn validate(&self, statement: &impl SectionContext) -> Result<(), WireError> {
        let count = self.moe_pushforward_roots.len();
        if count != 0 && (statement.moe_mode() == MoeSubMode::DenseNone || count != 24) {
            return Err(invalid(
                "MoE pushforward roots require a routed 24-layer table",
            ));
        }
        Ok(())
    }

    pub(super) fn encode_section_body(
        &self,
        header: &ObroHeader,
        statement: &impl SectionContext,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, WireError> {
        self.validate(statement)?;
        let mut w = BodyWriter::new(header, limits);
        w.digests(&self.mu_stack_roots, 64)?;
        w.digests(&self.vocab_pushforward_roots, 8)?;
        w.digests(&self.moe_pushforward_roots, 24)?;
        Ok(w.out)
    }

    pub(super) fn decode_section_body(
        mut body: WireCursor<'_>,
        _header: &ObroHeader,
        statement: &impl SectionContext,
        _limits: &WireLimits,
    ) -> Result<Self, WireError> {
        let section = Self {
            mu_stack_roots: read_digests(&mut body, 64)?,
            vocab_pushforward_roots: read_digests(&mut body, 8)?,
            moe_pushforward_roots: read_digests(&mut body, 24)?,
        };
        body.ensure_empty(Some(2))?;
        section.validate(statement)?;
        Ok(section)
    }
}

/// Ordinary round evaluations are flat with their size implied by the header.
/// The terminal at-zero polynomial carries a separate count because its degree
/// is determined by the gate. The verifier checks that count against the IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SumcheckBlockWire {
    pub block_id: u32,
    pub degree: u8,
    pub num_rounds: u8,
    pub round_evaluations: Vec<ExtScalar>,
    pub psc_evaluations: Vec<ExtScalar>,
    pub delta_ood: ExtScalar,
}

fn round_count(degree: u8, num_rounds: u8, limits: &WireLimits) -> Result<usize, WireError> {
    if !(1..=6).contains(&degree) || num_rounds > limits.max_sumcheck_rounds.min(30) {
        return Err(invalid(
            "sumcheck degree or round count exceeds the supported range",
        ));
    }
    Ok(usize::from(num_rounds) * (usize::from(degree) + 1))
}

fn check_psc_count(count: usize) -> Result<(), WireError> {
    // AtZero has gate degree + 1, with up to 8 evaluation points.
    if !(2..=8).contains(&count) {
        return Err(invalid(
            "terminal PSC polynomial must have 2 to 8 evaluations",
        ));
    }
    Ok(())
}

impl SumcheckBlockWire {
    fn write(&self, w: &mut BodyWriter, limits: &WireLimits) -> Result<(), WireError> {
        if self.round_evaluations.len() != round_count(self.degree, self.num_rounds, limits)? {
            return Err(invalid(
                "sumcheck evaluation count differs from degree and rounds",
            ));
        }
        check_psc_count(self.psc_evaluations.len())?;
        w.put(&self.block_id.to_le_bytes())?;
        w.put(&[self.degree, self.num_rounds])?;
        w.scalars(&self.round_evaluations)?;
        w.count(self.psc_evaluations.len(), 8)?;
        w.scalars(&self.psc_evaluations)?;
        w.scalar(self.delta_ood)
    }

    fn read(
        body: &mut WireCursor<'_>,
        profile: ArithmeticProfile,
        limits: &WireLimits,
    ) -> Result<Self, WireError> {
        let block_id = body.read_u32()?;
        let degree = body.read_u8()?;
        let num_rounds = body.read_u8()?;
        let count = round_count(degree, num_rounds, limits)?;
        let mut round_body = WireCursor::new(body.read_exact(count * scalar_width(profile))?);
        let round_evaluations = (0..count)
            .map(|_| round_body.read_ext_scalar(profile))
            .collect::<Result<Vec<_>, _>>()?;
        let psc_evaluations =
            body.read_vec_bounded(8, scalar_width(profile), |r| r.read_ext_scalar(profile))?;
        check_psc_count(psc_evaluations.len())?;
        let delta_ood = body.read_ext_scalar(profile)?;
        Ok(Self {
            block_id,
            degree,
            num_rounds,
            round_evaluations,
            psc_evaluations,
            delta_ood,
        })
    }
}

/// The v0.2 structural record represents an empty BDT-GKR transcript. Its
/// three u32 tables (layer rounds, F13 claims, dual selectors) must be empty.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BdtGkrWire;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlindedIop {
    pub stele_u_commitments: Vec<Digest>,
    pub psc_commitments: Vec<Digest>,
    pub virtual_digit_claims: Vec<ExtScalar>,
    pub sumcheck_blocks: Vec<SumcheckBlockWire>,
    pub bdt_gkr_transcript: BdtGkrWire,
}

impl BlindedIop {
    /// Check the exact number of claims using the verifier's static relation.
    pub fn validate_claim_slots(
        &self,
        batch: usize,
        slots_per_request: usize,
    ) -> Result<(), WireError> {
        if batch == 0
            || batch.checked_mul(slots_per_request) != Some(self.virtual_digit_claims.len())
        {
            return Err(invalid(
                "digit claims differ from the expected batch claim slots",
            ));
        }
        Ok(())
    }

    fn validate(&self, statement: &impl SectionContext) -> Result<(), WireError> {
        let batch = statement.batch_size();
        if batch == 0 || self.virtual_digit_claims.len() % batch != 0 {
            return Err(invalid("digit claims must fill complete request slots"));
        }
        unique(
            self.sumcheck_blocks.iter().map(|b| b.block_id),
            "duplicate sumcheck block ID",
        )
    }

    pub(super) fn encode_section_body(
        &self,
        header: &ObroHeader,
        statement: &impl SectionContext,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, WireError> {
        bounded(self.sumcheck_blocks.len(), limits.max_sumcheck_blocks)?;
        self.validate(statement)?;
        let mut w = BodyWriter::new(header, limits);
        w.digests(&self.stele_u_commitments, limits.max_obp_bytes / 64)?;
        w.digests(&self.psc_commitments, limits.max_obp_bytes / 64)?;
        w.count(
            self.virtual_digit_claims.len(),
            limits.max_obp_bytes / scalar_width(header.profile),
        )?;
        w.scalars(&self.virtual_digit_claims)?;
        w.count(self.sumcheck_blocks.len(), limits.max_sumcheck_blocks)?;
        for block in &self.sumcheck_blocks {
            block.write(&mut w, limits)?;
        }
        w.put(&[0; 12])?;
        Ok(w.out)
    }

    pub(super) fn decode_section_body(
        mut body: WireCursor<'_>,
        header: &ObroHeader,
        statement: &impl SectionContext,
        limits: &WireLimits,
    ) -> Result<Self, WireError> {
        let width = scalar_width(header.profile);
        let stele_u_commitments = read_digests(&mut body, limits.max_obp_bytes / 64)?;
        let psc_commitments = read_digests(&mut body, limits.max_obp_bytes / 64)?;
        let virtual_digit_claims =
            body.read_vec_bounded(limits.max_obp_bytes / width, width, |r| {
                r.read_ext_scalar(header.profile)
            })?;
        let sumcheck_blocks =
            body.read_vec_bounded(limits.max_sumcheck_blocks, 10 + 3 * width, |r| {
                SumcheckBlockWire::read(r, header.profile, limits)
            })?;
        for _ in 0..3 {
            if body.read_u32()? != 0 {
                return Err(invalid("nonempty BDT-GKR transcript is unsupported"));
            }
        }
        body.ensure_empty(Some(3))?;
        let section = Self {
            stele_u_commitments,
            psc_commitments,
            virtual_digit_claims,
            sumcheck_blocks,
            bdt_gkr_transcript: BdtGkrWire,
        };
        section.validate(statement)?;
        Ok(section)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcsLevelRootWire {
    pub level_idx: u8,
    pub tree_depth: u8,
    pub root: Digest,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoupledU1RowWire {
    pub source_tag: u32,
    pub log_cols_c: u8,
    pub row: Vec<ExtScalar>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecursivePcs {
    pub level_roots: Vec<PcsLevelRootWire>,
    pub coupled_u1_rows: Vec<CoupledU1RowWire>,
}

fn coupled_row_len(log_cols_c: u8) -> Result<usize, WireError> {
    if log_cols_c > 22 {
        return Err(invalid("coupled row log width exceeds 22"));
    }
    Ok(1usize << log_cols_c)
}

impl RecursivePcs {
    fn validate(&self) -> Result<(), WireError> {
        if self.level_roots.is_empty() || self.level_roots.len() > 9 {
            return Err(invalid(
                "expected recursive levels 0 through L, L at most 8",
            ));
        }
        for (index, level) in self.level_roots.iter().enumerate() {
            if usize::from(level.level_idx) != index || level.tree_depth > 30 {
                return Err(invalid("invalid recursive level index or tree depth"));
            }
        }
        unique(
            self.coupled_u1_rows.iter().map(|r| r.source_tag),
            "duplicate coupled row source tag",
        )
    }

    pub(super) fn encode_section_body(
        &self,
        header: &ObroHeader,
        _statement: &impl SectionContext,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, WireError> {
        bounded(self.coupled_u1_rows.len(), limits.max_sources as usize)?;
        self.validate()?;
        let mut w = BodyWriter::new(header, limits);
        w.count(self.level_roots.len(), 9)?;
        for level in &self.level_roots {
            w.put(&[level.level_idx, level.tree_depth])?;
            w.put(&level.root)?;
        }
        w.count(self.coupled_u1_rows.len(), limits.max_sources as usize)?;
        for row in &self.coupled_u1_rows {
            let count = coupled_row_len(row.log_cols_c)?;
            if row.row.len() != count {
                return Err(invalid("coupled row length differs from log_cols_c"));
            }
            w.put(&row.source_tag.to_le_bytes())?;
            w.put(&[row.log_cols_c])?;
            w.count(count, count)?;
            w.scalars(&row.row)?;
        }
        Ok(w.out)
    }

    pub(super) fn decode_section_body(
        mut body: WireCursor<'_>,
        header: &ObroHeader,
        _statement: &impl SectionContext,
        limits: &WireLimits,
    ) -> Result<Self, WireError> {
        let level_roots = body.read_vec_bounded(9, 66, |r| {
            Ok(PcsLevelRootWire {
                level_idx: r.read_u8()?,
                tree_depth: r.read_u8()?,
                root: r.read_digest512()?,
            })
        })?;
        let width = scalar_width(header.profile);
        let coupled_u1_rows =
            body.read_vec_bounded(limits.max_sources as usize, 9 + width, |r| {
                let source_tag = r.read_u32()?;
                let log_cols_c = r.read_u8()?;
                let expected = coupled_row_len(log_cols_c)?;
                let n = r.read_count_bounded(expected, width)?;
                if n != expected {
                    return Err(invalid("coupled row length differs from log_cols_c"));
                }
                let row = (0..n)
                    .map(|_| r.read_ext_scalar(header.profile))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(CoupledU1RowWire {
                    source_tag,
                    log_cols_c,
                    row,
                })
            })?;
        body.ensure_empty(Some(4))?;
        let section = Self {
            level_roots,
            coupled_u1_rows,
        };
        section.validate()?;
        Ok(section)
    }
}

#[cfg(test)]
mod tests;
