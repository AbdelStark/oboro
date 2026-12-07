//! Phase-1 encoding for the single-matrix proof. The public result provides
//! authenticated openings. All coefficient accesses stay inside the ledger.

use super::{
    MaskKind, MaskLedger, MaskLedgerError, MaskPayload, MaskSlotId, RoundFunctional, SteleUMask,
};
use crate::wire::{WITNESS_COMMITTED_ROWS, WITNESS_MERKLE_SOURCE_ID};
use crate::{
    CircleFftPlan, MerkleAuthPath512, MerkleError, Q44OpeningBundle, SaltedMerkleTree512,
    LEAF_SALT_BYTES,
};
use core::{fmt, mem};
use oboro_core::{Ext12M31, Redacted, M31};

/// Ledger slots for the two base rows and four extension-valued witness rows.
#[derive(Debug, Clone, Copy)]
pub struct WitnessMaskSlots {
    /// The two base digit rows, including their private Circle tails.
    pub base: [MaskSlotId; 2],
    /// The two digit-mask coefficient rows.
    pub digits: [MaskSlotId; 2],
    /// The homogeneous Plain degree-two round polynomials at the start of U.
    pub stele: MaskSlotId,
    /// The remainder of U, including the two PSC coefficients, the two claim
    /// blinds, zero padding, and the fresh randomizer tail.
    pub packed_tail: MaskSlotId,
    /// A complete independent row in the same Stele homogeneous subspace.
    pub ood: MaskSlotId,
}

/// Salted source tree with the exact codeword used to build its leaves.
pub struct CommittedWitnessRows {
    tree: SaltedMerkleTree512,
    columns: Redacted<Vec<Vec<M31>>>,
}

impl fmt::Debug for CommittedWitnessRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CommittedWitnessRows(<REDACTED>)")
    }
}

impl CommittedWitnessRows {
    /// Take custody of a complete physical codeword and its original salts.
    /// A confidential producer holds this behind its own one-use authorization.
    pub fn commit_columns(
        source_id: u32,
        columns: Redacted<Vec<Vec<M31>>>,
        salts: Vec<[u8; LEAF_SALT_BYTES]>,
    ) -> Result<Self, MerkleError> {
        let tree = SaltedMerkleTree512::build(source_id, columns.expose_secret(), salts)?;
        Ok(Self { tree, columns })
    }

    pub fn root(&self) -> [u8; 64] {
        self.tree.root()
    }

    pub(crate) fn committed_columns(&self) -> &[Vec<M31>] {
        self.columns.expose_secret()
    }

    pub fn domain_size(&self) -> usize {
        self.columns.expose_secret().len()
    }

    /// Open the distinct transcript-derived columns as a canonical Q44 segment.
    pub fn open_q44(
        &self,
        cap_depth: u8,
        query_indices: &[usize],
    ) -> Result<Q44OpeningBundle, MerkleError> {
        self.tree
            .open_q44(cap_depth, query_indices, self.columns.expose_secret())
    }

    /// Open a column at the caller's Fiat–Shamir query position.
    pub fn open(&self, index: usize) -> Result<(Vec<M31>, MerkleAuthPath512), MerkleError> {
        let path = self.tree.open(index)?;
        Ok((self.columns.expose_secret()[index].clone(), path))
    }
}

impl MaskLedger<Ext12M31> {
    fn uncommitted(
        &self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
        kind: MaskKind,
    ) -> Result<&MaskPayload<Ext12M31>, MaskLedgerError> {
        let i = self.checked_index(slot, epoch, req, Some(kind))?;
        if self.slots[i].committed {
            return Err(MaskLedgerError::AlreadyCommitted { slot });
        }
        Ok(self.slots[i]
            .payload
            .as_deref()
            .expect("checked armed slot"))
    }

    fn base_row(&self, slot: MaskSlotId, epoch: u64, req: u16) -> Result<&[M31], MaskLedgerError> {
        match self.uncommitted(slot, epoch, req, MaskKind::BaseCoeffRow)? {
            MaskPayload::BaseCoeffRow(row) => Ok(row),
            _ => unreachable!("checked base coefficient row"),
        }
    }

    fn coeff_row(
        &self,
        slot: MaskSlotId,
        epoch: u64,
        req: u16,
    ) -> Result<&[Ext12M31], MaskLedgerError> {
        match self.uncommitted(slot, epoch, req, MaskKind::CoeffRow)? {
            MaskPayload::CoeffRow(row) => Ok(row),
            _ => unreachable!("checked coefficient row"),
        }
    }

    /// Commit d0, d1, both digit masks, packed U and the independent OOD row.
    /// Each extension-valued row contributes its twelve limbs in tower order.
    /// On success each slot becomes ineligible for another commitment and
    /// retains its single consuming read. Errors leave the ledger unchanged.
    pub fn commit_witness_rows(
        &mut self,
        epoch: u64,
        req: u16,
        slots: WitnessMaskSlots,
        log_domain: u32,
        salts: Vec<[u8; LEAF_SALT_BYTES]>,
    ) -> Result<CommittedWitnessRows, MaskLedgerError> {
        let mut salts = Redacted::new(salts);
        SteleUMask::<Ext12M31>::validate_packing(log_domain)?;
        let invalid = |reason| MaskLedgerError::InvalidMaskGeometry { reason };
        // Distinct roles must never reuse the same underlying coefficient tape.
        let ids = [
            slots.base[0],
            slots.base[1],
            slots.digits[0],
            slots.digits[1],
            slots.stele,
            slots.packed_tail,
            slots.ood,
        ];
        if ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id)) {
            return Err(invalid("witness mask slots must be distinct"));
        }
        let base_rows = [
            self.base_row(slots.base[0], epoch, req)?,
            self.base_row(slots.base[1], epoch, req)?,
        ];
        let digits = [
            self.coeff_row(slots.digits[0], epoch, req)?,
            self.coeff_row(slots.digits[1], epoch, req)?,
        ];
        let tail = self.coeff_row(slots.packed_tail, epoch, req)?;
        let MaskPayload::SteleU(stele) =
            self.uncommitted(slots.stele, epoch, req, MaskKind::SteleU)?
        else {
            unreachable!("checked Stele-U")
        };
        let MaskPayload::OodRow(ood) = self.uncommitted(slots.ood, epoch, req, MaskKind::OodRow)?
        else {
            unreachable!("checked OOD")
        };
        let width = base_rows[0].len();
        let rounds = stele.round_polys();
        let prefix_len = width
            .checked_sub(tail.len())
            .ok_or_else(|| invalid("packed mask suffix exceeds coefficient width"))?;
        if !width.is_power_of_two()
            || base_rows[1].len() != width
            || digits.iter().any(|row| row.len() != width)
            || ood.len() != width
            || tail.len() < 4
            || rounds.is_empty()
            || !stele
                .functionals()
                .iter()
                .all(|functional| matches!(functional, RoundFunctional::Plain { degree: 2 }))
            || Some(prefix_len) != rounds.len().checked_mul(3)
        {
            return Err(invalid("invalid single-matrix witness row layout"));
        }
        stele.validate_homogeneous()?;
        // U and OOD must satisfy the same functional on their packed prefix.
        // This is the same check the verifier applies to U + gamma*OOD.
        crate::wire::verify_stele_u_homogeneous_subspace(&ood[..prefix_len], rounds.len())
            .map_err(|_| invalid("OOD mask lies outside the Stele-U homogeneous subspace"))?;

        let n = 1usize
            .checked_shl(log_domain)
            .filter(|_| (1..=30).contains(&log_domain))
            .ok_or(invalid("invalid Circle domain depth"))?;
        if width >= n {
            return Err(invalid(
                "witness coefficient width must be below Circle domain size",
            ));
        }
        if salts.expose_secret().len() != n {
            return Err(MaskLedgerError::Merkle(MerkleError::SaltCountMismatch {
                leaves: n,
                salts: salts.expose_secret().len(),
            }));
        }
        let plan = CircleFftPlan::new(log_domain).map_err(MaskLedgerError::Circle)?;
        let mut columns = Redacted::new(vec![vec![M31::ZERO; WITNESS_COMMITTED_ROWS]; n]);
        let mut base_evals = Redacted::new(vec![M31::ZERO; n]);
        for (i, row) in base_rows.iter().enumerate() {
            plan.forward_eval_m31(row, base_evals.expose_secret_mut())
                .map_err(MaskLedgerError::Circle)?;
            for (column, &value) in columns
                .expose_secret_mut()
                .iter_mut()
                .zip(base_evals.expose_secret())
            {
                column[i] = value;
            }
        }
        let mut packed = Redacted::new(Vec::with_capacity(width));
        for poly in rounds {
            packed.expose_secret_mut().extend_from_slice(poly);
        }
        packed.expose_secret_mut().extend_from_slice(tail);
        let mut ext_evals = Redacted::new(vec![Ext12M31::ZERO; n]);
        for (i, row) in [digits[0], digits[1], packed.expose_secret(), ood]
            .into_iter()
            .enumerate()
        {
            plan.forward_eval_ext(row, ext_evals.expose_secret_mut())
                .map_err(MaskLedgerError::Circle)?;
            let offset = 2 + i * 12;
            for (column, value) in columns
                .expose_secret_mut()
                .iter_mut()
                .zip(ext_evals.expose_secret())
            {
                column[offset..offset + 12].copy_from_slice(&value.to_m31_limbs());
            }
        }
        let tree = SaltedMerkleTree512::build(
            WITNESS_MERKLE_SOURCE_ID,
            columns.expose_secret(),
            mem::take(salts.expose_secret_mut()),
        )
        .map_err(MaskLedgerError::Merkle)?;
        // Every ID was checked above under this exclusive borrow. This last
        // step is infallible, so no error can leave only some slots committed.
        for id in ids {
            self.slots[id.index as usize].committed = true;
        }
        Ok(CommittedWitnessRows { tree, columns })
    }
}
