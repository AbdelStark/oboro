use super::{mismatch, round, CutWeightStatement, MaskedCutMessages};
use crate::core::{
    sample_uniform_ext, EntropySource, ExtensionField, ObroHeader, OsCsprng, Redacted, Sha512,
    ZeroizeOnDrop,
};
use crate::pcs::{MaskLedger, MaskPayload, MaskSlotId, RoundFunctional, SteleUMask};
use crate::{OboroError, ProverError};

/// Single-use owner of the Stele mask, aggregate blind, endpoint pad and their
/// salted commitment. Prepare the masks before the first sumcheck challenge.
pub struct PrivateCutMasks<F: ExtensionField> {
    bits: u8,
    ledger: MaskLedger<F>,
    stele: MaskSlotId,
    psc: MaskSlotId,
    commitment: [u8; 64],
    salt: Redacted<[u8; 64]>,
}

fn mask_digest<F: ExtensionField>(
    u: &SteleUMask<F>,
    blinds: &[F; 2],
    salt: &[u8; 64],
    epoch: u64,
    request: u16,
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"oboro:f13:private-weight-sumcheck-mask-precommit:v1");
    h.update(&(F::DEGREE as u32).to_le_bytes());
    h.update(&(u.round_polys().len() as u32).to_le_bytes());
    h.update(&epoch.to_le_bytes());
    h.update(&request.to_le_bytes());
    h.update(salt);
    let mut buffer = Redacted::new(Vec::with_capacity(F::WIRE_BYTES));
    for field in u.round_polys().iter().flatten().chain(blinds) {
        field.write_le_bytes(buffer.expose_secret_mut());
        h.update(buffer.expose_secret());
        // Keep the entire private allocation initialized through erasure.
        buffer.expose_secret_mut().zeroize_in_place();
        buffer.expose_secret_mut().clear();
    }
    h.finalize()
}

pub(super) fn fresh_masks<F: ExtensionField>(
    bits: u8,
    rng: &mut impl EntropySource,
) -> Result<(SteleUMask<F>, Redacted<[F; 2]>), OboroError> {
    let mut free = Redacted::new(vec![F::ZERO; 2 * usize::from(bits)]);
    for value in free.expose_secret_mut() {
        *value = sample_uniform_ext(rng).map_err(ProverError::from)?;
    }
    let stele = SteleUMask::homogeneous(
        vec![RoundFunctional::Plain { degree: 2 }; usize::from(bits)],
        free.expose_secret(),
    )
    .map_err(ProverError::from)?;
    let mut blinds = Redacted::new([F::ZERO; 2]);
    for blind in blinds.expose_secret_mut() {
        *blind = sample_uniform_ext(rng).map_err(ProverError::from)?;
    }
    Ok((stele, blinds))
}

impl<F: ExtensionField> PrivateCutMasks<F> {
    pub fn prepare(bits: u8, epoch: u64, request: u16) -> Result<Self, OboroError> {
        Self::from_entropy(
            bits,
            epoch,
            request,
            &mut OsCsprng::new().map_err(ProverError::from)?,
        )
    }

    fn from_entropy(
        bits: u8,
        epoch: u64,
        request: u16,
        rng: &mut impl EntropySource,
    ) -> Result<Self, OboroError> {
        if !(1..=30).contains(&bits) {
            return Err(mismatch());
        }
        let (stele, blinds) = fresh_masks(bits, rng)?;
        let mut salt = Redacted::new([0; 64]);
        rng.fill_bytes(salt.expose_secret_mut())
            .map_err(ProverError::from)?;
        let commitment = mask_digest(
            &stele,
            blinds.expose_secret(),
            salt.expose_secret(),
            epoch,
            request,
        );
        let mut ledger = MaskLedger::new(epoch);
        let stele = ledger.register(request, MaskPayload::SteleU(stele));
        let psc = ledger.register(
            request,
            MaskPayload::PscRow {
                claim_blind: blinds.expose_secret()[0],
                row: vec![blinds.expose_secret()[1]],
            },
        );
        Ok(Self {
            bits,
            ledger,
            stele,
            psc,
            commitment,
            salt,
        })
    }

    pub fn commitment(&self) -> [u8; 64] {
        self.commitment
    }

    /// The source tensor stays with its owner. Only a public kernel and an
    /// ephemeral source fold occupy row-sized working memory. No virtual
    /// column is committed. Both mask slots are consumed exactly once.
    pub fn prove(
        mut self,
        header: &ObroHeader,
        statement: &CutWeightStatement<'_, '_, F>,
        weights: &[i8],
    ) -> Result<MaskedCutMessages<F>, OboroError> {
        if statement.plan.source_bits(statement.source_id)? != self.bits
            || weights.len() != 1usize << self.bits
        {
            return Err(mismatch());
        }
        let epoch = self.stele.epoch;
        let req = self.stele.request_idx;
        let u = self
            .ledger
            .consume_stele_u_once(self.stele, epoch, req)
            .map_err(ProverError::from)?;
        let (pads, t) = self
            .ledger
            .consume_psc_once(self.psc, epoch, req)
            .map_err(ProverError::from)?;
        let pads = Redacted::new(pads);
        let blinds = Redacted::new([t, pads.expose_secret()[0]]);
        self.ledger.finalize_epoch().map_err(ProverError::from)?;
        if mask_digest(
            &u,
            blinds.expose_secret(),
            self.salt.expose_secret(),
            epoch,
            req,
        ) != self.commitment
        {
            return Err(mismatch());
        }
        let mut kernel = vec![F::ZERO; weights.len()];
        statement.plan.fill_boolean_kernel(
            statement.source_id,
            statement.check_point_msb,
            &mut kernel,
        )?;
        let fold = PrivateFold::new(kernel, weights, &u, blinds.expose_secret());
        let aggregate = fold.masked_aggregate();
        let (mut transcript, _, _) = statement.begin(header, &self.commitment, aggregate)?;
        fold.messages(aggregate, |claim, polynomial| {
            round(&mut transcript, claim, polynomial)
        })
    }
}

pub(super) struct PrivateFold<'a, F: ExtensionField> {
    kernel: Vec<F>,
    values: Redacted<Vec<F>>,
    u: &'a SteleUMask<F>,
    blinds: &'a [F; 2],
}

impl<'a, F: ExtensionField> PrivateFold<'a, F> {
    pub(super) fn new(
        kernel: Vec<F>,
        weights: &[i8],
        u: &'a SteleUMask<F>,
        blinds: &'a [F; 2],
    ) -> Self {
        Self {
            kernel,
            values: Redacted::new(weights.iter().map(|&w| F::from_i64(i64::from(w))).collect()),
            u,
            blinds,
        }
    }

    pub(super) fn masked_aggregate(&self) -> F {
        self.kernel
            .iter()
            .zip(self.values.expose_secret())
            .fold(self.blinds[0], |v, (&k, &w)| v + k * w)
    }

    pub(super) fn messages(
        mut self,
        aggregate: F,
        mut challenge: impl FnMut(&mut F, [F; 3]) -> Result<F, OboroError>,
    ) -> Result<MaskedCutMessages<F>, OboroError> {
        let mut claim = aggregate;
        let mut blind_prefix = Redacted::new(self.blinds[0]);
        let n = self.u.functionals().len();
        let mut coordinates = Vec::with_capacity(n);
        let mut rounds = Vec::with_capacity(n);
        let mut active = self.values.expose_secret().len();
        for j in 0..n {
            let half = active / 2;
            let masking = Redacted::new(self.u.round_univariate(j, &coordinates));
            let m = masking.expose_secret();
            let mut poly = [m[0], m[1] + *blind_prefix.expose_secret(), m[2]];
            for i in 0..half {
                let (k, w) = (self.kernel[i], self.values.expose_secret()[i]);
                let dk = self.kernel[i + half] - k;
                let dw = self.values.expose_secret()[i + half] - w;
                poly[0] += k * w;
                poly[1] += dk * w + k * dw;
                poly[2] += dk * dw;
            }
            let r = challenge(&mut claim, poly)?;
            rounds.push(poly);
            coordinates.push(r);
            *blind_prefix.expose_secret_mut() *= r;
            for i in 0..half {
                let (k, w) = (self.kernel[i], self.values.expose_secret()[i]);
                self.kernel[i] = k + r * (self.kernel[i + half] - k);
                self.values.expose_secret_mut()[i] =
                    w + r * (self.values.expose_secret()[i + half] - w);
            }
            active = half;
        }
        let pad = self.blinds[1];
        Ok(MaskedCutMessages {
            masked_aggregate: aggregate,
            rounds,
            masked_weight: self.values.expose_secret()[0] + pad,
            mask_correction: self.u.eval_full(&coordinates) + *blind_prefix.expose_secret()
                - self.kernel[0] * pad,
        })
    }
}
#[cfg(test)]
pub(super) mod tests;
