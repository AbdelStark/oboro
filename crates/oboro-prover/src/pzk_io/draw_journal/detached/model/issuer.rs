//! Sealed issuer for the registered detached singleton's physical digit source.
mod rounds;
use super::super::PrivateTokenPscGeneration;
use super::*;
use oboro_core::{sample_uniform_m31, ChallengePhase, Transcript512};
use oboro_pcs::{
    interlevel::row_equality,
    wire::{
        begin_private_lookup_roots_v2,
        sections::{Phase1Roots, Phase2Roots},
        PrivateDigitProjectionV2, PrivateTokenFoldVerifierV2,
    },
    RoundFunctional, SteleUMask,
};

struct PhaseOne<F: ExtensionField> {
    base: Redacted<Vec<Vec<M31>>>,
    ledger: MaskLedger<F>,
    slots: Vec<MaskSlotId>,
    epoch: u64,
}
impl<F: ExtensionField> PhaseOne<F> {
    fn sample(
        digits: &[Vec<i16>],
        layout: oboro_pcs::mask_prefix::MaskPrefixLayout,
        gate: PrivateDigitProjectionV2,
        epoch: u64,
        rng: &mut impl EntropySource,
    ) -> Result<Self, ProverError> {
        let mask = layout.mask_len();
        let k = gate.input_width as usize;
        let m = k.ilog2() as usize;
        let g = usize::from(gate.groups);
        let mut base = Redacted::new(Vec::with_capacity(digits.len() + (g + 2) * F::DEGREE));
        for logical in digits {
            let mut row = Redacted::new(vec![M31::ZERO; layout.width()]);
            for x in &mut row.expose_secret_mut()[..mask] {
                *x = sample_uniform_m31(rng)?;
            }
            for (x, &d) in row.expose_secret_mut()[mask..].iter_mut().zip(logical) {
                *x = M31::from_i64(i64::from(d));
            }
            base.expose_secret_mut()
                .push(std::mem::take(row.expose_secret_mut()));
        }
        let mut ledger = MaskLedger::new(epoch);
        let mut slots = Vec::with_capacity(g + 2);
        for role in 0..g + 2 {
            let mut row = Redacted::new(vec![F::ZERO; layout.width()]);
            if role < g {
                for x in &mut row.expose_secret_mut()[..mask + k] {
                    *x = sample_uniform_ext(rng)?;
                }
            } else {
                for x in &mut row.expose_secret_mut()[..mask] {
                    *x = sample_uniform_ext(rng)?;
                }
                let mut free = Redacted::new(vec![F::ZERO; 2 * m]);
                for x in free.expose_secret_mut() {
                    *x = sample_uniform_ext(rng)?;
                }
                let u = SteleUMask::homogeneous(
                    vec![RoundFunctional::Plain { degree: 2 }; m],
                    free.expose_secret(),
                )?;
                for (i, p) in u.round_polys().iter().enumerate() {
                    row.expose_secret_mut()[mask + 3 * i..mask + 3 * i + 3].copy_from_slice(p);
                }
                for x in &mut row.expose_secret_mut()[mask + 3 * m..mask + 3 * m + 2 + g] {
                    *x = sample_uniform_ext(rng)?;
                }
            }
            let start = base.expose_secret().len();
            base.expose_secret_mut()
                .extend((0..F::DEGREE).map(|_| vec![M31::ZERO; layout.width()]));
            let mut bytes = Redacted::new(Vec::with_capacity(F::WIRE_BYTES));
            for (i, &x) in row.expose_secret().iter().enumerate() {
                bytes.expose_secret_mut().clear();
                x.write_le_bytes(bytes.expose_secret_mut());
                for (j, w) in bytes.expose_secret().chunks_exact(4).enumerate() {
                    base.expose_secret_mut()[start + j][i] =
                        M31::new(u32::from_le_bytes(w.try_into().expect("canonical limb")));
                }
            }
            slots.push(ledger.register(
                0,
                MaskPayload::CoeffRow(std::mem::take(row.expose_secret_mut())),
            ));
        }
        Ok(Self {
            base,
            ledger,
            slots,
            epoch,
        })
    }

    fn project(mut self, rt: &[F], groups: usize) -> Result<WitnessProjection<F>, ProverError> {
        let eq = row_equality(rt);
        let mut data = Redacted::new(Vec::with_capacity(groups));
        for group in self.base.expose_secret()[..groups * eq.len()].chunks_exact(eq.len()) {
            let mut folded = vec![F::ZERO; group[0].len()];
            for (&lambda, r) in eq.iter().zip(group) {
                for (v, &x) in folded.iter_mut().zip(r) {
                    *v += lambda.scale_m31(x);
                }
            }
            data.expose_secret_mut().push(folded);
        }
        let mut masks = Redacted::new(Vec::with_capacity(self.slots.len()));
        for slot in self.slots {
            masks
                .expose_secret_mut()
                .push(self.ledger.consume_row_once(slot, self.epoch, 0)?);
        }
        self.ledger.finalize_epoch()?;
        Ok(WitnessProjection { data, masks })
    }
}
struct WitnessProjection<F: ExtensionField> {
    data: Redacted<Vec<Vec<F>>>,
    // G independent digit PSCs followed by the independent packed Stele/PSC and OOD.
    masks: Redacted<Vec<Vec<F>>>,
}

// No raw field, constructor, or callback leaves this module. Holding the prefix
// already spends the matrix lease. Dropping it cannot refund that epoch.
struct SealedProjection<'v, 'a, F: ExtensionField> {
    held: PrivateTokenOpeningGeneration<'v, 'a, F>,
    prefix: Redacted<Vec<u8>>,
    rows: Redacted<Vec<Vec<F>>>,
    lease: crate::EpochLease,
}
impl<F: ExtensionField> SealedProjection<'_, '_, F> {
    fn verify(
        self,
        model: &mut PrivateSingletonModelGeneration<F>,
        journal: &PrivateTokenDrawJournal<'_>,
        lookups: &PrivateLookupPlanV2,
    ) -> Result<PrivateTokenFoldEndpointsV2<F>, ProverError> {
        let v = self.held.generation.verifier;
        let selected = self.held.select(
            journal,
            lookups,
            self.prefix.expose_secret(),
            self.rows.expose_secret(),
        )?;
        model.finish(v, selected, self.lease)
    }
}
impl<F: ExtensionField> PrivateSingletonModelGeneration<F> {
    /// Issue and verify one original signed-digit × signed-matrix projection.
    /// Input rows are (group, time) in ascending order with k fastest.
    /// The caller supplies the separately committed Phase 2 lookup roots. This
    /// issuer supports zero KV-delta roots. Only checked masked endpoints leave.
    pub fn verify_signed_projection(
        &mut self,
        verifier: &PrivateTokenFoldVerifierV2<'_>,
        journal: &PrivateTokenDrawJournal<'_>,
        lookups: &PrivateLookupPlanV2,
        phase2: &Phase2Roots,
        digits: &[Vec<i16>],
        max_witness_cells: usize,
    ) -> Result<PrivateTokenFoldEndpointsV2<F>, ProverError> {
        self.prepare(verifier, lookups, phase2, digits, max_witness_cells)?
            .verify(self, journal, lookups)
    }

    fn prepare<'v, 'a>(
        &mut self,
        verifier: &'v PrivateTokenFoldVerifierV2<'a>,
        lookups: &PrivateLookupPlanV2,
        phase2: &Phase2Roots,
        digits: &[Vec<i16>],
        max_witness_cells: usize,
    ) -> Result<SealedProjection<'v, 'a, F>, ProverError> {
        let (geom, _, token) = verifier.witness_layout::<F>()?;
        let (plan, _) = verifier.registered_matrix();
        let gate = verifier.digit_gate();
        let times = token.layout.message_len();
        let g = usize::from(gate.groups);
        let k = gate.input_width as usize;
        let m = k.ilog2() as usize;
        if !(geom.active_rows as usize)
            .checked_mul(1usize << geom.tree_depth)
            .is_some_and(|n| n <= max_witness_cells)
            || digits.len() != g * times
            || digits
                .iter()
                .any(|r| r.len() != k || r.iter().any(|d| !(-256..=255).contains(d)))
        {
            return Err(invalid(
                "wrong signed digit row count, width, value, or original witness cell budget",
            ));
        }
        oboro_core::check_integer_span(i128::from(gate.input_width) * 256 * 128)
            .map_err(|_| invalid("integer dot bound exceeds the faithful M31 interval"))?;
        let expected = verifier.authenticated_input();
        let phase = PhaseOne::<F>::sample(
            digits,
            plan.coefficients,
            gate,
            expected.statement.e_epoch,
            &mut OsCsprng::new()?,
        )?;
        let held = PrivateTokenPscGeneration::<F>::fresh_retained(
            verifier,
            phase.base.expose_secret(),
            max_witness_cells,
        )?;
        let root = *held.witness_root();
        let (sections, mut tr) = begin_private_lookup_roots_v2(
            expected,
            lookups,
            &Phase1Roots {
                wit_roots: vec![root],
                ..Default::default()
            },
            phase2,
            verifier.limits(),
        )?;
        let mut iop = Redacted::new(Vec::new());
        let out = iop.expose_secret_mut();
        for role in [b"stele_u_witness_root".as_slice(), b"psc_witness_root"] {
            out.extend(1u32.to_le_bytes());
            out.extend(root);
            tr.absorb_digest(role, &root)?;
        }
        for label in [b"v2/q49/beta".as_slice(), b"v2/q49/alpha", b"v2/q49/gamma"] {
            tr.squeeze_lookup_challenge::<F>(label)?;
        }
        let mut geometry = gate.source_id.to_le_bytes().to_vec();
        geometry.extend(gate.block_id.to_le_bytes());
        geometry.extend([
            gate.groups,
            times.ilog2() as u8,
            gate.output_width.ilog2() as u8,
            m as u8,
        ]);
        tr.absorb_bytes(b"v2/single-digit-geometry", &geometry)?;
        let mut axis = |a, n: u32| {
            (0..n)
                .map(|i| tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, &[b'r', a, i as u8]))
                .collect::<Result<Vec<_>, _>>()
        };
        let rt = axis(b't', times.ilog2())?;
        let rj = axis(b'j', gate.output_width.ilog2())?;
        // Reserve before ANY dependent sumcheck / terminal sample, including
        // locally constructed samples which never leave this sealed operation.
        let epoch = self.reserve(verifier)?;
        let witness = phase.project(&rt, g)?;
        let low = rj.len() - plan.rows_data.ilog2() as usize;
        let model = self.source.projected_data(&row_equality(&rj[low..]));
        let combined = rounds::Contraction {
            gate,
            mask_len: plan.coefficients.mask_len(),
            output_low: &rj[..low],
            witness: &witness,
            model: model.expose_secret(),
            model_mask: epoch.mask.expose_secret(),
        }
        .prove(&mut tr, out)?;
        let bodies = [sections[0].as_slice(), &sections[1], &sections[2], out];
        let len = bodies.iter().map(|b| 8 + b.len()).sum::<usize>();
        if 16 + len > verifier.limits().max_obp_bytes {
            return Err(invalid("generated private prefix exceeds wire limit"));
        }
        let mut prefix = Redacted::new(expected.header(len as u64).encode().to_vec());
        for (i, b) in bodies.into_iter().enumerate() {
            prefix.expose_secret_mut().extend([i as u8, 0, 0, 0]);
            prefix
                .expose_secret_mut()
                .extend((b.len() as u32).to_le_bytes());
            prefix.expose_secret_mut().extend(b);
        }
        Ok(SealedProjection {
            held,
            prefix,
            rows: combined,
            lease: epoch.lease,
        })
    }
}

#[cfg(test)]
mod tests;
