use super::*;
use oboro_pcs::wire::eval_private_singleton_stele_psc;

pub(super) struct Contraction<'a, F: ExtensionField> {
    pub gate: PrivateDigitProjectionV2,
    pub mask_len: usize,
    pub output_low: &'a [F],
    pub witness: &'a WitnessProjection<F>,
    pub model: &'a [F],
    pub model_mask: &'a [F],
}
fn dot<F: ExtensionField>(a: &[F], b: &[F]) -> F {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(F::ZERO, |acc, (&a, &b)| acc + a * b)
}
fn fold_values<F: ExtensionField>(v: &[F], x: F) -> F {
    v.iter().rev().fold(F::ZERO, |acc, &c| acc * x + c)
}
fn write_absorb<F: ExtensionField>(
    tr: &mut Transcript512,
    out: &mut Vec<u8>,
    label: &[u8],
    x: F,
) -> Result<(), ProverError> {
    let start = out.len();
    x.write_le_bytes(out);
    tr.absorb_bytes(label, &out[start..])?;
    Ok(())
}
// A row-major model message packs (j_low,k); k varies fastest.
fn low_output<F: ExtensionField>(row: &[F], eq: &[F], k: usize) -> Redacted<Vec<F>> {
    let mut result = Redacted::new(vec![F::ZERO; k]);
    for (&e, r) in eq.iter().zip(row.chunks_exact(k)) {
        for (v, &x) in result.expose_secret_mut().iter_mut().zip(r) {
            *v += e * x;
        }
    }
    result
}
fn fix_low<F: ExtensionField>(v: &mut [F], r: F) {
    for i in 0..v.len() / 2 {
        let a = v[2 * i];
        v[i] = a + r * (v[2 * i + 1] - a);
    }
}

impl<F: ExtensionField> Contraction<'_, F> {
    pub(super) fn prove(
        self,
        tr: &mut Transcript512,
        out: &mut Vec<u8>,
    ) -> Result<Redacted<Vec<Vec<F>>>, ProverError> {
        let Self {
            gate,
            mask_len: p,
            output_low,
            witness,
            model,
            model_mask,
        } = self;
        let g = usize::from(gate.groups);
        let k = gate.input_width as usize;
        let m = k.ilog2() as usize;
        let digits = witness.data.expose_secret();
        let masks = witness.masks.expose_secret();
        let packed = &masks[g][p..];
        let ood = &masks[g + 1][p..];
        let u = SteleUMask::new_checked(
            packed[..3 * m]
                .chunks_exact(3)
                .map(|w| w.to_vec())
                .collect(),
        )?;
        let eq_j = row_equality(output_low);
        let mut w = low_output(&model[p..], &eq_j, k);
        // All G claims, each blinded by its own packed mask, precede beta.
        out.extend((g as u32).to_le_bytes());
        tr.begin_typed_claim_batch::<F>(g)?;
        let blinds = &packed[3 * m + 2..3 * m + 2 + g];
        for (i, (d, &blind)) in digits.iter().zip(blinds).enumerate() {
            let v = dot(&d[p..p + k], w.expose_secret()) + blind;
            let mut label = *b"digit_claim:\0";
            label[b"digit_claim:".len()] = i as u8;
            v.write_le_bytes(out);
            tr.absorb_virtual_claim(&label, v)?;
        }
        let beta = tr.squeeze_batch_rlc_challenge::<F>(b"digit_rlc_beta")?;
        let blind = fold_values(blinds, beta);
        let mut a = Redacted::new(vec![F::ZERO; k]);
        for d in digits.iter().rev() {
            for (v, &x) in a.expose_secret_mut().iter_mut().zip(&d[p..p + k]) {
                *v = *v * beta + x;
            }
        }
        out.extend(1u32.to_le_bytes());
        out.extend(gate.block_id.to_le_bytes());
        out.extend([2, m as u8]);
        let mut rk = Vec::with_capacity(m);
        let mut product = F::ONE;
        let mut active = k;
        for i in 0..m {
            let mut sums = [F::ZERO; 3];
            for (a, w) in a.expose_secret()[..active]
                .chunks_exact(2)
                .zip(w.expose_secret()[..active].chunks_exact(2))
            {
                sums[0] += a[0] * w[0];
                sums[1] += a[1] * w[1];
                sums[2] += (a[1] + a[1] - a[0]) * (w[1] + w[1] - w[0]);
            }
            let us = Redacted::new(u.round_univariate(i, &rk));
            for (x, label) in [b"sc_g0", b"sc_g1", b"sc_g2"].into_iter().enumerate() {
                let t = F::from_i64(x as i64);
                write_absorb(
                    tr,
                    out,
                    label,
                    sums[x] + fold_values(us.expose_secret(), t) + t * blind * product,
                )?;
            }
            let r = tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, &[b'r', b'k', i as u8])?;
            fix_low(&mut a.expose_secret_mut()[..active], r);
            fix_low(&mut w.expose_secret_mut()[..active], r);
            active /= 2;
            rk.push(r);
            product *= r;
        }
        let eq_k = row_equality(&rk);
        let slope = masks[..g]
            .iter()
            .rev()
            .fold(F::ZERO, |acc, r| acc * beta + dot(&r[p..p + k], &eq_k));
        let weight_slope = dot(
            low_output(&model_mask[p..], &eq_j, k).expose_secret(),
            &eq_k,
        );
        out.extend(3u32.to_le_bytes());
        for (i, label) in [b"psc_y0", b"psc_y1", b"psc_y2"].into_iter().enumerate() {
            let y = F::from_i64(i as i64);
            let v = (a.expose_secret()[0] + y * slope) * (w.expose_secret()[0] + y * weight_slope)
                + eval_private_singleton_stele_psc(packed, &rk, y, beta, g)?;
            write_absorb(tr, out, label, v)?;
        }
        let y = tr.squeeze_nonzero_ext::<F>(ChallengePhase::Mask, b"psc_r_y")?;
        write_absorb(
            tr,
            out,
            b"delta_ood",
            eval_private_singleton_stele_psc(ood, &rk, y, beta, g)?,
        )?;
        let gamma = tr.squeeze_nonzero_ext::<F>(ChallengePhase::Mask, b"u_ood_gamma")?;
        out.extend([0; 12]);
        let mut rows = Redacted::new(Vec::with_capacity(g + 2));
        for (d, c) in digits.iter().zip(masks) {
            rows.expose_secret_mut().push(mask_projection(d, c, y));
        }
        rows.expose_secret_mut()
            .push(mask_projection(model, model_mask, y));
        rows.expose_secret_mut()
            .push(mask_projection(&masks[g], &masks[g + 1], gamma));
        Ok(rows)
    }
}
