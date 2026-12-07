use super::*;
use crate::core::{Ext12M31, Ext16M31};

/// Test the very same masked prover with prescribed public challenges, so the
/// arithmetic view can be separated from its (unproved) composition with SHA-512.
fn view<F: ExtensionField>(
    weights: &[i8],
    kernel: &[F],
    challenges: &[F],
    randomness: &[F],
) -> MaskedCutMessages<F> {
    let n = challenges.len();
    let (free, tail) = randomness.split_at(2 * n);
    let u = SteleUMask::homogeneous(vec![RoundFunctional::Plain { degree: 2 }; n], free).unwrap();
    let blinds = [tail[0], tail[1]];
    let fold = PrivateFold::new(kernel.to_vec(), weights, &u, &blinds);
    let initial = fold.masked_aggregate();
    let mut draws = challenges.iter();
    fold.messages(initial, |claim, [a, b, c]| {
        assert_eq!(*claim, a + a + b + c);
        let r = *draws.next().unwrap();
        *claim = a + r * (b + r * c);
        Ok(r)
    })
    .unwrap()
}

fn coordinates<F: ExtensionField>(messages: &MaskedCutMessages<F>) -> Vec<F> {
    // At fixed challenges, b is fixed by the previous claim and a,c.
    // The correction is fixed by the final claim and the blinded endpoint.
    std::iter::once(messages.masked_aggregate)
        .chain(messages.rounds.iter().flat_map(|&[a, _, c]| [a, c]))
        .chain([messages.masked_weight])
        .collect()
}

fn solve<F: ExtensionField>(columns: &[Vec<F>], right: &[F]) -> Vec<F> {
    let n = right.len();
    let mut rows: Vec<Vec<_>> = (0..n)
        .map(|i| columns.iter().map(|col| col[i]).chain([right[i]]).collect())
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .find(|&row| rows[row][col] != F::ZERO)
            .expect("mask-to-view map lost rank");
        rows.swap(col, pivot);
        let inv = rows[col][col].inv().unwrap();
        for x in &mut rows[col][col..] {
            *x *= inv;
        }
        let pivot = rows[col].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i == col {
                continue;
            }
            let scale = row[col];
            for j in col..=n {
                row[j] -= scale * pivot[j];
            }
        }
    }
    rows.iter().map(|row| row[n]).collect()
}

pub(in crate::private_cut_weights) fn masks_for_view<F: ExtensionField>(
    weights: &[i8],
    kernel: &[F],
    r: &[F],
    observed: &MaskedCutMessages<F>,
) -> Vec<F> {
    let dimension = 2 * r.len() + 2;
    let zero = vec![F::ZERO; dimension];
    let base = view(weights, kernel, r, &zero);
    let base_coords = coordinates(&base);
    let matrix: Vec<_> = (0..dimension)
        .map(|i| {
            let mut basis = zero.clone();
            basis[i] = F::ONE;
            coordinates(&view(weights, kernel, r, &basis))
                .iter()
                .zip(&base_coords)
                .map(|(&a, &b)| a - b)
                .collect()
        })
        .collect();
    let right: Vec<_> = coordinates(observed)
        .iter()
        .zip(&base_coords)
        .map(|(&a, &b)| a - b)
        .collect();
    solve(&matrix, &right)
}

fn verify_ideal_mask_map<F: ExtensionField>(generator: F) {
    let w1 = [-3, 4, 0, 9, 2, 1, -1, 5];
    let w2 = [19, 0, -6, 7, 5, -12, 1, 1];
    let kernel: Vec<_> = (0..8).map(|i| generator + F::from_i64(i * i + 1)).collect();
    for r in [
        [F::ZERO, F::ONE, F::ZERO],
        [F::ONE, F::ONE, F::ONE],
        [generator, generator * generator, -generator],
    ] {
        let dimension = 2 * r.len() + 2;
        let zero = vec![F::ZERO; dimension];
        let reference_masks: Vec<_> = (0..dimension)
            .map(|i| generator - F::from_i64(3 * i as i64))
            .collect();
        let observed = view(&w1, &kernel, &r, &reference_masks);
        let base = view(&w2, &kernel, &r, &zero);
        assert_ne!(
            view(&w1, &kernel, &r, &zero).masked_aggregate,
            base.masked_aggregate
        );
        let translated = masks_for_view(&w2, &kernel, &r, &observed);
        assert_eq!(view(&w2, &kernel, &r, &translated), observed);
    }
}

#[test]
fn ideal_mask_translation_is_bijective_and_preserves_every_message() {
    verify_ideal_mask_map(Ext12M31::W);
    verify_ideal_mask_map(Ext16M31::Z);
}

struct Counter(u32);
impl EntropySource for Counter {
    fn fill_bytes(&mut self, out: &mut [u8]) -> Result<(), crate::core::EntropyError> {
        for word in out.chunks_mut(4) {
            self.0 += 1;
            word.copy_from_slice(&self.0.to_le_bytes()[..word.len()]);
        }
        Ok(())
    }
}

fn owner_oracle<F: ExtensionField>(generator: F, profile: crate::ArithmeticProfile) {
    use crate::ir::bdt_gkr::{
        CheckInstanceId, CutPartition, CutWeightMember, PublicCutWeightPlan, PublicSelectorMember,
        PublicSelectorRead,
    };
    let plan = PublicCutWeightPlan::new(
        CutPartition {
            instance_id: CheckInstanceId(11),
            start: 1,
            end: 5,
            weight_elements_read: 2,
        },
        &[CutWeightMember {
            source_id: 4,
            geometry: PublicSelectorMember {
                offset: 0,
                local_bits: 2,
                source_bits: 3,
                source_block: 1,
                selector: Some(PublicSelectorRead {
                    bit_sources: &[0],
                    entries: &[false, true],
                }),
            },
        }],
    )
    .unwrap();
    let z = [generator, generator + F::ONE];
    let statement = CutWeightStatement {
        plan: &plan,
        source_id: 4,
        source_root: [18; 64],
        check_point_msb: &z,
    };
    let header = ObroHeader::new(profile, crate::RegimeFlags::default_zk_cached(), 0);
    let weights = [17, -1, 3, 7, -5, 13, 91, -37];
    let mut counter = Counter(0);
    let free: Vec<_> = (0..6)
        .map(|_| sample_uniform_ext::<F>(&mut counter).unwrap())
        .collect();
    let u = SteleUMask::homogeneous(vec![RoundFunctional::Plain { degree: 2 }; 3], &free).unwrap();
    let t = sample_uniform_ext::<F>(&mut counter).unwrap();
    let p = sample_uniform_ext::<F>(&mut counter).unwrap();
    let mut salt = [0u8; 64];
    counter.fill_bytes(&mut salt).unwrap();
    let masks = PrivateCutMasks::from_entropy(3, 11, 0, &mut Counter(0)).unwrap();
    let root = masks.commitment();
    assert_eq!(root, mask_digest(&u, &[t, p], &salt, 11, 0));
    let messages = masks.prove(&header, &statement, &weights).unwrap();
    assert_eq!(
        messages.masked_aggregate,
        t + z[1] * ((F::ONE - z[0]) * F::from_i64(13) + z[0] * F::from_i64(-37))
    );
    let replay = statement
        .replay(&header, &root, messages.masked_aggregate, &messages)
        .unwrap();
    let r = &replay.claims().source_point_msb;
    let direct = weights
        .iter()
        .enumerate()
        .fold(F::ZERO, |acc, (row, &weight)| {
            acc + r
                .iter()
                .rev()
                .enumerate()
                .fold(F::from_i64(i64::from(weight)), |a, (bit, &x)| {
                    a * if (row >> bit) & 1 == 1 { x } else { F::ONE - x }
                })
        });
    let blind_correction = u.eval_full(r) + t * r.iter().copied().fold(F::ONE, |a, b| a * b)
        - replay.claims().kernel * p;
    assert_eq!(messages.masked_weight, direct + p);
    assert_eq!(messages.mask_correction, blind_correction);
}

#[test]
fn masked_endpoints_match_the_independent_owner_witness_and_masks() {
    owner_oracle(Ext12M31::W, crate::ArithmeticProfile::ExactCqis12M31WorldB);
    owner_oracle(Ext16M31::Z, crate::ArithmeticProfile::ExactCqis16M31Td);
}
