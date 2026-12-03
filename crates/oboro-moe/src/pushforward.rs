//! Public arithmetic for the activation pushforward in RFC-0006 §2.

use crate::router::{MoeError, NUM_MAVERICK_EXPERTS};
use oboro_core::{Ext12M31, M31};
use std::fmt;

/// The 128 public activation evaluations and the set of experts selected by a token.
/// The caller supplies the routes, scaled activations, and evaluation points.
/// Authentication of those inputs and of any expert weight openings is separate.
pub struct PublicExpertPushforward {
    values: [Ext12M31; NUM_MAVERICK_EXPERTS],
    touched: [u64; 2],
}

impl fmt::Debug for PublicExpertPushforward {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublicExpertPushforward")
            .finish_non_exhaustive()
    }
}

impl PublicExpertPushforward {
    /// Compute `p[e] = Σ_{t : winner[t] = e} eq(token_point,t) · x̃_t(input_point)`.
    ///
    /// Each row of `activations` contains `input_width` already-scaled signed
    /// 16-bit cells. Supply 1 through 2²⁰ tokens and 1 through 16,384 cells per
    /// row. Each point addresses the next power of two of its corresponding
    /// length, with its lowest-order coordinate first. Missing cells and tokens
    /// contribute zero. This operation uses the public field relation.
    pub fn from_public_activations(
        winners: &[usize],
        activations: &[i16],
        input_width: usize,
        token_point: &[Ext12M31],
        input_point: &[Ext12M31],
    ) -> Result<Self, MoeError> {
        let tokens = winners.len();
        if !(1..=1 << 20).contains(&tokens)
            || !(1..=16_384).contains(&input_width)
            || tokens.checked_mul(input_width) != Some(activations.len())
            || token_point.len() != tokens.next_power_of_two().ilog2() as usize
            || input_point.len() != input_width.next_power_of_two().ilog2() as usize
        {
            return Err(MoeError::InvalidPushforwardGeometry);
        }
        if let Some(&winner) = winners.iter().find(|&&e| e >= NUM_MAVERICK_EXPERTS) {
            return Err(MoeError::WinnerOutOfRange { winner });
        }

        let mut input_basis = vec![Ext12M31::ZERO; input_width];
        visit_basis(input_point, 0, input_width, Ext12M31::ONE, &mut |k, eq| {
            input_basis[k] = eq;
        });
        let mut values = [Ext12M31::ZERO; NUM_MAVERICK_EXPERTS];
        let mut touched = [0u64; 2];
        visit_basis(token_point, 0, tokens, Ext12M31::ONE, &mut |t, eq| {
            let e = winners[t];
            touched[e / 64] |= 1u64 << (e % 64);
            let start = t * input_width;
            let row = &activations[start..start + input_width];
            let at_input = input_basis
                .iter()
                .zip(row)
                .fold(Ext12M31::ZERO, |sum, (&basis, &x)| {
                    sum + basis.scale_m31(M31::from_i64(i64::from(x)))
                });
            values[e] += eq * at_input;
        });
        Ok(Self { values, touched })
    }

    /// Activation-only evaluations indexed by expert ID.
    pub fn values(&self) -> &[Ext12M31; NUM_MAVERICK_EXPERTS] {
        &self.values
    }

    /// Bit `e % 64` of word `e / 64` records a routed token, including when
    /// that expert's evaluation cancels to zero.
    pub fn touched_mask(&self) -> [u64; 2] {
        self.touched
    }

    /// Compute the Boolean expert sum `Σ_e p[e] · W_e` from caller-supplied
    /// weight evaluations at the corresponding matrix coordinates.
    pub fn contract(&self, expert_weight_values: &[Ext12M31; NUM_MAVERICK_EXPERTS]) -> Ext12M31 {
        self.values
            .iter()
            .zip(expert_weight_values)
            .fold(Ext12M31::ZERO, |sum, (&p, &w)| sum + p * w)
    }
}

// Visit the physical prefix of a padded Boolean table in index order. Splitting
// on its high bit saves a full 2^20-element token basis at the largest window.
pub(crate) fn visit_basis(
    point: &[Ext12M31],
    start: usize,
    count: usize,
    weight: Ext12M31,
    visit: &mut impl FnMut(usize, Ext12M31),
) {
    if let Some((&high_bit, lower_bits)) = point.split_last() {
        let half = 1usize << lower_bits.len();
        let high = weight * high_bit;
        visit_basis(lower_bits, start, count.min(half), weight - high, visit);
        if count > half {
            visit_basis(lower_bits, start + half, count - half, high, visit);
        }
    } else {
        visit(start, weight);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    type F = Ext12M31;

    fn basis(index: usize, point: &[i64]) -> i64 {
        point
            .iter()
            .enumerate()
            .map(|(bit, &r)| if index >> bit & 1 == 1 { r } else { 1 - r })
            .product()
    }

    #[test]
    fn activation_pushforward_and_weighted_sum_match_dense_honest_inputs() {
        let width = 3;
        let token_coordinates = [2, -1, 3, 2];
        let input_coordinates = [3, -1];
        let output_coordinates = [-2];
        let weight = |e: usize, j: usize, k: usize| ((e + 3 * j + 7 * k) % 17) as i64 - 8;
        let weight_at_output = |e: usize, k: usize| {
            (0..2)
                .map(|j| basis(j, &output_coordinates) * weight(e, j, k))
                .sum::<i64>()
        };
        for tokens in [1usize, 3, 8, 16] {
            let winners: Vec<_> = (0..tokens).map(|t| [127, 0, 64, 127][t % 4]).collect();
            let activations: Vec<_> = (0..tokens * width).map(|i| (i % 19) as i16 - 9).collect();
            let rt = &token_coordinates[..tokens.next_power_of_two().ilog2() as usize];
            let rt_field: Vec<_> = rt.iter().copied().map(F::from_i64).collect();
            let push = |rk: [i64; 2]| {
                PublicExpertPushforward::from_public_activations(
                    &winners,
                    &activations,
                    width,
                    &rt_field,
                    &rk.map(F::from_i64),
                )
                .unwrap()
            };
            let p = push(input_coordinates);
            let mut dense_matrix_sum = 0;
            let mut dense_at_point = 0;
            let weight_values = std::array::from_fn(|e| {
                let mut expected = 0;
                for t in 0..tokens {
                    if winners[t] == e {
                        for k in 0..width {
                            let a = basis(t, rt) * i64::from(activations[t * width + k]);
                            expected += a * basis(k, &input_coordinates);
                            dense_matrix_sum += a * weight_at_output(e, k);
                        }
                    }
                }
                assert_eq!(p.values()[e], F::from_i64(expected));
                let w = (0..width)
                    .map(|k| basis(k, &input_coordinates) * weight_at_output(e, k))
                    .sum::<i64>();
                dense_at_point += expected * w;
                F::from_i64(w)
            });
            assert_eq!(p.contract(&weight_values), F::from_i64(dense_at_point));

            let mut boolean_input_sum = F::ZERO;
            for k in 0..width {
                let at_k = push([(k & 1) as i64, (k >> 1) as i64]);
                boolean_input_sum += at_k.contract(&std::array::from_fn(|e| {
                    F::from_i64(weight_at_output(e, k))
                }));
            }
            assert_eq!(boolean_input_sum, F::from_i64(dense_matrix_sum));
        }
    }

    #[test]
    fn cancelled_and_zero_activations_preserve_touched_expert_ids() {
        let half = F::ONE.halve();
        let p = PublicExpertPushforward::from_public_activations(
            &[63, 63, 127],
            &[2, -2, 0],
            1,
            &[half, half],
            &[],
        )
        .unwrap();
        assert_eq!(p.touched_mask(), [1u64 << 63, 1u64 << 63]);
        assert_eq!(p.values(), &[F::ZERO; NUM_MAVERICK_EXPERTS]);
    }

    #[test]
    fn accepts_nonbase_points_and_signed_endpoints() {
        let p = PublicExpertPushforward::from_public_activations(
            &[7],
            &[i16::MIN, i16::MAX],
            2,
            &[],
            &[F::W],
        )
        .unwrap();
        assert_eq!(
            p.values()[7],
            F::from_i64(-32_768) + F::W * F::from_i64(65_535)
        );
    }

    #[test]
    fn checks_input_shape_before_allocating_and_rejects_unknown_winners() {
        let eval = PublicExpertPushforward::from_public_activations;
        for (winners, cells, k, rt, rk) in [
            (&[][..], &[][..], 1, &[][..], &[][..]),
            (&[0], &[], 0, &[], &[]),
            (&[0], &[1], usize::MAX, &[], &[]),
            (&[0, 1], &[1], 1, &[F::ZERO], &[]),
            (&[0], &[1, 2, 3], 3, &[], &[F::ZERO]),
            (&[0], &[1], 1, &[F::ZERO], &[]),
        ] {
            assert_eq!(
                eval(winners, cells, k, rt, rk).unwrap_err(),
                MoeError::InvalidPushforwardGeometry
            );
        }
        assert_eq!(
            eval(&[128], &[4], 1, &[], &[]).unwrap_err(),
            MoeError::WinnerOutOfRange { winner: 128 }
        );
    }
}
