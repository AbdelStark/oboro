//! Public arithmetic for the weighted LogUp* pushforward identity in RFC-0006 §3.

use crate::{MoeError, NUM_MAVERICK_EXPERTS};
use oboro_core::Ext12M31;

struct Fraction {
    numerator: Ext12M31,
    denominator: Ext12M31,
}

impl Fraction {
    const ZERO: Self = Self {
        numerator: Ext12M31::ZERO,
        denominator: Ext12M31::ONE,
    };

    fn add(self, right: Self) -> Self {
        Self {
            numerator: self.numerator * right.denominator + right.numerator * self.denominator,
            denominator: self.denominator * right.denominator,
        }
    }
}

/// Read each leaf once, padding missing leaves to the next power of two with 0/1.
/// A depth-first traversal holds one left child per level while computing its sibling.
fn fraction_tree(count: usize, leaf: impl Fn(usize) -> Fraction) -> Fraction {
    fn subtree(
        start: usize,
        width: usize,
        count: usize,
        leaf: &impl Fn(usize) -> Fraction,
    ) -> Fraction {
        if start >= count {
            return Fraction::ZERO;
        }
        if width == 1 {
            return leaf(start);
        }
        let half = width / 2;
        let left = subtree(start, half, count, leaf);
        let right = subtree(start + half, half, count, leaf);
        left.add(right)
    }
    subtree(0, count.next_power_of_two(), count, &leaf)
}

pub(crate) fn check_weighted_pushforward_inputs(
    winners: &[usize],
    token_count: usize,
) -> Result<(), MoeError> {
    if winners.len() != token_count || token_count > 1 << 20 {
        return Err(MoeError::InvalidPushforwardGeometry);
    }
    if let Some(&winner) = winners.iter().find(|&&e| e >= NUM_MAVERICK_EXPERTS) {
        return Err(MoeError::WinnerOutOfRange { winner });
    }
    Ok(())
}

/// Compare the token and expert fractions at one caller-supplied evaluation point.
/// The inputs are public, including the winners and all 128 expert values.
/// The caller supplies 1 through 2²⁰ tokens and an alpha outside the expert IDs.
/// The two balanced trees take O(T + 128) field operations, O(log(max(T,128)))
/// stack space, and zero inversions.
/// This checks the field identity at alpha. Authenticating inputs, sampling a
/// challenge, and proving a private GKR computation are separate operations.
pub fn check_public_weighted_pushforward(
    winners: &[usize],
    token_weights: &[Ext12M31],
    pushforward_p: &[Ext12M31; NUM_MAVERICK_EXPERTS],
    alpha: Ext12M31,
) -> Result<(), MoeError> {
    if winners.is_empty() {
        return Err(MoeError::InvalidPushforwardGeometry);
    }
    check_weighted_pushforward_inputs(winners, token_weights.len())?;
    check_validated_weighted_pushforward(winners, |t| token_weights[t], pushforward_p, alpha)
}

/// Both callers validate the token count, row lengths, and expert IDs before this step.
pub(crate) fn check_validated_weighted_pushforward(
    winners: &[usize],
    weight_at: impl Fn(usize) -> Ext12M31,
    pushforward_p: &[Ext12M31; NUM_MAVERICK_EXPERTS],
    alpha: Ext12M31,
) -> Result<(), MoeError> {
    for expert in 0..NUM_MAVERICK_EXPERTS {
        if alpha == Ext12M31::from_i64(expert as i64) {
            return Err(MoeError::PoleCollisionInLogUpStar { expert });
        }
    }
    let tokens = fraction_tree(winners.len(), |t| Fraction {
        numerator: weight_at(t),
        denominator: alpha - Ext12M31::from_i64(winners[t] as i64),
    });
    let experts = fraction_tree(NUM_MAVERICK_EXPERTS, |e| Fraction {
        numerator: pushforward_p[e],
        denominator: alpha - Ext12M31::from_i64(e as i64),
    });
    if tokens.numerator * experts.denominator != experts.numerator * tokens.denominator {
        return Err(MoeError::PushforwardResidueMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::M31;
    type F = Ext12M31;

    #[test]
    fn three_leaf_tree_retains_both_unreduced_root_components() {
        let leaves = [(2, 3), (5, 7), (-4, 11)];
        let root = fraction_tree(leaves.len(), |i| Fraction {
            numerator: F::from_i64(leaves[i].0),
            denominator: F::from_i64(leaves[i].1),
        });
        // 2/3 + 5/7 - 4/11 = (154 + 165 - 84) / 231. Pad by 0/1.
        assert_eq!(root.numerator, F::from_i64(235));
        assert_eq!(root.denominator, F::from_i64(231));
        let empty = fraction_tree(0, |_| unreachable!());
        assert_eq!(empty.numerator, F::ZERO);
        assert_eq!(empty.denominator, F::ONE);
    }

    #[test]
    fn balanced_roots_agree_with_inverse_sums_across_the_lookup_crossover() {
        let mut state = 0x3278_3904_u64;
        let mut field = || {
            F::from_m31_limbs(std::array::from_fn(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                M31::new((state >> 32) as u32)
            }))
        };
        let alpha = field();
        let inverse: [F; NUM_MAVERICK_EXPERTS] =
            std::array::from_fn(|e| (alpha - F::from_i64(e as i64)).inv().unwrap());
        for count in [1, 68, 69, 70, 71] {
            let winners: Vec<_> = (0..count).map(|t| [127, 0, 63, 64, 0][t % 5]).collect();
            let mut weights: Vec<_> = (0..count).map(|_| field()).collect();
            if count > 1 {
                weights[4] = -weights[1];
            }
            let mut p = [F::ZERO; NUM_MAVERICK_EXPERTS];
            let mut lhs = F::ZERO;
            for (&winner, &w) in winners.iter().zip(&weights) {
                p[winner] += w;
                lhs += w * inverse[winner];
            }
            for delta in [F::ZERO, F::ONE] {
                p[3] += delta;
                let rhs = p
                    .iter()
                    .zip(inverse)
                    .fold(F::ZERO, |s, (&w, inv)| s + w * inv);
                let result = check_public_weighted_pushforward(&winners, &weights, &p, alpha);
                assert_eq!(lhs == rhs, delta == F::ZERO);
                assert_eq!(
                    result,
                    if lhs == rhs {
                        Ok(())
                    } else {
                        Err(MoeError::PushforwardResidueMismatch)
                    }
                );
            }
        }
    }

    #[test]
    fn zero_or_cancelled_numerators_leave_every_expert_pole_excluded() {
        let p = [F::ZERO; NUM_MAVERICK_EXPERTS];
        let weights = [F::W, -F::W, F::ZERO];
        for expert in 0..NUM_MAVERICK_EXPERTS {
            let alpha = F::from_i64(expert as i64);
            assert_eq!(
                check_public_weighted_pushforward(&[0, 0, 127], &weights, &p, alpha),
                Err(MoeError::PoleCollisionInLogUpStar { expert })
            );
        }
        check_public_weighted_pushforward(&[0, 0, 127], &weights, &p, F::from_i64(128)).unwrap();
    }

    #[test]
    fn malformed_public_inputs_are_rejected() {
        let p = [F::ZERO; NUM_MAVERICK_EXPERTS];
        let check = |w: &[usize], x: &[F]| check_public_weighted_pushforward(w, x, &p, F::W);
        assert_eq!(check(&[], &[]), Err(MoeError::InvalidPushforwardGeometry));
        assert_eq!(
            check(&[0, 1], &[F::ONE]),
            Err(MoeError::InvalidPushforwardGeometry)
        );
        assert_eq!(
            check(&[128], &[F::ZERO]),
            Err(MoeError::WinnerOutOfRange { winner: 128 })
        );
    }
}
