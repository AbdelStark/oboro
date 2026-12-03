//! Clear gate/up/down lookup arithmetic with post-commitment role batching.

use crate::fraction_tree::{
    check_validated_weighted_pushforward, check_weighted_pushforward_inputs,
};
use crate::{
    select_moe_routing_regime, LookupRegime, MoeError, ShoutD2Witness, NUM_MAVERICK_EXPERTS,
};
use oboro_core::{ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags, Sha512, Transcript512};

/// Dispatch public inputs at the published single-table planning cutoff. For a short
/// window supply the two one-hot rows per token and the verifier's seven-coordinate
/// expert point. For a long window the public role tables suffice to check the fractions.
/// This dispatch exercises both reference algorithms; it does not certify their cost or privacy.
pub fn check_public_moe_lookup(
    winners: &[usize],
    token_roles: &[[Ext12M31; 3]],
    expert_roles: &[[Ext12M31; NUM_MAVERICK_EXPERTS]; 3],
    shout: Option<(&ShoutD2Witness, &[Ext12M31; 7])>,
) -> Result<(), MoeError> {
    match (select_moe_routing_regime(winners.len()), shout) {
        (LookupRegime::WeightedLogUpStar { .. }, None) => {
            check_public_weighted_roles(winners, token_roles, expert_roles)
        }
        (LookupRegime::Shout { .. }, Some((selectors, point))) => {
            check_weighted_pushforward_inputs(winners, token_roles.len())?;
            for (role, p) in expert_roles.iter().enumerate() {
                let weights: Vec<_> = token_roles.iter().map(|row| row[role]).collect();
                selectors.verify_public_pushforward(winners, &weights, point, p)?;
            }
            Ok(())
        }
        _ => Err(MoeError::InvalidPushforwardGeometry),
    }
}

/// Check the three public pushforwards in gate, up and down order. Each token row
/// supplies its three already evaluated contributions, including its token basis factors.
/// Replay checks one batched residue identity at transcript-derived η and α. The
/// public data digests bind this computation and confer no PCS-opening semantics.
pub fn check_public_weighted_roles(
    winners: &[usize],
    token_roles: &[[Ext12M31; 3]],
    expert_roles: &[[Ext12M31; NUM_MAVERICK_EXPERTS]; 3],
) -> Result<(), MoeError> {
    let (eta, alpha) = role_challenges(winners, token_roles, expert_roles)?;
    let fold = |gate, up, down| gate + eta * (up + eta * down);
    let combined =
        std::array::from_fn(|e| fold(expert_roles[0][e], expert_roles[1][e], expert_roles[2][e]));
    check_validated_weighted_pushforward(
        winners,
        |t| {
            let [gate, up, down] = token_roles[t];
            fold(gate, up, down)
        },
        &combined,
        alpha,
    )
}

fn role_challenges(
    winners: &[usize],
    token_roles: &[[Ext12M31; 3]],
    expert_roles: &[[Ext12M31; NUM_MAVERICK_EXPERTS]; 3],
) -> Result<(Ext12M31, Ext12M31), MoeError> {
    if winners.is_empty() {
        return Err(MoeError::InvalidPushforwardGeometry);
    }
    check_weighted_pushforward_inputs(winners, token_roles.len())?;
    let mut counts = [0u32; NUM_MAVERICK_EXPERTS];
    let mut tokens = Sha512::new();
    tokens.update(b"OBRO-public-MoE-tokens-v1");
    tokens.update(&(winners.len() as u32).to_le_bytes());
    for (&winner, row) in winners.iter().zip(token_roles) {
        counts[winner] += 1;
        tokens.update(&[winner as u8]);
        for role in row {
            tokens.update(&role.to_le_bytes());
        }
    }
    let mut histogram = Sha512::new();
    histogram.update(b"OBRO-public-MoE-counts-v1");
    for count in counts {
        histogram.update(&count.to_le_bytes());
    }
    let mut claims = Sha512::new();
    claims.update(b"OBRO-public-MoE-gate-up-down-v1");
    for role in expert_roles {
        for entry in role {
            claims.update(&entry.to_le_bytes());
        }
    }

    let mut tr = Transcript512::new(b"OBRO-public-MoE-weighted-roles-v1");
    let flags = RegimeFlags::from_bits_checked(RegimeFlags::ACTIVE_MOE).expect("known MoE flag");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 0);
    tr.absorb_wire_header(&header.encode())?;
    tr.absorb_phase1_root(b"public_tokens", &tokens.finalize())?;
    tr.begin_lookup_phase(&histogram.finalize(), 1)?;
    tr.absorb_phase2_lookup_root(b"public_role_tables", &claims.finalize())?;
    let eta = tr.squeeze_lookup_challenge(b"eta")?;
    let alpha = tr.squeeze_lookup_challenge(b"alpha")?;
    Ok((eta, alpha))
}

#[cfg(test)]
mod tests {
    use super::*;

    type F = Ext12M31;

    #[test]
    fn data_and_role_order_bind_both_challenges_before_evaluation() {
        for tokens in [68usize, 69, 70, 71] {
            let winners: Vec<_> = (0..tokens).map(|t| (t * 13) % 128).collect();
            let rows: Vec<_> = (0..tokens)
                .map(|t| [F::from_i64(t as i64 - 17), F::W, F::from_i64(3)])
                .collect();
            let mut roles = [[F::ZERO; 128]; 3];
            for (&e, row) in winners.iter().zip(&rows) {
                for role in 0..3 {
                    roles[role][e] += row[role];
                }
            }
            let expected = if tokens <= 69 {
                LookupRegime::Shout {
                    dimension_d: 2,
                    cells_per_layer: 24 * tokens,
                }
            } else {
                LookupRegime::WeightedLogUpStar {
                    cells_per_layer: 1536 + 2 * tokens,
                }
            };
            assert_eq!(select_moe_routing_regime(tokens), expected);
            let point = [F::W; 7];
            let short = (tokens <= 69).then(|| ShoutD2Witness::from_winners(&winners).unwrap());
            let witness = short.as_ref().map(|s| (s, &point));
            check_public_moe_lookup(&winners, &rows, &roles, witness).unwrap();
            let wrong_selector = ShoutD2Witness::from_winners(&winners[..1]).unwrap();
            let wrong_mode = if short.is_some() {
                None
            } else {
                Some((&wrong_selector, &point))
            };
            assert_eq!(
                check_public_moe_lookup(&winners, &rows, &roles, wrong_mode),
                Err(MoeError::InvalidPushforwardGeometry)
            );
            check_public_weighted_roles(&winners, &rows, &roles).unwrap();
            let original = role_challenges(&winners, &rows, &roles).unwrap();
            roles.swap(1, 2);
            let swapped = role_challenges(&winners, &rows, &roles).unwrap();
            assert_ne!(original.0, swapped.0);
            assert_ne!(original.1, swapped.1);
            assert_eq!(
                check_public_weighted_roles(&winners, &rows, &roles),
                Err(MoeError::PushforwardResidueMismatch)
            );
        }
    }

    #[test]
    fn estimator_handles_unrepresentable_costs_and_public_checks_require_real_rows() {
        let roles = [[F::ZERO; 128]; 3];
        assert_eq!(
            check_public_weighted_roles(&[], &[], &roles),
            Err(MoeError::InvalidPushforwardGeometry)
        );
        assert_eq!(
            check_public_weighted_roles(&[0], &[], &roles),
            Err(MoeError::InvalidPushforwardGeometry)
        );
        assert_eq!(
            select_moe_routing_regime(usize::MAX),
            LookupRegime::WeightedLogUpStar {
                cells_per_layer: usize::MAX
            }
        );
    }
}
