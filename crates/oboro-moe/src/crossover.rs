//! Dual-regime `Shout` (`ePrint 2025/105`) vs weighted `LogUp*` (`ePrint 2025/946`) crossovers
//! and `NC-MoE-1` / `NC-MoE-2` soundness guards.

use oboro_core::{Ext12M31, Transcript512};

use crate::fraction_tree::{
    check_validated_weighted_pushforward, check_weighted_pushforward_inputs,
};

use crate::router::{MoeError, NUM_MAVERICK_EXPERTS};

/// Exact Maverick MoE crossover: `Shout D=2` (`16x8 = 24 T`) vs `LogUp*` (`1,536 + 2 T`) -> `T <= 69`.
pub const MAVERICK_MOE_SHOUT_MAX_T: usize = 69;

/// Exact Llama 3.1 8B Vocab (`V_p = 2^17`) crossover: `Shout D=3` (`160 T`) vs `LogUp*` (`1,572,864 + 5 T`) -> `T <= 10,147`.
pub const LLAMA3_8B_VOCAB_SHOUT_MAX_T: usize = oboro_core::Vocabulary::Llama3_8B.shout_max_tokens();

/// Exact Llama 4 Maverick Vocab (`V_p = 2^18`) crossover: `Shout D=3` (`192 T`) vs `LogUp*` (`3,145,728 + 5 T`) -> `T <= 16,822`.
pub const MAVERICK_VOCAB_SHOUT_MAX_T: usize = oboro_core::Vocabulary::Maverick.shout_max_tokens();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupRegime {
    /// `Shout` one-hot tensor read/pushforward (`D = 2` for MoE, `D = 3` for Vocab).
    Shout {
        dimension_d: u8,
        cells_per_layer: usize,
    },
    /// Pre-committed VZP pushforward vector verified via `SelectedProduct` `LogUp*` fraction tree.
    WeightedLogUpStar { cells_per_layer: usize },
}

/// Strictly separated PCS weight-opening profiles (`Lemma NC-MoE-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoePcsProfile {
    /// Open-weight Maverick audit or declared `7b/layer` touch parity: opens only `e in S_touch`
    /// (`17.18B` end-to-end reads at `B = 1, T = 1` = `69.96x` < FlashProve `1,202.13B`).
    MoeActiveTouch,
    /// Closed-weight strict `TV = 0` transcript privacy: matmul sumcheck skips inactive experts (`17.18B`),
    /// while PCS streams `M-Cached` host codeword `1.000x` once per batch (`16.70B/req` @ `B=24`, `6.26B/req` @ `B=64`).
    MoePrivateZk,
}

/// Cell count for RFC-0006's single-table planning model. Counts larger than
/// usize::MAX saturate; accepted inference windows contain at most 2^20 tokens.
pub const fn select_moe_routing_regime(seq_len: usize) -> LookupRegime {
    if seq_len <= MAVERICK_MOE_SHOUT_MAX_T {
        LookupRegime::Shout {
            dimension_d: 2,
            cells_per_layer: 24 * seq_len,
        }
    } else {
        LookupRegime::WeightedLogUpStar {
            cells_per_layer: 1_536usize.saturating_add(seq_len.saturating_mul(2)),
        }
    }
}

/// Compare Shout and MSB LogUp* cell counts. The supported padded vocabularies
/// have 2^17 or 2^18 entries. Counts outside usize capacity saturate.
pub const fn select_vocab_lookup_regime(vocab_padded: usize, seq_len: usize) -> LookupRegime {
    let geometry = if vocab_padded <= oboro_core::Vocabulary::Llama3_8B.padded() {
        oboro_core::Vocabulary::Llama3_8B
    } else {
        oboro_core::Vocabulary::Maverick
    };
    let rows = geometry.shout_cells_per_token();
    let shout_cells = rows as u128 * seq_len as u128;
    let logup_cells = 12 * vocab_padded as u128 + 5 * seq_len as u128;
    if shout_cells <= logup_cells {
        LookupRegime::Shout {
            dimension_d: 3,
            cells_per_layer: rows.saturating_mul(seq_len),
        }
    } else {
        LookupRegime::WeightedLogUpStar {
            cells_per_layer: vocab_padded
                .saturating_mul(12)
                .saturating_add(seq_len.saturating_mul(5)),
        }
    }
}

/// Enforces `NC-MoE-1`: in `MoePrivateZk`, omitting untouched expert commitments from the transcript
/// leaks `|S_touch|` (`TV = 1`) and is strictly rejected.
pub fn validate_moe_pcs_profile(
    profile: MoePcsProfile,
    committed_expert_trees_in_transcript: usize,
) -> Result<(), MoeError> {
    if profile == MoePcsProfile::MoePrivateZk
        && committed_expert_trees_in_transcript != NUM_MAVERICK_EXPERTS
    {
        return Err(MoeError::SparseTreeLeakInPrivateZk {
            committed_trees: committed_expert_trees_in_transcript,
            required_trees: NUM_MAVERICK_EXPERTS,
        });
    }
    Ok(())
}

/// Checks the public fixed-weight residue identity after binding the caller's opaque
/// multiplicity and pushforward roots. The enclosing relation must authenticate the
/// supplied arrays against those roots. An empty legacy request list has sum zero.
pub fn verify_weighted_logup_star_pushforward(
    transcript: &mut Transcript512,
    mu_stack_root: &[u8; 64],
    wit_root_phase2: &[u8; 64],
    winners: &[usize],
    token_weights: &[Ext12M31],
    pushforward_p: &[Ext12M31; NUM_MAVERICK_EXPERTS],
) -> Result<(), MoeError> {
    check_weighted_pushforward_inputs(winners, token_weights.len())?;
    transcript.require_field::<Ext12M31>()?;
    transcript.begin_lookup_phase(mu_stack_root, 1)?;
    transcript.absorb_phase2_lookup_root(b"wit_root_phase2_moe_pushforward", wit_root_phase2)?;
    let alpha = transcript.squeeze_lookup_challenge::<Ext12M31>(b"moe_logup_star_alpha")?;

    check_validated_weighted_pushforward(winners, |t| token_weights[t], pushforward_p, alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup_transcript() -> Transcript512 {
        use oboro_core::{ArithmeticProfile, ObroHeader, RegimeFlags};
        let mut tr = Transcript512::new(b"moe-push");
        let flags =
            RegimeFlags::from_bits_checked(RegimeFlags::ACTIVE_MOE | RegimeFlags::ZK_TV0).unwrap();
        let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 0);
        tr.absorb_wire_header(&header.encode()).unwrap();
        tr.absorb_phase1_root(b"witness", &[1; 64]).unwrap();
        tr
    }

    #[test]
    fn exact_moe_and_vocab_crossovers_match_spec() {
        assert!(matches!(
            select_moe_routing_regime(69),
            LookupRegime::Shout { dimension_d: 2, .. }
        ));
        assert!(matches!(
            select_moe_routing_regime(70),
            LookupRegime::WeightedLogUpStar { .. }
        ));

        assert!(matches!(
            select_vocab_lookup_regime(1 << 17, 10_147),
            LookupRegime::Shout { dimension_d: 3, .. }
        ));
        assert!(matches!(
            select_vocab_lookup_regime(1 << 17, 10_148),
            LookupRegime::WeightedLogUpStar { .. }
        ));

        assert!(matches!(
            select_vocab_lookup_regime(1 << 18, 16_822),
            LookupRegime::Shout { dimension_d: 3, .. }
        ));
        assert!(matches!(
            select_vocab_lookup_regime(1 << 18, 16_823),
            LookupRegime::WeightedLogUpStar { .. }
        ));
    }

    #[test]
    fn vocabulary_costs_compare_before_saturating_on_the_host() {
        for model in [
            oboro_core::Vocabulary::Llama3_8B,
            oboro_core::Vocabulary::Maverick,
        ] {
            let at = model.shout_max_tokens();
            assert_eq!(
                select_vocab_lookup_regime(model.padded(), at),
                LookupRegime::Shout {
                    dimension_d: 3,
                    cells_per_layer: at * model.shout_cells_per_token()
                }
            );
            assert_eq!(
                select_vocab_lookup_regime(model.padded(), at + 1),
                LookupRegime::WeightedLogUpStar {
                    cells_per_layer: model.padded() * 12 + 5 * (at + 1)
                }
            );
            assert_eq!(
                select_vocab_lookup_regime(model.padded(), usize::MAX),
                LookupRegime::WeightedLogUpStar {
                    cells_per_layer: usize::MAX
                }
            );
        }
    }

    #[test]
    fn public_lookup_preflight_preserves_live_transcript_on_rejected_inputs() {
        use oboro_core::{ArithmeticProfile, ObroHeader, RegimeFlags, TranscriptError};
        let p = [Ext12M31::ZERO; NUM_MAVERICK_EXPERTS];
        let mut tr = lookup_transcript();
        let initial = tr.sequence();
        for (ids, weights) in [(&[0][..], &[][..]), (&[128][..], &[Ext12M31::ONE][..])] {
            assert!(verify_weighted_logup_star_pushforward(
                &mut tr, &[1; 64], &[2; 64], ids, weights, &p
            )
            .is_err());
            assert_eq!(tr.sequence(), initial);
        }
        let mut td = Transcript512::new(b"lookup-preflight");
        td.absorb_wire_header(
            &ObroHeader::new(
                ArithmeticProfile::ExactCqis16M31Td,
                RegimeFlags::default_zk_cached(),
                0,
            )
            .encode(),
        )
        .unwrap();
        td.absorb_phase1_root(b"witness", &[1; 64]).unwrap();
        let initial = td.sequence();
        assert!(matches!(
            verify_weighted_logup_star_pushforward(&mut td, &[1; 64], &[2; 64], &[], &[], &p),
            Err(MoeError::Transcript(
                TranscriptError::ChallengeFieldMismatch { .. }
            ))
        ));
        assert_eq!(td.sequence(), initial);

        let mut reference = lookup_transcript();
        reference.begin_lookup_phase(&[1; 64], 1).unwrap();
        assert!(matches!(
            reference.squeeze_lookup_challenge::<Ext12M31>(b"early"),
            Err(TranscriptError::IncompletePushforwardRoots { remaining: 1 })
        ));
        reference
            .absorb_phase2_lookup_root(b"wit_root_phase2_moe_pushforward", &[2; 64])
            .unwrap();
        reference
            .squeeze_lookup_challenge::<Ext12M31>(b"moe_logup_star_alpha")
            .unwrap();
        verify_weighted_logup_star_pushforward(&mut tr, &[1; 64], &[2; 64], &[], &[], &p).unwrap();
        assert_eq!(
            tr.squeeze_lookup_challenge::<Ext12M31>(b"next").unwrap(),
            reference
                .squeeze_lookup_challenge::<Ext12M31>(b"next")
                .unwrap()
        );
    }

    #[test]
    fn nc_moe_1_and_nc_moe_2_soundness_checks() {
        assert!(validate_moe_pcs_profile(MoePcsProfile::MoeActiveTouch, 1).is_ok());
        assert_eq!(
            validate_moe_pcs_profile(MoePcsProfile::MoePrivateZk, 1),
            Err(MoeError::SparseTreeLeakInPrivateZk {
                committed_trees: 1,
                required_trees: 128,
            })
        );
        assert!(validate_moe_pcs_profile(MoePcsProfile::MoePrivateZk, 128).is_ok());

        let winners = vec![3usize, 19, 3, 127];
        let weights = vec![
            Ext12M31::from_i64(11),
            Ext12M31::from_i64(23),
            Ext12M31::from_i64(5),
            Ext12M31::from_i64(41),
        ];
        let mut push = [Ext12M31::ZERO; NUM_MAVERICK_EXPERTS];
        for (&e, &w) in winners.iter().zip(&weights) {
            push[e] += w;
        }
        let mut multiplicities = [0u8; NUM_MAVERICK_EXPERTS];
        for &expert in &winners {
            multiplicities[expert] += 1;
        }
        let mu_stack_root = oboro_core::sha512(&multiplicities);
        let mut tr = lookup_transcript();
        verify_weighted_logup_star_pushforward(
            &mut tr,
            &mu_stack_root,
            &[0x55; 64],
            &winners,
            &weights,
            &push,
        )
        .unwrap();

        // NC-MoE-2: Sum-preserving +1 / -1 shift onto untouched expert 42 must fail!
        let mut tampered = push;
        tampered[3] -= Ext12M31::ONE;
        tampered[42] += Ext12M31::ONE;
        let mut tr_bad = lookup_transcript();
        assert_eq!(
            verify_weighted_logup_star_pushforward(
                &mut tr_bad,
                &mu_stack_root,
                &[0x55; 64],
                &winners,
                &weights,
                &tampered
            ),
            Err(MoeError::PushforwardResidueMismatch)
        );
    }
}
