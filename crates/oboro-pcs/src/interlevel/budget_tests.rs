use super::*;
use crate::UdrError;
use oboro_core::{ArithmeticProfile, Ext12M31, ObroHeader};

#[test]
fn two_level_budget_includes_the_batch_and_partial_sumcheck() {
    let levels = [
        LigeritoLevelSpec {
            level: 0,
            log_rows: 4,
            log_cols: 2,
            blowup_bits: 1,
            q_queries: 885,
            cap_depth: 2,
        },
        LigeritoLevelSpec {
            level: 1,
            log_rows: 1,
            log_cols: 1,
            blowup_bits: 3,
            q_queries: 666,
            cap_depth: 2,
        },
    ];
    let schedule = RecursivePcsSchedule {
        regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
        target_bits: 360,
        levels: levels.to_vec(),
    };
    // Both levels together consume about 0.999887 of the budget before the reduction.
    schedule.validate::<Ext12M31>().unwrap();
    let mut claim = PublicInterlevelClaim {
        levels,
        source_ids: [1, 2],
        root: [0; 64],
        row_weights: &[Ext12M31::ONE; 16],
        running_weights: &[Ext12M31::ONE; 4],
        value: Ext12M31::ZERO,
    };
    let mut tr = Transcript512::new(b"interlevel-budget");
    let public = RegimeFlags::from_bits_checked(0).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, public, 0);
    tr.absorb_wire_header(&header.encode()).unwrap();

    assert!(matches!(
        claim.recursive().geometry(&tr, &WireLimits::default()),
        Err(VerifyError::Udr(UdrError::InsufficientPolicy3Security))
    ));
    claim.levels[1].q_queries = 667;
    claim
        .recursive()
        .geometry(&tr, &WireLimits::default())
        .unwrap();
}

#[test]
fn omitting_either_inner_reduction_would_admit_this_three_level_schedule() {
    let levels: Vec<_> = [1223, 869, 871]
        .into_iter()
        .enumerate()
        .map(|(i, q_queries)| LigeritoLevelSpec {
            level: i as u8,
            log_rows: 1,
            log_cols: 3 - i as u32,
            blowup_bits: 1,
            q_queries,
            cap_depth: 2,
        })
        .collect();
    let schedule = RecursivePcsSchedule {
        regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
        target_bits: 360,
        levels: levels.clone(),
    };
    let base = schedule.soundness_error::<Ext12M31>().unwrap();
    // The commitments consume 99.8771% of the budget. Each reduction adds
    // 3/|F|, and either alone fits in the remaining 0.1229%.
    require_policy3_security(round_error_up(
        base + crate::udr::field_error::<Ext12M31>(3.0),
    ))
    .unwrap();
    let mut tr = Transcript512::new(b"chain-budget");
    let public = RegimeFlags::from_bits_checked(0).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, public, 0);
    tr.absorb_wire_header(&header.encode()).unwrap();
    let claim = PublicRecursiveClaim {
        levels: &levels,
        source_ids: &[1, 2, 3],
        source_kind: SourceKind::M31,
        root: [0; 64],
        row_weights: &[Ext12M31::ONE; 2],
        running_weights: &[Ext12M31::ONE; 8],
        value: Ext12M31::ZERO,
    };
    assert!(matches!(
        claim.geometry(&tr, &WireLimits::default()),
        Err(VerifyError::Udr(UdrError::InsufficientPolicy3Security))
    ));
}
