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
        claim.geometry(&tr),
        Err(VerifyError::Udr(UdrError::InsufficientPolicy3Security))
    ));
    claim.levels[1].q_queries = 667;
    claim.geometry(&tr).unwrap();
}
