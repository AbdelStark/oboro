use oboro_core::{ErrorCode, OboroErrorCode};
use oboro_moe::router::{
    clamp_router_logit_monotone, select_top1_expert_lowest_tiebreak, verify_top1_router_tiebreak,
    MoeError, RouterSigmoidTable, NUM_MAVERICK_EXPERTS as E, ROUTER_LOGIT_MAX as MAX,
    ROUTER_LOGIT_MIN as MIN, ROUTER_TIE_MAX,
};

// Independently supplied fixture entries in signed-key order. This monotone test
// table makes the lookup address visible without needing any transcendental evaluation.
fn fixture_entries() -> Vec<u32> {
    let mut entries: Vec<_> = (0..32_768).map(|key| 16 * (key / 8)).collect();
    entries[32_767] = 65_536;
    entries
}

#[test]
fn five_hundred_five_router_rows_match_direct_integer_selection() {
    let entries = fixture_entries();
    let table = RouterSigmoidTable::from_trusted_q16_entries(&entries).unwrap();
    let mut tested = 0;
    let mut largest_tie_value = 0;
    let mut check = |raw: [i64; E]| {
        let clamped = raw.map(|v| v.clamp(MIN, MAX));
        let maximum = *clamped.iter().max().unwrap();
        let first = clamped.iter().position(|&v| v == maximum).unwrap();
        assert_eq!(
            select_top1_expert_lowest_tiebreak(&clamped),
            (first, maximum)
        );
        let ties = verify_top1_router_tiebreak(&clamped, first, maximum).unwrap();
        let scale = entries[(maximum - MIN) as usize];
        table.verify_route(&raw, first, maximum, scale).unwrap();
        for (index, d) in ties.into_iter().enumerate() {
            let distance = 128 * (maximum - clamped[index]) + index as i64 - first as i64;
            assert_eq!(i64::from(d), distance);
            let low = (d & 0xffff) as u16;
            let high = d >> 16;
            assert!(high < 64);
            assert_eq!(i64::from(low) + (i64::from(high) << 16), distance);
            largest_tie_value = largest_tie_value.max(distance);
        }
        tested += 1;
    };

    for level in [i64::MIN, MIN, 0, MAX, i64::MAX] {
        check([level; E]);
    }
    for first in 0..E {
        let mut unique = [-100_000; E];
        unique[first] = 100_000;
        check(unique);

        let mut pair = [MIN + 99; E];
        pair[first] = first as i64;
        pair[(first + 41) % E] = pair[first];
        check(pair);

        let mut triple = [MIN + 101; E];
        triple[first] = MAX;
        triple[(first + 17) % E] = MAX + 1;
        triple[(first + 71) % E] = MAX + 33;
        check(triple);
    }
    for seed in 0..116 {
        // Distinct deterministic rows with varying lower/upper saturation and interior values.
        check(std::array::from_fn(|e| {
            (((e * 37 + seed * 13) % 2048) as i64 - 1024) * 30
        }));
    }
    assert_eq!(tested, 505);
    assert_eq!(largest_tie_value, ROUTER_TIE_MAX);
}

#[test]
fn already_clamped_and_raw_entries_have_distinct_domain_checks() {
    let table_data = fixture_entries();
    let table = RouterSigmoidTable::from_trusted_q16_entries(&table_data).unwrap();
    for value in [i64::MIN, MIN - 1, MAX + 1, i64::MAX] {
        assert_eq!(
            verify_top1_router_tiebreak(&[value; E], 0, value)
                .unwrap_err()
                .code(),
            ErrorCode::MOE_009
        );
        let mut logits = [MAX; E];
        logits[1] = value;
        assert_eq!(
            verify_top1_router_tiebreak(&logits, 0, MAX)
                .unwrap_err()
                .code(),
            ErrorCode::MOE_009
        );
        let clamped = clamp_router_logit_monotone(value);
        let scale = table_data[(clamped - MIN) as usize];
        table.verify_route(&[value; E], 0, clamped, scale).unwrap();
        assert!(matches!(
            table.verify_route(&[value; E], E, clamped, scale),
            Err(MoeError::WinnerOutOfRange { .. })
        ));
        assert!(matches!(
            table.verify_route(&[value; E], 1, clamped, scale),
            Err(MoeError::RouterTieBreakViolation { .. })
        ));
        assert!(matches!(
            table.verify_route(&[value; E], 0, clamped / 2, scale),
            Err(MoeError::RouterAttainmentMismatch { .. })
        ));
    }
}

#[test]
fn gate_uses_signed_keys_and_exact_q16_rounding() {
    let entries = fixture_entries();
    let table = RouterSigmoidTable::from_trusted_q16_entries(&entries).unwrap();
    let inputs = [i32::MIN, -65_537, -3, -2, -1, 0, 1, 2, 3, 65_537, i32::MAX];
    for level in [MIN, -1, 0, 1, MAX] {
        let scale = entries[(level - MIN) as usize];
        let gate = table.verify_route(&[level; E], 0, level, scale).unwrap();
        assert_eq!(format!("{gate:?}"), "CheckedRouterGate { .. }");
        for m in inputs {
            let product = i64::from(m) * i64::from(scale);
            let routed = gate.scale_input(m);
            let residual = product - 65_536 * i64::from(routed);
            assert!((-32_768..32_768).contains(&residual));
            if level == MIN {
                assert_eq!(routed, 0);
            }
            if level == MAX {
                assert_eq!(routed, m);
            }
        }
    }
    let half = table.verify_route(&[0; E], 0, 0, 32_768).unwrap();
    assert_eq!(half.scale_input(-3), -1);
    assert_eq!(half.scale_input(-1), 0);
    assert_eq!(half.scale_input(1), 1);
    assert_eq!(half.scale_input(3), 2);
    let err = table.verify_route(&[0; E], 0, 0, 32_769).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MOE_010);
    assert!(!format!("{err:?}").contains("32769"));
}

#[test]
fn rejects_malformed_model_local_tables() {
    let mut entries = fixture_entries();
    assert!(matches!(
        RouterSigmoidTable::from_trusted_q16_entries(&entries[1..]),
        Err(MoeError::InvalidRouterScale)
    ));
    entries[32_767] += 1;
    assert!(matches!(
        RouterSigmoidTable::from_trusted_q16_entries(&entries),
        Err(MoeError::InvalidRouterScale)
    ));
    entries[32_767] = 0;
    assert!(matches!(
        RouterSigmoidTable::from_trusted_q16_entries(&entries),
        Err(MoeError::InvalidRouterScale)
    ));
}
