use oboro_core::{ErrorCode, OboroErrorCode, SpanError, TranscriptError, WireError};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn assigned_codes_match_the_published_registry_both_ways() {
    let spec = include_str!("../../../docs/spec/11-error-model.md");
    let section = spec
        .split_once("## 3. Machine Error Code Registry")
        .unwrap()
        .1;
    let (ranges, assignments) = section.split_once("### 3.1 Assigned codes").unwrap();
    let mut bases = BTreeMap::new();
    for row in ranges.lines().filter(|line| line.starts_with("| `OBR-")) {
        let cells: Vec<_> = row.split('|').map(str::trim).collect();
        let prefix = cells[1].trim_matches('`').trim_end_matches('-');
        let (base, end) = cells[2].trim_matches('`').split_once("..").unwrap();
        let base: u32 = base.parse().unwrap();
        assert_eq!(end.parse::<u32>().unwrap(), base + 99);
        assert!(bases.insert(prefix, base).is_none());
    }
    let mut documented = BTreeMap::new();
    for row in assignments
        .lines()
        .take_while(|line| *line != "---")
        .filter(|line| line.starts_with("| OBR-"))
    {
        let cells: Vec<_> = row.split('|').map(str::trim).collect();
        let prefix = cells[1];
        let (start, end) = cells[2].split_once("..").unwrap_or((cells[2], cells[2]));
        let exit = cells[3].parse::<u8>().unwrap();
        let retry = match cells[4] {
            "Yes" => true,
            "No" => false,
            value => panic!("invalid retry classification {value}"),
        };
        for suffix in start.parse::<u32>().unwrap()..=end.parse().unwrap() {
            assert!((1..=99).contains(&suffix));
            let name = format!("{prefix}-{suffix:03}");
            assert!(documented
                .insert(name, (bases[prefix] + suffix, exit, retry))
                .is_none());
        }
    }
    let mut numbers = BTreeSet::new();
    for &code in ErrorCode::ALL {
        let (numeric, exit, retryable) = documented
            .remove(code.as_str())
            .unwrap_or_else(|| panic!("duplicate or undocumented code {code}"));
        assert_eq!(
            (
                code.numeric_code(),
                code.cli_exit_code(),
                code.is_retryable()
            ),
            (numeric, exit, retryable),
            "{code}"
        );
        assert!(numbers.insert(numeric), "duplicate numeric code {numeric}");
        assert_eq!(
            ErrorCode::EPOCH_NAMESPACE.contains(&numeric),
            code.as_str().starts_with("OBR-EPCH-")
        );
    }
    assert!(
        documented.is_empty(),
        "documented codes absent from ErrorCode::ALL: {documented:?}"
    );
    assert_eq!(
        ErrorCode::EPOCH_NAMESPACE,
        bases["OBR-EPCH"] + 1..=bases["OBR-EPCH"] + 99
    );
}

#[test]
fn core_errors_expose_machine_classification_without_wrapping_a_cause() {
    let cases: &[(&dyn OboroErrorCode, ErrorCode)] = &[
        (
            &WireError::NonZeroReservedByte { byte: 1 },
            ErrorCode::WIRE_006,
        ),
        (
            &WireError::NonCanonicalM31 { raw: u32::MAX },
            ErrorCode::WIRE_010,
        ),
        (
            &WireError::VectorLengthExceeded {
                declared: 3,
                max_allowed: 2,
            },
            ErrorCode::WIRE_011,
        ),
        (
            &WireError::PayloadExceedsMaxSize {
                declared: 32,
                max_allowed: 16,
            },
            ErrorCode::WIRE_011,
        ),
        // Older callers can still return this spelling of the artifact-size error.
        (
            &WireError::PayloadTooLarge {
                declared: 32,
                max_allowed: 16,
            },
            ErrorCode::WIRE_011,
        ),
        (&SpanError { max_abs: i128::MAX }, ErrorCode::SPAN_001),
        (
            &TranscriptError::InsufficientPqQromSecurity {
                achieved_bits: 127.0,
                required_bits: 128.0,
            },
            ErrorCode::TRAN_004,
        ),
    ];
    for &(error, code) in cases {
        assert_eq!(error.code(), code);
        assert_eq!(error.error_code(), code.as_str());
        assert_eq!(error.numeric_code(), code.numeric_code());
        assert_eq!(error.cli_exit_code(), code.cli_exit_code());
        assert!(!error.is_retryable());
        assert!(error.source().is_none());
    }
}
