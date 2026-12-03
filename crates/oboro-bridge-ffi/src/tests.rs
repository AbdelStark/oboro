use std::ptr;

use super::*;

#[test]
fn empty_and_oversize_descriptors_have_stable_status_and_empty_report() {
    let report = || OboroVerifyReport {
        pq_qrom_bits: 12.0,
        verified_queries: 55,
        proof_bytes: 20,
    };
    let mut out = report();
    // SAFETY: null/zero inputs are permitted. out is valid and exclusive.
    let code = unsafe {
        oboro_verify_public_fixture_obp(ptr::null(), 0, ptr::null(), 0, ptr::null(), 0, &mut out)
    };
    assert_ne!(code, 0);
    assert_eq!(
        (out.pq_qrom_bits, out.verified_queries, out.proof_bytes),
        (0.0, 0, 0)
    );

    out = report();
    // The limit check precedes construction of all Rust input slices.
    // SAFETY: no nonempty span is borrowed when a descriptor exceeds its wire cap.
    let code = unsafe {
        oboro_verify_obp(
            ptr::null(),
            usize::MAX,
            ptr::null(),
            0,
            ptr::null(),
            0,
            &mut out,
        )
    };
    assert_eq!(code, ErrorCode::WIRE_011.numeric_code() as i32);
    assert_eq!(
        (out.pq_qrom_bits, out.verified_queries, out.proof_bytes),
        (0.0, 0, 0)
    );
}

#[test]
fn range_checks_cover_null_alignment_and_portable_size_limits() {
    let words = [0u16; 2];
    let start = words.as_ptr();
    assert!(check_range(start, words.len()).is_ok());
    let misaligned = start.cast::<u8>().wrapping_add(1).cast::<u16>();
    assert_eq!(check_range(misaligned, 1), Err(ErrorCode::FFI_001));
    assert_eq!(check_range(start, usize::MAX), Err(ErrorCode::FFI_001));
    assert_eq!(
        check_range(start, isize::MAX as usize / 2 + 1),
        Err(ErrorCode::FFI_001)
    );
    assert_eq!(check_range(ptr::null::<u8>(), 1), Err(ErrorCode::FFI_001));
}

#[test]
fn panic_disables_only_its_session_and_free_releases_it_once() {
    let new_session = || backend::Session::new(&[1; ROWS * COLS], &[1; COLS], &[4; 64]);
    let first = registry::sessions().create(new_session).unwrap();
    let result = boundary(|| registry::sessions().with(first, |_| panic!("injected test failure")));
    assert_eq!(result, ErrorCode::FFI_005.numeric_code() as i32);
    assert_eq!(
        registry::sessions().with(first, |_| Ok(())),
        Err(ErrorCode::FFI_005)
    );
    assert!(registry::sessions().free(first).is_ok());
    let second = registry::sessions().create(new_session).unwrap();
    assert_ne!(first, second);
    assert_eq!(registry::sessions().free(first), Err(ErrorCode::FFI_002));

    let mut threads = Vec::new();
    for _ in 0..4 {
        threads.push(std::thread::spawn(move || {
            registry::sessions().free(second)
        }));
    }
    let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(
        results
            .iter()
            .filter(|r| r == &&Err(ErrorCode::FFI_002))
            .count(),
        3
    );
}
