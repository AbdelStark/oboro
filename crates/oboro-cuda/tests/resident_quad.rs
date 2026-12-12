//! Opt-in replay of mixed windows with separate HBM reservations.
#![cfg(feature = "cuda")]

use oboro_core::{Ext16M31 as F, M31};
use oboro_cuda::{
    CpuQuadSession, CudaError, CudaKernelBackend, GpuKernelBackend, QuadSession, QuadWindow,
};

fn scalar(i: usize) -> F {
    F::from_m31_limbs(core::array::from_fn(|j| {
        M31::from_u64((i as u64 + 13) * (j as u64 + 19) * 965_637_541)
    }))
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn lockstep_messages_terminals_and_retained_witness() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let arena = backend.hbm_arena();
    let initial = arena.usage();
    let n = 4096;
    let values: Vec<_> = (0..n * 25)
        .map(|i| match i % 4 {
            0 => M31::ZERO,
            1 => M31::from_i64(-1),
            _ => M31::from_u64(i as u64 * 747_001_757),
        })
        .collect();
    let cols: Vec<_> = values.chunks_exact(n).collect();
    let points: Vec<_> = (0..60).map(scalar).collect();
    let a = QuadWindow {
        columns: &cols[..19],
        s: &points[..12],
        lut16: &points[12..24],
        lut14: Some(&points[24..36]),
    };
    let b = QuadWindow {
        columns: &cols[19..],
        s: &points[36..48],
        lut16: &points[48..],
        lut14: None,
    };
    let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * scalar(101)))
        .take(19)
        .collect();
    let open = |ws: &[QuadWindow<'_>]| backend.quad_session(ws, &powers, scalar(102), scalar(103));
    let small: Vec<_> = cols[..19].iter().map(|c| &c[..n / 2]).collect();
    let short = QuadWindow {
        columns: &small,
        s: &a.s[..11],
        lut16: &a.lut16[..11],
        lut14: None,
    };
    assert!(open(&[short]).unwrap().is_none());
    assert!(open(&[a, short]).unwrap().is_none());
    assert!(open(&[a; 21]).unwrap().is_none());
    assert!(open(&[QuadWindow {
        columns: &small,
        ..a
    }])
    .is_err());
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);

    let held = open(&[a]).unwrap().unwrap();
    let usage = arena.usage();
    assert!(usage.live_bytes > initial.live_bytes);
    let block = arena
        .reserve(usage.cap_bytes - usage.reserved_bytes)
        .unwrap();
    assert!(matches!(
        open(&[a, b]),
        Err(CudaError::HbmBudgetExceeded { .. })
    ));
    drop(block);
    let mut gpu = open(&[a, b]).unwrap().expect("lockstep session");
    let mut cpu = CpuQuadSession::new(&[a, b], &powers, scalar(102), scalar(103)).unwrap();
    let live_bytes = arena.usage().live_bytes;
    assert!(live_bytes > usage.live_bytes);
    let mut r = None;
    for j in 0..12 {
        assert!(gpu.terminals(F::ONE).is_err());
        assert!(gpu
            .round(if j == 0 { Some(F::ZERO) } else { None })
            .is_err());
        assert_eq!(gpu.round(r).unwrap(), cpu.round(r).unwrap());
        r = Some(scalar(600 + j));
        assert_eq!(arena.usage().live_bytes, live_bytes);
    }
    assert!(gpu.round(r).is_err());
    assert_eq!(
        gpu.terminals(r.unwrap()).unwrap(),
        cpu.terminals(r.unwrap()).unwrap()
    );
    assert!(gpu.terminals(F::ZERO).is_err());
    let weights: Vec<_> = (710..726).map(scalar).collect();
    assert!(gpu.combine(&weights[..15]).is_err());
    assert_eq!(
        gpu.combine(&weights).unwrap(),
        cpu.combine(&weights).unwrap()
    );
    assert!(gpu.combine(&weights).is_err());
    assert_eq!(arena.usage().live_bytes, usage.live_bytes);
    drop(held);
    assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);
    assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
}
