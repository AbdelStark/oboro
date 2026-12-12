//! Opt-in parity gate for the actual resident kernel session.
#![cfg(feature = "cuda")]

use oboro_core::{Ext16M31 as F, M31};
use oboro_cuda::{
    CarryCollapseGkrSession, CpuCarryCollapseGkrSession, CudaKernelBackend, GpuKernelBackend,
};

fn scalar(i: u32) -> F {
    F::from_m31_limbs(core::array::from_fn(|j| {
        M31::from_u64((i as u64 + 27) * (j as u64 + 13) * 965_637_541)
    }))
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn resident_gkr_matches_cpu_and_releases_slots() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let arena = backend.hbm_arena();
    let alpha = scalar(1);
    let open = |q: &[M31]| backend.carry_collapse_gkr_session(q, alpha);
    for n in [0, 1, 3, 5] {
        assert!(open(&vec![M31::ZERO; n]).is_err());
    }
    let initial = arena.usage();
    let abandoned = open(&[M31::ONE; 8]).unwrap().unwrap();
    let held = arena.usage();
    assert_eq!(held.live_bytes - initial.live_bytes, 132 * 8 + 2304);
    let block = arena.reserve(held.cap_bytes - held.reserved_bytes).unwrap();
    assert!(matches!(
        open(&[M31::ZERO; 2]),
        Err(oboro_cuda::CudaError::HbmBudgetExceeded { .. })
    ));
    drop(block);

    for depth in 1..=6 {
        let n = 1usize << depth;
        let q = (0..n)
            .map(|i| match i % 4 {
                0 => M31::ZERO,
                1 => M31::from_i64(-1),
                _ => M31::from_u64(i as u64 * 747_001_757),
            })
            .collect::<Vec<_>>();
        let mut cpu = CpuCarryCollapseGkrSession::new(&q, alpha).unwrap();
        let mut gpu = open(&q).unwrap().expect("resident backend");
        assert_eq!(gpu.root(), cpu.root());
        assert_eq!(
            arena.usage().live_bytes - held.live_bytes,
            132 * n as u64 + 2304
        );
        for layer in 0..depth {
            assert!(gpu.round().is_err());
            if layer != 0 {
                let point = (0..layer)
                    .map(|i| scalar(i + 11 * layer))
                    .collect::<Vec<_>>();
                let eta = scalar(layer + 200);
                assert!(gpu.begin_layer(&point[1..], eta).is_err());
                gpu.begin_layer(&point, eta).unwrap();
                cpu.begin_layer(&point, eta).unwrap();
                for j in 0..layer {
                    assert!(gpu.children().is_err());
                    let r = scalar(layer * 10 + j + 500);
                    assert!(gpu.fold(r).is_err());
                    assert_eq!(gpu.round().unwrap(), cpu.round().unwrap());
                    assert!(gpu.round().is_err());
                    gpu.fold(r).unwrap();
                    cpu.fold(r).unwrap();
                }
            }
            assert_eq!(gpu.children().unwrap(), cpu.children().unwrap());
        }
        assert!(gpu.children().is_err());
        assert_eq!(arena.usage().live_bytes, held.live_bytes);
    }
    drop(abandoned);
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);
    assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
    assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
}
