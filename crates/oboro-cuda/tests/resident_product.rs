//! Opt-in parity gate for the actual RFC-0018 resident session.
#![cfg(feature = "cuda")]

use oboro_core::{Ext16M31 as F, M31};
use oboro_cuda::{
    CpuProductSession, CudaError, CudaKernelBackend, GpuKernelBackend, ProductSession,
};

fn scalar(i: u32) -> F {
    F::from_m31_limbs(core::array::from_fn(|j| {
        M31::from_u64((i as u64 + 19) * (j as u64 + 7) * 965_637_541)
    }))
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn resident_product_prefix_matches_explicit_padding() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let arena = backend.hbm_arena();
    let initial = arena.usage();
    let alpha = scalar(1);
    for (live, n) in [(0, 8), (9, 8), (2, 3), (3, 1 << 28)] {
        assert!(backend
            .product_session(&vec![M31::ONE; live], n, alpha)
            .is_err());
    }
    for (live, n) in [(1, 2usize), (3, 4), (5, 16), (21, 32), (31, 32)] {
        let mut q = vec![M31::ZERO; n];
        q[..live].fill(M31::ONE);
        q[live - 1] = M31::from_i64(-1);
        let mut gpu = backend
            .product_session(&q[..live], n, alpha)
            .unwrap()
            .unwrap();
        let mut cpu = CpuProductSession::new(&q, n, alpha).unwrap();
        assert_eq!(gpu.root(), cpu.root());
        for d in 0..n.ilog2() {
            let mut last = None;
            if d > 0 {
                let point: Vec<_> = (0..d).map(scalar).collect();
                gpu.begin_layer(&point).unwrap();
                cpu.begin_layer(&point).unwrap();
                for j in 0..d {
                    assert_eq!(gpu.round(last).unwrap(), cpu.round(last).unwrap());
                    last = Some(scalar(32 + j));
                }
            }
            assert_eq!(gpu.children(last).unwrap(), cpu.children(last).unwrap());
        }
        assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
    }
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn resident_products_match_cpu_and_release_slots() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let arena = backend.hbm_arena();
    let alpha = scalar(1);
    let open = |q: &[M31]| backend.product_session(q, q.len(), alpha);
    for n in [0, 1, 3, 5] {
        assert!(open(&vec![M31::ZERO; n]).is_err());
    }
    let initial = arena.usage();
    let abandoned = open(&[M31::ONE; 8]).unwrap().unwrap();
    let held = arena.usage();
    assert_eq!(held.live_bytes - initial.live_bytes, 68 * 8 + 1920);
    let block = arena.reserve(held.cap_bytes - held.reserved_bytes).unwrap();
    assert!(matches!(
        open(&[M31::ZERO; 2]),
        Err(CudaError::HbmBudgetExceeded { .. })
    ));
    drop(block);

    // At depth 16 the last layer has 16,384 leaf terms, followed by
    // 8,192 fused M31 quartets and 4,096 fused Ext16 quartets. All revisit
    // their grid-stride loops at the 1,024-block cap. Use dense suffixes
    // there so each pass contributes to the checked message. Depth 20
    // adds a split internal layer at d=18 and a split leaf at d=19.
    for depth in (1..=7).chain([16, 20]) {
        let n = 1usize << depth;
        let q = (0..n)
            .map(|i| match i % 4 {
                0 => M31::ZERO,
                1 => M31::from_i64(-1),
                _ => M31::from_u64(i as u64 * 747_001_757),
            })
            .collect::<Vec<_>>();
        let mut cpu = CpuProductSession::new(&q, n, alpha).unwrap();
        let mut gpu = open(&q).unwrap().expect("resident backend");
        assert_eq!(gpu.root(), cpu.root());
        assert_eq!(
            arena.usage().live_bytes - held.live_bytes,
            68 * n as u64 + 1920
        );
        for layer in 0..depth {
            assert!(gpu.round(None).is_err());
            let mut last = None;
            if layer != 0 {
                let mut point = (0..layer)
                    .map(|i| match i % 4 {
                        1 if depth < 16 => F::ZERO,
                        2 if depth < 16 => F::ONE,
                        _ => scalar(i + 11 * layer),
                    })
                    .collect::<Vec<_>>();
                if layer == 18 {
                    point[6] = F::ZERO;
                    // The high-index-zero slice has scale zero but must
                    // still write the low marginals for the other slices.
                    point[10] = F::ONE;
                }
                assert!(gpu.begin_layer(&point[1..]).is_err());
                gpu.begin_layer(&point).unwrap();
                cpu.begin_layer(&point).unwrap();
                for j in 0..layer {
                    assert!(gpu.children(last).is_err());
                    assert!(gpu.round((j == 0).then_some(F::ONE)).is_err());
                    assert_eq!(gpu.round(last).unwrap(), cpu.round(last).unwrap());
                    last = Some(scalar(layer * 10 + j + 500));
                }
            }
            assert!(gpu.children((layer == 0).then_some(F::ONE)).is_err());
            assert_eq!(gpu.children(last).unwrap(), cpu.children(last).unwrap());
        }
        assert!(gpu.children(None).is_err());
        assert_eq!(arena.usage().live_bytes, held.live_bytes);
    }
    drop(abandoned);
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);
    assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
    assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
}
