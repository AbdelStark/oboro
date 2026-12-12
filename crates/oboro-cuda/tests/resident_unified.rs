//! Opt-in device replay for every Stage A sumcheck transition.
#![cfg(feature = "cuda")]

use oboro_core::{Ext16M31 as F, M31};
use oboro_cuda::{
    CpuUnifiedSession, CudaKernelBackend, GpuKernelBackend, UnifiedCell, UnifiedInput,
    UnifiedSession,
};

fn scalar(i: usize) -> F {
    F::from_m31_limbs(core::array::from_fn(|k| {
        M31::from_u64((i as u64 + 31) * (k as u64 + 3) * 965_637_541)
    }))
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn resident_unified_matches_extension_oracle() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let arena = backend.hbm_arena();
    let initial = arena.usage();
    for (live, depth, u, wide) in [
        (2usize, 2, 0, false),
        (3, 79, 39, true),
        (5, 9, 3, false),
        (9, 9, 3, true),
        (17, 6, 2, false),
        (45, 8, 3, true),
        (257, 9, 4, false),
        // 8,192 padded rows and a 1,024-block grid give four M31
        // iterations and two Ext16 iterations per CTA before the tail.
        (4097, 11, 5, false),
    ] {
        let n = live.next_power_of_two();
        let d = n.ilog2() as usize;
        let cells = (0..live)
            .map(|i| UnifiedCell {
                l_start: (i % (depth - 1)) as u8,
                l_digits: [-127, 127, 0],
                u_top: (i % (u + 1)) as u8,
                mode: (1 + i % 3) as u8,
                m_top: 24_576,
            })
            .collect::<Vec<_>>();
        let count = u + 2 + (depth - 1) * if wide { 2 } else { 1 };
        let raw = (0..n * count)
            .map(|i| {
                if !wide && i / n >= u + 2 {
                    M31::from_u64((i as u64 * 19_303_251) & 0xffff)
                } else if i % 3 == 0 {
                    M31::from_i64(-1)
                } else {
                    M31::from_u64(i as u64 * 19_303_251)
                }
            })
            .collect::<Vec<_>>();
        let columns = raw.chunks_exact(n).collect::<Vec<_>>();
        let mut linear = (0..count).map(scalar).collect::<Vec<_>>();
        linear[u] = F::ZERO;
        linear[u + 1] = F::ZERO;
        let r = (0..d).map(|i| scalar(200 + i)).collect::<Vec<_>>();
        let tau = (0..d).map(|i| scalar(300 + i)).collect::<Vec<_>>();
        let z = scalar(500);
        let powers = std::iter::successors(Some(F::ONE), |&x| Some(x * z))
            .take(depth)
            .collect::<Vec<_>>();
        let input = UnifiedInput {
            cells: &cells,
            columns: &columns,
            r: &r,
            tau: &tau,
            z_pows: &powers,
            linear: &linear,
            bias: -scalar(40),
            u_limbs: u,
        };
        let mut cpu = CpuUnifiedSession::new(input).unwrap();
        let mut gpu = backend
            .unified_session(input)
            .unwrap()
            .expect("unified device session");
        assert_eq!(cpu.v_l(), gpu.v_l());
        let held = arena.usage().live_bytes;
        assert!(held > initial.live_bytes);
        for j in 0..d {
            assert!(gpu.terminal().is_err());
            assert!(gpu.fold(F::ZERO).is_err());
            assert_eq!(gpu.round().unwrap(), cpu.round().unwrap());
            assert!(gpu.round().is_err());
            let coord = scalar(600 + j);
            gpu.fold(coord).unwrap();
            cpu.fold(coord).unwrap();
            assert_eq!(arena.usage().live_bytes, held);
        }
        assert_eq!(gpu.terminal().unwrap(), cpu.terminal().unwrap());
        assert!(gpu.terminal().is_err());
        assert!(gpu.round().is_err());
        assert_eq!(arena.usage().live_bytes, initial.live_bytes);
        drop(backend.unified_session(input).unwrap());
        assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
        assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
    }
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn interleaved_extension_folds_cross_warp_and_grid_boundaries() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let maximum = F::from_m31_limbs([M31::from_i64(-1); 16]);
    let tables = 3;
    let half = 137;
    for lanes in 1..=8 {
        let mut src = (0..tables * half * 2 * lanes)
            .map(scalar)
            .collect::<Vec<_>>();
        let end = src.len() - 1;
        src[end - lanes] = F::ZERO;
        src[end] = maximum;
        for r in [scalar(991), maximum] {
            let expected = oboro_cuda::cpu_cc_fold_ext16(&src, r, tables, half, lanes).unwrap();
            let actual = backend
                .carry_collapse_fold_ext16(&src, r, tables, half, lanes)
                .unwrap();
            assert_eq!(actual, expected, "interleaved lanes = {lanes}");
        }
    }
}
