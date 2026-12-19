//! CPU arithmetic regression and an opt-in device gate. On a CUDA-toolkit Linux
//! host with an H100 device at ordinal zero, run:
//! ```sh
//! OBORO_CUDA_ARCH=sm_90a cargo test --offline --release -p oboro-cuda --features cuda --test device_parity h100_kernel_parity -- --ignored --exact
//! ```
//! The hardware test fails when the image or H100 is unavailable.

use oboro_core::{Ext12M31, Ext16M31, ExtensionField, M31, M31_PRIME};
use oboro_cuda::{CpuReferenceGpuBackend, CudaError, GpuKernelBackend, MAX_SAFE_INT32_K};

// Include byte carries, a high seven-bit lane, zero, one and p-1. Odd lengths
// exercise K tiles; column counts of 1, 2 and 65 exercise output tile edges.
fn coordinate(row: usize, coord: usize) -> M31 {
    const DIGITS: [u32; 10] = [
        0,
        1,
        255,
        256,
        65_535,
        65_536,
        0x7f00_00ff,
        0x00ff_ffff,
        M31_PRIME - 1,
        0x7654_3210,
    ];
    M31::new(DIGITS[(row * 7 + coord * 3) % DIGITS.len()])
}

fn weights(rows: usize, cols: usize) -> Vec<i8> {
    (0..rows * cols)
        .map(|pos| match pos % cols {
            0 => -128,
            1 => 127,
            _ => (pos.wrapping_mul(37).wrapping_add(17) as u8) as i8,
        })
        .collect()
}

// The oracle never splits a field coordinate or recombines signed byte sums.
fn eager<F: ExtensionField>(x: &[F], w: &[i8], cols: usize) -> Vec<F> {
    let mut y = vec![F::ZERO; cols];
    for (&x, row) in x.iter().zip(w.chunks_exact(cols)) {
        for (sum, &w) in y.iter_mut().zip(row) {
            *sum += x.scale_m31(M31::from_i64(i64::from(w)));
        }
    }
    y
}

fn biased(rows: &[i8]) -> Vec<u8> {
    rows.iter().map(|&w| (i16::from(w) + 128) as u8).collect()
}

fn check_backend(backend: &impl GpuKernelBackend, rows: usize, cols: usize) {
    let w = weights(rows, cols);
    let x12: Vec<_> = (0..rows)
        .map(|i| Ext12M31::from_m31_limbs(std::array::from_fn(|j| coordinate(i, j))))
        .collect();
    let x16: Vec<_> = (0..rows)
        .map(|i| Ext16M31::from_m31_limbs(std::array::from_fn(|j| coordinate(i, j))))
        .collect();
    assert_eq!(
        backend
            .tensor_core_split_gemv_ext12(&x12, &w, cols)
            .unwrap(),
        eager(&x12, &w, cols)
    );
    assert_eq!(
        backend
            .tensor_core_split_gemv_ext16(&x16, &w, cols)
            .unwrap(),
        eager(&x16, &w, cols)
    );
    assert_eq!(
        backend
            .tensor_core_split_gemv_ext16_biased(&x16, &biased(&w), cols)
            .unwrap(),
        eager(&x16, &w, cols)
    );
}

// Every weight row meets every lane, so the oracle is one scalar dot per cell.
fn check_gemm(backend: &impl GpuKernelBackend, rows: usize, width: usize, k: usize) {
    let w = weights(rows, k); // both signed extremes lead every row
    let lanes: Vec<u8> = (0..width * k)
        .map(|i| [255, 0, 1, 128][i % 4] ^ (i / 5) as u8)
        .collect();
    let got = backend.int8_gemm(&w, &lanes, k).unwrap();
    assert_eq!(got.len(), rows * width);
    for (r, w) in w.chunks_exact(k).enumerate() {
        for (n, x) in lanes.chunks_exact(k).enumerate() {
            let dot: i64 = w
                .iter()
                .zip(x)
                .map(|(&w, &x)| i64::from(w) * i64::from(x))
                .sum();
            assert_eq!(i64::from(got[n * rows + r]), dot, "row {r} lane {n} k {k}");
        }
    }
    if k > 1 {
        // A ragged operand is refused. With K = 1 every length is whole.
        assert!(backend.int8_gemm(&w[1..], &lanes, k).is_err());
        assert!(backend.int8_gemm(&w, &lanes[1..], k).is_err());
    }
    assert!(backend.int8_gemm(&w, &lanes, 0).is_err());
}

// Device digit diagonals equal the CPU reference composition of per-plane GEMMs.
#[cfg(feature = "cuda")]
fn check_diagonals(gpu: &oboro_cuda::CudaKernelBackend) {
    for (rows, k, planes, digits) in [
        (1usize, 16, 1, vec![1]),
        (63, 48, 6, vec![3, 1, 5]),
        (64, 32, 3, vec![7; 9]),
        (65, 64, 4, vec![4; 16]),
        (65, 4096, 8, vec![2, 2, 4, 1, 3]),
        (200, 32, 5, vec![5; 40]),
    ] {
        let plane = rows.next_power_of_two() * k;
        let w: Vec<i8> = (0..(planes - 1) * plane + rows * k)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as u8 as i8)
            .collect();
        let width: usize = digits.iter().sum::<usize>() + 1;
        let mut lanes: Vec<u8> = (0..width * k)
            .map(|i| (i.wrapping_mul(40_503) >> 3) as u8)
            .collect();
        lanes[(width - 1) * k..].fill(1);
        let cpu = CpuReferenceGpuBackend
            .int8_diagonals(&w, plane, planes, rows, &lanes, k, &digits)
            .unwrap();
        let device = gpu
            .int8_diagonals(&w, plane, planes, rows, &lanes, k, &digits)
            .unwrap();
        assert_eq!(device, cpu, "rows {rows} k {k} planes {planes}");
    }
    check_diagonal_bounds(gpu);
}

// Three products of -128 * 127 * K meet one cell and leave i32; two do not.
fn check_diagonal_bounds(backend: &dyn GpuKernelBackend) {
    let k = 65_792;
    let w = vec![i8::MIN; 3 * k];
    let lanes = [vec![255u8; 3 * k], vec![1; k]].concat();
    assert!(backend
        .int8_diagonals(&w, k, 3, 1, &lanes, k, &[3])
        .is_err());
    let one = -128 * 127 * k as i32;
    assert_eq!(
        backend
            .int8_diagonals(&w[k..], k, 2, 1, &lanes[k..], k, &[2])
            .unwrap(),
        [one, 2 * one, one]
    );
    // Inconsistent planes, lanes or digit counts are refused.
    assert!(backend
        .int8_diagonals(&w, k, 3, 1, &lanes, k, &[2])
        .is_err());
    assert!(backend
        .int8_diagonals(&w[1..], k, 3, 1, &lanes, k, &[3])
        .is_err());
    assert!(backend
        .int8_diagonals(&w, k, 3, 1, &lanes, k, &[3, 0])
        .is_err());
    assert!(backend
        .int8_diagonals(&w, k, 3, 1, &lanes, k, &[usize::MAX, 4])
        .is_err());
    // At K=2^14 each pair of all-(-128) digit lanes contributes 2^28.
    // Seven overlaps fit the direct epilogue, eight attain 2^31.
    let k = 16_384;
    let w = vec![i8::MIN; 8 * k];
    let lanes = [vec![0; 8 * k], vec![1; k]].concat();
    let sums = |planes| backend.int8_diagonals(&w[..planes * k], k, planes, 1, &lanes, k, &[8]);
    assert_eq!(sums(7).unwrap()[6], 7 * (1 << 28));
    assert!(sums(8).is_err());
}

#[test]
fn cpu_diagonals_refuse_overflow_and_inconsistent_digits() {
    check_diagonal_bounds(&CpuReferenceGpuBackend);
}

fn check_gemm_cap(backend: &impl GpuKernelBackend) {
    // Both rows attain an extreme of the signed accumulator at the largest K.
    let k = MAX_SAFE_INT32_K;
    let w = [vec![i8::MIN; k], vec![i8::MAX; k]].concat();
    let got = backend.int8_gemm(&w, &vec![255; k], k).unwrap();
    assert_eq!(got, [-2_147_483_520, 127 * 255 * k as i32]);
    assert_eq!(
        backend.int8_gemm(&vec![0; k + 1], &vec![0; k + 1], k + 1),
        Err(CudaError::Int32AccumulatorOverflow {
            k_len: k + 1,
            max_safe_k: k,
        })
    );
}

fn check_cap(backend: &impl GpuKernelBackend) {
    // All four-byte inputs are canonical, with a 255 low byte. Column 0
    // attains exactly -2,147,483,520 in that signed hardware accumulator.
    let rows = MAX_SAFE_INT32_K;
    let w = weights(rows, 2);
    let x12 = vec![Ext12M31::from_m31_limbs([M31::new(0x7fff_feff); 12]); rows];
    let x16 = vec![Ext16M31::from_m31_limbs([M31::new(0x7fff_feff); 16]); rows];
    assert_eq!(
        backend.tensor_core_split_gemv_ext12(&x12, &w, 2).unwrap(),
        eager(&x12, &w, 2)
    );
    assert_eq!(
        backend.tensor_core_split_gemv_ext16(&x16, &w, 2).unwrap(),
        eager(&x16, &w, 2)
    );
    assert_eq!(
        backend
            .tensor_core_split_gemv_ext16_biased(&x16, &biased(&w), 2)
            .unwrap(),
        eager(&x16, &w, 2)
    );
    let err = CudaError::Int32AccumulatorOverflow {
        k_len: rows + 1,
        max_safe_k: rows,
    };
    assert_eq!(
        backend.tensor_core_split_gemv_ext12(&vec![Ext12M31::ZERO; rows + 1], &[], 0),
        Err(err.clone())
    );
    assert_eq!(
        backend.tensor_core_split_gemv_ext16_biased(&vec![Ext16M31::ZERO; rows + 1], &[], 0),
        Err(err.clone())
    );
    assert_eq!(
        backend.tensor_core_split_gemv_ext16(&vec![Ext16M31::ZERO; rows + 1], &[], 0),
        Err(err)
    );
}

fn check_dot(backend: &impl GpuKernelBackend) {
    // More than four p-1 products per lane make the low 64-bit word carry.
    let a = vec![M31::new(M31_PRIME - 1); 2049];
    let b: Vec<_> = (0..a.len())
        .map(|i| {
            if i % 17 == 0 {
                M31::new(19)
            } else {
                M31::new(M31_PRIME - 1)
            }
        })
        .collect();
    for n in [0, 1, 3, 4, 5, 129, 2049] {
        let expected = (0..n).fold(M31::ZERO, |s, i| s + a[i] * b[i]);
        assert_eq!(backend.try_lazy_dot_m31(&a[..n], &b[..n]), Ok(expected));
    }
    assert!(matches!(
        backend.try_lazy_dot_m31(&a, &b[..7]),
        Err(CudaError::DimensionMismatch { .. })
    ));
}

#[test]
fn cpu_split_matches_independent_eager_field_operations() {
    let cpu = CpuReferenceGpuBackend;
    for (rows, cols) in [(0, 2), (1, 1), (31, 3), (33, 65), (17, 256)] {
        check_backend(&cpu, rows, cols);
    }
    check_dot(&cpu);
    for (rows, width, k) in [(1, 1, 1), (5, 7, 17), (65, 3, 33)] {
        check_gemm(&cpu, rows, width, k);
    }
    assert_eq!(
        cpu.tensor_core_split_gemv_ext16(&[], &[], usize::MAX),
        Err(CudaError::AllocationFailed)
    );
    assert!(cpu
        .tensor_core_split_gemv_ext16(&[Ext16M31::ONE], &[], 0)
        .unwrap()
        .is_empty());
}

#[test]
#[cfg_attr(
    miri,
    ignore = "full 65,793-row boundary is covered by native CPU gates"
)]
fn cpu_accepts_exact_boundary_and_rejects_first_out_of_range_length() {
    check_cap(&CpuReferenceGpuBackend);
    check_gemm_cap(&CpuReferenceGpuBackend);
}

#[cfg(feature = "cuda")]
#[test]
fn missing_device_image_fails_as_unavailable() {
    use oboro_cuda::CudaKernelBackend;
    fn require_thread_safe<T: Send + Sync>() {}
    require_thread_safe::<CudaKernelBackend>();
    require_thread_safe::<oboro_cuda_sys::CudaDevice>();
    if !cfg!(all(target_os = "linux", target_pointer_width = "64"))
        || option_env!("OBORO_CUDA_ARCH").is_none()
    {
        assert!(matches!(
            CudaKernelBackend::open(0),
            Err(CudaError::DeviceNotAvailable)
        ));
    }
}

// Admission probes deliberately leave only the raw payload available.
// All handles to the same GPU in this test process share the HBM budget.
#[cfg(feature = "cuda")]
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a compiled sm_90a device image and an H100 at ordinal zero"]
fn h100_kernel_parity() {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    use oboro_cuda::CudaKernelBackend;
    let gpu = CudaKernelBackend::open(0).expect("an H100 and verified device image are required");
    assert!(gpu.name().contains("H100"), "driver reports {}", gpu.name());
    check_hopper_kernels(&gpu);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a compiled sm_90a device image and an H200 at ordinal zero"]
fn h200_kernel_parity() {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = oboro_cuda::CudaKernelBackend::open(0)
        .expect("an H200 and verified device image are required");
    assert!(gpu.name().contains("H200"), "driver reports {}", gpu.name());
    check_hopper_kernels(&gpu);
    // Exercise both packed challenge widths with a partial K tile and output tile.
    check_backend(&gpu, 513, 16_385);
    {
        // Leave exactly the raw Ext16 payload available. Packing must fall back.
        let arena = gpu.hbm_arena();
        let raw_bytes = 513 * 16_385 + 4 * 16 * (513 + 16_385);
        let _held = arena.reserve(arena.cap_bytes() - raw_bytes).unwrap();
        check_backend(&gpu, 513, 16_385);
    }
    circle_merkle::check_hopper(&gpu);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a compiled device image and its matching GPU at ordinal zero"]
fn cuda_device_kernel_parity() {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = oboro_cuda::CudaKernelBackend::open(0)
        .expect("a supported GPU and matching compiled device image are required");
    assert!(
        matches!(gpu.sm(), 90 | 100 | 103 | 120),
        "unexpected compute capability sm_{} ({})",
        gpu.sm(),
        gpu.name()
    );
    check_device_kernels(&gpu);
    check_backend(&gpu, 513, 16_385);
    circle_merkle::check_hopper(&gpu);
}

#[cfg(feature = "cuda")]
fn check_hopper_kernels(gpu: &oboro_cuda::CudaKernelBackend) {
    assert_eq!(gpu.sm(), 90);
    check_device_kernels(gpu);
}

#[cfg(feature = "cuda")]
fn check_wide_scratch(gpu: &oboro_cuda::CudaKernelBackend) {
    const WIDTH: usize = 1 << 18;
    const ROWS: usize = 1024;
    // The aligned source, twiddles, output, indices and FFT workspace.
    let (exact, capacity) = if gpu.sm() == 90 {
        (304_861_184, 292 << 20)
    } else {
        (2_424_166_400, 3 << 30)
    };
    let mut digits = vec![0i8; WIDTH * ROWS];
    let mut indices: Vec<_> = (0..1500).collect();
    indices[..8].copy_from_slice(&[
        2 * WIDTH - 1,
        0,
        WIDTH,
        WIDTH - 1,
        8191,
        8192,
        0,
        2 * WIDTH - 1,
    ]);
    let mut basis = vec![0i8; WIDTH];
    basis[0] = 1;
    basis[1] = 1;
    basis[WIDTH - 1] = -1;
    let reference = CpuReferenceGpuBackend
        .circle_source_columns(&basis, WIDTH, 2 * WIDTH, &indices)
        .unwrap();
    assert!(reference.iter().any(|&v| v != reference[0]));
    let coefficient = |i: usize| (1 + i % ROWS % 127) as i8;
    let arena = gpu.hbm_arena();
    let before = arena.usage();
    for cap in [exact - 256, exact, capacity] {
        assert_eq!(gpu.enable_scratch_arena(cap).unwrap(), cap);
        let held = arena.usage();
        assert_eq!(held.live_bytes, before.live_bytes + cap as u64);
        // No capacity remains for a separate allocation if any one slice misses.
        let block = arena.reserve(held.cap_bytes - held.reserved_bytes).unwrap();
        for sign in [1i8, -1] {
            for (i, row) in digits.chunks_exact_mut(WIDTH).enumerate() {
                row[0] = sign * coefficient(i);
                row[1] = row[0];
                row[WIDTH - 1] = -row[0];
            }
            let columns = gpu.circle_source_columns(&digits, WIDTH, 2 * WIDTH, &indices);
            if cap < exact {
                assert!(matches!(columns, Err(CudaError::HbmBudgetExceeded { .. })));
                break;
            }
            let columns = columns.unwrap();
            assert_eq!(columns.len(), indices.len() * ROWS);
            for (i, x) in columns.into_iter().enumerate() {
                let v = sign * coefficient(i);
                assert_eq!(x, reference[i / ROWS] * M31::from_i64(i64::from(v)));
            }
        }
        drop(block);
        gpu.release_scratch_arena().unwrap();
        let after = arena.usage();
        assert_eq!(after.reserved_bytes, before.reserved_bytes);
        assert_eq!(after.live_bytes, before.live_bytes);
        assert_eq!(after.unconfirmed_bytes, before.unconfirmed_bytes);
    }
}

#[cfg(feature = "cuda")]
fn check_device_kernels(gpu: &oboro_cuda::CudaKernelBackend) {
    if matches!(gpu.sm(), 90 | 103) {
        check_wide_scratch(gpu);
    }
    check_diagonals(gpu);
    {
        // Charge every remaining byte. Even one extra per-call allocation must fail.
        let arena = gpu.hbm_arena();
        let initial = arena.usage();
        let position = [oboro_cuda::IndexedClaimPosition {
            bounds: &[1],
            exponent: 0,
            products: &[-1, 0, 1],
        }];
        let reference = gpu.try_pack_indexed(3, &position).unwrap().unwrap();
        gpu.enable_scratch_arena(32 << 20).unwrap();
        let held = arena.usage();
        let block = arena.reserve(held.cap_bytes - held.reserved_bytes).unwrap();
        assert_eq!(
            gpu.try_pack_indexed(3, &position).unwrap().unwrap(),
            reference
        );
        drop(block);
        gpu.release_scratch_arena().unwrap();
        assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
        assert_eq!(arena.usage().live_bytes, initial.live_bytes);
    }
    {
        // Admit exactly the raw call. The extra packed staging space
        // fits the static device cap but exceeds the remaining budget.
        let (k, rows) = (16, 256);
        let weights = vec![0; rows * k];
        let mut lanes = vec![128; 2 * k];
        lanes[k..].fill(1);
        let mut positions = [vec![73]];
        let raw = lanes.len() + weights.len() + 4 * (rows + 1) + 2 * 8;
        let arena = gpu.hbm_arena();
        let _held = arena.reserve(arena.cap_bytes() - raw as u64).unwrap();
        assert!(!gpu
            .try_pack_obpc(&weights, rows * k, 1, rows, &lanes, k, &[1], &mut positions)
            .unwrap());
        assert_eq!(positions, [vec![73]]);
        assert_eq!(
            gpu.int8_diagonals(&weights, rows * k, 1, rows, &lanes, k, &[1])
                .unwrap(),
            vec![0; rows]
        );
    }
    for (rows, cols) in [
        (0, 2),
        (1, 1),
        (31, 3),
        (32, 64),
        (33, 65),
        (35, 68),
        (17, 256),
        (7, 4),
    ] {
        check_backend(gpu, rows, cols);
    }
    check_cap(gpu);
    check_dot(gpu);
    // K tile edges 15|16|17 and 31|32|33, row tile edges 64|65 and lane groups 64|65.
    for (rows, width, k) in [
        (1, 1, 1),
        (3, 2, 15),
        (2, 3, 16),
        (5, 7, 17),
        (64, 64, 31),
        (65, 65, 32),
        (130, 129, 33),
        (67, 200, 4096),
    ] {
        check_gemm(gpu, rows, width, k);
    }
    check_gemm_cap(gpu);
    // The last lane uses a second launch after max grid-y tiles.
    let lanes: Vec<u8> = (0..(65_535 * 64 + 1)).map(|i| (i % 251) as u8).collect();
    let sums = gpu.int8_gemm(&[-3], &lanes, 1).unwrap();
    assert_eq!(sums.len(), lanes.len());
    assert!(sums.iter().zip(lanes).all(|(&y, x)| y == -3 * i32::from(x)));
}

#[path = "device_parity/circle_merkle.rs"]
mod circle_merkle;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a compiled sm_90a device image and an H100 at ordinal zero"]
fn h100_circle_and_merkle_parity() {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = oboro_cuda::CudaKernelBackend::open(0)
        .expect("an H100 and verified device image are required");
    assert_eq!(gpu.sm(), 90);
    assert!(
        gpu.name().contains("H100"),
        "expected an H100, driver reports {}",
        gpu.name()
    );
    // Exercise both packed challenge widths with a partial K tile and output tile.
    check_backend(&gpu, 513, 16_385);
    circle_merkle::check_hopper(&gpu);
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[path = "device_parity/direct.rs"]
mod direct;

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires an H100 and Linux O_DIRECT/io_uring on the temporary filesystem"]
fn h100_pinned_direct_scatter() {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = oboro_cuda::CudaKernelBackend::open(0).expect("H100 with verified image required");
    assert!(gpu.name().contains("H100"));
    direct::check_pinned_scatter(&gpu);
}
