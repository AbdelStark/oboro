// Include from public_bf16_projection/joint.rs in a disposable export.
// Captures are the 5,115 ordered public inputs for one slot, BF16 LE.
#[cfg(test)]
mod terminal_probe {
    use super::{fold_activations_tiled, powers, F};
    use oboro_core::{sha512, M31};
    use oboro_cuda::{CudaKernelBackend, GpuKernelBackend, MAX_SAFE_INT32_K};
    use oboro_ir::native_fp::input_slices::GroupedInput;
    use std::time::{Duration, Instant};

    fn element(i: usize) -> F {
        let bytes = sha512(&(i as u64).to_le_bytes());
        F::from_m31_limbs(std::array::from_fn(|j| {
            M31::from_u64(u32::from_le_bytes(bytes[4 * j..4 * j + 4].try_into().unwrap()).into())
        }))
    }

    fn compare(backend: &dyn GpuKernelBackend, x: &[u16], k: usize, slot: usize, runs: usize) {
        let words: Vec<_> = x.chunks_exact(k).collect();
        let stride = k.next_power_of_two();
        let (prepared, lanes) = GroupedInput::pack(&words).unwrap();
        let digits: usize = prepared.iter().map(|p| p.grid().len()).sum();
        assert_eq!(lanes.len(), (digits + 1) * stride);
        assert!(digits <= MAX_SAFE_INT32_K && digits <= 8 * words.len());
        let (data, ones) = lanes.split_at(stride * digits);
        assert!(ones.iter().all(|&b| b == 1));
        assert!(data
            .chunks_exact(stride)
            .all(|row| row[k..].iter().all(|&b| b == 128)));
        for i in 0..=runs {
            let at = i * (words.len() + 1);
            let z = powers(element(at), 15);
            let rows: Vec<_> = prepared
                .iter()
                .zip(&words)
                .enumerate()
                .map(|(i, (p, &x))| (element(at + 1 + i), x, p.grid()))
                .collect();
            let original = || {
                let start = Instant::now();
                let mut out = vec![[0i64; 16]; k];
                fold_activations_tiled(&mut out, &rows, &z).unwrap();
                let mut padded: Vec<_> = out
                    .into_iter()
                    .map(|v| F::from_m31_limbs(v.map(M31::from_i64)))
                    .collect();
                padded.resize(stride, F::ZERO);
                (start.elapsed(), padded)
            };
            let trial = |mode: usize| {
                if mode == 0 {
                    let (t, values) = original();
                    return (t, Duration::ZERO, values);
                }
                let start = Instant::now();
                let mut scalars = Vec::with_capacity(digits);
                for &(r, _, g) in &rows {
                    scalars.extend(z[..g.len()].iter().map(|&v| r * v));
                }
                let (prepared, out) = if mode == 1 {
                    let signed: Vec<i8> = data.iter().map(|&b| (b ^ 128) as i8).collect();
                    let prepared = start.elapsed();
                    let out = backend
                        .tensor_core_split_gemv_ext16(&scalars, &signed, stride)
                        .unwrap();
                    (prepared, out)
                } else {
                    let prepared = start.elapsed();
                    let out = backend
                        .tensor_core_split_gemv_ext16_biased(&scalars, data, stride)
                        .unwrap();
                    (prepared, out)
                };
                drop(scalars);
                (start.elapsed(), prepared, out)
            };
            let order = [
                [0, 1, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
                [1, 0, 2],
                [0, 2, 1],
            ][i % 6];
            let mut observed = [None, None, None];
            for mode in order {
                observed[mode] = Some(trial(mode));
            }
            let [(cpu, _, a), (gpu, packing, b), (direct, prep, c)] = observed.map(Option::unwrap);
            assert_eq!(a, b);
            assert_eq!(a, c);
            assert!(b[k..].iter().all(|&x| x == F::ZERO));
            let digest = sha512(&b.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
            let pin: String = digest.iter().map(|v| format!("{v:02x}")).collect();
            let us = |t: Duration| t.as_micros();
            println!("terminal slot={slot} k={k} stride={stride} trial={i} positions={} digits={digits} bytes={} cpu_us={} candidate_us={} prepare_us={} direct_us={} scalar_us={} order={order:?} sha512={pin}",words.len(),data.len(),us(cpu),us(gpu),us(packing),us(direct),us(prep));
        }
    }

    #[test]
    fn host_sanity() {
        let xs = [0x3f80u16, 0, 0x8000, 0xc0a1, 0x3d81, 0xbe80, 0x4010, 0x3280];
        let x: Vec<_> = xs.into_iter().cycle().take(17 * 33).collect();
        compare(&oboro_cuda::CpuReferenceGpuBackend, &x, 33, 999, 1);
    }

    #[test]
    #[ignore = "requires the H100 and fresh captures"]
    fn device() {
        let gpu = CudaKernelBackend::open(0).expect("CUDA device");
        let dir = std::path::PathBuf::from(std::env::var("BRR_ACTIVATIONS").unwrap());
        for (slot, k) in [(0, 4096), (4, 4096), (6, 14336), (224, 4096)] {
            let bytes = std::fs::read(dir.join(format!("{slot}.bf16le"))).unwrap();
            assert_eq!(bytes.len(), 5115 * k * 2);
            let x: Vec<_> = bytes
                .chunks_exact(2)
                .map(|p| u16::from_le_bytes([p[0], p[1]]))
                .collect();
            drop(bytes);
            let idle = gpu.hbm_arena().usage().live_bytes;
            compare(&gpu, &x, k, slot, 12);
            let end = gpu.hbm_arena().usage();
            assert_eq!((end.live_bytes, end.unconfirmed_bytes), (idle, 0));
        }
    }
}
