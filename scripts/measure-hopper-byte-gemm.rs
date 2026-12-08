// End-to-end timing through the production backend, including allocations,
// transfers, kernel launches, explicit clearing and the returned host Vec.
use oboro_cuda::{CudaKernelBackend, GpuKernelBackend};
use std::time::Instant;

fn main() {
    let gpu = CudaKernelBackend::open(0).expect("open sm_90a device");
    assert!(gpu.name().contains("H200"));
    for (rows, width, k) in [(1024, 65, 4096), (1024, 4093, 4096)] {
        let w: Vec<i8> = (0..rows * k)
            .map(|i| (i / k * 17 + (i % k) * 31 + i / 203) as i8)
            .collect();
        let x: Vec<u8> = (0..width * k)
            .map(|i| ((i / k * 11) ^ ((i % k % 16) * 37) ^ (i / k / 257)) as u8)
            .collect();
        // Lanes repeat their sixteen-byte pattern along K. Sum weights by
        // residue modulo sixteen to verify every cell in O(rows * width * 16).
        let folded: Vec<[i32; 16]> = w
            .chunks_exact(k)
            .map(|row| {
                let mut s = [0; 16];
                for (i, &v) in row.iter().enumerate() {
                    s[i % 16] += i32::from(v);
                }
                s
            })
            .collect();
        let mut times = Vec::new();
        for run in 0..10 {
            let start = Instant::now();
            let y = gpu.int8_gemm(&w, &x, k).unwrap();
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            if run >= 3 {
                times.push(ms);
            }
            if run == 0 || run == 9 {
                assert_eq!(y.len(), rows * width);
                for (lane, tile) in y.chunks_exact(rows).enumerate() {
                    let bytes = &x[lane * k..lane * k + 16];
                    for (r, &actual) in tile.iter().enumerate() {
                        let expect: i32 = bytes
                            .iter()
                            .zip(folded[r])
                            .map(|(&b, s)| i32::from(b) * s)
                            .sum();
                        assert_eq!(actual, expect, "lane {lane} row {r}");
                    }
                }
            }
        }
        println!("{{\"device\":\"{}\",\"rows\":{rows},\"width\":{width},\"k\":{k},\"verified_words\":{},\"warmup\":3,\"samples_ms\":{:?}}}", gpu.name(), rows*width, times);
    }
}
