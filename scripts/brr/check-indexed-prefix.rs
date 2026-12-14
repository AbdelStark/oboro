//! Public arithmetic diagnostic for the 8,192 × 5,115 indexed CUDA fold.
//! Run the same source against both libraries. There is no proof or timing
//! claim for a model here. All challenges are deterministic test inputs.
use oboro_core::{sha512, Ext16M31 as F, M31};
use oboro_cuda::{CudaKernelBackend, GpuKernelBackend, IndexedQuadPosition};
use std::time::Instant;

const ROWS: usize = 8192;
const POSITIONS: usize = 5115;
const WIDTH: usize = 9;

fn scalar(i: usize) -> F {
    let b = sha512(&(i as u64).to_le_bytes());
    F::from_m31_limbs(std::array::from_fn(|j| {
        M31::from_u64(u64::from(u32::from_le_bytes(
            b[4 * j..4 * j + 4].try_into().unwrap(),
        )))
    }))
}

// On a tensor product, summing over the other axis contributes its
// dot product to both messages. Use scalar interpolation on this axis.
fn axis(mut a: Vec<F>, mut b: Vec<F>, scale: F, rounds: &mut Vec<([F; 2], F)>) -> (F, F) {
    assert_eq!(a.len(), b.len());
    assert!(a.len().is_power_of_two());
    while a.len() > 1 {
        let n = a.len() / 2;
        let r = scalar(30_000 + rounds.len());
        let mut pair = [F::ZERO; 2];
        for i in 0..n {
            let (x, y) = (a[2 * i], b[2 * i]);
            let (dx, dy) = (a[2 * i + 1] - x, b[2 * i + 1] - y);
            pair[0] += x * y;
            pair[1] += (x + dx + dx) * (y + dy + dy);
            a[i] = x + dx * r;
            b[i] = y + dy * r;
        }
        rounds.push((pair.map(|x| x * scale), r));
        a.truncate(n);
        b.truncate(n);
    }
    (a[0], b[0])
}

fn main() {
    let gpu = CudaKernelBackend::open(0).expect("one CUDA device");
    let arena = gpu.hbm_arena();
    let alpha: Vec<_> = (0..ROWS).map(scalar).collect();
    let masks = [scalar(9000), scalar(9001), scalar(9002)];
    let ids = [2u16, 0, 1];
    let ranks: Vec<_> = (0..ROWS).map(|i| (i % 3) as u16).collect();
    let z = scalar(9999);
    let mut powers = [F::ONE; 15];
    for j in 1..powers.len() {
        powers[j] = powers[j - 1] * z;
    }
    let products: Vec<_> = (0..ROWS * WIDTH)
        .map(|j| ((j * 97 + 19) % 131071) as i32 - 65535)
        .collect();
    let reversed: Vec<_> = products.iter().map(|&x| -x).collect();
    let positions: Vec<_> = (0..POSITIONS)
        .map(|p| IndexedQuadPosition {
            ranks: &ranks,
            ids: &ids,
            lambda: scalar(10_000 + p),
            products: if p % 3 == 1 { &reversed } else { &products },
        })
        .collect();
    let mut l: Vec<_> = positions.iter().map(|p| p.lambda).collect();
    let mut s: Vec<_> = (0..POSITIONS)
        .map(|p| if p % 3 == 1 { -F::ONE } else { F::ONE })
        .collect();
    l.resize(POSITIONS.next_power_of_two(), F::ZERO);
    s.resize(l.len(), F::ZERO);
    let left = alpha
        .iter()
        .zip(&ranks)
        .map(|(&a, &r)| a * masks[ids[r as usize] as usize])
        .collect();
    let right = products
        .chunks_exact(WIDTH)
        .map(|row| {
            row.iter()
                .rev()
                .fold(F::ZERO, |y, &x| y * z + F::from_i64(i64::from(x)))
        })
        .collect();
    let mut expected = Vec::new();
    let (a, b) = axis(left, right, F::dot(&l, &s), &mut expected);
    let (_, y) = axis(l, s, a * b, &mut expected);
    let terminal = y * b;
    assert_eq!(expected.len(), 26);
    assert_ne!(terminal, F::ZERO);
    let initial = arena.usage();
    let start = Instant::now();
    let mut session = gpu
        .indexed_quad_session(&alpha, &powers, &masks, &positions)
        .unwrap()
        .expect("indexed device path");
    let live = arena.usage().live_bytes - initial.live_bytes;
    let build = start.elapsed();
    let mut previous = None;
    let mut message = Vec::with_capacity(53 * 64);
    for (pair, r) in expected {
        let got = session.round(previous).unwrap();
        assert_eq!(got, [pair]);
        for x in got[0] {
            message.extend(x.to_le_bytes());
        }
        previous = Some(r);
    }
    let got = session.terminals(previous.unwrap()).unwrap();
    let elapsed = start.elapsed();
    assert_eq!(got, [terminal]);
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);
    assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
    assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
    message.extend(got[0].to_le_bytes());
    print!("prefix rows={ROWS} positions={POSITIONS} width={WIDTH} live={live} build_us={} total_us={} sha512=",build.as_micros(),elapsed.as_micros());
    for x in sha512(&message) {
        print!("{x:02x}");
    }
    println!();
}
