//! Independent split-coordinate oracle for the public plane message.
use super::*;
use oboro_cuda::CpuReferenceGpuBackend;

fn fixture(d: usize, k: usize, high: usize, low: usize) -> (Fold, Vec<i8>) {
    // All limbs can be nonzero. These deterministic test vectors contain
    // both signs of i8 and arbitrary values even in the discarded columns.
    let mut state = 0x1223_4500_6789_abcdu64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut vector = |n: usize| {
        (0..n)
            .map(|_| F::from_m31_limbs(std::array::from_fn(|_| M31::from_u64(next()))))
            .collect()
    };
    let fold = Fold {
        transcript: Transcript512::new(b"slice-message-test"),
        hi: vector(high),
        lo: vector(low),
        inputs: (0..d).map(|_| vector(k)).collect(),
        value: F::ZERO,
    };
    let size = d.next_power_of_two() * high * low * k.next_power_of_two();
    (fold, (0..size).map(|_| next() as i8).collect())
}

// Fold high and low rows in separate steps as in the original implementation.
// Evaluate every off-grid vector with full extension-field products.
fn split(f: &Fold, packed: &[i8]) -> Vec<F> {
    let d = f.inputs.len();
    let k = f.inputs[0].len();
    let stride = k.next_power_of_two();
    let cols = f.lo.len() * stride;
    let mut a = Vec::new();
    for plane in packed.chunks_exact(f.hi.len() * cols).take(d) {
        let folded = checked_weight_gemv(&CpuReferenceGpuBackend, &f.hi, plane, cols).unwrap();
        let mut row = vec![F::ZERO; k];
        for (&w, block) in f.lo.iter().zip(folded.chunks_exact(stride)) {
            for (dst, &v) in row.iter_mut().zip(block) {
                *dst += w * v;
            }
        }
        a.push(row);
    }
    evaluate(f, &a)
}

fn combined_full_field(f: &Fold, packed: &[i8]) -> Vec<F> {
    let k = f.inputs[0].len();
    let stride = k.next_power_of_two();
    let alpha = F::outer_product(&f.hi, &f.lo);
    let mut weights = Vec::new();
    for plane in packed
        .chunks_exact(alpha.len() * stride)
        .take(f.inputs.len())
    {
        let mut row = checked_weight_gemv(&CpuReferenceGpuBackend, &alpha, plane, stride).unwrap();
        row.truncate(k);
        weights.push(row);
    }
    evaluate(f, &weights)
}

fn evaluate(f: &Fold, a: &[Vec<F>]) -> Vec<F> {
    let d = a.len();
    let k = f.inputs[0].len();
    let mut message: Vec<_> = a.iter().zip(&f.inputs).map(|(x, y)| F::dot(x, y)).collect();
    for j in d..2 * d - 1 {
        let l = basis(d, F::from_i64(j as i64));
        let at = |planes: &[Vec<F>]| {
            let mut out = vec![F::ZERO; k];
            for (plane, &c) in planes.iter().zip(&l) {
                for (dst, &v) in out.iter_mut().zip(plane) {
                    *dst += v * c;
                }
            }
            out
        };
        message.push(F::dot(&at(a), &at(&f.inputs)));
    }
    message
}

#[test]
fn plane_messages_match_split_coordinates() {
    for d in 1..=MAX_PLANES {
        for (k, hi, lo) in [(1, 1, 1), (7, 4, 2), (17, 1, 8), (63, 16, 1), (65, 32, 4)] {
            let (f, data) = fixture(d, k, hi, lo);
            assert_eq!(
                f.message(&data, &CpuReferenceGpuBackend).unwrap(),
                split(&f, &data)
            );
            assert!(f.message(&data[1..], &CpuReferenceGpuBackend).is_err());
        }
    }
    let (f, data) = fixture(1, 2, MAX_ROWS / 64, 64);
    assert_eq!(
        f.message(&data, &CpuReferenceGpuBackend).unwrap(),
        split(&f, &data)
    );
}

#[test]
#[ignore = "CPU diagnostic with full public projection dimensions"]
fn time_plane_messages() {
    time_messages(split)
}

#[test]
#[ignore = "CPU diagnostic with full public projection dimensions"]
fn time_base_field_messages() {
    time_messages(combined_full_field)
}

fn time_messages(oracle: fn(&Fold, &[i8]) -> Vec<F>) {
    use std::{hint::black_box, time::Instant};
    for (d, k, hi, lo) in [(5, 4096, 16, 64), (6, 4096, 128, 64), (6, 14_336, 128, 16)] {
        let (f, data) = fixture(d, k, hi, lo);
        let reference = oracle(&f, &data);
        assert_eq!(
            f.message(&data, &CpuReferenceGpuBackend).unwrap(),
            reference
        );
        let digest = sha512(
            &reference
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let hash = digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        for arm in "ABBABAAB".chars() {
            let start = Instant::now();
            let message = if arm == 'A' {
                oracle(black_box(&f), black_box(&data))
            } else {
                black_box(&f)
                    .message(black_box(&data), &CpuReferenceGpuBackend)
                    .unwrap()
            };
            let us = start.elapsed().as_micros();
            assert_eq!(message, reference);
            println!("plane {d} {k} {hi} {lo} {arm} {us} {hash}");
        }
    }
}
