use oboro_core::{Ext16M31, ExtensionField, M31};
use std::{hint::black_box, time::Instant};

fn next(state: &mut u64) -> M31 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    M31::new(*state as u32)
}

// The hot final loop of reduced_weights. Each scalar and extension input is
// full width, and every accumulated output contributes to the final digest.
#[inline(never)]
fn accumulate<F: ExtensionField>(out: &mut [F], high: F, factors: &[M31]) {
    for (dst, &factor) in out.iter_mut().zip(factors) {
        *dst += high.scale_m31(factor);
    }
}

fn main() {
    let mut state = 0x7d93_2149_fc62_98a1;
    let factors: Vec<_> = (0..256).map(|_| next(&mut state)).collect();
    let high: Vec<_> = (0..1024)
        .map(|_| Ext16M31::from_m31_limbs(std::array::from_fn(|_| next(&mut state))))
        .collect();
    let mut totals = vec![Ext16M31::ZERO; factors.len()];
    let start = Instant::now();
    for _ in 0..96 {
        for &h in &high {
            accumulate(black_box(&mut totals), black_box(h), black_box(&factors));
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let mut hash = oboro_core::Sha512::new();
    for value in totals {
        hash.update(&value.to_le_bytes());
    }
    let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    println!("{elapsed:.9} {digest}");
}
