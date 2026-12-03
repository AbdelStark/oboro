//! `sm_90` / `sm_100` deferred-reduction lazy Mersenne `u64` 4-product fold-chain and
//! `acc96` (`add.cc` / `addc.cc` / `addc`) carry-chain emulator.

use oboro_core::{M31, M31_PRIME};

/// Exact maximum unreduced `M31` products in `u64`: `4 * p^2 = 2^64 - 2^34 + 4 < 2^64`,
/// whereas `5 * (p - 1) * p >= 2^64`.
pub const MAX_U64_UNREDUCED_PRODUCTS: usize = 4;

/// Partial Mersenne fold of a `u64` accumulator into `<= 2p + 3`:
/// splits at bit 31 and bit 62 (`2^31 == 1 mod p`, `2^62 == 1 mod p`).
#[inline]
pub const fn fold_u64_4prod(x: u64) -> u64 {
    let p_mask = M31_PRIME as u64;
    let lo = x & p_mask;
    let mid = (x >> 31) & p_mask;
    let hi = x >> 62; // 0..=3
    lo + mid + hi
}

/// 96-bit carry-chain accumulator `(lo_mid: u64, hi: u32)` mirroring PTX `IADD3 + 2x IADD3.X`.
/// The limbs retain the exact integer sum until it exceeds 96 bits. At that
/// boundary the accumulator keeps a smaller representative of the same M31 residue.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Acc96 {
    pub lo_mid: u64,
    pub hi: u32,
}

impl Acc96 {
    pub const fn new() -> Self {
        Self { lo_mid: 0, hi: 0 }
    }

    /// Add to the exact register pair while the result fits in 96 bits.
    /// On a carry out of that pair, retain an equivalent M31 representative.
    #[inline]
    pub fn accumulate_u64(&mut self, term: u64) {
        let (sum, carry) = self.lo_mid.overflowing_add(term);
        self.lo_mid = sum;
        if carry {
            if let Some(hi) = self.hi.checked_add(1) {
                self.hi = hi;
            } else {
                // The exact sum is 2^96 + sum. Since 2^31 == 1 mod p,
                // the outgoing carry contributes 2^3, and the folded low
                // word is at most 2p + 3, leaving room for that contribution.
                self.hi = 0;
                self.lo_mid = fold_u64_4prod(sum) + 8;
            }
        }
    }

    /// Once-per-thread Mersenne reduction along 32-bit PTX words `(l, m, h)`:
    /// `l + 2^32 * m + 2^64 * h == l + 2 * m + 4 * h (mod 2^31 - 1)`
    /// since `2^32 == 2` and `2^64 == 4 (mod 2^31 - 1)`.
    #[inline]
    pub fn reduce_m31(self) -> M31 {
        let l = self.lo_mid & 0xFFFF_FFFF;
        let m = self.lo_mid >> 32;
        let combined = l + 2 * m + 4 * u64::from(self.hi);
        M31::from_u64(combined)
    }
}

/// Computes `sum_i a[i] * b[i] mod (2^31 - 1)` using 4-product `u64` chunks accumulated into `Acc96`.
pub fn dot_product_lazy_acc96(a: &[M31], b: &[M31]) -> M31 {
    assert_eq!(a.len(), b.len());
    let mut acc = Acc96::new();
    let mut idx = 0;
    while idx + 4 <= a.len() {
        let p0 = u64::from(a[idx].value()) * u64::from(b[idx].value());
        let p1 = u64::from(a[idx + 1].value()) * u64::from(b[idx + 1].value());
        let p2 = u64::from(a[idx + 2].value()) * u64::from(b[idx + 2].value());
        let p3 = u64::from(a[idx + 3].value()) * u64::from(b[idx + 3].value());
        // Exact u64 non-overflow: 4 * (p - 1)^2 < 4 * p^2 = 2^64 - 2^34 + 4 < 2^64.
        let chunk = p0 + p1 + p2 + p3;
        acc.accumulate_u64(chunk);
        idx += 4;
    }
    if idx < a.len() {
        let mut tail = 0u64;
        for (&x, &y) in a[idx..].iter().zip(&b[idx..]) {
            tail += u64::from(x.value()) * u64::from(y.value());
        }
        acc.accumulate_u64(tail);
    }
    acc.reduce_m31()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u64_4prod_and_acc96_match_eager_m31_on_extreme_vectors() {
        // Worst-case canonical elements p - 1: 4 products fit u64 without overflow!
        let max_elem = M31::new(M31_PRIME - 1);
        let a = vec![max_elem; 1_027];
        let b = vec![max_elem; 1_027];
        let lazy = dot_product_lazy_acc96(&a, &b);
        let eager = a.iter().zip(&b).fold(M31::ZERO, |s, (&x, &y)| s + x * y);
        assert_eq!(lazy, eager);

        // Verify fold_chain seeding invariant: fold_u64_4prod(4*(p-1)^2) + 4*(p-1)*p < 2^64.
        let worst_4prod = 4u128 * u128::from(M31_PRIME - 1) * u128::from(M31_PRIME - 1);
        assert!(worst_4prod <= u128::from(u64::MAX));
        let folded = fold_u64_4prod(worst_4prod as u64);
        assert!(folded <= 2 * u64::from(M31_PRIME) + 3);
        let next_seed =
            u128::from(folded) + 4u128 * u128::from(M31_PRIME - 1) * u128::from(M31_PRIME);
        assert!(next_seed <= u128::from(u64::MAX));
    }
}
