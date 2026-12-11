//! Degree-16 extension arithmetic for the conservative trace-distance profile.

use super::{CM31, M31, M31_PRIME, QM31};
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Multiplicative inverse of 5 in M31.
pub const INV5_M31: u32 = 858_993_459;
/// Multiplicative inverse of 12 in M31.
pub const INV12_M31: u32 = 894_784_853;
/// Multiplicative inverse of 45 in M31.
pub const INV45_M31: u32 = 811_271_600;

/// Element of `QM31[z]/(z^4 - u)` in ascending powers of `z`. The norm of
/// `u` down to M31 is 5, a nonsquare. Thus `u` is a nonsquare in QM31,
/// whose field order is 1 modulo 4. The binomial irreducibility criterion
/// then gives degree four over QM31.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Ext16M31(pub [QM31; 4]);

impl Ext16M31 {
    pub const ZERO: Self = Self([QM31::ZERO; 4]);
    pub const ONE: Self = Self::from_m31(M31::ONE);
    /// Polynomial generator satisfying `Z^4 = u`.
    pub const Z: Self = Self([QM31::ZERO, QM31::ONE, QM31::ZERO, QM31::ZERO]);

    #[inline]
    pub const fn new(c0: QM31, c1: QM31, c2: QM31, c3: QM31) -> Self {
        Self([c0, c1, c2, c3])
    }

    #[inline]
    pub const fn from_m31(x: M31) -> Self {
        Self::new(QM31::from_m31(x), QM31::ZERO, QM31::ZERO, QM31::ZERO)
    }

    #[inline]
    pub fn from_i64(x: i64) -> Self {
        Self::from_m31(M31::from_i64(x))
    }

    #[inline]
    pub fn from_m31_limbs(limbs: [M31; 16]) -> Self {
        Self([
            QM31::from_m31_array([limbs[0], limbs[1], limbs[2], limbs[3]]),
            QM31::from_m31_array([limbs[4], limbs[5], limbs[6], limbs[7]]),
            QM31::from_m31_array([limbs[8], limbs[9], limbs[10], limbs[11]]),
            QM31::from_m31_array([limbs[12], limbs[13], limbs[14], limbs[15]]),
        ])
    }

    #[inline]
    pub fn to_m31_limbs(self) -> [M31; 16] {
        let a = self.0[0].to_m31_array();
        let b = self.0[1].to_m31_array();
        let c = self.0[2].to_m31_array();
        let d = self.0[3].to_m31_array();
        [
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3], d[0], d[1],
            d[2], d[3],
        ]
    }

    /// Canonical encoding of the sixteen M31 limbs, least-significant coefficient first.
    #[inline]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut bytes = [0; 64];
        for (dst, limb) in bytes.chunks_exact_mut(4).zip(self.to_m31_limbs()) {
            dst.copy_from_slice(&limb.value().to_le_bytes());
        }
        bytes
    }

    #[inline]
    pub fn from_le_bytes(bytes: &[u8; 64]) -> Option<Self> {
        let mut limbs = [M31::ZERO; 16];
        for (dst, src) in limbs.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = M31::from_canonical_checked(u32::from_le_bytes(src.try_into().ok()?))?;
        }
        Some(Self::from_m31_limbs(limbs))
    }

    #[inline]
    pub fn scale_m31(self, s: M31) -> Self {
        let [a, b, c, d] = self.0;
        Self::new(
            a.scale_m31(s),
            b.scale_m31(s),
            c.scale_m31(s),
            d.scale_m31(s),
        )
    }

    #[inline]
    pub fn halve(self) -> Self {
        Self([
            self.0[0].halve(),
            self.0[1].halve(),
            self.0[2].halve(),
            self.0[3].halve(),
        ])
    }

    /// Toom-4 at 0, ±1, ±2, 1/2 and infinity. Seven QM31 products cost
    /// 63 base multiplications, plus three QM31-by-constant interpolation scales.
    #[inline]
    pub fn mul_toom4(self, rhs: Self) -> Self {
        let (a, b) = (toom_points(self.0), toom_points(rhs.0));
        toom_interpolate([
            a[0] * b[0],
            a[1] * b[1],
            a[2] * b[2],
            a[3] * b[3],
            a[4] * b[4],
            a[5] * b[5],
            a[6] * b[6],
        ])
    }

    /// `sum a[i] * b[i]` over equal-length slices. Both Karatsuba over `QM31`
    /// and Toom-4 interpolation / reduction modulo `z^4 - u` are linear, so
    /// the 63 canonical base-field products are accumulated in wrap-free 4-term
    /// `u64` chunks (`4 * (p - 1)^2 < 2^64`) and interpolated once.
    pub fn dot(a: &[Self], b: &[Self]) -> Self {
        assert_eq!(a.len(), b.len(), "dot product of unequal lengths");
        let len = a.len();
        let mut total4 = [[0u64; 4]; 63];
        let mut chunks_since_reduce = 0u32;
        let full16 = len / 16 * 16;
        let mask = u64::from(M31_PRIME);
        for base in (0..full16).step_by(16) {
            let ea0 = eval63_x8(load_ext16_x8(&a[base..base + 8]));
            let eb0 = eval63_x8(load_ext16_x8(&b[base..base + 8]));
            let ea1 = eval63_x8(load_ext16_x8(&a[base + 8..base + 16]));
            let eb1 = eval63_x8(load_ext16_x8(&b[base + 8..base + 16]));
            for j in 0..63 {
                let a0j = ea0[j].0;
                let b0j = eb0[j].0;
                let a1j = ea1[j].0;
                let b1j = eb1[j].0;
                let dst = &mut total4[j];
                for l in 0..4 {
                    // Strictly 4 canonical M31 products per u64: 4 * (p - 1)^2 < 2^64.
                    let s = u64::from(a0j[l].value()) * u64::from(b0j[l].value())
                        + u64::from(a0j[l + 4].value()) * u64::from(b0j[l + 4].value())
                        + u64::from(a1j[l].value()) * u64::from(b1j[l].value())
                        + u64::from(a1j[l + 4].value()) * u64::from(b1j[l + 4].value());
                    dst[l] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
                }
            }
            chunks_since_reduce += 1;
            if chunks_since_reduce == 1 << 20 {
                reduce_acc63x4(&mut total4);
                chunks_since_reduce = 0;
            }
        }
        let mut total = [0u64; 64];
        for j in 0..63 {
            let lane = total4[j];
            total[j] = lane[0] + lane[1] + lane[2] + lane[3];
        }
        let rem = &a[full16..];
        let rem_b = &b[full16..];
        let full4 = rem.len() / 4 * 4;
        for (ac, bc) in rem[..full4]
            .chunks_exact(4)
            .zip(rem_b[..full4].chunks_exact(4))
        {
            let mut local = [0u64; 64];
            for k in 0..4 {
                let ea = eval64(ac[k]);
                let eb = eval64(bc[k]);
                for j in 0..63 {
                    local[j] += u64::from(ea[j]) * u64::from(eb[j]);
                }
            }
            fold_4prod_into(&mut total, &local);
        }
        if full4 < rem.len() {
            let mut local = [0u64; 64];
            for (&x, &y) in rem[full4..].iter().zip(&rem_b[full4..]) {
                let ea = eval64(x);
                let eb = eval64(y);
                for j in 0..63 {
                    local[j] += u64::from(ea[j]) * u64::from(eb[j]);
                }
            }
            fold_4prod_into(&mut total, &local);
        }
        interp64(&total)
    }

    /// `sum weights[i].scale_m31(values[i])` using wrap-free 4-product `u64` chunks.
    pub fn scale_dot_m31(weights: &[Self], values: &[M31]) -> Self {
        assert_eq!(
            weights.len(),
            values.len(),
            "dot product of unequal lengths"
        );
        let mut total = [0u64; 16];
        let mut chunks_since_reduce = 0u32;
        let full = weights.len() / 4 * 4;
        for (wc, vc) in weights[..full]
            .chunks_exact(4)
            .zip(values[..full].chunks_exact(4))
        {
            let mut local = [0u64; 16];
            for k in 0..4 {
                let limbs = wc[k].to_m31_limbs();
                let v = u64::from(vc[k].value());
                for j in 0..16 {
                    local[j] += u64::from(limbs[j].value()) * v;
                }
            }
            for j in 0..16 {
                let s = local[j];
                total[j] +=
                    (s & u64::from(M31_PRIME)) + ((s >> 31) & u64::from(M31_PRIME)) + (s >> 62);
            }
            chunks_since_reduce += 1;
            if chunks_since_reduce == 1 << 20 {
                for slot in &mut total {
                    *slot = u64::from(M31::from_u64(*slot).value());
                }
                chunks_since_reduce = 0;
            }
        }
        if full < weights.len() {
            let mut local = [0u64; 16];
            for (&w, &v) in weights[full..].iter().zip(&values[full..]) {
                let limbs = w.to_m31_limbs();
                let v = u64::from(v.value());
                for j in 0..16 {
                    local[j] += u64::from(limbs[j].value()) * v;
                }
            }
            for j in 0..16 {
                let s = local[j];
                total[j] +=
                    (s & u64::from(M31_PRIME)) + ((s >> 31) & u64::from(M31_PRIME)) + (s >> 62);
            }
        }
        Self::from_m31_limbs(total.map(M31::from_u64))
    }

    /// Evaluate `[dot(a, u), dot(b, v), dot(2b - a, 2v - u)]` in a single zero-alloc
    /// pass using 8-wide SoA Toom-4/Karatsuba evaluation and linearity
    /// (`eval(2b - a) = 2 * eval(b) - eval(a)`).
    pub fn row_round_pair(a: &[Self], b: &[Self], u: &[Self], v: &[Self]) -> [Self; 3] {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), u.len());
        assert_eq!(a.len(), v.len());
        let len = a.len();
        let mut t0_4 = [[0u64; 4]; 63];
        let mut t1_4 = [[0u64; 4]; 63];
        let mut t2_4 = [[0u64; 4]; 63];
        let mut chunks_since_reduce = 0u32;
        let full16 = len / 16 * 16;
        let mask = u64::from(M31_PRIME);
        for base in (0..full16).step_by(16) {
            let ea0 = eval63_x8(load_ext16_x8(&a[base..base + 8]));
            let eb0 = eval63_x8(load_ext16_x8(&b[base..base + 8]));
            let eu0 = eval63_x8(load_ext16_x8(&u[base..base + 8]));
            let ev0 = eval63_x8(load_ext16_x8(&v[base..base + 8]));
            let ea1 = eval63_x8(load_ext16_x8(&a[base + 8..base + 16]));
            let eb1 = eval63_x8(load_ext16_x8(&b[base + 8..base + 16]));
            let eu1 = eval63_x8(load_ext16_x8(&u[base + 8..base + 16]));
            let ev1 = eval63_x8(load_ext16_x8(&v[base + 8..base + 16]));
            for j in 0..63 {
                let ec0 = eb0[j].double_sub(ea0[j]).0;
                let ew0 = ev0[j].double_sub(eu0[j]).0;
                let ec1 = eb1[j].double_sub(ea1[j]).0;
                let ew1 = ev1[j].double_sub(eu1[j]).0;
                let a0j = ea0[j].0;
                let b0j = eb0[j].0;
                let u0j = eu0[j].0;
                let v0j = ev0[j].0;
                let a1j = ea1[j].0;
                let b1j = eb1[j].0;
                let u1j = eu1[j].0;
                let v1j = ev1[j].0;
                let d0 = &mut t0_4[j];
                let d1 = &mut t1_4[j];
                let d2 = &mut t2_4[j];
                for l in 0..4 {
                    let s0 = u64::from(a0j[l].value()) * u64::from(u0j[l].value())
                        + u64::from(a0j[l + 4].value()) * u64::from(u0j[l + 4].value())
                        + u64::from(a1j[l].value()) * u64::from(u1j[l].value())
                        + u64::from(a1j[l + 4].value()) * u64::from(u1j[l + 4].value());
                    let s1 = u64::from(b0j[l].value()) * u64::from(v0j[l].value())
                        + u64::from(b0j[l + 4].value()) * u64::from(v0j[l + 4].value())
                        + u64::from(b1j[l].value()) * u64::from(v1j[l].value())
                        + u64::from(b1j[l + 4].value()) * u64::from(v1j[l + 4].value());
                    let s2 = u64::from(ec0[l].value()) * u64::from(ew0[l].value())
                        + u64::from(ec0[l + 4].value()) * u64::from(ew0[l + 4].value())
                        + u64::from(ec1[l].value()) * u64::from(ew1[l].value())
                        + u64::from(ec1[l + 4].value()) * u64::from(ew1[l + 4].value());
                    d0[l] += (s0 & mask) + ((s0 >> 31) & mask) + (s0 >> 62);
                    d1[l] += (s1 & mask) + ((s1 >> 31) & mask) + (s1 >> 62);
                    d2[l] += (s2 & mask) + ((s2 >> 31) & mask) + (s2 >> 62);
                }
            }
            chunks_since_reduce += 1;
            if chunks_since_reduce == 1 << 20 {
                reduce_acc63x4(&mut t0_4);
                reduce_acc63x4(&mut t1_4);
                reduce_acc63x4(&mut t2_4);
                chunks_since_reduce = 0;
            }
        }
        let mut t0 = [0u64; 64];
        let mut t1 = [0u64; 64];
        let mut t2 = [0u64; 64];
        for j in 0..63 {
            t0[j] = t0_4[j][0] + t0_4[j][1] + t0_4[j][2] + t0_4[j][3];
            t1[j] = t1_4[j][0] + t1_4[j][1] + t1_4[j][2] + t1_4[j][3];
            t2[j] = t2_4[j][0] + t2_4[j][1] + t2_4[j][2] + t2_4[j][3];
        }
        let rem_len = len - full16;
        let full4 = full16 + rem_len / 4 * 4;
        for base in (full16..full4).step_by(4) {
            let mut l0 = [0u64; 64];
            let mut l1 = [0u64; 64];
            let mut l2 = [0u64; 64];
            for k in 0..4 {
                let ea = eval64(a[base + k]);
                let eb = eval64(b[base + k]);
                let eu = eval64(u[base + k]);
                let ev = eval64(v[base + k]);
                for j in 0..63 {
                    let ec = double_sub_canonical(eb[j], ea[j]);
                    let ew = double_sub_canonical(ev[j], eu[j]);
                    l0[j] += u64::from(ea[j]) * u64::from(eu[j]);
                    l1[j] += u64::from(eb[j]) * u64::from(ev[j]);
                    l2[j] += u64::from(ec) * u64::from(ew);
                }
            }
            fold_4prod_into(&mut t0, &l0);
            fold_4prod_into(&mut t1, &l1);
            fold_4prod_into(&mut t2, &l2);
        }
        if full4 < len {
            let mut l0 = [0u64; 64];
            let mut l1 = [0u64; 64];
            let mut l2 = [0u64; 64];
            for idx in full4..len {
                let ea = eval64(a[idx]);
                let eb = eval64(b[idx]);
                let eu = eval64(u[idx]);
                let ev = eval64(v[idx]);
                for j in 0..63 {
                    let ec = double_sub_canonical(eb[j], ea[j]);
                    let ew = double_sub_canonical(ev[j], eu[j]);
                    l0[j] += u64::from(ea[j]) * u64::from(eu[j]);
                    l1[j] += u64::from(eb[j]) * u64::from(ev[j]);
                    l2[j] += u64::from(ec) * u64::from(ew);
                }
            }
            fold_4prod_into(&mut t0, &l0);
            fold_4prod_into(&mut t1, &l1);
            fold_4prod_into(&mut t2, &l2);
        }
        [interp64(&t0), interp64(&t1), interp64(&t2)]
    }

    /// Allocate and return the row-major outer product `lhs ⊗ rhs` using 8-wide SoA evaluation.
    pub fn outer_product(lhs: &[Self], rhs: &[Self]) -> Vec<Self> {
        let mut out = vec![Self::ZERO; lhs.len() * rhs.len()];
        Self::outer_product_into(lhs, rhs, &mut out);
        out
    }

    /// Compute the row-major outer product `out[r * rhs.len() + c] = lhs[r] * rhs[c]`
    /// using 8-wide SoA Toom-4/Karatsuba with hoisted evaluations on both axes.
    pub fn outer_product_into(lhs: &[Self], rhs: &[Self], out: &mut [Self]) {
        let rows = lhs.len();
        let cols = rhs.len();
        assert_eq!(out.len(), rows * cols);
        if rows == 0 || cols == 0 {
            return;
        }
        let lhs_evals: Vec<[M31; 63]> = lhs
            .iter()
            .map(|&l| {
                let e = eval64(l);
                core::array::from_fn(|j| M31::new(e[j]))
            })
            .collect();
        // Process strips of 64 columns (8 x8 SoA blocks = ~16 KiB evals, L1d-resident)
        // so `eval63_x8` runs once per `rhs` block and each output row streams contiguously.
        const STRIP_BLOCKS: usize = 8;
        let full8 = cols / 8 * 8;
        let mut strip_evals = vec![[M31x8::ZERO; 63]; STRIP_BLOCKS];
        let mut c0 = 0usize;
        while c0 < full8 {
            let blocks = ((full8 - c0) / 8).min(STRIP_BLOCKS);
            for (b, dst) in strip_evals[..blocks].iter_mut().enumerate() {
                let off = c0 + b * 8;
                *dst = eval63_x8(load_ext16_x8(&rhs[off..off + 8]));
            }
            for (r, ec) in lhs_evals.iter().enumerate() {
                let row_base = r * cols + c0;
                for (b, ev_in) in strip_evals[..blocks].iter().enumerate() {
                    let prod: [M31x8; 63] = core::array::from_fn(|j| ev_in[j].scale(ec[j]));
                    let off = row_base + b * 8;
                    store_ext16_x8(interp63_x8(&prod), &mut out[off..off + 8]);
                }
            }
            c0 += blocks * 8;
        }
        if full8 < cols {
            for (r, &l) in lhs.iter().enumerate() {
                let row_base = r * cols;
                for c in full8..cols {
                    out[row_base + c] = l * rhs[c];
                }
            }
        }
    }

    /// In-place fold `lo[b] = lo[b] + challenge * (hi[b] - lo[b])` using
    /// 8-wide SoA Toom-4/Karatsuba with hoisted `challenge` evaluations.
    pub fn fold_slice_pair(lo: &mut [Self], hi: &[Self], challenge: Self) {
        debug_assert_eq!(lo.len(), hi.len());
        let width = lo.len();
        if width == 0 {
            return;
        }
        let ec_raw = eval64(challenge);
        let ec: [M31; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]));
        let full8 = width / 8 * 8;
        for b in (0..full8).step_by(8) {
            let va = load_ext16_x8(&lo[b..b + 8]);
            let vb = load_ext16_x8(&hi[b..b + 8]);
            let ed = eval63_x8(sub_ext16_x8(vb, va));
            let prod: [M31x8; 63] = core::array::from_fn(|j| ed[j].scale(ec[j]));
            store_ext16_x8(add_ext16_x8(va, interp63_x8(&prod)), &mut lo[b..b + 8]);
        }
        for b in full8..width {
            let a = lo[b];
            lo[b] = a + challenge * (hi[b] - a);
        }
    }

    /// In-place fold `table[row*width + b] = a + challenge * (b - a)` using
    /// 8-wide SoA Toom-4/Karatsuba with hoisted `challenge` evaluations.
    pub fn fold_row_pairs(table: &mut [Self], width: usize, challenge: Self) {
        let half_len = table.len() / 2;
        if width == 0 || half_len == 0 {
            return;
        }
        let ec_raw = eval64(challenge);
        let ec: [M31; 63] = core::array::from_fn(|j| M31::new(ec_raw[j]));
        let full8 = width / 8 * 8;
        let rows = half_len / width;
        // Row 0 writes in-place onto its own low half (`dst == src_a`).
        {
            let (row0, rest) = table.split_at_mut(width);
            let row1 = &rest[..width];
            for b in (0..full8).step_by(8) {
                let va = load_ext16_x8(&row0[b..b + 8]);
                let vb = load_ext16_x8(&row1[b..b + 8]);
                let ed = eval63_x8(sub_ext16_x8(vb, va));
                let prod: [M31x8; 63] = core::array::from_fn(|j| ed[j].scale(ec[j]));
                store_ext16_x8(add_ext16_x8(va, interp63_x8(&prod)), &mut row0[b..b + 8]);
            }
            for b in full8..width {
                let a = row0[b];
                row0[b] = a + challenge * (row1[b] - a);
            }
        }
        // Remaining rows have disjoint destination (`row * width`) and source (`2 * row * width`).
        for row in 1..rows {
            let dst_base = row * width;
            let src_base = (2 * row) * width;
            let (dst_part, src_part) = table.split_at_mut(src_base);
            let dst = &mut dst_part[dst_base..dst_base + width];
            let (src_a, src_b) = (&src_part[..width], &src_part[width..2 * width]);
            for b in (0..full8).step_by(8) {
                let va = load_ext16_x8(&src_a[b..b + 8]);
                let vb = load_ext16_x8(&src_b[b..b + 8]);
                let ed = eval63_x8(sub_ext16_x8(vb, va));
                let prod: [M31x8; 63] = core::array::from_fn(|j| ed[j].scale(ec[j]));
                store_ext16_x8(add_ext16_x8(va, interp63_x8(&prod)), &mut dst[b..b + 8]);
            }
            for b in full8..width {
                let a = src_a[b];
                dst[b] = a + challenge * (src_b[b] - a);
            }
        }
    }

    /// Compute `out[b] = sum_a row_weights[a] * running[a * width + b]` with
    /// pre-evaluated `row_weights`, 8-wide SoA evaluation/interpolation, and
    /// wrap-free 4-term `u64` accumulation per lane.
    pub fn fold_rows_by_weights(running: &[Self], row_weights: &[Self], width: usize) -> Vec<Self> {
        let mut out = vec![Self::ZERO; width];
        if width == 0 || row_weights.is_empty() {
            return out;
        }
        let rows = row_weights.len();
        debug_assert_eq!(running.len(), rows * width);
        let eq_evals: Vec<[u32; 64]> = row_weights.iter().map(|&w| eval64(w)).collect();
        let full_rows = rows / 4 * 4;
        let full8 = width / 8 * 8;
        let mask = u64::from(M31_PRIME);
        let mut totals = [[0u64; 8]; 63];
        let mut locals = [[0u64; 8]; 63];
        for col_base in (0..full8).step_by(8) {
            totals.fill([0u64; 8]);
            let mut chunks_since_reduce = 0u32;
            for row_base in (0..full_rows).step_by(4) {
                locals.fill([0u64; 8]);
                for k in 0..4 {
                    let eq = &eq_evals[row_base + k];
                    let ev = eval63_x8(load_ext16_x8(
                        &running[(row_base + k) * width + col_base..][..8],
                    ));
                    for j in 0..63 {
                        let eq_j = u64::from(eq[j]);
                        let ev_j = ev[j].0;
                        let loc = &mut locals[j];
                        for l in 0..8 {
                            loc[l] += eq_j * u64::from(ev_j[l].value());
                        }
                    }
                }
                for j in 0..63 {
                    let tot = &mut totals[j];
                    let loc = &locals[j];
                    for l in 0..8 {
                        let s = loc[l];
                        tot[l] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
                    }
                }
                chunks_since_reduce += 1;
                if chunks_since_reduce == 1 << 20 {
                    for tot in &mut totals {
                        for slot in tot {
                            *slot = u64::from(M31::from_u64(*slot).value());
                        }
                    }
                    chunks_since_reduce = 0;
                }
            }
            if full_rows < rows {
                locals.fill([0u64; 8]);
                for r in full_rows..rows {
                    let eq = &eq_evals[r];
                    let ev = eval63_x8(load_ext16_x8(&running[r * width + col_base..][..8]));
                    for j in 0..63 {
                        let eq_j = u64::from(eq[j]);
                        let ev_j = ev[j].0;
                        let loc = &mut locals[j];
                        for l in 0..8 {
                            loc[l] += eq_j * u64::from(ev_j[l].value());
                        }
                    }
                }
                for j in 0..63 {
                    let tot = &mut totals[j];
                    let loc = &locals[j];
                    for l in 0..8 {
                        let s = loc[l];
                        tot[l] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
                    }
                }
            }
            let p: [M31x8; 63] = core::array::from_fn(|j| {
                M31x8(core::array::from_fn(|l| M31::from_u64(totals[j][l])))
            });
            store_ext16_x8(interp63_x8(&p), &mut out[col_base..col_base + 8]);
        }
        if full8 < width {
            for col in full8..width {
                let mut total = [0u64; 64];
                let mut chunks_since_reduce = 0u32;
                for row_base in (0..full_rows).step_by(4) {
                    let mut local = [0u64; 64];
                    for k in 0..4 {
                        let eq = &eq_evals[row_base + k];
                        let ev = eval64(running[(row_base + k) * width + col]);
                        for j in 0..63 {
                            local[j] += u64::from(eq[j]) * u64::from(ev[j]);
                        }
                    }
                    fold_4prod_into(&mut total, &local);
                    chunks_since_reduce += 1;
                    if chunks_since_reduce == 1 << 20 {
                        reduce_acc64(&mut total);
                        chunks_since_reduce = 0;
                    }
                }
                if full_rows < rows {
                    let mut local = [0u64; 64];
                    for r in full_rows..rows {
                        let eq = &eq_evals[r];
                        let ev = eval64(running[r * width + col]);
                        for j in 0..63 {
                            local[j] += u64::from(eq[j]) * u64::from(ev[j]);
                        }
                    }
                    fold_4prod_into(&mut total, &local);
                }
                out[col] = interp64(&total);
            }
        }
        out
    }

    /// Reference convolution followed by reduction modulo `z^4 - u`.
    pub fn mul_schoolbook(self, rhs: Self) -> Self {
        let mut product = [QM31::ZERO; 7];
        for (i, a) in self.0.into_iter().enumerate() {
            for (j, b) in rhs.0.into_iter().enumerate() {
                product[i + j] = product[i + j] + a * b;
            }
        }
        let [a, b, c, d, e, f, g] = product;
        Self([a + e.mul_by_u(), b + f.mul_by_u(), c + g.mul_by_u(), d])
    }

    /// Inverts `P + Qz` by taking norms twice through `v = z²` and `u = v²`.
    pub fn inv(self) -> Option<Self> {
        let [a, b, c, d] = self.0;
        // P = a + cv, Q = b + dv. Write P² - vQ² = n0 + n1*v.
        let n0 = a * a + (c * c - (b * d).double()).mul_by_u();
        let n1 = (a * c).double() - b * b - (d * d).mul_by_u();
        let inv_norm = (n0 * n0 - (n1 * n1).mul_by_u()).inv()?;
        let r = n0 * inv_norm;
        let s = -n1 * inv_norm;
        // (P - Qz)(r + sv), where r + sv = (n0 + n1*v)^-1.
        Some(Self([
            a * r + (c * s).mul_by_u(),
            -(b * r + (d * s).mul_by_u()),
            a * s + c * r,
            -(b * s + d * r),
        ]))
    }

    pub fn pow(mut self, mut exp: u64) -> Self {
        let mut acc = Self::ONE;
        while exp != 0 {
            if exp & 1 == 1 {
                acc *= self;
            }
            self *= self;
            exp >>= 1;
        }
        acc
    }
}

impl Add for Ext16M31 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
}

impl Sub for Ext16M31 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
}

#[inline]
fn times_four(x: QM31) -> QM31 {
    x.double().double()
}

/// Values of `a + b z + c z^2 + d z^3` at 0, 1, -1, 2, -2, 1/2 and infinity.
#[inline]
fn toom_points([a, b, c, d]: [QM31; 4]) -> [QM31; 7] {
    let even1 = a + c;
    let odd1 = b + d;
    let even2 = a + times_four(c);
    let odd2 = (b + times_four(d)).double();
    let half = a + (b + (c + d.halve()).halve()).halve();
    [
        a,
        even1 + odd1,
        even1 - odd1,
        even2 + odd2,
        even2 - odd2,
        half,
        d,
    ]
}

/// 63 canonical M31 Karatsuba-of-Toom-4 evaluation coordinates, zero-padded to 64 lanes.
#[inline]
fn eval64(x: Ext16M31) -> [u32; 64] {
    let pts = toom_points(x.0);
    let mut out = [0u32; 64];
    for (t, &q) in pts.iter().enumerate() {
        let r0 = q.c0.re;
        let i0 = q.c0.im;
        let r1 = q.c1.re;
        let i1 = q.c1.im;
        let sr = r0 + r1;
        let si = i0 + i1;
        let base = 9 * t;
        out[base] = r0.value();
        out[base + 1] = i0.value();
        out[base + 2] = (r0 + i0).value();
        out[base + 3] = r1.value();
        out[base + 4] = i1.value();
        out[base + 5] = (r1 + i1).value();
        out[base + 6] = sr.value();
        out[base + 7] = si.value();
        out[base + 8] = (sr + si).value();
    }
    out
}

#[inline]
fn double_sub_canonical(b: u32, a: u32) -> u32 {
    let doubled = b + b;
    let b2 = if doubled < M31_PRIME {
        doubled
    } else {
        doubled - M31_PRIME
    };
    let diff = b2.wrapping_sub(a);
    let alt = diff.wrapping_add(M31_PRIME);
    if diff < alt {
        diff
    } else {
        alt
    }
}

#[inline]
fn fold_4prod_into(total: &mut [u64; 64], local: &[u64; 64]) {
    let mask = u64::from(M31_PRIME);
    for j in 0..64 {
        let s = local[j];
        total[j] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
    }
}

#[inline]
fn reduce_acc64(total: &mut [u64; 64]) {
    for slot in total.iter_mut() {
        *slot = u64::from(M31::from_u64(*slot).value());
    }
}

#[inline]
fn interp64(total: &[u64; 64]) -> Ext16M31 {
    let m31: [M31; 64] = core::array::from_fn(|j| M31::from_u64(total[j]));
    interp64_m31(&m31)
}

#[inline]
fn interp64_m31(p: &[M31; 64]) -> Ext16M31 {
    let mut pts = [QM31::ZERO; 7];
    for (t, pt) in pts.iter_mut().enumerate() {
        let b = 9 * t;
        let v0 = CM31::new(p[b] - p[b + 1], p[b + 2] - p[b] - p[b + 1]);
        let v1 = CM31::new(p[b + 3] - p[b + 4], p[b + 5] - p[b + 3] - p[b + 4]);
        let v2 = CM31::new(p[b + 6] - p[b + 7], p[b + 8] - p[b + 6] - p[b + 7]);
        *pt = QM31::new(v0 + v1.mul_by_2_plus_i(), v2 - v0 - v1);
    }
    toom_interpolate(pts)
}

/// Interpolate a degree-6 product from its values at the Toom-4 points, then
/// reduce it modulo `z^4 - u`. Linear in the seven values.
#[inline]
fn toom_interpolate([c0, p1, m1, p2, m2, half, c6]: [QM31; 7]) -> Ext16M31 {
    // Remove known endpoint coefficients from the even parts at 1 and 2.
    let even1 = (p1 + m1).halve() - c0 - c6; // c2 + c4
    let even2 = ((p2 + m2).halve() - c0).halve().halve() - times_four(times_four(c6)); // c2 + 4*c4
    let c4 = (even2 - even1).scale_m31(M31::INV3);
    let c2 = even1 - c4;

    let odd1 = (p1 - m1).halve(); // c1 + c3 + c5
    let odd2 = (p2 - m2).halve().halve(); // c1 + 4*c3 + 16*c5

    // Strip the even powers at 1/2, working from the constant term up.
    let mut residual = half - c0;
    for even in [c2, c4, c6] {
        residual = times_four(residual) - even;
    }
    let odd_half = residual.halve(); // 16*c1 + 4*c3 + c5
    let twenty_odd1 = times_four(times_four(odd1) + odd1);
    let c5 = (odd_half + times_four(odd2) - twenty_odd1).scale_m31(M31::new(INV45_M31));
    let c3 = (odd2 - odd1).scale_m31(M31::INV3) - times_four(c5) - c5;
    let c1 = odd1 - c3 - c5;

    Ext16M31([
        c0 + c4.mul_by_u(),
        c1 + c5.mul_by_u(),
        c2 + c6.mul_by_u(),
        c3,
    ])
}

impl Neg for Ext16M31 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }
}

impl Mul for Ext16M31 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_toom4(rhs)
    }
}

impl AddAssign for Ext16M31 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Ext16M31 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for Ext16M31 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

#[derive(Clone, Copy)]
struct M31x8([M31; 8]);

impl M31x8 {
    const ZERO: Self = Self([M31::ZERO; 8]);

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }

    #[inline]
    fn double(self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].double()))
    }

    #[inline]
    fn halve(self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].halve()))
    }

    #[inline]
    fn scale(self, s: M31) -> Self {
        Self(core::array::from_fn(|i| self.0[i] * s))
    }

    #[inline]
    fn double_sub(self, other: Self) -> Self {
        self.double().sub(other)
    }
}

#[derive(Clone, Copy)]
struct CM31x8 {
    re: M31x8,
    im: M31x8,
}

impl CM31x8 {
    const ZERO: Self = Self {
        re: M31x8::ZERO,
        im: M31x8::ZERO,
    };

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re.add(rhs.re),
            im: self.im.add(rhs.im),
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re.sub(rhs.re),
            im: self.im.sub(rhs.im),
        }
    }

    #[inline]
    fn double(self) -> Self {
        Self {
            re: self.re.double(),
            im: self.im.double(),
        }
    }

    #[inline]
    fn halve(self) -> Self {
        Self {
            re: self.re.halve(),
            im: self.im.halve(),
        }
    }

    #[inline]
    fn scale(self, s: M31) -> Self {
        Self {
            re: self.re.scale(s),
            im: self.im.scale(s),
        }
    }

    #[inline]
    fn mul_by_2_plus_i(self) -> Self {
        Self {
            re: self.re.double().sub(self.im),
            im: self.re.add(self.im.double()),
        }
    }
}

#[derive(Clone, Copy)]
struct QM31x8 {
    c0: CM31x8,
    c1: CM31x8,
}

impl QM31x8 {
    const ZERO: Self = Self {
        c0: CM31x8::ZERO,
        c1: CM31x8::ZERO,
    };

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.add(rhs.c0),
            c1: self.c1.add(rhs.c1),
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            c0: self.c0.sub(rhs.c0),
            c1: self.c1.sub(rhs.c1),
        }
    }

    #[inline]
    fn double(self) -> Self {
        Self {
            c0: self.c0.double(),
            c1: self.c1.double(),
        }
    }

    #[inline]
    fn times_four(self) -> Self {
        self.double().double()
    }

    #[inline]
    fn halve(self) -> Self {
        Self {
            c0: self.c0.halve(),
            c1: self.c1.halve(),
        }
    }

    #[inline]
    fn scale(self, s: M31) -> Self {
        Self {
            c0: self.c0.scale(s),
            c1: self.c1.scale(s),
        }
    }

    #[inline]
    fn mul_by_u(self) -> Self {
        Self {
            c0: self.c1.mul_by_2_plus_i(),
            c1: self.c0,
        }
    }
}

#[inline]
fn load_ext16_x8(xs: &[Ext16M31]) -> [QM31x8; 4] {
    debug_assert_eq!(xs.len(), 8);
    core::array::from_fn(|k| QM31x8 {
        c0: CM31x8 {
            re: M31x8(core::array::from_fn(|i| xs[i].0[k].c0.re)),
            im: M31x8(core::array::from_fn(|i| xs[i].0[k].c0.im)),
        },
        c1: CM31x8 {
            re: M31x8(core::array::from_fn(|i| xs[i].0[k].c1.re)),
            im: M31x8(core::array::from_fn(|i| xs[i].0[k].c1.im)),
        },
    })
}

#[inline]
fn store_ext16_x8(v: [QM31x8; 4], out: &mut [Ext16M31]) {
    debug_assert_eq!(out.len(), 8);
    for i in 0..8 {
        out[i] = Ext16M31(core::array::from_fn(|k| QM31 {
            c0: CM31 {
                re: v[k].c0.re.0[i],
                im: v[k].c0.im.0[i],
            },
            c1: CM31 {
                re: v[k].c1.re.0[i],
                im: v[k].c1.im.0[i],
            },
        }));
    }
}

#[inline]
fn add_ext16_x8(a: [QM31x8; 4], b: [QM31x8; 4]) -> [QM31x8; 4] {
    [
        a[0].add(b[0]),
        a[1].add(b[1]),
        a[2].add(b[2]),
        a[3].add(b[3]),
    ]
}

#[inline]
fn sub_ext16_x8(a: [QM31x8; 4], b: [QM31x8; 4]) -> [QM31x8; 4] {
    [
        a[0].sub(b[0]),
        a[1].sub(b[1]),
        a[2].sub(b[2]),
        a[3].sub(b[3]),
    ]
}

#[inline]
fn toom_points_x8([a, b, c, d]: [QM31x8; 4]) -> [QM31x8; 7] {
    let even1 = a.add(c);
    let odd1 = b.add(d);
    let even2 = a.add(c.times_four());
    let odd2 = b.add(d.times_four()).double();
    let half = a.add(b.add(c.add(d.halve()).halve()).halve());
    [
        a,
        even1.add(odd1),
        even1.sub(odd1),
        even2.add(odd2),
        even2.sub(odd2),
        half,
        d,
    ]
}

#[inline]
fn eval63_x8(x: [QM31x8; 4]) -> [M31x8; 63] {
    let pts = toom_points_x8(x);
    let mut out = [M31x8::ZERO; 63];
    for (t, &q) in pts.iter().enumerate() {
        let r0 = q.c0.re;
        let i0 = q.c0.im;
        let r1 = q.c1.re;
        let i1 = q.c1.im;
        let sr = r0.add(r1);
        let si = i0.add(i1);
        let base = 9 * t;
        out[base] = r0;
        out[base + 1] = i0;
        out[base + 2] = r0.add(i0);
        out[base + 3] = r1;
        out[base + 4] = i1;
        out[base + 5] = r1.add(i1);
        out[base + 6] = sr;
        out[base + 7] = si;
        out[base + 8] = sr.add(si);
    }
    out
}

#[inline]
fn interp63_x8(p: &[M31x8; 63]) -> [QM31x8; 4] {
    let mut pts = [QM31x8::ZERO; 7];
    for (t, pt) in pts.iter_mut().enumerate() {
        let b = 9 * t;
        let v0 = CM31x8 {
            re: p[b].sub(p[b + 1]),
            im: p[b + 2].sub(p[b]).sub(p[b + 1]),
        };
        let v1 = CM31x8 {
            re: p[b + 3].sub(p[b + 4]),
            im: p[b + 5].sub(p[b + 3]).sub(p[b + 4]),
        };
        let v2 = CM31x8 {
            re: p[b + 6].sub(p[b + 7]),
            im: p[b + 8].sub(p[b + 6]).sub(p[b + 7]),
        };
        *pt = QM31x8 {
            c0: v0.add(v1.mul_by_2_plus_i()),
            c1: v2.sub(v0).sub(v1),
        };
    }
    let [c0, p1, m1, p2, m2, half, c6] = pts;
    let even1 = p1.add(m1).halve().sub(c0).sub(c6);
    let even2 = p2
        .add(m2)
        .halve()
        .sub(c0)
        .halve()
        .halve()
        .sub(c6.times_four().times_four());
    let c4 = even2.sub(even1).scale(M31::INV3);
    let c2 = even1.sub(c4);

    let odd1 = p1.sub(m1).halve();
    let odd2 = p2.sub(m2).halve().halve();

    let mut residual = half.sub(c0);
    for even in [c2, c4, c6] {
        residual = residual.times_four().sub(even);
    }
    let odd_half = residual.halve();
    let twenty_odd1 = odd1.times_four().add(odd1).times_four();
    let c5 = odd_half
        .add(odd2.times_four())
        .sub(twenty_odd1)
        .scale(M31::new(INV45_M31));
    let c3 = odd2.sub(odd1).scale(M31::INV3).sub(c5.times_four()).sub(c5);
    let c1 = odd1.sub(c3).sub(c5);

    [
        c0.add(c4.mul_by_u()),
        c1.add(c5.mul_by_u()),
        c2.add(c6.mul_by_u()),
        c3,
    ]
}

#[inline]
fn reduce_acc63x4(total: &mut [[u64; 4]; 63]) {
    for row in total.iter_mut() {
        for slot in row.iter_mut() {
            *slot = u64::from(M31::from_u64(*slot).value());
        }
    }
}
