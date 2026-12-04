//! W8A8 projection stage of the frozen BF16 fidelity study. Each signed row
//! has a dyadic scale; the common scale factors out of its integer dot.
use super::{Duration, GpuKernelBackend, Instant, Result, Sha512};
use oboro::core::{check_integer_span, Ext16M31, M31};
use oboro::ir::native_fp::MAX_NATIVE_DOT_LEN;

pub(super) struct Rows {
    codes: Vec<i8>,
    scales: Vec<i16>,
    k: usize,
}

impl Rows {
    pub fn from_rows<'a>(rows: impl Iterator<Item = &'a [u16]>, k: usize) -> Result<Self> {
        if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) {
            return Err("unsupported W8A8 dot width".into());
        }
        let mut codes = Vec::new();
        let mut scales = Vec::new();
        for row in rows {
            if row.len() != k {
                return Err("W8A8 row size mismatch".into());
            }
            let max = row.iter().map(|w| w & 0x7fff).max().expect("nonempty row");
            if max > 0x7f7f {
                return Err("nonfinite W8A8 operand".into());
            }
            let exponent = if max == 0 {
                0
            } else {
                let b = i32::from(max >> 7);
                let top = if b == 0 {
                    max.ilog2() as i32 - 133
                } else {
                    b - 127
                };
                let base = top - 6;
                base + i32::from(widen(max) > 127.0 * 2f64.powi(base))
            };
            let inverse = 2f64.powi(-exponent);
            // The quantized operands themselves must remain finite BF16.
            round_dyadic((widen(max) * inverse).round_ties_even() as i32, exponent)?;
            scales.push(exponent as i16);
            codes.extend(
                row.iter()
                    .map(|&w| (widen(w) * inverse).round_ties_even() as i8),
            );
        }
        if scales.is_empty() {
            return Err("empty W8A8 operand".into());
        }
        Ok(Self { codes, scales, k })
    }

    /// SHA-512(domain || LE64(rows) || LE64(K) || (LE_i16(exponent) || signed bytes[K])*).
    pub fn mapping_digest(&self, domain: &[u8]) -> [u8; 64] {
        let mut hash = Sha512::new();
        hash.update(domain);
        hash.update(&(self.scales.len() as u64).to_le_bytes());
        hash.update(&(self.k as u64).to_le_bytes());
        let mut bytes = vec![0; self.k];
        for (row, &exponent) in self.codes.chunks_exact(self.k).zip(&self.scales) {
            hash.update(&exponent.to_le_bytes());
            for (dst, &v) in bytes.iter_mut().zip(row) {
                *dst = v as u8;
            }
            hash.update(&bytes);
        }
        hash.finalize()
    }
}

fn widen(raw: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(raw) << 16))
}

fn round_dyadic(n: i32, exponent: i32) -> Result<u16> {
    if n == 0 {
        return Ok(0);
    }
    let mag = u64::from(n.unsigned_abs());
    let unit = (-133).max(exponent + mag.ilog2() as i32 - 7);
    let shift = unit - exponent;
    let kept = if shift <= 0 {
        mag << -shift
    } else if shift >= 64 {
        0
    } else {
        let q = mag >> shift;
        let half = 1u64 << (shift - 1);
        let rem = mag & ((1u64 << shift) - 1);
        q + u64::from(rem > half || (rem == half && q & 1 == 1))
    };
    let raw = if kept < 128 {
        kept
    } else {
        ((unit + 134) as u64) * 128 + kept - 128
    };
    if raw > 0x7f7f {
        return Err("nonfinite W8A8 BF16 rounding".into());
    }
    Ok((if n < 0 { 0x8000 } else { 0 }) | raw as u16)
}

// Independent output control. The integer dot has fewer than 29 significant
// bits and scales range from −278 to 244. The exact dyadic value and the
// two BF16 midpoints are exactly representable in binary64.
fn in_rounding_cell(n: i32, exponent: i32, word: u16) -> bool {
    if n == 0 {
        return word == 0;
    }
    let mag = word & 0x7fff;
    if (word >> 15 != 0) != (n < 0) || mag > 0x7f7f {
        return false;
    }
    let value = f64::from(n.unsigned_abs()) * 2f64.powi(exponent);
    let center = widen(mag);
    let low = (widen(mag.saturating_sub(1)) + center) * 0.5;
    let next = if mag == 0x7f7f {
        2f64.powi(128)
    } else {
        widen(mag + 1)
    };
    let high = (center + next) * 0.5;
    let even = mag & 1 == 0;
    (low < value || (even && low == value)) && (value < high || (even && value == high))
}

pub(super) struct Projection {
    pub words: Vec<Vec<u16>>,
    pub packing: Duration,
    pub kernel: Duration,
    pub reconstruction: Duration,
    pub cpu_check: Duration,
}

pub(super) fn project(gpu: &dyn GpuKernelBackend, w: &Rows, x: &Rows) -> Result<Projection> {
    let (k, rows, t) = (w.k, w.scales.len(), x.scales.len());
    if x.k != k || !(1..=32).contains(&t) {
        return Err("incompatible W8A8 activation cohort".into());
    }
    // Each signed dot fits 29 bits. A reported coefficient in [-bound,bound]
    // has a faithful M31 equality iff the difference fits HALF_M31.
    let bound = k as i64 * 127 * 127;
    check_integer_span(2 * i128::from(bound))?;
    let start = Instant::now();
    let mut groups = Vec::new();
    for p0 in (0..t).step_by(16) {
        let mut input = vec![Ext16M31::ZERO; k];
        for (i, dst) in input.iter_mut().enumerate() {
            let mut limbs = [M31::ZERO; 16];
            for (lane, p) in (p0..t.min(p0 + 16)).enumerate() {
                limbs[lane] = M31::from_i64(i64::from(x.codes[p * k + i]));
            }
            *dst = Ext16M31::from_m31_limbs(limbs);
        }
        groups.push(input);
    }
    let mut timing = Projection {
        words: vec![vec![0; rows]; t],
        packing: start.elapsed(),
        kernel: Duration::ZERO,
        reconstruction: Duration::ZERO,
        cpu_check: Duration::ZERO,
    };
    // Use the same signed-byte times Ext16 backend as the BF16 contraction.
    // Quantization needs one weight plane and one tower lane per position.
    let chunk = ((16 << 20) / k).min(rows);
    for first in (0..rows).step_by(chunk) {
        let width = chunk.min(rows - first);
        let before = Instant::now();
        let mut transpose = vec![0; width * k];
        for (j, slab) in transpose.chunks_mut(32 * width).enumerate() {
            for r in 0..width {
                let src = &w.codes[(first + r) * k + j * 32..];
                for (col, &v) in slab.chunks_exact_mut(width).zip(src) {
                    col[r] = v;
                }
            }
        }
        timing.packing += before.elapsed();
        for (g, input) in groups.iter().enumerate() {
            let start = Instant::now();
            let sums = gpu.tensor_core_split_gemv_ext16(input, &transpose, width)?;
            timing.kernel += start.elapsed();
            if sums.len() != width {
                return Err("wrong W8A8 kernel output size".into());
            }
            let start = Instant::now();
            let positions = (t - 16 * g).min(16);
            let mut integers = vec![[0i32; 16]; width];
            for (r, (raw, dst)) in sums.iter().zip(&mut integers).enumerate() {
                let limbs = raw.to_m31_limbs();
                if limbs[positions..].iter().any(|&v| v != M31::ZERO) {
                    return Err("nonzero unused W8A8 lane".into());
                }
                for (lane, &v) in limbs[..positions].iter().enumerate() {
                    let p = 16 * g + lane;
                    let n = v.to_centered_i64();
                    if !(-bound..=bound).contains(&n) {
                        return Err("W8A8 dot exceeds signed span".into());
                    }
                    dst[lane] = n as i32;
                    timing.words[p][first + r] = round_dyadic(
                        n as i32,
                        i32::from(w.scales[first + r]) + i32::from(x.scales[p]),
                    )?;
                }
            }
            timing.reconstruction += start.elapsed();
            let start = Instant::now();
            for (r, lanes) in integers.iter().enumerate() {
                let row = &w.codes[(first + r) * k..(first + r + 1) * k];
                for (lane, &actual) in lanes[..positions].iter().enumerate() {
                    let p = 16 * g + lane;
                    let exact: i32 = row
                        .iter()
                        .zip(&x.codes[p * k..(p + 1) * k])
                        .map(|(&w, &x)| i32::from(w) * i32::from(x))
                        .sum();
                    let exponent = i32::from(w.scales[first + r]) + i32::from(x.scales[p]);
                    if actual != exact
                        || !in_rounding_cell(exact, exponent, timing.words[p][first + r])
                    {
                        return Err("W8A8 differs from full CPU integer oracle".into());
                    }
                }
            }
            timing.cpu_check += start.elapsed();
        }
    }
    Ok(timing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::bf16_dot;

    #[test]
    fn ties_ragged_groups_and_quantized_dot_match_exact_bf16_oracle() {
        let raw = [
            [0x42fe, 0x3fc0, 0x4020, 0xc020, 0x8000],
            [1, 0x8001, 0, 1, 1],
        ];
        let w = Rows::from_rows(raw.iter().map(|r| r.as_slice()), 5).unwrap();
        assert_eq!(w.scales, [0, -139]);
        assert_eq!(&w.codes[..5], &[127, 2, 2, -2, 0]);
        let mut xs = vec![[0u16; 5]; 17];
        xs[0] = [0x3f80, 0x3fc0, 0xbf80, 0, 0x3f80];
        xs[16] = [0, 0x3f80, 0x3f00, 0x8000, 0x3f80];
        let x = Rows::from_rows(xs.iter().map(|r| r.as_slice()), 5).unwrap();
        assert_eq!(x.scales[1], 0);
        let y = project(&CpuReferenceGpuBackend, &w, &x).unwrap().words;
        let dequant = |codes: &[i8], exponent: i16| {
            codes
                .iter()
                .map(|&v| round_dyadic(i32::from(v), i32::from(exponent)).unwrap())
                .collect::<Vec<_>>()
        };
        for (p, out) in y.iter().enumerate() {
            let act = dequant(&x.codes[p * 5..p * 5 + 5], x.scales[p]);
            for (r, &word) in out.iter().enumerate() {
                assert_eq!(
                    word,
                    bf16_dot(&dequant(&w.codes[r * 5..r * 5 + 5], w.scales[r]), &act)
                        .unwrap()
                        .bits
                );
            }
        }
        assert_eq!(round_dyadic(-1, -134).unwrap(), 0x8000);
        assert!(in_rounding_cell(257, -8, 0x3f80));
        assert!(!in_rounding_cell(257, -8, 0x3f81));
        assert!(in_rounding_cell(-1, -134, 0x8000));
        assert!(!in_rounding_cell(0, -134, 0x8000));
        assert!(Rows::from_rows([&[0x7f7f][..]].into_iter(), 1).is_err());
    }
}
