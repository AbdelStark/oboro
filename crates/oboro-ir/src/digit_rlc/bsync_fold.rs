//! Public, clear-input arithmetic for the rank-one B-Sync contraction in RFC-0005 §5.1.

use super::{check_digit_contraction_width, fold_digit_values, BSyncClaimBatch, IrError};
use crate::DigitGrouping;
use core::fmt;
use oboro_core::{
    ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags, Sha512, Transcript512, M31,
};

/// An immutable row-major public matrix. Preparation hashes its signed bytes once,
/// independently of the online scans reported by [`PublicBatchFold`].
pub struct PublicBatchMatrix<'a> {
    j: usize,
    k: usize,
    weights: &'a [i8],
    digest: [u8; 64],
}

impl fmt::Debug for PublicBatchMatrix<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublicBatchMatrix")
            .field("j", &self.j)
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

/// Public reference transcript coordinates and the checked clear contraction.
/// `weight_reads` counts signed bytes consumed by the online arithmetic.
#[derive(Debug, PartialEq, Eq)]
pub struct PublicBatchFold {
    pub r_t: Vec<Ext12M31>,
    pub r_j: Vec<Ext12M31>,
    pub r_b: Vec<Ext12M31>,
    pub beta: Ext12M31,
    pub combined_claim: Ext12M31,
    pub weight_reads: usize,
}

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidBatchGeometry { reason }
}

// Each point coordinate corresponds to the same-index bit, least-significant first.
// Evaluate only real indices, leaving padded Boolean slots with zero contributions.
fn eq_index(point: &[Ext12M31], index: usize) -> Ext12M31 {
    point
        .iter()
        .enumerate()
        .fold(Ext12M31::ONE, |acc, (bit, &r)| {
            acc * if (index >> bit) & 1 == 1 {
                r
            } else {
                Ext12M31::ONE - r
            }
        })
}

fn point_bits(size: usize) -> u8 {
    (usize::BITS - (size - 1).leading_zeros()) as u8
}

impl<'a> PublicBatchMatrix<'a> {
    pub fn new(j: usize, k: usize, weights: &'a [i8]) -> Result<Self, IrError> {
        check_digit_contraction_width(k)?;
        if j == 0
            || j.checked_mul(k) != Some(weights.len())
            || u16::from(point_bits(j)) + u16::from(point_bits(k)) > 30
        {
            return Err(invalid("invalid public weight table dimensions"));
        }
        let mut h = Sha512::new();
        h.update(b"OBORO-public-batch-matrix-v1");
        h.update(&(j as u64).to_le_bytes());
        h.update(&(k as u64).to_le_bytes());
        for &weight in weights {
            h.update(&weight.to_le_bytes());
        }
        Ok(Self {
            j,
            k,
            weights,
            digest: h.finalize(),
        })
    }

    /// Evaluate an explicit public batch with zero claim blinds. Each request supplies
    /// one t-by-k table in row-major order. Public input digests bind every sample before
    /// the shared point is drawn. Matrix preparation and the online arithmetic use
    /// separate passes; the online fold reads the signed weight matrix once for all requests.
    pub fn fold_public(
        &self,
        grouping: DigitGrouping,
        t: usize,
        requests: &[&[i32]],
    ) -> Result<PublicBatchFold, IrError> {
        if !(1..=64).contains(&requests.len())
            || !(1..=1 << 20).contains(&t)
            || u16::from(point_bits(t)) + u16::from(point_bits(self.j)) > 30
            || u16::from(point_bits(t)) + u16::from(point_bits(self.k)) > 30
        {
            return Err(invalid("invalid public request table dimensions"));
        }
        let tk = t
            .checked_mul(self.k)
            .ok_or_else(|| invalid("request length overflow"))?;
        if requests.iter().any(|r| r.len() != tk) {
            return Err(invalid("request dimensions differ from the public T and K"));
        }
        let groups = match grouping {
            DigitGrouping::Grouped2 => 2,
            DigitGrouping::Grouped4 => 4,
        };
        let mut roots = Vec::with_capacity(requests.len());
        for &samples in requests {
            let mut h = Sha512::new();
            h.update(b"OBORO-public-batch-activations-v1");
            h.update(&(t as u64).to_le_bytes());
            h.update(&(self.k as u64).to_le_bytes());
            for &sample in samples {
                h.update(&sample.to_le_bytes());
            }
            roots.push(h.finalize());
        }

        let bits = if requests.len() == 1 {
            0
        } else {
            RegimeFlags::B_SYNC
        };
        let flags = RegimeFlags::from_bits_checked(bits).expect("known host reference flags");
        let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 0);
        let mut tr = Transcript512::new(b"OBORO-public-clear-batch-fold-v1");
        tr.absorb_wire_header(&header.encode())?;
        tr.absorb_digest(b"public_weights", &self.digest)?;
        let (log_t, log_j) = (point_bits(t), point_bits(self.j));
        let mut schedule = if requests.len() == 1 {
            BSyncClaimBatch::bind_single_public_root(&mut tr, groups, log_t, log_j, &roots[0])?
        } else {
            BSyncClaimBatch::bind_roots(&mut tr, requests.len(), groups, log_t, log_j, &roots)?
        };
        let (r_t, r_j) = schedule.shared_point();
        let (r_t, r_j) = (r_t.to_vec(), r_j.to_vec());

        let mut w_at_rj = vec![Ext12M31::ZERO; self.k];
        let mut weight_reads = 0;
        for (j, row) in self.weights.chunks_exact(self.k).enumerate() {
            let e_j = eq_index(&r_j, j);
            for (folded, &weight) in w_at_rj.iter_mut().zip(row) {
                *folded += e_j.scale_m31(M31::from_i64(i64::from(weight)));
                weight_reads += 1;
            }
        }

        let mut claims = Vec::with_capacity(requests.len());
        for (b, request) in requests.iter().enumerate() {
            let mut y = [Ext12M31::ZERO; 4];
            for (t, row) in request.chunks_exact(self.k).enumerate() {
                let e_t = eq_index(&r_t, t);
                for (&value, &w) in row.iter().zip(&w_at_rj) {
                    let weighted = e_t * w;
                    let digits = grouping.decompose(value)?;
                    for (claim, &digit) in y.iter_mut().zip(digits.as_slice()) {
                        *claim += weighted.scale_m31(M31::from_i64(i64::from(digit)));
                    }
                }
            }
            schedule.absorb_blinded_claims(b, &y[..groups])?;
            claims.push(y);
        }
        let (r_b, beta) = schedule.squeeze_rb_and_beta()?;
        let mut combined_claim = Ext12M31::ZERO;
        let mut a_batch = vec![Ext12M31::ZERO; self.k];
        for (b, (&request, y)) in requests.iter().zip(&claims).enumerate() {
            let e_b = eq_index(&r_b, b);
            combined_claim += e_b * fold_digit_values(beta, &y[..groups])?;
            for (t, row) in request.chunks_exact(self.k).enumerate() {
                let weight = e_b * eq_index(&r_t, t);
                for (a, &value) in a_batch.iter_mut().zip(row) {
                    let digits = grouping.decompose(value)?;
                    let mut values = [Ext12M31::ZERO; 4];
                    for (dst, &digit) in values.iter_mut().zip(digits.as_slice()) {
                        *dst = Ext12M31::from_i64(i64::from(digit));
                    }
                    *a += weight * fold_digit_values(beta, &values[..groups])?;
                }
            }
        }
        let rhs = a_batch
            .iter()
            .zip(&w_at_rj)
            .fold(Ext12M31::ZERO, |sum, (&a, &w)| sum + a * w);
        if combined_claim != rhs {
            return Err(IrError::RlcClaimMismatch {
                lhs: combined_claim,
                rhs,
            });
        }
        Ok(PublicBatchFold {
            r_t,
            r_j,
            r_b,
            beta,
            combined_claim,
            weight_reads,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Interpolate adjacent pairs at successive coordinates; indexing and padding
    // are independent of the product-of-equalities used by the online scan.
    fn interpolate(mut values: Vec<Ext12M31>, point: &[Ext12M31]) -> Ext12M31 {
        values.resize(1 << point.len(), Ext12M31::ZERO);
        for &r in point {
            values = values
                .chunks_exact(2)
                .map(|pair| pair[0] + r * (pair[1] - pair[0]))
                .collect();
        }
        values[0]
    }

    #[test]
    fn shared_fold_matches_direct_integer_contractions_for_real_and_padded_slots() {
        let w = [-9, 3, 0, 7, -128, 22, -2, 5, 127];
        let matrix = PublicBatchMatrix::new(3, 3, &w).unwrap();
        for grouping in [DigitGrouping::Grouped2, DigitGrouping::Grouped4] {
            for b in [1, 2, 3, 8, 64] {
                let samples: Vec<Vec<_>> = (0..b)
                    .map(|request| {
                        (0..9)
                            .map(|i| {
                                let signed = (31 * request as i32 - 73 * i) * 13 + 19;
                                match grouping {
                                    DigitGrouping::Grouped2 => signed,
                                    DigitGrouping::Grouped4 => signed * 65_537,
                                }
                            })
                            .collect()
                    })
                    .collect();
                let requests: Vec<_> = samples.iter().map(Vec::as_slice).collect();
                let result = matrix.fold_public(grouping, 3, &requests).unwrap();
                assert_eq!(result.weight_reads, w.len());
                assert_eq!(result.r_b.len(), point_bits(b) as usize);
                let mut direct = Vec::new();
                let mut naive_reads = 0;
                for request in &requests {
                    let mut times = Vec::new();
                    for activations in request.chunks_exact(3) {
                        let mut outputs = Vec::new();
                        for row in w.chunks_exact(3) {
                            let sums = grouping
                                .contract(
                                    activations,
                                    row.iter().copied().inspect(|_| naive_reads += 1),
                                )
                                .unwrap();
                            let mut value = Ext12M31::ZERO;
                            let mut power = Ext12M31::ONE;
                            for &dot in sums.as_slice() {
                                value += power * Ext12M31::from_i64(dot);
                                power *= result.beta;
                            }
                            outputs.push(value);
                        }
                        times.push(interpolate(outputs, &result.r_j));
                    }
                    direct.push(interpolate(times, &result.r_t));
                }
                assert_eq!(naive_reads, b * 3 * w.len());
                assert_eq!(interpolate(direct, &result.r_b), result.combined_claim);
            }
        }
    }

    #[test]
    fn public_inputs_and_digit_geometry_bind_the_shared_point() {
        let w = [1, 0, -3, 8];
        let a = [9, 7, 2, -3];
        let b = [-2, 7, 1, 9];
        let fold = |weights: &[i8], grouping, rows: &[&[i32]]| {
            PublicBatchMatrix::new(2, 2, weights)
                .unwrap()
                .fold_public(grouping, 2, rows)
                .unwrap()
        };
        let expected = fold(&w, DigitGrouping::Grouped2, &[&a, &b]);
        assert_eq!(expected, fold(&w, DigitGrouping::Grouped2, &[&a, &b]));
        for changed in [
            fold(&[1, 0, -3, 9], DigitGrouping::Grouped2, &[&a, &b]),
            fold(&w, DigitGrouping::Grouped2, &[&a, &[-2, 7, 1, 10]]),
            fold(&w, DigitGrouping::Grouped2, &[&b, &a]),
            fold(&w, DigitGrouping::Grouped4, &[&a, &b]),
        ] {
            assert_ne!(expected.r_t, changed.r_t);
            assert_ne!(expected.r_j, changed.r_j);
        }
    }

    #[test]
    fn invalid_public_dimensions_and_grouped2_samples_are_rejected() {
        use DigitGrouping::Grouped2;
        assert!(PublicBatchMatrix::new(0, 1, &[]).is_err());
        assert!(PublicBatchMatrix::new(1, 0, &[]).is_err());
        assert!(PublicBatchMatrix::new(usize::MAX, 2, &[]).is_err());
        assert!(PublicBatchMatrix::new(1, 3, &[0; 2]).is_err());
        let matrix = PublicBatchMatrix::new(1, 1, &[7]).unwrap();
        assert!(matrix.fold_public(Grouped2, 0, &[&[]]).is_err());
        assert!(matrix.fold_public(Grouped2, usize::MAX, &[&[]]).is_err());
        assert!(matrix.fold_public(Grouped2, 1, &[]).is_err());
        assert!(matrix.fold_public(Grouped2, 1, &[&[0][..]; 65]).is_err());
        assert!(matrix.fold_public(Grouped2, 2, &[&[0, 1], &[0]]).is_err());
        assert!(matches!(
            matrix.fold_public(Grouped2, 1, &[&[65_536]]),
            Err(IrError::DigitOutOfRange { .. })
        ));
    }
}
