//! RFC-0020. Only the public indexed format can expose overflow locations.
use super::cell::{build_witness, check_carry_span, invalid};
use super::{CarryCollapseWitness, CarryRegime, CARRY_RADIX, NARROW16_BIAS};
use crate::IrError;
use oboro_core::Ext16M31 as F;

const LIMIT: usize = 4096;
const STEP: i32 = 2 * NARROW16_BIAS;
const SIGN: u32 = 1 << 31;

/// Strictly increasing column-major indices, each with a single ±65536 offset.
#[derive(Default)]
pub struct PublicCarryCorrections(Vec<u8>);

fn entries(bytes: &[u8]) -> impl Iterator<Item = (usize, i32)> + '_ {
    bytes.chunks_exact(4).map(|w| {
        let v = u32::from_le_bytes(w.try_into().unwrap());
        (
            (v & !SIGN) as usize,
            if v & SIGN == 0 { STEP } else { -STEP },
        )
    })
}

/// The returned witness proves the corrected contraction. Both the list and the
/// original registered contraction must be bound by the caller.
pub fn build_public_window_witness(
    diagonals: &[&[i32]],
    exponents: &[i32],
    k: usize,
    served: &[u16],
) -> Result<(CarryCollapseWitness, PublicCarryCorrections), IrError> {
    let mut list = PublicCarryCorrections::default();
    let w = build_witness(diagonals, exponents, k, served, false, Some(&mut list))?;
    Ok((w, list))
}

impl PublicCarryCorrections {
    pub(super) fn split(
        &mut self,
        raw: &mut [Vec<i32>],
        live: usize,
        k: usize,
    ) -> Result<bool, IrError> {
        check_carry_span(k, STEP + NARROW16_BIAS)?;
        CarryRegime::Narrow16.lookup_lengths(live, raw.len() + 1, 0)?;
        let padded = live.next_power_of_two();
        let mut bytes = Vec::new();
        for (s, column) in raw.iter().enumerate() {
            for (i, &q) in column[..live].iter().enumerate() {
                if (-NARROW16_BIAS..NARROW16_BIAS).contains(&q) {
                    continue;
                }
                let bound = STEP + NARROW16_BIAS;
                if !(-bound..bound).contains(&q) || bytes.len() == LIMIT * 4 {
                    return Ok(false);
                }
                let index = (s * padded + i) as u32;
                let word = if q < 0 { index | SIGN } else { index };
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        // Keep the original Wide23 carries intact until the whole candidate fits.
        for (index, offset) in entries(&bytes) {
            raw[index / padded][index % padded] -= offset;
        }
        self.0 = bytes;
        Ok(true)
    }

    /// Reject both the final tail and the holes in each non-dyadic output tile.
    pub fn decode(
        bytes: &[u8],
        live: usize,
        depth: usize,
        k: usize,
        regime: CarryRegime,
        rows: usize,
    ) -> Result<Self, IrError> {
        if bytes.is_empty() {
            return Ok(Self::default());
        }
        regime.lookup_lengths(live, depth, 0)?;
        check_carry_span(k, STEP + NARROW16_BIAS)?;
        if bytes.len() > LIMIT * 4
            || bytes.len() % 4 != 0
            || regime != CarryRegime::Narrow16
            || !(1..=live).contains(&rows)
        {
            return Err(invalid("invalid public carry list"));
        }
        let padded = live.next_power_of_two();
        let stride = rows.next_power_of_two();
        let mut previous = None;
        for (index, _) in entries(bytes) {
            let i = index % padded;
            if index / padded >= depth - 1
                || i >= live
                || i % stride >= rows
                || previous.is_some_and(|p| p >= index)
            {
                return Err(invalid("invalid public carry index"));
            }
            previous = Some(index);
        }
        Ok(Self(bytes.to_vec()))
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Evaluate (128 − z) times the sparse high carries at the window's LSB-first point.
    pub fn delta(&self, point: &[F], z: F) -> F {
        let mut sum = F::ZERO;
        for (mut index, offset) in entries(&self.0) {
            let mut eq = F::ONE;
            for &r in point {
                eq *= if index & 1 == 1 { r } else { F::ONE - r };
                index >>= 1;
            }
            let term = eq * z.pow(index as u64);
            sum += if offset > 0 { term } else { -term };
        }
        sum * (F::from_i64(CARRY_RADIX) - z) * F::from_i64(i64::from(STEP))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_fp::carry_collapse::build_eq_table_lsb;

    #[test]
    fn exact_endpoints_match_the_dense_lsb_polynomial() {
        let mut raw = vec![
            vec![-98304, -32769, -32768, 0],
            vec![32767, 32768, 98303, 0],
        ];
        let original = raw.clone();
        let mut list = PublicCarryCorrections::default();
        assert!(list.split(&mut raw, 3, 16384).unwrap());
        assert_eq!(raw[0], [-32768, 32767, -32768, 0]);
        assert_eq!(raw[1], [32767, -32768, 32767, 0]);
        let decoded =
            PublicCarryCorrections::decode(list.as_bytes(), 3, 3, 16384, CarryRegime::Narrow16, 3)
                .unwrap();
        for r in [
            [F::ZERO, F::ONE],
            [F::ONE, F::ZERO],
            [F::from_i64(13), F::from_i64(-2)],
        ] {
            let eq = build_eq_table_lsb(&r);
            for z in [F::ONE, F::from_i64(3), F::from_i64(128)] {
                let mut dense = F::ZERO;
                for (i, &e) in eq.iter().enumerate() {
                    let diff = |s: usize| F::from_i64(i64::from(original[s][i] - raw[s][i]));
                    dense += e * (diff(0) + z * diff(1));
                }
                assert_eq!(decoded.delta(&r, z), (F::from_i64(128) - z) * dense);
            }
        }
    }

    #[test]
    fn ineligible_windows_keep_all_wide_carries() {
        for col in [
            vec![32768, -98305],
            vec![-32769, 98304],
            vec![32768; LIMIT + 1],
        ] {
            let live = col.len();
            let mut list = PublicCarryCorrections::default();
            let mut raw = vec![col.clone()];
            assert!(!list.split(&mut raw, live, 16384).unwrap());
            assert!(list.as_bytes().is_empty());
            assert_eq!(raw, [col]);
        }
        let mut list = PublicCarryCorrections::default();
        let mut full = [vec![-32769; LIMIT]];
        assert!(list.split(&mut full, LIMIT, 16384).unwrap());
        assert_eq!(list.as_bytes().len(), LIMIT * 4);
        assert!(full[0].iter().all(|&q| q == 32767));
    }

    #[test]
    fn reject_noncanonical_lists_before_transcript_replay() {
        let read =
            |bytes: &[u8], regime| PublicCarryCorrections::decode(bytes, 12, 3, 4096, regime, 3);
        let canonical = [0, SIGN | 1, 10, SIGN | 16, 26u32]
            .map(u32::to_le_bytes)
            .concat();
        assert!(read(&canonical, CarryRegime::Narrow16).is_ok());
        assert!(read(&canonical, CarryRegime::Wide23).is_err());
        assert!(read(&canonical[1..], CarryRegime::Narrow16).is_err());
        for words in [
            vec![3],
            vec![7],
            vec![12],
            vec![32],
            vec![0, SIGN],
            vec![1, 0],
            vec![SIGN | 10, 2],
        ] {
            let bytes = words
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>();
            assert!(read(&bytes, CarryRegime::Narrow16).is_err());
        }
        let too_many = (0..=LIMIT as u32)
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        assert!(PublicCarryCorrections::decode(
            &too_many,
            8192,
            2,
            1024,
            CarryRegime::Narrow16,
            8192
        )
        .is_err());
    }
}
