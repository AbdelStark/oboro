use crate::IrError;
use oboro_core::{ExtensionField, M31};

/// Additive cubic contribution of one public Boolean flag column in an existing
/// parallel gate sumcheck. Coordinates are least significant first. Padded
/// positions hold zero. The outer prover supplies and binds every round challenge.
pub struct PublicBooleanGate<F: ExtensionField> {
    tau: Vec<F>,
    values: Vec<F>,
    round: usize,
    fixed_eq: F,
}

fn bit_eq<F: ExtensionField>(a: F, b: F) -> F {
    a * b + (F::ONE - a) * (F::ONE - b)
}

impl<F: ExtensionField> PublicBooleanGate<F> {
    pub fn new(bits: &[M31], tau: &[F]) -> Result<Self, IrError> {
        if tau.len() > 30 || bits.len() > (1usize << tau.len()) {
            return Err(IrError::InvalidCqis {
                reason: "boolean gate outside the registered cube",
            });
        }
        Ok(Self {
            tau: tau.into(),
            values: bits.iter().copied().map(F::from_m31).collect(),
            round: 0,
            fixed_eq: F::ONE,
        })
    }
    /// Return g(0)..g(3) for addition to the outer prover's round evaluations.
    pub fn round_evaluations(&self) -> Result<[F; 4], IrError> {
        let target = *self.tau.get(self.round).ok_or(IrError::InvalidCqis {
            reason: "boolean gate rounds already complete",
        })?;
        let mut sums = [F::ZERO; 4];
        for (row, pair) in self.values.chunks(2).enumerate() {
            let a = pair[0];
            let b = pair.get(1).copied().unwrap_or(F::ZERO);
            let mut eq = self.fixed_eq;
            for (bit, &t) in self.tau[self.round + 1..].iter().enumerate() {
                eq *= if row & (1usize << bit) != 0 {
                    t
                } else {
                    F::ONE - t
                };
            }
            for (i, sum) in sums.iter_mut().enumerate() {
                let x = F::from_i64(i as i64);
                let value = a + (b - a) * x;
                *sum += eq * bit_eq(target, x) * value * (value - F::ONE);
            }
        }
        Ok(sums)
    }
    /// Apply the challenge already issued by the outer parallel gate sumcheck.
    pub fn fold(&mut self, r: F) -> Result<(), IrError> {
        let t = *self.tau.get(self.round).ok_or(IrError::InvalidCqis {
            reason: "boolean gate rounds already complete",
        })?;
        for i in 0..self.values.len().div_ceil(2) {
            let a = self.values[2 * i];
            let b = self.values.get(2 * i + 1).copied().unwrap_or(F::ZERO);
            self.values[i] = a + (b - a) * r;
        }
        self.values.truncate(self.values.len().div_ceil(2));
        self.fixed_eq *= bit_eq(t, r);
        self.round += 1;
        Ok(())
    }
    pub fn terminal(&self) -> Result<F, IrError> {
        if self.round != self.tau.len() {
            return Err(IrError::InvalidCqis {
                reason: "unfinished boolean gate rounds",
            });
        }
        let b = self.values.first().copied().unwrap_or(F::ZERO);
        Ok(self.fixed_eq * b * (b - F::ONE))
    }
}
