//! Compact Stage A unified sumcheck with one context-owned allocation.
//! Only the L_base buckets, cubic triples and terminal oracle cross back.

use crate::{CudaDevice, DeviceError};
use oboro_core::{Ext16M31 as F, Redacted, M31};

// Aligned with enum unified_op in resident_unified.h.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub(crate) enum UnifiedOp {
    Build,
    Round,
    Fold,
    Terminal,
}

/// One descent over a public rounding witness. The transcript lives on the host.
pub struct ResidentUnified<'a> {
    device: &'a CudaDevice,
    slot: Option<usize>,
    // log2(padded rows), live rows, u_limbs, depth, committed column count.
    shape: [u32; 5],
    round: u32,
    next: Option<UnifiedOp>,
    v_l: F,
}

fn field(words: [u32; 16]) -> F {
    // The driver already rejected any noncanonical output before unlocking.
    F::from_m31_limbs(words.map(M31::new))
}

impl CudaDevice {
    /// Build Eq tables and the Stage A oracle in HBM. The column order is
    /// [d_top, aux, d_limbs, q_lo, optional q_hi]. The controls concatenate
    /// r, tau, z powers, column coefficients in device order and the bias.
    /// Each packed cell consists of two little-endian words
    /// [l_start|digits, u_top|mode|m_top].
    pub fn cc_unified_session(
        &self,
        cells: &[[u32; 2]],
        columns: &[&[M31]],
        params: &[F],
        depth: usize,
        u: usize,
    ) -> Result<ResidentUnified<'_>, DeviceError> {
        if !(2..=1 << 25).contains(&cells.len())
            || !(2..=79).contains(&depth)
            || u > (depth - 1) / 2
            || columns.len() > 197
        {
            return Err(DeviceError::Shape);
        }
        let d = cells.len().next_power_of_two().ilog2() as usize;
        let z = 2 * d;
        let linear = z + depth;
        if columns.len() < 2
            || params.len() != linear + columns.len() + 1
            || params[z] != F::ONE
            || params[linear] != F::ZERO
            || params[linear + 1] != F::ZERO
        {
            return Err(DeviceError::Shape);
        }
        let mut session = ResidentUnified {
            device: self,
            slot: None,
            shape: [
                d as u32,
                cells.len() as u32,
                u as u32,
                depth as u32,
                columns.len() as u32,
            ],
            round: 0,
            next: Some(UnifiedOp::Build),
            v_l: F::ZERO,
        };
        let mut raw = Redacted::new([[0u32; 16]; 79]);
        let buckets = &mut raw.expose_secret_mut()[..depth];
        session.step(UnifiedOp::Build, cells, columns, params, buckets)?;
        session.v_l = buckets
            .iter()
            .zip(&params[z..linear])
            .fold(F::ZERO, |acc, (&words, &power)| acc + field(words) * power);
        session.next = Some(UnifiedOp::Round);
        Ok(session)
    }
}

impl ResidentUnified<'_> {
    fn close(&mut self) -> Result<(), DeviceError> {
        if let Some(slot) = self.slot.take() {
            #[cfg(oboro_hopper_image)]
            self.device.driver.release_resident(slot)?;
            #[cfg(not(oboro_hopper_image))]
            let _ = slot;
        }
        Ok(())
    }

    fn step(
        &mut self,
        op: UnifiedOp,
        cells: &[[u32; 2]],
        columns: &[&[M31]],
        params: &[F],
        out: &mut [[u32; 16]],
    ) -> Result<(), DeviceError> {
        if self.next != Some(op) {
            return Err(DeviceError::Shape);
        }
        #[cfg(oboro_hopper_image)]
        {
            if let Err(e) = self.device.driver.unified_step(
                &mut self.slot,
                &self.shape,
                self.round,
                op,
                cells,
                columns,
                params,
                out,
            ) {
                self.next = None;
                let cleanup = self.close();
                if e != DeviceError::ContextStateUncertain {
                    cleanup?;
                }
                return Err(e);
            }
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (self.device, cells, columns, params, out);
            Err(DeviceError::Unavailable)
        }
    }

    /// The public lower-bound evaluation.
    pub fn v_l(&self) -> F {
        self.v_l
    }

    /// Five triples in the existing unified cubic kernel order.
    pub fn round(&mut self) -> Result<[[F; 3]; 5], DeviceError> {
        let mut raw = Redacted::new([[0u32; 16]; 15]);
        self.step(UnifiedOp::Round, &[], &[], &[], raw.expose_secret_mut())?;
        self.next = Some(UnifiedOp::Fold);
        Ok(core::array::from_fn(|i| {
            core::array::from_fn(|j| field(raw.expose_secret()[3 * i + j]))
        }))
    }

    /// Bind one coordinate of all tables to the same challenge.
    pub fn fold(&mut self, r: F) -> Result<(), DeviceError> {
        self.step(UnifiedOp::Fold, &[], &[], &[r], &mut [])?;
        self.round += 1;
        self.next = Some(if self.round == self.shape[0] {
            UnifiedOp::Terminal
        } else {
            UnifiedOp::Round
        });
        Ok(())
    }

    /// Consume the final Ext16 tables after successful device erasure.
    pub fn terminal(&mut self) -> Result<Vec<F>, DeviceError> {
        let count = 8 + 2 * self.shape[2] as usize;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| DeviceError::Allocation)?;
        let mut raw = Redacted::new([[0u32; 16]; 86]);
        let result = &mut raw.expose_secret_mut()[..count];
        self.step(UnifiedOp::Terminal, &[], &[], &[], result)?;
        self.next = None;
        self.close()?;
        out.extend(result.iter().copied().map(field));
        Ok(out)
    }
}

impl Drop for ResidentUnified<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
