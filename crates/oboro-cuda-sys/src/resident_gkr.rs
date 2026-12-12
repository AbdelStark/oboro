//! A checked resident GKR descent. None of the transitions owns or squeezes
//! a transcript. Only root, cubic messages and endpoint fractions leave HBM.

use crate::{CudaDevice, DeviceError};
use oboro_core::{Ext16M31 as F, Redacted, M31};

// Aligned with enum gkr_op in resident_gkr.h.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub(crate) enum Op {
    Build,
    Begin,
    Round,
    Fold,
    Children,
    #[cfg(oboro_hopper_image)]
    Release,
}

#[derive(PartialEq)]
enum Phase {
    Layer,
    Message,
    Fold,
    Children,
    Done,
}

/// Single-use descent, with a private allocation owned by its CUDA context.
/// Context locks are released before returning to the transcript owner.
pub struct ResidentGkr<'a> {
    device: &'a CudaDevice,
    slot: Option<usize>,
    n: u32,
    layer: u32,
    round: u32,
    phase: Phase,
    alpha: F,
    eta: F,
    root: Redacted<[F; 2]>,
    // At N=2 there is no internal child level on the device.
    two_den: Redacted<[F; 2]>,
}

impl CudaDevice {
    /// Build all internal fractions with one canonical M31 query upload.
    pub fn cc_gkr_session(
        &self,
        queries: &[M31],
        alpha: F,
    ) -> Result<ResidentGkr<'_>, DeviceError> {
        let n = queries.len();
        if !(2..=1 << 27).contains(&n) || !n.is_power_of_two() {
            return Err(DeviceError::Shape);
        }
        let mut session = ResidentGkr {
            device: self,
            slot: None,
            n: n as u32,
            layer: 0,
            round: 0,
            phase: Phase::Children,
            alpha,
            eta: F::ZERO,
            root: Redacted::new([F::ZERO; 2]),
            two_den: Redacted::new(if n == 2 {
                [
                    alpha - F::from_m31(queries[0]),
                    alpha - F::from_m31(queries[1]),
                ]
            } else {
                [F::ZERO; 2]
            }),
        };
        session.root = Redacted::new(session.step(Op::Build, queries, &[alpha, alpha * alpha])?);
        Ok(session)
    }
}

impl ResidentGkr<'_> {
    fn step<const N: usize>(
        &mut self,
        op: Op,
        queries: &[M31],
        input: &[F],
    ) -> Result<[F; N], DeviceError> {
        #[cfg(oboro_hopper_image)]
        {
            let shape = [self.n, self.layer, self.round];
            match self
                .device
                .driver
                .gkr_step(&mut self.slot, shape, op, queries, input)
            {
                Ok(out) => Ok(out),
                Err(e) => {
                    self.phase = Phase::Done;
                    let cleanup = self.close();
                    if e != DeviceError::ContextStateUncertain {
                        cleanup?;
                    }
                    Err(e)
                }
            }
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (self.device, op, queries, input);
            Err(DeviceError::Unavailable)
        }
    }

    fn close(&mut self) -> Result<(), DeviceError> {
        if let Some(slot) = self.slot.take() {
            #[cfg(oboro_hopper_image)]
            self.device.driver.release_gkr(slot)?;
            #[cfg(not(oboro_hopper_image))]
            let _ = slot;
        }
        Ok(())
    }

    fn leaf(&self) -> bool {
        (2u32 << self.layer) == self.n
    }

    /// The root numerator and denominator.
    pub fn root(&self) -> (F, F) {
        (*self.root.expose_secret()).into()
    }

    /// Initialize a nontrivial layer's equality table and child state.
    pub fn begin_layer(&mut self, point_lsb: &[F], eta: F) -> Result<(), DeviceError> {
        if self.phase != Phase::Layer || point_lsb.len() != self.layer as usize {
            return Err(DeviceError::Shape);
        }
        let mut params = Redacted::new([F::ZERO; 27]);
        let input = &mut params.expose_secret_mut()[..=point_lsb.len()];
        input[..point_lsb.len()].copy_from_slice(point_lsb);
        input[point_lsb.len()] = eta;
        self.step::<0>(Op::Begin, &[], input)?;
        self.eta = eta;
        self.phase = Phase::Message;
        Ok(())
    }

    /// Return the cubic evaluations at 0, 2 and 3.
    pub fn round(&mut self) -> Result<[F; 3], DeviceError> {
        if self.phase != Phase::Message {
            return Err(DeviceError::Shape);
        }
        let msg = if self.leaf() && self.round == 0 {
            let a = self.alpha;
            let ea = self.eta * a;
            self.step(Op::Round, &[], &[a + a + ea * a, F::ONE + ea, self.eta])?
        } else {
            self.step(Op::Round, &[], &[])?
        };
        self.phase = Phase::Fold;
        Ok(msg)
    }

    /// Bind one more low coordinate to the transcript challenge.
    pub fn fold(&mut self, r: F) -> Result<(), DeviceError> {
        if self.phase != Phase::Fold {
            return Err(DeviceError::Shape);
        }
        if self.leaf() && self.round == 0 {
            let (a, eta) = (self.alpha, self.eta);
            self.step::<0>(Op::Fold, &[], &[a, r, eta, F::ONE + eta * a, eta * r])?;
        } else {
            self.step::<0>(Op::Fold, &[], &[r])?;
        }
        self.round += 1;
        self.phase = if self.round == self.layer {
            Phase::Children
        } else {
            Phase::Message
        };
        Ok(())
    }

    /// Consume both child fractions. The final call also checks that the
    /// entire device allocation was wiped and released before returning.
    pub fn children(&mut self) -> Result<[(F, F); 2], DeviceError> {
        if self.phase != Phase::Children {
            return Err(DeviceError::Shape);
        }
        let children = if self.leaf() {
            let [ld, rd] = if self.n == 2 {
                *self.two_den.expose_secret()
            } else {
                self.step(Op::Children, &[], &[])?
            };
            self.phase = Phase::Done;
            self.close()?;
            [(F::ONE, ld), (F::ONE, rd)]
        } else {
            let [ln, ld, x, y] = self.step(Op::Children, &[], &[])?;
            let right = if self.layer == 0 {
                (x, y)
            } else {
                (y - self.eta * x, x)
            };
            self.layer += 1;
            self.round = 0;
            self.phase = Phase::Layer;
            [(ln, ld), right]
        };
        Ok(children)
    }
}

impl Drop for ResidentGkr<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
