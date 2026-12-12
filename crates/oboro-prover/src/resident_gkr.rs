//! RFC-0015 unweighted range proofs. The device holds the fraction tree and
//! folding tables. Only the Rust prover owns the transcript and proof messages.

use oboro_core::{ChallengePhase, Ext16M31 as F, Transcript512, M31};
use oboro_cuda::{CarryCollapseGkrSession, CudaError, GpuKernelBackend};
use oboro_ir::native_fp::carry_collapse::{
    eval_cubic, eval_eq_point, FractionLayerProof, FractionPair, HostRangeProver,
    RangeLookupGkrProof, RangeProver, MAX_LOOKUP_PARTITION_SIZE,
};
use oboro_ir::IrError;

// Keep small trees on the host to avoid a device handshake for every round.
// This is a dispatch policy, independent of the witness and transcript.
const MIN_RESIDENT_QUERIES: usize = 1 << 12;

/// Prove a range lookup with a resident backend when available. Once a session
/// is requested, only an explicit `Ok(None)` permits host fallback.
pub struct BackendRangeProver<'a>(pub &'a dyn GpuKernelBackend);

impl RangeProver for BackendRangeProver<'_> {
    fn prove_range(
        &self,
        tr: &mut Transcript512,
        label: &[u8],
        queries: &[M31],
        live_len: usize,
        alpha: F,
    ) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
        let len = queries.len();
        if !(MIN_RESIDENT_QUERIES..=MAX_LOOKUP_PARTITION_SIZE).contains(&len)
            || !len.is_power_of_two()
        {
            return HostRangeProver.prove_range(tr, label, queries, live_len, alpha);
        }
        if !(1..=len).contains(&live_len) || queries[live_len..].iter().any(|&v| v != M31::ZERO) {
            return Err(invalid("invalid padded range queries"));
        }
        let Some(mut session) = self
            .0
            .carry_collapse_gkr_session(queries, alpha)
            .map_err(device_error)?
        else {
            return HostRangeProver.prove_range(tr, label, queries, live_len, alpha);
        };
        prove_resident(tr, label, len.ilog2() as usize, session.as_mut())
    }
}

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidLookup { reason }
}

fn device_error(error: CudaError) -> IrError {
    invalid(match error {
        CudaError::InvalidKernelShape { reason } | CudaError::KernelLaunchFailed { reason } => {
            reason
        }
        CudaError::HbmBudgetExceeded { .. } => "resident GKR exceeds the HBM budget",
        CudaError::AllocationFailed => "resident GKR allocation failed",
        CudaError::HostDmaTransferFailed => "resident GKR transfer failed",
        _ => "resident GKR session failed",
    })
}

fn absorb<const N: usize>(
    tr: &mut Transcript512,
    label: &[u8],
    values: [F; N],
) -> Result<(), IrError> {
    tr.absorb_bytes(label, values.map(F::to_le_bytes).as_flattened())?;
    Ok(())
}

fn prove_resident(
    tr: &mut Transcript512,
    label: &[u8],
    depth: usize,
    session: &mut dyn CarryCollapseGkrSession,
) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
    let (num, den) = session.root();
    if den == F::ZERO {
        return Err(invalid("zero range lookup root denominator"));
    }
    let root = FractionPair { num, den };
    absorb(tr, label, [num, den])?;
    let mut parent = root;
    let mut layers = Vec::with_capacity(depth);
    let mut point_lsb = Vec::with_capacity(depth);
    let mut next = Vec::with_capacity(depth);

    for d in 0..depth {
        let mut rounds = Vec::with_capacity(d);
        next.clear();
        let terminal = if d == 0 {
            None
        } else {
            absorb(tr, b"rfc0015-gkr-parent", [parent.num, parent.den])?;
            let eta = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
            session.begin_layer(&point_lsb, eta).map_err(device_error)?;
            let mut claim = parent.combine(eta);
            for _ in 0..d {
                let [m0, m2, m3] = session.round().map_err(device_error)?;
                let msg = [m0, claim - m0, m2, m3];
                absorb(tr, b"rfc0015-gkr-cubic", msg)?;
                let r = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                session.fold(r).map_err(device_error)?;
                claim = eval_cubic(msg, r);
                rounds.push(msg);
                next.push(r);
            }
            Some((eta, claim))
        };

        let [left, right] = session
            .children()
            .map_err(device_error)?
            .map(|(num, den)| FractionPair { num, den });
        let joined = left.join(right);
        if let Some((eta, claim)) = terminal {
            if claim != eval_eq_point(&point_lsb, &next) * joined.combine(eta) {
                return Err(invalid("fraction GKR terminal gate mismatch"));
            }
        } else if joined != root {
            return Err(invalid("fraction tree root join mismatch"));
        }
        // The verifier independently checks the mixed denominator against the
        // committed columns. Re-evaluating the query MLE here would rescan N rows.
        if d + 1 == depth && (left.num != F::ONE || right.num != F::ONE) {
            return Err(invalid(
                "unweighted fraction leaves must have unit numerators",
            ));
        }
        absorb(
            tr,
            b"rfc0015-gkr-children",
            [left.num, left.den, right.num, right.den],
        )?;
        let branch = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-branch")?;
        parent = left.mix(right, branch);
        next.insert(0, branch);
        core::mem::swap(&mut point_lsb, &mut next);
        layers.push(FractionLayerProof {
            rounds,
            children: [left, right],
        });
    }
    Ok((RangeLookupGkrProof { root, layers }, point_lsb))
}

#[cfg(test)]
mod tests;
