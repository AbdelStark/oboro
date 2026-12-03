//! In-process capture of one greedy output projection per authorized request position.
//! The caller supplies the matrix and inputs independently of the serving bridge.
//! Successful validation checks the listed projection arithmetic and served choices.

use core::fmt;

use crate::ProverError;
use oboro_core::ArithmeticProfile;
use oboro_zeroize::zeroize_with;

mod exact;
pub mod native;
pub mod obtr;
pub use exact::ExactRequestTrace;
pub use native::{NativeOperand, NativeProjection, NativeRequestTrace};

/// Largest matrix dimensions supported by this host projection checker.
pub const MAX_PROJECTION_ROWS: usize = 1 << 20;
pub const MAX_PROJECTION_COLS: usize = oboro_ir::native_fp::MAX_NATIVE_DOT_LEN;
pub const MAX_PROJECTION_REQUESTS: usize = 64;

pub enum ProjectionSource<'a> {
    /// Row-major signed 8-bit weights; one row per possible output.
    ExactCqis {
        rows: usize,
        cols: usize,
        weights: &'a [i8],
    },
    NativeFp(NativeProjection<'a>),
}

pub enum ExpectedInput<'a> {
    ExactCqis(&'a [i16]),
    NativeFp(&'a NativeOperand),
}

/// Request identifier and prediction position in the independently supplied schedule.
pub struct ExpectedRequest<'a> {
    pub request_id: u64,
    pub position: u32,
    pub input: ExpectedInput<'a>,
}

/// Trusted configuration for this comparison. The caller owns its borrowed inputs.
pub struct ExpectedProjection<'a> {
    pub profile: ArithmeticProfile,
    pub source: ProjectionSource<'a>,
    pub requests: &'a [ExpectedRequest<'a>],
}

/// Owning capture of activation and served-output buffers for one projection.
pub enum ProfileStepTrace {
    ExactCqis(ExactRequestTrace),
    NativeFp(NativeRequestTrace),
}

pub struct CapturedRequest {
    pub request_id: u64,
    pub position: u32,
    pub trace: ProfileStepTrace,
}

impl Drop for CapturedRequest {
    fn drop(&mut self) {
        zeroize_with(core::slice::from_mut(&mut self.request_id), 0);
        zeroize_with(core::slice::from_mut(&mut self.position), 0);
    }
}

pub struct CapturedStepBundle {
    pub profile: ArithmeticProfile,
    pub requests: Vec<CapturedRequest>,
}

// Keep request identities, sizes and raw operands out of both Debug formats.
macro_rules! redacted_debug {
    ($($kind:ident),+) => { $(
        impl fmt::Debug for $kind {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(concat!(stringify!($kind), " { <redacted> }"))
            }
        }
    )+ };
}
redacted_debug!(CapturedStepBundle, CapturedRequest, ProfileStepTrace);

/// Supplies a capture from the serving process. Implementations and their
/// returned data are untrusted; [`capture_projection_batch`] applies the guard.
pub trait ServingTraceBridge: Send + Sync {
    fn capture(&self) -> Result<CapturedStepBundle, ProverError>;
}

impl<F> ServingTraceBridge for F
where
    F: Fn() -> Result<CapturedStepBundle, ProverError> + Send + Sync,
{
    fn capture(&self) -> Result<CapturedStepBundle, ProverError> {
        self()
    }
}

/// Captures an in-process batch and returns it only after successful validation.
/// The application must keep its authorized source and schedule independent of
/// the provider. Changing the returned data requires revalidation. Registration
/// and inference proofs are separate operations.
pub fn capture_projection_batch(
    provider: &(impl ServingTraceBridge + ?Sized),
    expected: &ExpectedProjection<'_>,
) -> Result<CapturedStepBundle, ProverError> {
    let captured = provider.capture()?;
    validate_projection_batch(expected, &captured)?;
    Ok(captured)
}

/// Checks the complete ordered request list and every row of each captured output.
pub fn validate_projection_batch(
    expected: &ExpectedProjection<'_>,
    captured: &CapturedStepBundle,
) -> Result<(), ProverError> {
    use ArithmeticProfile::*;
    if expected.profile != captured.profile
        || !(1..=MAX_PROJECTION_REQUESTS).contains(&expected.requests.len())
        || expected.requests.len() != captured.requests.len()
    {
        return Err(ProverError::ServingDriftDetected);
    }
    let (rows, cols) = match (&expected.source, expected.profile) {
        (
            ProjectionSource::ExactCqis {
                rows,
                cols,
                weights,
            },
            ExactCqis12M31WorldB | ExactCqis16M31Td,
        ) if rows.checked_mul(*cols) == Some(weights.len()) => (*rows, *cols),
        (ProjectionSource::NativeFp(source), NativeBf16Ziv | NativeFp8Ziv | NativeMxfp4Ziv) => {
            (source.rows, source.cols)
        }
        _ => return Err(ProverError::ServingDriftDetected),
    };
    if !(1..=MAX_PROJECTION_ROWS).contains(&rows)
        || !(1..=MAX_PROJECTION_COLS).contains(&cols)
        || rows.checked_mul(cols).is_none()
    {
        return Err(ProverError::ServingDriftDetected);
    }
    for (i, (request, observed)) in expected.requests.iter().zip(&captured.requests).enumerate() {
        let key = (request.request_id, request.position);
        if (observed.request_id, observed.position) != key
            || expected.requests[..i]
                .iter()
                .any(|r| (r.request_id, r.position) == key)
        {
            return Err(ProverError::ServingDriftDetected);
        }
    }
    for (request, observed) in expected.requests.iter().zip(&captured.requests) {
        match (&expected.source, &request.input, &observed.trace) {
            (
                ProjectionSource::ExactCqis { weights, .. },
                ExpectedInput::ExactCqis(input),
                ProfileStepTrace::ExactCqis(trace),
            ) => exact::check_request(rows, cols, weights, input, trace)?,
            (
                ProjectionSource::NativeFp(source),
                ExpectedInput::NativeFp(input),
                ProfileStepTrace::NativeFp(trace),
            ) => native::check_request(expected.profile, source, input, trace)?,
            _ => return Err(ProverError::ServingDriftDetected),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
