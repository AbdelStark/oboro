//! C ABI for the single-matrix public fixture. See the generated C header for
//! the pointer, ownership and assurance contracts of the foreign entry points.
#![deny(unsafe_op_in_unsafe_fn)]

mod backend;
mod registry;

use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{ptr, slice};

use oboro::prover::bridge::obtr::{COLS, ROWS, TRACE_BYTES};
use oboro::{ErrorCode, VerifyPolicy};

pub type SessionHandle = u64;

pub const OBORO_MODE_STRICT: u32 = 0;
pub const OBORO_MODE_PUBLIC_FIXTURE: u32 = 1;
pub const OBORO_ARTIFACT_MANIFEST: u32 = 1;
pub const OBORO_ARTIFACT_STATEMENT: u32 = 2;
pub const OBORO_ARTIFACT_PROOF: u32 = 3;

#[repr(C)]
#[derive(Default)]
pub struct OboroVerifyReport {
    pub pq_qrom_bits: f64,
    pub verified_queries: u64,
    pub proof_bytes: u64,
}

fn boundary(call: impl FnOnce() -> Result<(), ErrorCode>) -> i32 {
    match catch_unwind(AssertUnwindSafe(call)) {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => code.numeric_code() as i32,
        Err(_) => ErrorCode::FFI_005.numeric_code() as i32,
    }
}

// Checks representability, alignment, and nullness. Only the caller can
// guarantee allocation extent, initialization, lifetime and non-aliasing.
fn check_range<T>(ptr: *const T, count: usize) -> Result<(), ErrorCode> {
    if count == 0 {
        return Ok(());
    }
    let bytes = count
        .checked_mul(size_of::<T>())
        .ok_or(ErrorCode::FFI_001)?;
    if ptr.is_null()
        || (ptr as usize) % align_of::<T>() != 0
        || bytes > isize::MAX as usize
        || (ptr as usize).checked_add(bytes).is_none()
    {
        return Err(ErrorCode::FFI_001);
    }
    Ok(())
}

unsafe fn input<'a, T>(ptr: *const T, count: usize) -> Result<&'a [T], ErrorCode> {
    if count == 0 {
        return Ok(&[]);
    }
    check_range(ptr, count)?;
    // SAFETY: the foreign caller guarantees one initialized, readable, stable
    // allocation for the extent and lifetime of this call.
    Ok(unsafe { slice::from_raw_parts(ptr, count) })
}

/// Open a session for one independently authorized public projection.
///
/// # Safety
/// Supply readable, initialized arrays of the stated element counts. The
/// writable handle is exclusive and all buffers stay valid throughout the call.
#[no_mangle]
pub unsafe extern "C" fn oboro_bridge_v1_session_new(
    mode: u32,
    weights: *const i8,
    nweights: usize,
    activations: *const i16,
    nacts: usize,
    io_digest: *const u8,
    digest_len: usize,
    out_handle: *mut SessionHandle,
) -> i32 {
    boundary(|| {
        check_range(out_handle, 1)?;
        // SAFETY: out_handle is caller-owned, writable and exclusive.
        unsafe { out_handle.write(0) };
        if (nweights, nacts, digest_len) != (ROWS * COLS, COLS, 64) {
            return Err(ErrorCode::FFI_001);
        }
        // SAFETY: each input satisfies the documented allocation contract.
        let (weights, activations, digest) = unsafe {
            (
                input(weights, nweights)?,
                input(activations, nacts)?,
                input(io_digest, digest_len)?,
            )
        };
        match mode {
            OBORO_MODE_STRICT => return Err(ErrorCode::VRFY_013),
            OBORO_MODE_PUBLIC_FIXTURE => {}
            _ => return Err(ErrorCode::FFI_001),
        }
        let digest = digest.try_into().map_err(|_| ErrorCode::FFI_001)?;
        let handle =
            registry::sessions().create(|| backend::Session::new(weights, activations, digest))?;
        // SAFETY: the caller keeps the exclusive output alive until return.
        unsafe { out_handle.write(handle) };
        Ok(())
    })
}

/// Check one canonical 212-byte OBTR record against the registered public inputs.
///
/// # Safety
/// trace must be initialized and readable for trace_len bytes during this call.
#[no_mangle]
pub unsafe extern "C" fn oboro_bridge_v1_push_layer_trace(
    handle: SessionHandle,
    trace: *const u8,
    trace_len: usize,
) -> i32 {
    boundary(|| {
        if trace_len != TRACE_BYTES {
            return Err(ErrorCode::FFI_001);
        }
        // SAFETY: the caller lends readable trace bytes for this call.
        let trace = unsafe { input(trace, trace_len)? };
        registry::sessions().with(handle, |session| session.push(trace))
    })
}

/// Prove the checked public fixture and cache the result.
#[no_mangle]
pub extern "C" fn oboro_bridge_v1_prove_batch(handle: SessionHandle) -> i32 {
    boundary(|| registry::sessions().with(handle, backend::Session::prove))
}

/// Read an immutable session artifact. A null destination with zero capacity
/// queries its size. A short destination receives zero bytes.
///
/// # Safety
/// needed must be exclusively writable for one usize. buf, when non-null,
/// must be exclusively writable for cap bytes and disjoint from needed.
#[no_mangle]
pub unsafe extern "C" fn oboro_bridge_v1_copy_artifact(
    handle: SessionHandle,
    kind: u32,
    buf: *mut u8,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    boundary(|| {
        check_range(needed, 1)?;
        // SAFETY: needed satisfies the writable output contract.
        unsafe { needed.write(0) };
        check_range(buf, cap)?;
        registry::sessions().with(handle, |session| {
            let bytes = match kind {
                OBORO_ARTIFACT_MANIFEST => session.manifest(),
                OBORO_ARTIFACT_STATEMENT => session.statement(),
                OBORO_ARTIFACT_PROOF => session.proof()?,
                _ => return Err(ErrorCode::FFI_001),
            };
            // SAFETY: needed stays live and is disjoint from the destination.
            unsafe { needed.write(bytes.len()) };
            if buf.is_null() {
                return Ok(());
            }
            if cap < bytes.len() {
                return Err(ErrorCode::FFI_004);
            }
            // SAFETY: the foreign destination has sufficient exclusive storage.
            // Session-owned bytes are never exposed to the caller by reference.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len()) };
            Ok(())
        })
    })
}

/// Wait for any active operation and release this session.
#[no_mangle]
pub extern "C" fn oboro_bridge_v1_session_free(handle: SessionHandle) -> i32 {
    boundary(|| registry::sessions().free(handle))
}

struct VerifyInputs {
    manifest: (*const u8, usize),
    statement: (*const u8, usize),
    proof: (*const u8, usize),
}

unsafe fn verify(
    inputs: VerifyInputs,
    report: *mut OboroVerifyReport,
    public: bool,
) -> Result<(), ErrorCode> {
    check_range(report, 1)?;
    // SAFETY: the caller owns this exclusive output for the whole call.
    unsafe { report.write(OboroVerifyReport::default()) };
    let policy = VerifyPolicy::strict_v1();
    if inputs.manifest.1 > policy.max_obm_bytes
        || inputs.statement.1 > oboro::verifier::MAX_STATEMENT_JSON_BYTES
        || inputs.proof.1 > policy.max_obp_bytes
    {
        return Err(ErrorCode::WIRE_011);
    }
    // SAFETY: the verifier entry points require stable, readable input buffers.
    let verified = unsafe {
        backend::verify(
            input(inputs.manifest.0, inputs.manifest.1)?,
            input(inputs.statement.0, inputs.statement.1)?,
            input(inputs.proof.0, inputs.proof.1)?,
            public,
        )?
    };
    let result = OboroVerifyReport {
        pq_qrom_bits: verified.pq_qrom_bits,
        verified_queries: u64::try_from(verified.verified_queries)
            .map_err(|_| ErrorCode::FFI_005)?,
        proof_bytes: u64::try_from(verified.proof_bytes).map_err(|_| ErrorCode::FFI_005)?,
    };
    // SAFETY: the caller keeps the output exclusively writable until return.
    unsafe { report.write(result) };
    Ok(())
}

/// Request strict verification using independently authenticated public inputs.
///
/// # Safety
/// The aligned, exclusively writable report is disjoint from the inputs.
/// If all lengths are within their caps, nonempty input spans must provide
/// initialized, readable bytes. Oversize lengths are rejected before any input
/// pointer is used. A null pointer with positive length is rejected.
#[no_mangle]
pub unsafe extern "C" fn oboro_verify_obp(
    obm: *const u8,
    obm_len: usize,
    stmt_json: *const u8,
    stmt_len: usize,
    obp: *const u8,
    obp_len: usize,
    out_report: *mut OboroVerifyReport,
) -> i32 {
    // SAFETY: all foreign buffers meet this entry point's documented contract.
    boundary(|| unsafe {
        verify(
            VerifyInputs {
                manifest: (obm, obm_len),
                statement: (stmt_json, stmt_len),
                proof: (obp, obp_len),
            },
            out_report,
            false,
        )
    })
}

/// Verify only the public single-matrix fixture. The numerical report describes
/// its public arithmetic and sampled openings.
///
/// # Safety
/// The input and output buffers obey the same contract as oboro_verify_obp.
#[no_mangle]
pub unsafe extern "C" fn oboro_verify_public_fixture_obp(
    obm: *const u8,
    obm_len: usize,
    stmt_json: *const u8,
    stmt_len: usize,
    obp: *const u8,
    obp_len: usize,
    out_report: *mut OboroVerifyReport,
) -> i32 {
    // SAFETY: all foreign buffers meet this entry point's documented contract.
    boundary(|| unsafe {
        verify(
            VerifyInputs {
                manifest: (obm, obm_len),
                statement: (stmt_json, stmt_len),
                proof: (obp, obp_len),
            },
            out_report,
            true,
        )
    })
}

#[cfg(test)]
mod tests;
