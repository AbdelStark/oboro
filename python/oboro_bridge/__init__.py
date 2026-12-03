"""Host adapter for the public 16×32 Exact-CQIS projection fixture."""

import ctypes as C
import struct
import threading
import weakref
from array import array
from pathlib import Path
from typing import NamedTuple

from . import _native

__all__ = ["Bridge", "BridgeError", "PublicFixtureSession", "VerifyReport"]


class BridgeError(RuntimeError):
    """A native failure carrying the stable numeric Oboro status."""

    def __init__(self, code: int):
        self.code = code
        super().__init__(f"Oboro status {code}")


def _check(code):
    if code:
        raise BridgeError(code)


class VerifyReport(NamedTuple):
    pq_qrom_bits: float
    verified_queries: int
    proof_bytes: int


def _verify(function, expected_manifest, expected_statement, proof):
    inputs = (expected_manifest, expected_statement, proof)
    if any(type(value) is not bytes for value in inputs):
        raise TypeError("manifest, statement and proof must be immutable bytes")
    report = _native.Report()
    _check(function(expected_manifest, len(expected_manifest), expected_statement,
                    len(expected_statement), proof, len(proof), C.byref(report)))
    return VerifyReport(report.pq_qrom_bits, report.verified_queries, report.proof_bytes)


class Bridge:
    """Load a caller-selected local dynamic library. Each session is explicitly public."""

    def __init__(self, library_path):
        self._lib = _native.load(Path(library_path).resolve(strict=True))

    def open_public_fixture(self, weights, expected_activations, public_io_digest):
        return PublicFixtureSession(self, weights, expected_activations, public_io_digest)

    def verify(self, expected_manifest, expected_statement, proof):
        """Strict verification. The current public projection cannot satisfy this policy."""
        return _verify(self._lib.oboro_verify_obp, expected_manifest, expected_statement, proof)

    def verify_public_fixture(self, expected_manifest, expected_statement, proof):
        """Check the public fixture against independently authenticated expected bytes."""
        return _verify(self._lib.oboro_verify_public_fixture_obp,
                       expected_manifest, expected_statement, proof)


def _release(free, handle):
    if handle.value:
        return free(handle.value)
    return 0


class PublicFixtureSession:
    """One host-validated capture and one cached proof. Use as a context manager."""

    def __init__(self, bridge, weights, expected_activations, public_io_digest):
        w = _native.signed_array(weights, C.c_int8, 512, ((512,), (16, 32)))
        x = _native.signed_array(expected_activations, C.c_int16, 32, ((32,), (1, 32)))
        if type(public_io_digest) is not bytes or len(public_io_digest) != 64:
            raise ValueError("public IO digest must be 64 immutable bytes")
        self._lib = bridge._lib
        self._lock = threading.Lock()
        self._handle = C.c_uint64()
        self._finalizer = weakref.finalize(self, _release, self._lib.oboro_bridge_v1_session_free,
                                           self._handle)
        _check(self._lib.oboro_bridge_v1_session_new(1, w, len(w), x, len(x), public_io_digest,
                                                     64, C.byref(self._handle)))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Release the native session; repeated calls succeed."""
        with self._lock:
            code = self._finalizer()
            self._handle.value = 0
            _check(code)

    def _artifact(self, kind, limit):
        # Called with the session lock held across size discovery and copying.
        copy = self._lib.oboro_bridge_v1_copy_artifact
        needed = C.c_size_t()
        _check(copy(self._handle, kind, None, 0, C.byref(needed)))
        size = needed.value
        if not 0 < size <= limit:
            raise RuntimeError("bridge returned an invalid artifact size")
        output = (C.c_uint8 * size)()
        _check(copy(self._handle, kind, output, size, C.byref(needed)))
        if needed.value != size:
            raise RuntimeError("bridge changed the artifact size during copying")
        return bytes(output)

    def manifest(self):
        with self._lock:
            return self._artifact(1, 2 * 1024 * 1024)

    def statement(self):
        with self._lock:
            return self._artifact(2, 16 * 1024)

    def worker_step(self, activations, logits, served_token):
        """Submit actual host buffers and the chosen token from one public worker step."""
        x = _native.signed_array(activations, C.c_int16, 32, ((32,), (1, 32)))
        y = _native.signed_array(logits, C.c_int64, 16, ((16,), (1, 16)))
        if type(served_token) is not int or not 0 <= served_token < 2**32:
            raise ValueError("served token must be a uint32 integer")
        trace = struct.pack("<4sBBHII32h16qI", b"OBTR", 1, 1, 0, 16, 32, *x, *y, served_token)
        with self._lock:
            _check(self._lib.oboro_bridge_v1_push_layer_trace(self._handle, trace, len(trace)))

    def forward_hook(self, module, inputs, output):
        """PyTorch forward hook for a public projection returning (int64 logits, served token)."""
        import torch

        if not isinstance(inputs, tuple) or len(inputs) != 1:
            raise ValueError("expected one activation tensor")
        if not isinstance(output, tuple) or len(output) != 2:
            raise ValueError("expected a (logits, served token) result")
        x, (y, token) = inputs[0], output
        if isinstance(token, torch.Tensor):
            if token.dtype not in (torch.int32, torch.int64) or tuple(token.shape) != ():
                raise TypeError("expected a scalar integer token")
            token = token.detach().cpu().item()

        def host(tensor, dtype, width, typecode):
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
                raise TypeError("unexpected projection tensor dtype")
            if tuple(tensor.shape) not in ((width,), (1, width)) or tensor.layout != torch.strided:
                raise ValueError("unexpected projection tensor shape or layout")
            return array(typecode, tensor.detach().cpu().reshape(width).tolist())

        self.worker_step(host(x, torch.int16, 32, "h"), host(y, torch.int64, 16, "q"), token)

    def prove(self):
        """Return the self-verified proof bytes, reusing an existing proof on repeat calls."""
        with self._lock:
            _check(self._lib.oboro_bridge_v1_prove_batch(self._handle))
            return self._artifact(3, 32 * 1024 * 1024)
