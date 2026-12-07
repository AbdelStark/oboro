"""Numerical execution of the single-rounded BF16 linear operator for the fidelity study."""

import ctypes
import functools
import os

import numpy as np
from canonical_ops import F64, FINITE, round_bf16, round_dot_integer


def quantize_rows(raw):
    """Use the smallest power-of-two scale covering each whole row at ±127."""
    values = F64[raw]
    largest = np.max(np.abs(values), axis=-1, keepdims=True)
    _, exp = np.frexp(largest)
    shift = exp - 7
    shift += largest > np.ldexp(127.0, shift)
    shift = np.where(largest == 0, 0, shift)
    integers = np.rint(np.ldexp(values, -shift)).astype(np.int16)
    if np.any(np.abs(integers) > 127):
        raise ArithmeticError("dyadic quantization outside signed symmetric INT8")
    return round_bf16(np.ldexp(integers.astype(np.float64), shift))


def signed_mantissa_exponent(words):
    mag = words & 0x7FFF
    exp = (mag >> 7).astype(np.int32)
    frac = (mag & 127).astype(np.int32)
    mant = frac + 128 * (exp > 0)
    return np.where(words >= 0x8000, -mant, mant), np.maximum(exp, 1) - 1


def resolve_rows(w, x, native_bins=None):
    """Compute selected pairwise rows exactly on the BF16 product lattice."""
    if (
        w.ndim != 2
        or w.shape != x.shape
        or w.dtype != np.uint16
        or x.dtype != np.uint16
        or not 0 < w.shape[1] <= 16384
    ):
        raise ValueError("unexpected lattice dot geometry")
    sums = np.empty((len(w), 19), dtype=np.int64)
    if native_bins is None:
        sums.fill(0)
        wm, we = signed_mantissa_exponent(w)
        xm, xe = signed_mantissa_exponent(x)
        bins, shifts = np.divmod(we + xe, 28)
        products = (wm * xm).astype(np.int64) << shifts
        np.add.at(sums, (np.arange(len(w))[:, None], bins), products)
    else:
        w, x = np.ascontiguousarray(w), np.ascontiguousarray(x)
        if native_bins(
            w.ctypes.data, x.ctypes.data, sums.ctypes.data, len(w), w.shape[1]
        ):
            raise ValueError("invalid native BF16 lattice dot")
    return [
        round_dot_integer(sum(int(v) << (28 * j) for j, v in enumerate(row)))
        for row in sums
    ]


def certify(est, w, x, max_w, both_quantized=False):
    """Correct binary64 GEMM results when their enclosure straddles a BF16 boundary."""
    k = x.shape[1]
    if not 0 < k <= 16384 or est.shape != (len(x), len(w)):
        raise ValueError("unexpected projection geometry")
    if both_quantized:
        # Products share one dyadic scale in each dot; every reduction fits 29 bits.
        # An exact zero dot has positive sign, including an all-negative-zero input.
        return round_bf16(np.where(est == 0, 0.0, est))
    max_x = np.max(np.abs(F64[x]), axis=1)
    # Products are exactly representable. Any order has at most K binary64
    # additions per product. The extra factor covers outward endpoint formation.
    error = (8 * k * k * 2.0**-53) * max_x[:, None] * max_w[None, :]
    # For equal finite BF16 endpoints the entire interval rounds to that word.
    # Near the finite-format boundary use the exact integer path.
    max_finite = F64[FINITE]
    crossing = np.abs(est) + error >= max_finite
    low = np.nextafter(est - error, -np.inf)
    high = np.nextafter(est + error, np.inf)
    out = round_bf16(np.clip(low, -max_finite, max_finite))
    hi = round_bf16(np.clip(high, -max_finite, max_finite))
    positions, outputs = np.nonzero((out != hi) | crossing)
    for i in range(0, len(positions), 32):
        p, o = positions[i : i + 32], outputs[i : i + 32]
        out[p, o] = resolve_rows(w[o], x[p])
    return out


@functools.cache
def _kernels(path):
    library = ctypes.CDLL(path)
    pointers = [ctypes.c_void_p] * 4
    ints = [ctypes.c_int, ctypes.c_int]
    library.oboro_bf16_gemv.argtypes = (
        pointers + ints + [ctypes.c_double, ctypes.c_void_p]
    )
    library.oboro_bf16_certify.argtypes = pointers + ints + [ctypes.c_void_p]
    bins = getattr(library, "oboro_bf16_lattice_bins", None)
    if bins is not None:
        bins.argtypes = [ctypes.c_void_p] * 3 + ints
    return library


class Projection:
    """Cache one device matrix. Exact fallback and public words stay in host memory."""

    def __init__(self, raw, weight_int8):
        import torch

        if raw.ndim != 2 or not (0 < raw.shape[1] <= 16384):
            raise ValueError("expected a registered linear matrix")
        self.raw = np.empty_like(raw, subok=False) if weight_int8 else raw
        path = os.environ.get("OBORO_BF16_GEMV")
        self.kernels = _kernels(path) if path and not weight_int8 else None
        self.weight_int8 = weight_int8
        self.gpu = torch.empty(raw.shape, dtype=torch.float64, device="cuda")
        self.maximum = np.empty(len(raw), dtype=np.float64)
        for start in range(0, len(raw), 256):
            sl = slice(start, start + 256)
            source = raw[sl]
            if np.any((source & 0x7F80) == 0x7F80):
                raise ValueError("nonfinite model weight")
            if weight_int8:
                self.raw[sl] = quantize_rows(source)
            slab = self.raw[sl]
            self.maximum[sl] = F64[(slab & 0x7FFF).max(axis=1)]
            self.gpu[sl].copy_(torch.from_numpy(slab.copy()).view(torch.bfloat16))

        if self.kernels:
            self.row_max_gpu = torch.from_numpy(self.maximum).to(self.gpu.device)

    def apply(self, inputs, activation_int8):
        import torch

        if inputs.dtype != np.uint16 or inputs.shape[-1] != self.raw.shape[1]:
            raise ValueError("expected BF16 activation row for this matrix")
        x = np.ascontiguousarray(inputs.reshape(-1, inputs.shape[-1]))
        if np.any((x & 0x7F80) == 0x7F80):
            raise ValueError("nonfinite graph activation")
        if activation_int8:
            x = quantize_rows(x)
        if (
            self.kernels
            and not activation_int8
            and len(x) == 1
            and x.shape[1] % 8 == 0
            and len(self.raw) <= 202048
        ):
            return self._decode_row(x).reshape(*inputs.shape[:-1], len(self.raw))
        if self.gpu.dtype != torch.float64:
            self.gpu = self.gpu.double()
        gpu_x = (
            torch.from_numpy(x)
            .view(torch.bfloat16)
            .to(device="cuda", dtype=torch.float64)
        )
        estimates = gpu_x @ self.gpu.T
        if self.kernels and not activation_int8 and 0 < estimates.numel() < 2**31:
            out = torch.empty_like(estimates, dtype=torch.uint16)
            k = x.shape[1]
            bounds = 8 * k * k * 2.0**-53 * F64[(x & 0x7FFF).max(axis=1)]
            device_bounds = torch.from_numpy(bounds).to(self.gpu.device)
            code = self.kernels.oboro_bf16_certify(
                estimates.data_ptr(),
                device_bounds.data_ptr(),
                self.row_max_gpu.data_ptr(),
                out.data_ptr(),
                len(self.raw),
                estimates.numel(),
                torch.cuda.current_stream(self.gpu.device).cuda_stream,
            )
            return self._resolve_device(code, out, x).reshape(
                *inputs.shape[:-1], len(self.raw)
            )
        out = np.empty((len(x), len(self.raw)), dtype="<u2")
        # Bound host peak memory even for the vocabulary head.
        step = max(1, (1 << 20) // len(x))
        for start in range(0, len(self.raw), step):
            sl = slice(start, start + step)
            out[:, sl] = certify(
                estimates[:, sl].cpu().numpy(),
                self.raw[sl],
                x,
                self.maximum[sl],
                self.weight_int8 and activation_int8,
            )
        return out.reshape(*inputs.shape[:-1], len(self.raw))

    def _decode_row(self, x):
        import torch

        if self.gpu.dtype != torch.bfloat16:
            self.gpu = self.gpu.to(torch.bfloat16)
        gpu_x = torch.from_numpy(x).to(self.gpu.device)
        out = torch.empty(
            (1, len(self.raw)), device=self.gpu.device, dtype=torch.uint16
        )
        k = x.shape[1]
        bound = 8 * k * k * 2.0**-53 * F64[(x & 0x7FFF).max()]
        code = self.kernels.oboro_bf16_gemv(
            self.gpu.data_ptr(),
            gpu_x.data_ptr(),
            self.row_max_gpu.data_ptr(),
            out.data_ptr(),
            k,
            len(self.raw),
            bound,
            torch.cuda.current_stream(self.gpu.device).cuda_stream,
        )
        return self._resolve_device(code, out, x)

    def _resolve_device(self, code, out, x):
        if code:
            raise RuntimeError(f"BF16 projection returned CUDA error {code}")
        words = out.cpu().numpy()
        positions, rows = np.nonzero(words == 0x7FFF)
        native_bins = getattr(self.kernels, "oboro_bf16_lattice_bins", None)
        for start in range(0, len(rows), 32):
            p, r = positions[start : start + 32], rows[start : start + 32]
            words[p, r] = resolve_rows(self.raw[r], x[p], native_bins)
        return words
