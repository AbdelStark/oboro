"""Batched host evaluation of the canonical Llama 3.1 BF16 public graph.

All public functions consume and return raw uint16 BF16 words. Attention takes
complete equal-length prefixes. Its rotary table is the registered 128-word
row for each position (64 cosines followed by 64 sines).
"""

import ctypes
import functools
import hashlib
import os
import struct
from pathlib import Path

import numpy as np

FINITE = 0x7F7F
SIGN = np.uint16(0x8000)
EPSILON = struct.unpack("<f", struct.pack("<I", 0x3727C5AC))[0]
UNIT_ROUNDOFF = 2.0**-53
with np.errstate(invalid="ignore"):
    F64 = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)


def _words(x):
    x = np.asarray(x)
    if x.dtype != np.uint16 or np.any((x & 0x7FFF) > FINITE):
        raise ValueError("expected finite BF16 uint16 words")
    return x


@functools.lru_cache(maxsize=1)
def _host_rounder(path):
    if path:
        kernel = getattr(ctypes.CDLL(path), "oboro_bf16_round_f64", None)
        if kernel is not None:
            kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            return kernel
    return None


def _round_bits(x):
    native = _host_rounder(os.environ.get("OBORO_BF16_GEMV"))
    if native is None:
        return _numpy_round_bits(x)
    values = np.asarray(x, dtype=np.float64)
    contiguous = np.ascontiguousarray(values)
    out = np.empty(values.shape, dtype=np.uint16)
    if native(contiguous.ctypes.data, out.ctypes.data, values.size):
        raise ArithmeticError("invalid native BF16 rounding input")
    return out[()] if values.ndim == 0 else out


def _numpy_round_bits(x):
    """Direct binary64 to BF16 RNE, returning infinity on a rounding overflow."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        approx = x.astype(np.float32)
    bits = approx.view(np.uint32)
    base = (bits >> 16).astype(np.uint16)
    tail = bits & 0xFFFF
    # Every BF16 midpoint is exactly representable in binary32. Only a
    # midpoint needs the original binary64 value to avoid double rounding.
    above_midpoint = np.where(
        x == approx, (base & 1) != 0, np.signbit(x) ^ (x > approx)
    )
    return base + ((tail > 0x8000) | ((tail == 0x8000) & above_midpoint))


def _finite_result(raw):
    if np.any((raw & 0x7FFF) > FINITE):
        raise ValueError("canonical result exceeds finite BF16")
    return raw


def _units(word):
    """Signed integer on the exact BF16 2^-133 lattice."""
    w = int(word)
    e, f = divmod(w & 0x7FFF, 128)
    n = (f + (128 if e else 0)) << max(e - 1, 0)
    return -n if w & 0x8000 else n


INTEGER = [_units(w) for w in range(65536)]


def round_dot_integer(n):
    """Round a signed integer on the exact product lattice (unit 2^-266)."""
    m = abs(n)
    shift = max(133, m.bit_length() - 8)
    q, rem = divmod(m, 1 << shift)
    half = 1 << (shift - 1)
    q += rem > half or rem == half and q % 2 == 1
    raw = q if q < 128 else ((shift - 132) * 128 + q - 128)
    if raw > FINITE:
        raise ValueError("exact dot exceeds finite BF16")
    return raw | (0x8000 if n < 0 else 0)


def _exact_dot(a, b):
    n = sum(INTEGER[i] * INTEGER[j] for i, j in zip(a, b, strict=True))
    return round_dot_integer(n)


def round_bf16(x):
    """Round finite binary64 values directly to finite BF16, including signed zero."""
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("nonfinite host input")
    return _finite_result(_round_bits(x))


def add(a, b):
    return _finite_result(_round_bits(F64[_words(a)] + F64[_words(b)]))


def multiply(a, b):
    return _finite_result(_round_bits(F64[_words(a)] * F64[_words(b)]))


def norm(x, gamma):
    x, gamma = _words(x), _words(gamma)
    if x.ndim != 3 or not 1 <= x.shape[-1] <= 16384 or gamma.shape != (x.shape[-1],):
        raise ValueError("RMSNorm expects [B,T,H] and [H]")
    fx = F64[x]
    squares = fx * fx
    # np.sum can reassociate additions. The registered candidate uses ascending
    # lane order for each binary64 row, with the binary32 epsilon widened exactly.
    np.add.accumulate(squares, axis=-1, out=squares)
    h = x.shape[-1]
    y = (fx * F64[gamma]) / np.sqrt(squares[..., -1:] / h + EPSILON)
    limit = F64[FINITE]
    out = _round_bits(np.clip(y, -limit, limit))

    # Off saturation, BF16 RNE contributes at most half a served ULP. Squaring
    # and x*gamma are exact; the positive binary64 sum, mean, sqrt and division
    # perturb the relative value by < 4*(H+4)*2^-53, far below half a BF16 ULP.
    # At saturation the candidate can instead fail the one-served-ULP relation.
    # Compare those lanes to its exact upper magnitude endpoint on the 2^-133 grid.
    for batch, pos in np.argwhere(np.any(np.abs(y) >= limit, axis=-1)):
        row = x[batch, pos]
        en, ed = EPSILON.as_integer_ratio()
        denominator = sum(INTEGER[w] ** 2 for w in row) + h * ((en << 266) // ed)
        upper = INTEGER[FINITE] + (1 << 253)
        for i in np.flatnonzero(np.abs(y[batch, pos]) >= limit):
            numerator = INTEGER[row[i]] * INTEGER[gamma[i]]
            if h * numerator**2 > denominator * upper**2:
                raise ValueError("RMSNorm candidate exceeds the registered enclosure")
    return out


@functools.lru_cache(maxsize=1)
def _unaries():
    path = (
        Path(__file__).resolve().parents[2]
        / "crates/oboro-ir/src/native_fp/bf16-unary-v1.bin"
    )
    data = path.read_bytes()
    if hashlib.sha512(data).hexdigest() != (
        "9697b8221600890e5575575d2c832685c21368da6d53465edeb6255d1dd035ea"
        "54cd40bcd3bd3c402dd06e5755d4348c2e7c85ffe9834a6fada59437a5a0e57c"
    ):
        raise ValueError("unexpected registered BF16 unary table")
    start = len(b"OBORO/BF16-unary-half-ulp-v1\0")
    offsets = struct.unpack_from("<7I", data, start)
    records = list(struct.iter_unpack("<HHHb", data[start + 28 :]))
    lower = np.full((2, 65536), 0xFFFF, dtype=np.uint16)
    for result, group in [(0, 0), (0, 1), (1, 4), (1, 5)]:
        sign = (group & 1) << 15
        first = 0
        for end, lo, _, stride in records[offsets[group] : offsets[group + 1]]:
            if lo != 0xFFFF:
                words = lo + stride * np.arange(end - first, dtype=np.int32)
                lower[result, sign + first : sign + end] = words | (
                    sign if result == 1 else 0
                )
            first = end
    return lower


def silu(x):
    return _finite_result(_unaries()[1, _words(x)])


def _span(a, axis):
    # Ignore zero terms when bounding the exponent spread of a dot.
    mag = a & 0x7FFF
    exps = np.maximum(mag >> 7, 1).astype(np.int16)
    return np.max(np.where(mag, exps, 1), axis=axis) - np.min(
        np.where(mag, exps, 255), axis=axis
    )


def _matmul(a, b, *, cached_right=None):
    """Round each exact dot once. Shapes are [batch, KV head, row, inner/col]."""
    fa = F64[a]
    if cached_right is None:
        fb = F64[b]
        max_b = np.max(np.abs(fb), axis=-2, keepdims=True)
    else:
        fb, max_b, span_b = cached_right
    n = a.shape[-1]
    # Some BLAS implementations set speculative floating-point flags in tail
    # lanes. Every actual finite BF16 dot here fits the binary64 exponent range.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        estimates = fa @ fb
    if not np.all(np.isfinite(estimates)):
        raise ArithmeticError("nonfinite host dot estimate")
    # Every product is exact in binary64. For any reduction order the error is
    # at most gamma_n * sum(abs(products)), gamma_n < 2*n*2^-53. Bound this sum
    # by n*max(abs(a))*max(abs(b)); extra slack covers the endpoint arithmetic.
    err = (
        (8 * n * n * UNIT_ROUNDOFF) * np.max(np.abs(fa), axis=-1, keepdims=True) * max_b
    )
    out = _round_bits(np.nextafter(estimates - err, -np.inf))
    uncertain = out != _round_bits(np.nextafter(estimates + err, np.inf))
    if np.any(uncertain):
        # If every possible partial sum fits 53 bits on a common dyadic lattice,
        # the estimate is exact, even at a rounding midpoint or cancellation.
        bits = 16 + (n - 1).bit_length()
        if cached_right is None:
            span_b = _span(b, -2)
        exact = _span(a, -1)[..., :, None] + span_b[..., None, :] + bits <= 53
        out[uncertain & exact] = _round_bits(estimates[uncertain & exact] + 0.0)
        for batch, head, r, c in np.argwhere(uncertain & ~exact):
            out[batch, head, r, c] = _exact_dot(a[batch, head, r], b[batch, head, :, c])
    return _finite_result(out)


@functools.lru_cache(maxsize=1)
def _score_scale():
    # Compare |dot|² with 128 times each exact BF16 midpoint². All products fit
    # binary64 exactly (at most 18 significant bits, and no exponent underflow).
    hi = np.arange(FINITE + 1, dtype=np.int32)
    square = F64[hi] ** 2
    lo = np.zeros_like(hi)
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        threshold = 128 * ((F64[mid] + F64[np.minimum(mid + 1, FINITE)]) * 0.5) ** 2
        right = (square > threshold) | ((square == threshold) & ((mid & 1) == 1))
        lo = np.where((lo < hi) & right, mid + 1, lo)
        hi = np.where(~right, mid, hi)
    return lo.astype(np.uint16)


def _exact_probability(num, den):
    scaled = num << 133
    lo, hi = 0, 0x3F80
    while lo < hi:
        mid = (lo + hi) // 2
        if den * INTEGER[mid] < scaled:
            lo = mid + 1
        else:
            hi = mid
    if not lo:
        return 0
    delta = 2 * scaled - den * (INTEGER[lo - 1] + INTEGER[lo])
    return lo if delta > 0 or delta == 0 and lo % 2 == 0 else lo - 1


def _probabilities(scores):
    shift = F64[scores] - np.max(F64[scores], axis=-1, keepdims=True)
    words = _round_bits(np.clip(shift, -128, 0))
    exps = np.where(shift <= -128, 0, _unaries()[0, words])
    exps = np.where(shift == 0, 0x3F80, exps).astype(np.uint16)
    _finite_result(exps)
    f = F64[exps]
    # At least one term is exactly one. All terms are nonnegative, so a relative
    # binary64 sum/division enclosure suffices, even if a small term was lost.
    ratio = f / np.sum(f, axis=-1, keepdims=True)
    margin = (8 * (f.shape[-1] + 2) * UNIT_ROUNDOFF) * ratio
    lo = _round_bits(np.nextafter(ratio - margin, 0))
    hi = _round_bits(np.nextafter(ratio + margin, np.inf))
    unresolved = lo != hi
    for row in np.argwhere(np.any(unresolved, axis=-1)):
        key = tuple(row)
        den = sum(INTEGER[w] for w in exps[key])
        for j in np.flatnonzero(unresolved[key]):
            lo[(*key, j)] = _exact_probability(INTEGER[exps[(*key, j)]], den)
    return lo


def _rotate(x, rope):
    out = x.copy()
    # Position zero is the identity, including signed zeros.
    a, b = x[:, 1:, :, :64], x[:, 1:, :, 64:]
    c, s = rope[None, 1:, None, :64], rope[None, 1:, None, 64:]
    out[:, 1:, :, :64] = add(multiply(a, c), multiply(b ^ SIGN, s))
    out[:, 1:, :, 64:] = add(multiply(b, c), multiply(a, s))
    return out


def attention(q, k, v, rope):
    q, k, v, rope = map(_words, (q, k, v, rope))
    if (
        q.ndim != 3
        or not 1 <= q.shape[1] <= 32
        or q.shape[0] == 0
        or q.shape[2] != 4096
    ):
        raise ValueError("expected [B,1..32,4096] queries")
    b, t = q.shape[:2]
    if k.shape != (b, t, 1024) or v.shape != k.shape or rope.shape != (t, 128):
        raise ValueError("wrong Llama 3.1 key, value or rotary coefficient dimensions")
    qr = _rotate(q.reshape(b, t, 32, 128), rope).reshape(b, t, 8, 4, 128)
    kr = _rotate(k.reshape(b, t, 8, 128), rope).transpose(0, 2, 3, 1)
    values = v.reshape(b, t, 8, 128).transpose(0, 2, 1, 3)
    out = np.empty_like(qr)
    for p in range(t):
        # Excluding future keys/values before arithmetic also excludes overflow
        # in a masked score. Groups of four consecutive query heads share one KV.
        dots = _matmul(qr[:, p], kr[..., : p + 1])
        scores = (dots & SIGN) | _score_scale()[dots & 0x7FFF]
        if p == 0:
            out[:, 0] = values[:, :, :1, :]
        else:
            out[:, p] = _matmul(_probabilities(scores), values[:, :, : p + 1, :])
    return out.reshape(b, t, 4096)
