"""Independent BF16 integer, rational and outward-rounded unary operations for the block oracle."""

import decimal
import functools
import hashlib
import math

import numpy as np

FINITE = 0x7F7F
with np.errstate(invalid="ignore"):
    F64 = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)


def units(word):
    exp, frac = divmod(int(word) & 0x7FFF, 128)
    assert exp < 255
    m = (frac + (128 if exp else 0)) << max(0, exp - 1)
    return -m if int(word) >> 15 else m


INTEGER = [units(i) if i & 0x7FFF <= FINITE else None for i in range(65536)]


def integer_rne(total, scale=-266, negative_zero=False):
    """Round signed integer * 2**scale directly to binary BF16, ties to even."""
    m = abs(total)
    shift = max(-133 - scale, m.bit_length() - 8, 0)
    base, rem = divmod(m, 1 << shift)
    base += int(rem * 2 > (1 << shift) or rem * 2 == (1 << shift) and base % 2 != 0)
    if base >= 256:
        shift += 1
        base >>= 1
    word = base if base < 128 else ((shift + scale + 134) << 7) + base - 128
    assert word <= FINITE, ("nonfinite arithmetic result", total, scale)
    return word | (0x8000 if total < 0 or total == 0 and negative_zero else 0)


def rne_double(values):
    a = np.abs(values)
    _, exp = np.frexp(a)
    power = np.maximum(exp - 8, -133)
    sig = np.rint(np.ldexp(a, -power)).astype(np.int32)
    # A significand of 256 carries naturally into the next exponent field.
    raw = np.where(sig < 128, sig, (power + 134) * 128 + sig - 128)
    assert np.all(raw <= FINITE) and np.all(raw >= 0)
    return (raw | (np.signbit(values).astype(np.int32) << 15)).astype("<u2")


def words(values):
    return np.asarray(values, dtype="<u2")


def digest(row):
    return hashlib.sha512(np.ascontiguousarray(row, dtype="<u2")).hexdigest()


def product(a, b):
    return words(
        [
            integer_rne(INTEGER[i] * INTEGER[j], negative_zero=bool((i ^ j) & 0x8000))
            for i, j in zip(a, b, strict=True)
        ]
    )


def add(a, b):
    return words(
        [
            integer_rne(INTEGER[i] + INTEGER[j], -133, i == j == 0x8000)
            for i, j in zip(a, b, strict=True)
        ]
    )


def norm(x, gamma, eps):
    # Spec representative: uncontracted binary64 sum in ascending index order.
    fx, fg = F64[x], F64[gamma]
    total = 0.0
    for a in fx:
        total += float(a) * float(a)
    out = rne_double((fx * fg) / math.sqrt(total / len(x) + eps))
    # Separately verify |x*gamma/sqrt(mean(x*x)+eps)-served| <= ulp(served)
    # using only integers, sign-aware endpoints, and binary32 epsilon's exact ratio.
    n, d = eps.as_integer_ratio()
    eps_units = (n << 266) // d
    assert eps_units * d == n << 266
    den = sum(INTEGER[i] ** 2 for i in x) + len(x) * eps_units
    for i, j, k in zip(x, gamma, out, strict=True):
        num = INTEGER[i] * INTEGER[j]
        v = INTEGER[k]
        delta = 1 << max(0, (int(k) & 0x7FFF) // 128 - 1)
        lo, hi = v - delta, v + delta
        if num < 0:
            num, lo, hi = -num, -hi, -lo
        sq = num * num * len(x)
        assert hi >= 0 and sq <= den * hi * hi and (lo <= 0 or sq >= den * lo * lo)
    return out


@functools.lru_cache(maxsize=65536)
def silu_word(raw):
    x = float(F64[raw])
    sign = raw & 0x8000
    if not x:
        return sign
    # Evaluate a rigorous interval independently of the registered lookup table.
    T = decimal.Decimal
    dx = T.from_float(x)
    with decimal.localcontext() as ctx:
        ctx.prec = 128
        approximate = (-dx).exp()
        exp_lo, exp_hi = approximate.next_minus(), approximate.next_plus()
        ctx.rounding = decimal.ROUND_FLOOR
        den_lo = 1 + exp_lo
        ctx.rounding = decimal.ROUND_CEILING
        den_hi = 1 + exp_hi
        silu_hi = abs(dx) / den_lo
        ctx.rounding = decimal.ROUND_FLOOR
        silu_lo = abs(dx) / den_hi
    near = int(rne_double(np.array([float(silu_lo)]))[0])
    begin = max(0, near - 2)
    for i in range(begin, min(FINITE + 1, near + 3)):
        center = float(F64[i])
        ulp = 2.0 ** (max(1, i // 128) - 134)
        lo, hi = T.from_float(center - ulp / 2), T.from_float(center + ulp / 2)
        if i == begin and i:
            prev = float(F64[i - 1])
            prev_ulp = 2.0 ** (max(1, (i - 1) // 128) - 134)
            assert T.from_float(prev + prev_ulp / 2) < silu_lo
        if lo <= silu_lo and silu_hi <= hi:
            return i | sign
        assert hi < silu_lo or silu_hi < lo, ("ambiguous high-precision SiLU", raw, i)
    raise AssertionError(("no admissible SiLU", raw))


def round_ratio(num, den):
    """Positive normalized attention probability; compare to the exact BF16 midpoint."""
    assert 0 <= num <= den and den > 0
    scaled = num << 133
    lo, hi = 0, 0x3F80
    while lo < hi:
        mid = (lo + hi) // 2
        if den * INTEGER[mid] >= scaled:
            hi = mid
        else:
            lo = mid + 1
    if den * INTEGER[lo] == scaled:
        return lo
    assert lo > 0
    d = 2 * scaled - den * (INTEGER[lo - 1] + INTEGER[lo])
    return lo if d > 0 or d == 0 and lo % 2 == 0 else lo - 1


def decimal_rne(value):
    """Round positive Decimal directly by comparison with neighboring BF16 midpoints."""
    near = int(rne_double(np.array([float(value)]))[0])

    def d(word):
        return decimal.Decimal.from_float(float(F64[word]))

    midpoints = [
        (d(near - 1) + d(near)) / 2 if near else None,
        (d(near) + d(near + 1)) / 2,
    ]
    low, high = midpoints
    if low is not None and (value < low or value == low and near % 2):
        return near - 1
    if value > high or value == high and near % 2:
        return near + 1
    return near


def rotate(raw, table):
    heads = raw.reshape(-1, 128)
    c, s = table.T
    rotated = []
    for head in heads:
        a, b = head[:64], head[64:]
        rotated.extend(add(product(a, c), product(b ^ 0x8000, s)))
        rotated.extend(add(product(b, c), product(a, s)))
    return words(rotated)


@functools.lru_cache(maxsize=65536)
def exp_admitted(word):
    x = decimal.Decimal.from_float(float(F64[word]))
    if x <= -128:
        return 0
    with decimal.localcontext() as ctx:
        ctx.prec = 145
        y = x.exp()
        lo, hi = y.next_minus(), y.next_plus()
        if x == 0:
            lo = hi = decimal.Decimal(1)
        near = decimal_rne(y)
        for i in range(max(0, near - 2), near + 3):
            center = float(F64[i])
            ulp = math.ldexp(1.0, max(1, i // 128) - 134)
            l = decimal.Decimal.from_float(center - ulp / 2)
            u = decimal.Decimal.from_float(center + ulp / 2)
            if l <= lo <= hi <= u:
                return i
            assert hi < l or u < lo
    raise AssertionError(("unadmitted exp", word))


def scaled_dot(q, k):
    """The dot rounds once. Compare its scaled magnitude to exact squared BF16 midpoints."""
    raw = integer_rne(sum(INTEGER[a] * INTEGER[b] for a, b in zip(q, k, strict=True)))
    magnitude = raw & 0x7FFF
    square = 4 * INTEGER[magnitude] ** 2
    lo, hi = 0, magnitude
    while lo < hi:
        m = (lo + hi) // 2
        threshold = len(q) * (INTEGER[m] + INTEGER[m + 1]) ** 2
        if square > threshold or (square == threshold and m % 2):
            lo = m + 1
        else:
            hi = m
    return (raw & 0x8000) | lo
