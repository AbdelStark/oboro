#!/usr/bin/env python3
"""Generate the full BF16 finite-domain half-ULP admission table with integers.

For a proposed *served* magnitude y, the inclusive interval is
[y - ulp(y)/2, y + ulp(y)/2]. The spacing at zero/subnormals is 2^-133;
at a normal y it is the spacing of y's binade, including at a power of two.
Input signs choose separate groups. A zero output magnitude permits either
zero encoding. SiLU is negative on negative nonzero inputs; exp and sigmoid
are positive everywhere.
"""

import argparse
from bisect import bisect_left, bisect_right
from pathlib import Path
import struct
import sys


PATH = (Path(__file__).resolve().parents[1] / "crates/oboro-ir/src/native_fp"
        / "bf16-unary-v1.bin")
HEADER = b"OBORO/BF16-unary-half-ulp-v1\0"
FINITE = 0x7F80
EMPTY = (0xFFFF, 0xFFFF)
ONE = 0x3F80
HALF = 0x3F00
GROUPS = ("exp+", "exp-", "sigmoid+", "sigmoid-", "silu+", "silu-")


def bf16_geometry(raw):
    """Return magnitude and half its output ULP, both in units of 2^-134."""
    exponent, fraction = divmod(raw, 128)
    half_ulp = 1 << (max(exponent, 1) - 1)
    significand = fraction + (128 if exponent else 0)
    return 2 * significand * half_ulp, half_ulp


def ceil_div(n, d):
    return -(-n // d)


class OutputIntervals:
    def __init__(self):
        geometry = [bf16_geometry(raw) for raw in range(FINITE)]
        self.left = [v - half for v, half in geometry]
        self.right = [v + half for v, half in geometry]
        # Both endpoints increase, including where successive binades overlap.
        assert all(a < b for a, b in zip(self.left, self.left[1:]))
        assert all(a < b for a, b in zip(self.right, self.right[1:]))

    def indices(self, value, precision):
        # value is a nonnegative integer in units 2^-precision. Compare to the
        # exact dyadic BF16 acceptance boundaries without rounding value first.
        unit = 1 << (precision - 134)
        lo = bisect_left(self.right, ceil_div(value, unit))
        hi = bisect_right(self.left, value // unit) - 1
        return lo, hi


def exp_positive(a, precision):
    """Enclose exp(a / 2^precision) in units of 2^-precision, for 0<a<256."""
    unit = 1 << precision
    # a/512 is exactly representable here: the smallest BF16 has exponent
    # -133 and the first working precision is 160. The reduced value is <1/2.
    t = a >> 9
    assert a == t << 9 and 0 < 2 * t < unit
    low_term = high_term = low_sum = high_sum = unit
    n = 0
    while high_term > 1:
        n += 1
        divisor = unit * n
        low_term = low_term * t // divisor
        high_term = ceil_div(high_term * t, divisor)
        low_sum += low_term
        high_sum += high_term
    # Every subsequent term is less than half its predecessor. Their sum
    # is bounded by the current term, even when its lower bound is zero.
    high_sum += high_term
    for _ in range(9):
        low_sum = low_sum * low_sum // unit
        high_sum = ceil_div(high_sum * high_sum, unit)
    return low_sum, high_sum


def enclosures(magnitude, precision):
    """Positive magnitudes of all six functions, rounded outwards."""
    unit = 1 << precision
    a = magnitude << (precision - 134)
    lo, hi = exp_positive(a, precision)
    inverse = (unit * unit // hi, ceil_div(unit * unit, lo))
    # E/(1+E) increases with E; 1/(1+E) decreases.
    pos = (lo * unit // (unit + lo), ceil_div(hi * unit, unit + hi))
    neg = (unit * unit // (unit + hi), ceil_div(unit * unit, unit + lo))
    return [
        (lo, hi), inverse, pos, neg,
        (a * pos[0] // unit, ceil_div(a * pos[1], unit)),
        (a * neg[0] // unit, ceil_div(a * neg[1], unit)),
    ]


def certified_row(raw, intervals):
    magnitude, _ = bf16_geometry(raw)
    if magnitude == 0:
        return [(ONE, ONE)] * 2 + [(HALF, HALF)] * 2 + [(0, 0)] * 2, 0

    if magnitude >= 256 << 134:
        # e>2. Thus e^a>2^256, and 0<1/(1+e^a)<e^-a<2^-256.
        # For a>=256, a*e^-a decreases and is <2^-248. Positive SiLU lies
        # strictly below a by less than 2^-248: it admits only a (the next
        # binade's left boundary can equal a, so strictness matters).
        return [EMPTY, (0, 0), (ONE, ONE), (0, 0), (raw, raw), (0, 0)], 0

    prior = [None] * 6
    precision = 160
    # Increasing precision drives all interval widths to zero: per-operation
    # outward errors are <=1 grid unit, and the Taylor cutoff advances.
    # For nonzero dyadic x, exp(x) is transcendental (Lindemann's theorem).
    # The sigmoid and SiLU are invertible rational functions of exp(x) at
    # fixed nonzero x, so none equals a dyadic boundary. Thus each finite
    # input eventually resolves. x=0 was treated exactly above.
    while True:
        bounds = enclosures(magnitude, precision)
        result = []
        for i, (low, high) in enumerate(bounds):
            if prior[i] is not None:
                old_low, old_high = prior[i]
                increase = precision // 2
                low = max(low, old_low << increase)
                high = min(high, old_high << increase)
            assert 0 <= low <= high
            prior[i] = low, high
            first = intervals.indices(low, precision)
            last = intervals.indices(high, precision)
            # Each index is nondecreasing. Agreement proves the same *whole*
            # accepted interval for every real value between low and high.
            if first != last:
                continue
            result.append(first if first[0] <= first[1] else EMPTY)
        if len(result) == len(GROUPS):
            return result, precision
        precision *= 2


def records(rows):
    """Maximal forward affine runs with the same slope for both endpoints."""
    start = 0
    while start < len(rows):
        low, high = rows[start]
        stride = 0
        if start + 1 < len(rows) and rows[start] != EMPTY and rows[start + 1] != EMPTY:
            a, b = rows[start + 1]
            if a - low == b - high and a - low in (-1, 0, 1):
                stride = a - low
        end = start + 1
        while end < len(rows):
            offset = (end - start) * stride
            if rows[end] != (low + offset, high + offset):
                break
            end += 1
        yield struct.pack("<HHHb", end, low, high, stride)
        start = end


def generate():
    intervals = OutputIntervals()
    rows = [[] for _ in GROUPS]
    max_precision = 0
    for raw in range(FINITE):
        row, precision = certified_row(raw, intervals)
        max_precision = max(max_precision, precision)
        for group, values in zip(rows, row):
            group.append(values)

    offsets = [0]
    payload = bytearray()
    for name, group in zip(GROUPS, rows):
        last = offsets[-1]
        for record in records(group):
            payload.extend(record)
            last += 1
        widths = [hi - lo + 1 for lo, hi in group if (lo, hi) != EMPTY]
        print(f"{name:8} {last - offsets[-1]:4} records, {max(widths)} maximum admitted, "
              f"{group.count(EMPTY)} empty")
        offsets.append(last)
    print(f"Maximum directed precision {max_precision} bits")
    return HEADER + struct.pack("<7I", *offsets) + payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare regenerated bytes to the table")
    args = parser.parse_args()
    table = generate()
    if args.check:
        if not PATH.is_file() or PATH.read_bytes() != table:
            sys.exit("BF16 unary admission table differs from regeneration")
        print(f"Verified {len(table)} bytes")
    else:
        PATH.write_bytes(table)
        print(f"Wrote {len(table)} bytes to {PATH.name}")


if __name__ == "__main__":
    main()
