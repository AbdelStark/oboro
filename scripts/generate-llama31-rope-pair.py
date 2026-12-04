#!/usr/bin/env python3
"""Generate the first 32 positions of BF16 cosine and sine constants with rational bounds.

The 128-lane head, base 500000 and Llama 3 scaling parameters come from
https://huggingface.co/unsloth/llama-3.1-8B-Instruct/blob/4699cc75b550f9c6f3173fb80f4703b62d946aa5/config.json
The wavelength interpolation follows _compute_llama3_parameters in
https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/modeling_rope_utils.py
"""

import argparse
from fractions import Fraction
from math import factorial
from pathlib import Path
import struct

OUT = Path(__file__).resolve().parents[1] / 'crates/oboro/src/public_bf16_singleton'


def arctan_bounds(x):
    # The alternating series brackets its limit on consecutive partial sums.
    positive = sum((-1)**j * x**(2*j+1) / (2*j+1) for j in range(13))
    return positive - x**27 / 27, positive


def frequency_bounds(index):
    # Bracket 500000^(-index/64) on a 64-bit fractional grid. The integer
    # comparison is the original inequality raised to the positive power 64.
    unit = 1 << 64
    lo, hi = 0, unit
    factor = 500000**index
    while lo < hi:
        m = (lo + hi + 1) // 2
        if m**64 * factor <= unit**64:
            lo = m
        else:
            hi = m - 1
    return Fraction(lo, unit), Fraction(min(lo + 1, unit), unit)


def scale(freq, pi):
    t = min(1, max(0, (8192 * freq / (2*pi) - 1) / 3))
    return freq * (1 + 7*t) / 8


def trig_bounds(angle_lo, angle_hi, pi_lo, pi_hi):
    # Reduce to |x| <= pi/4, enclosing the reduction even when pi is uncertain.
    quarter_turns = round((angle_lo + angle_hi) / ((pi_lo + pi_hi) / 2))
    lo = angle_lo - quarter_turns * pi_hi / 2
    hi = angle_hi - quarter_turns * pi_lo / 2
    # Use a small dyadic point for exact Taylor evaluation. Both functions
    # change by at most the distance to this point (|derivative| <= 1).
    center = Fraction(round((lo + hi) / 2 * 2**64), 2**64)
    radius = max(abs(center-lo), abs(hi-center))
    assert abs(center) <= 1
    bounds = []
    for shift in (0, 1):
        approx = sum((-1)**j * center**(2*j+shift) / factorial(2*j+shift) for j in range(9))
        # The omitted alternating tail is bounded by the first omitted term.
        error = abs(center)**(18+shift) / factorial(18+shift) + radius
        bounds.append((approx-error, approx+error))
    cosine, sine = bounds
    for _ in range(quarter_turns % 4):
        cosine, sine = (-sine[1], -sine[0]), cosine
    return cosine, sine


def bf16_word(x):
    if x < 0:
        return 0x8000 | bf16_word(-x)
    if x == 0:
        return 0
    exp = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2)**exp:
        exp -= 1
    assert -126 <= exp <= 0
    return ((exp + 126) << 7) + round(x * Fraction(2)**(7-exp))


def coefficients():
    a, b = arctan_bounds(Fraction(1, 5)), arctan_bounds(Fraction(1, 239))
    pi_lo, pi_hi = 16*a[0] - 4*b[1], 16*a[1] - 4*b[0]
    frequencies = []
    for index in range(64):
        lo, hi = frequency_bounds(index)
        frequencies.append((scale(lo, pi_hi), scale(hi, pi_lo)))
    result = bytearray()
    for pos in range(32):
        cosines, sines = [], []
        for lo, hi in frequencies:
            for dest, (low, high) in zip((cosines, sines), trig_bounds(pos*lo, pos*hi, pi_lo, pi_hi)):
                assert low <= high and bf16_word(low) == bf16_word(high)
                dest.append(bf16_word(low))
        result.extend(struct.pack('<128H', *cosines, *sines))
    return bytes(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    check = p.parse_args().check
    table = coefficients()
    if table[256:512] != (OUT / 'rope-position-one.bin').read_bytes():
        raise SystemExit('historical position-one coefficients differ')
    path = OUT / 'rope-positions-0-31.bin'
    if check:
        if path.read_bytes() != table:
            raise SystemExit('position 0..31 RoPE table differs')
    else:
        path.write_bytes(table)
