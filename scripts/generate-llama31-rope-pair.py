#!/usr/bin/env python3
"""Generate the position-one BF16 sine and cosine constants with rational bounds.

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

DEST = Path(__file__).resolve().parents[1] / 'crates/oboro/src/public_bf16_singleton/rope-position-one.bin'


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


def trig_bounds(x, sine):
    # For 0 <= x <= 1, adjacent Taylor partial sums enclose sin and cos.
    shift = int(sine)
    lower = sum((-1)**j * x**(2*j+shift) / factorial(2*j+shift) for j in range(8))
    return lower, lower + x**(16+shift) / factorial(16+shift)


def bf16_word(x):
    # All coefficients are positive normal BF16, including at the smallest frequency.
    exp = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2)**exp:
        exp -= 1
    assert -126 <= exp <= 0
    return ((exp + 126) << 7) + round(x * Fraction(2)**(7-exp))


def coefficients():
    a, b = arctan_bounds(Fraction(1, 5)), arctan_bounds(Fraction(1, 239))
    pi_lo, pi_hi = 16*a[0] - 4*b[1], 16*a[1] - 4*b[0]
    result = []
    for sine in (False, True):
        for index in range(64):
            lo, hi = frequency_bounds(index)
            # Scaled frequency increases in the base frequency and decreases in pi.
            lo, hi = scale(lo, pi_hi), scale(hi, pi_lo)
            if not sine:  # cos decreases on [0,1].
                lo, hi = hi, lo
            low, high = trig_bounds(lo, sine)[0], trig_bounds(hi, sine)[1]
            assert low <= high and bf16_word(low) == bf16_word(high)
            result.append(bf16_word(low))
    return struct.pack('<128H', *result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    if p.parse_args().check:
        if DEST.read_bytes() != coefficients():
            raise SystemExit('position-one RoPE table differs')
    else:
        DEST.write_bytes(coefficients())
