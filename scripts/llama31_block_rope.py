"""Independently enclose all Llama 3.1 scaled sine/cosine coefficients for bounded absolute positions."""

from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction

from llama31_block_arithmetic import round_ratio, words

D = Context(prec=65, rounding=ROUND_FLOOR)
U = Context(prec=65, rounding=ROUND_CEILING)


def point(value):
    return (Decimal(value), Decimal(value))


def plus(a, b):
    return D.add(a[0], b[0]), U.add(a[1], b[1])


def negative(a):
    return a[1].copy_negate(), a[0].copy_negate()


def multiply(a, b):
    return (
        min(D.multiply(x, y) for x in a for y in b),
        max(U.multiply(x, y) for x in a for y in b),
    )


def divide(a, positive):
    return D.divide(a[0], positive), U.divide(a[1], positive)


def scaled_frequency(j, pi):
    # The unscaled frequency is the positive 64th root of 500000**(-j).
    # Bracket on a 100-bit grid via exact integer comparisons.
    unit = 1 << 100
    lo, hi = 0, unit
    p = 500000**j
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if mid**64 * p <= unit**64:
            lo = mid
        else:
            hi = mid

    def scale(h, pi_value):
        base = Fraction(h, unit)
        z = base * 8192 / (2 * pi_value)
        return base * (1 + 7 * min(1, max(0, (z - 1) / 3))) / 8

    # Scale is monotone increasing in frequency, decreasing in pi.
    a, b = scale(lo, pi[1]), scale(hi, pi[0])
    return D.divide(a.numerator, a.denominator), U.divide(b.numerator, b.denominator)


def pi_bounds():
    def atan(k):
        # Consecutive alternating partial sums enclose atan(1/k).
        low = sum(
            Fraction((-1) ** i, (2 * i + 1) * k ** (2 * i + 1)) for i in range(32)
        )
        return low, low + Fraction(1, 65 * k**65)

    a, b = atan(5), atan(239)
    return 16 * a[0] - 4 * b[1], 16 * a[1] - 4 * b[0]


def coefficient(value):
    # An interval can extend past +/-1 at an exact extremum; the function is bounded.
    value = max(Decimal(-1), min(Decimal(1), value))
    n, d = value.copy_abs().as_integer_ratio()
    return round_ratio(n, d) | (0x8000 if value < 0 else 0)


def sin_cos(omega, position):
    if position == 0:
        return [0x3F80, 0]
    # Reduce to [0,1] before the alternating series; 0..31 retains five steps.
    steps = max(5, position.bit_length())
    # For alternating
    # Taylor series, the first omitted term bounds the remainder. Restore the
    # angle by doubling, rounding each interval outwards.
    angle = divide(multiply(omega, point(position)), 1 << steps)
    minus_sq = negative(multiply(angle, angle))
    values = []
    for odd in (0, 1):
        term = angle if odd else point(1)
        total = term
        for i in range(1, 21):
            term = divide(multiply(term, minus_sq), (2 * i - 1 + odd) * (2 * i + odd))
            total = plus(total, term)
        term = divide(multiply(term, minus_sq), (41 + odd) * (42 + odd))
        values.append(
            (D.add(total[0], min(0, term[0])), U.add(total[1], max(0, term[1])))
        )
    c, s = values
    for _ in range(steps):
        c, s = (
            plus(multiply(c, c), negative(multiply(s, s))),
            multiply(point(2), multiply(s, c)),
        )
    result = []
    for lo, hi in (c, s):
        assert lo <= hi and coefficient(lo) == coefficient(hi), (
            "ambiguous rotary coefficient"
        )
        result.append(coefficient(lo))
    return result


def table(positions=32):
    if not 1 <= positions <= 1024:
        raise ValueError("supported rotary table extent is 1..1024")
    pi = pi_bounds()
    freqs = [scaled_frequency(i, pi) for i in range(64)]
    return words(
        [[sin_cos(omega, position) for omega in freqs] for position in range(positions)]
    )
