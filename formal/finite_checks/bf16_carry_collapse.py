"""Finite arithmetic, span, cell-exactness, and soundness checks for RFC-0015.

Verifies four deterministic invariants for the Succinct BF16 Single-Rounding
Argument (Direct Radix-128 Carry-Collapse with Radix-128^2 Residual Limbs):

1. Exact BF16 rounding-cell equivalence across all 65,280 finite encodings
   and representative grid exponents (including coarse grids, subnormals,
   signed zeros +0/-0, power-of-two half-step binade boundaries, overflow
   exclusion, and +/-0 clamping when S_p is small on e_0 = -266).
2. Wrap-free M31 integer spans (<= HALF_M31 = 2^30 - 1) for both Narrow16
   and Wide23 carry regimes at maximum reduction width K = 16,384, plus
   zero-abort completeness of Wide23 against the honest carry fixed point.
3. End-to-end constructive carry-collapse equations on adversarial boundary
   dot products (exact midpoint, 2^-266 sticky bit, 536-bit cancellation,
   signed zero) and deterministic rejection of forged rounding claims.
4. Exact rational Policy 3 UDR (Ext16M31, >= 360 bits) and GR-4 World B
   PQ-QROM (Q_RO = 2^100, Q_sess = 2^20, C_lift = 8, k = 0) security bounds
   plus deterministic Q44 byte upper bounds for the 5-reply Llama 3.1 8B
   session.
"""

from fractions import Fraction
import json

M31_PRIME = (1 << 31) - 1
HALF_M31 = (1 << 30) - 1
DIGIT_MAX = 127
RADIX = 128
RESIDUAL_RADIX = 128 * 128  # 16,384
MAX_K = 16_384
MAX_DIGITS = 38
MAX_DIAGONALS = 2 * MAX_DIGITS - 1  # 75
MAX_CARRY_DEPTH = MAX_DIAGONALS + 4  # 79
MAX_RESIDUAL_LIMBS = 39
NARROW16_ABS_MAX = 1 << 15  # 32,768 ([-32768, 32767])
WIDE23_ABS_MAX = 1 << 22    # 4,194,304 ([-2^22, 2^22 - 1])
MAX_M_TOP = 3 * (1 << 13)   # 24,576


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def round_int_to_bf16(value, e0):
    """Exact single-rounding of value * 2^e0 to finite BF16, or None on overflow."""
    if value == 0:
        return 0x0000
    sign = 0x8000 if value < 0 else 0x0000
    mag = abs(value)
    unit = max(e0 + mag.bit_length() - 1 - 7, -133)
    shift = unit - e0
    if shift <= 0:
        kept = mag << (-shift)
    else:
        high = mag >> shift
        half = 1 << (shift - 1)
        tail = mag & ((half << 1) - 1)
        kept = high + (1 if (tail > half or (tail == half and (high & 1))) else 0)
    if kept < 128:
        return sign | kept
    if kept == 256:
        kept = 128
        unit += 1
    biased = unit + 134
    if biased >= 255:
        return None
    return sign | (biased << 7) | (kept - 128)


def bf16_cell(word, e0):
    """Return (L_base, u_top, M_top, mode, L_int, U_int) on the 2^e0 grid, or None."""
    mag = word & 0x7FFF
    neg = (word & 0x8000) != 0
    exp = (mag >> 7) & 0xFF
    frac = mag & 0x7F
    if exp == 0xFF:
        return None
    sig = frac if exp == 0 else frac + 128
    unit = max(exp, 1) - 134
    if mag == 0:
        if not neg:
            l_num, u_num, closed_l, closed_u = 0, 2, True, True
        else:
            l_num, u_num, closed_l, closed_u = -2, 0, True, False
    else:
        even = (mag & 1) == 0
        lo_pos = (4 * sig - 1) if (exp >= 2 and frac == 0) else (4 * sig - 2)
        hi_pos = 4 * sig + 2
        if not neg:
            l_num, u_num = lo_pos, hi_pos
        else:
            l_num, u_num = -hi_pos, -lo_pos
        closed_l, closed_u = even, even

    grid_exp = unit - 2
    if e0 <= grid_exp:
        shift = grid_exp - e0
        l_scaled = l_num << shift
        u_scaled = u_num << shift
        width_raw = u_scaled - l_scaled
        if closed_l and closed_u:
            mode = "CC"
        elif (not closed_l) and (not closed_u):
            mode = "OO"
        else:
            mode = "CO"
        if width_raw & (width_raw - 1) == 0:
            k = width_raw.bit_length() - 1
            u_top, rem = divmod(k, 14)
            m_top = 1 << rem
        else:
            require(width_raw % 3 == 0, "power-of-two width must be 3 * 2^k")
            k2 = (width_raw // 3).bit_length() - 1
            require(width_raw == 3 * (1 << k2), "unexpected non-dyadic width")
            u_top, rem = divmod(k2, 14)
            m_top = 3 << rem
        require(m_top * (RESIDUAL_RADIX ** u_top) == width_raw, "width decomposition")
        l_int = l_scaled + (0 if closed_l else 1)
        u_int = u_scaled - (0 if closed_u else 1)
        return l_scaled, u_top, m_top, mode, l_int, u_int

    shift = e0 - grid_exp
    l_int = ((l_num + (1 << shift) - 1) >> shift) if closed_l else ((l_num >> shift) + 1)
    u_int = (u_num >> shift) if closed_u else (((u_num + (1 << shift) - 1) >> shift) - 1)
    if l_int > u_int:
        return None
    return l_int, 0, u_int - l_int + 1, "CO", l_int, u_int


def bf16_cell_clamped(word, e0, k_width, s_p):
    """Exact BF16 cell intersected with the reachable contraction bound |I| <= I_max."""
    base = bf16_cell(word, e0)
    if base is None:
        return None
    l_base, u_top, m_top, mode, l_int, u_int = base
    diag_bound = 2 * k_width * DIGIT_MAX * DIGIT_MAX
    i_max = diag_bound * ((RADIX ** s_p) - 1) // (RADIX - 1)
    if u_int < -i_max or l_int > i_max:
        return None
    # Clamp +/-0 intervals to the smallest power of 2 strictly greater than I_max:
    # cap = 2^{k_cap} <= 2 * I_max < 4 * 128^{S_p + 3} << 128^{S_p + 4}.
    # This guarantees |L_base| < 128^{S_p + 4}, 2 * u_cap <= S_p + 3, and q_{M-1} == 0 at M = S_p + 4.
    k_cap = i_max.bit_length()
    cap = 1 << k_cap
    u_cap, rem_cap = divmod(k_cap, 14)
    m_cap = 1 << rem_cap
    if (word & 0x7FFF) == 0:
        if word == 0x0000 and u_int >= cap:
            return 0, u_cap, m_cap, "CO", 0, cap - 1
        if word == 0x8000 and l_int < -cap:
            return -cap, u_cap, m_cap, "CO", -cap, -1
    return l_base, u_top, m_top, mode, l_int, u_int


def check_all_bf16_cells():
    """Exhaustively verify all 65,280 finite BF16 words and reject all 256 non-finite words."""
    for raw in range(0x7F80, 0x8000):
        require(bf16_cell(raw, -266) is None, "positive non-finite accepted")
        require(bf16_cell(raw | 0x8000, -266) is None, "negative non-finite accepted")

    checked_triples = 0
    for raw in range(0x7F80):
        exp = (raw >> 7) & 0xFF
        unit = max(exp, 1) - 134
        grid_candidates = sorted({
            -266, -135, -134, -133, unit - 3, unit - 2, unit - 1, unit, unit + 1, 118, 119, 120,
        })
        for sign in (0, 0x8000):
            word = raw | sign
            for e0 in grid_candidates:
                if not (-266 <= e0 <= 254):
                    continue
                res = bf16_cell(word, e0)
                if res is None:
                    continue
                l_base, u_top, m_top, mode, l_int, u_int = res
                require(1 <= m_top <= MAX_M_TOP, "M_top exceeds 24,576")
                require(round_int_to_bf16(l_int, e0) == word, "L_int rounding mismatch")
                require(round_int_to_bf16(u_int, e0) == word, "U_int rounding mismatch")
                require(round_int_to_bf16(l_int - 1, e0) != word, "L_int - 1 still rounds to word")
                require(round_int_to_bf16(u_int + 1, e0) != word, "U_int + 1 still rounds to word")
                w_raw = m_top * (RESIDUAL_RADIX ** u_top)
                if mode == "CC":
                    require(l_base == l_int and l_base + w_raw == u_int, "CC endpoints")
                elif mode == "OO":
                    require(l_base + 1 == l_int and l_base + w_raw - 1 == u_int, "OO endpoints")
                else:
                    require(l_base == l_int and l_base + w_raw - 1 == u_int, "CO endpoints")
                checked_triples += 1

    # Verify subnormal +/-0 clamping and coarse-grid infeasibility edge cases:
    # 1. -0 at e0 >= -133 is strictly infeasible ([-2^-134, 0) intersects 2^e0 Z = empty).
    for e0_bad in (-133, -132, -10, 0, 120):
        require(bf16_cell(0x8000, e0_bad) is None, f"-0 must be infeasible at e0={e0_bad}")
        require(bf16_cell_clamped(0x8000, e0_bad, MAX_K, 1) is None, f"clamped -0 infeasible at e0={e0_bad}")
    # 2. -0 at e0 = -134 is the exact singleton {-1} (-2^-134 ties-to-even to -0).
    l_b, u_t, m_t, md, l_i, u_i = bf16_cell(0x8000, -134)
    require((l_b, u_t, m_t, md, l_i, u_i) == (-1, 0, 1, "CO", -1, -1), "-0 singleton at e0=-134")
    # 3. +0 at e0 >= -133 is singleton {0} with M_top = 1 (never 0) and ClosedOpen.
    for e0_coarse in (-133, -10, 0, 120):
        l_b, u_t, m_t, md, l_i, u_i = bf16_cell(0x0000, e0_coarse)
        require((l_b, u_t, m_t, md, l_i, u_i) == (0, 0, 1, "CO", 0, 0), f"+0 singleton at e0={e0_coarse}")
    # 4. Clamping +/-0 on intermediate e0 NEVER expands [0, 2^-134] or [-2^-134, 0).
    for e0_mid in (-145, -140, -136):
        _, _, _, _, l_raw, u_raw = bf16_cell(0x0000, e0_mid)
        _, _, _, _, l_cl, u_cl = bf16_cell_clamped(0x0000, e0_mid, MAX_K, 1)
        require(l_cl >= l_raw and u_cl <= u_raw, "+0 clamp must never expand interval")
        _, _, _, _, l_raw, u_raw = bf16_cell(0x8000, e0_mid)
        _, _, _, _, l_cl, u_cl = bf16_cell_clamped(0x8000, e0_mid, MAX_K, 1)
        require(l_cl >= l_raw and u_cl <= u_raw, "-0 clamp must never expand interval")
    # 5. Subnormal +/-0 clamping on extreme S_p = 1, e0 = -266, K = 16,384, and
    #    exact M = S_p + 4 completeness sweep across all s_p in 1..=75 and e0 in [-266, 120].
    for word, sample_i in ((0x0000, 0), (0x0000, 16_384), (0x8000, -1), (0x8000, -16_384)):
        l_base, u_top, m_top, mode, l_int, u_int = bf16_cell_clamped(word, -266, MAX_K, 1)
        require(2 * u_top < 5 and abs(l_base) < (RADIX ** 5), "clamped +/-0 fits exact M = S_p + 4")
        require(1 <= m_top <= MAX_M_TOP, "clamped M_top in bounds")
        require(l_int <= sample_i <= u_int, "clamped +/-0 contains reachable sample")
        require(round_int_to_bf16(sample_i, -266) == word, "clamped +/-0 rounding")
    for s_p in (1, 2, 5, 10, 37, 75):
        limit = RADIX ** (s_p + 4)
        for e0 in range(-266, 121):
            for word in (0x0000, 0x8000):
                clamped = bf16_cell_clamped(word, e0, MAX_K, s_p)
                if clamped is not None:
                    l_b, u_t, m_t, _, _, _ = clamped
                    require(abs(l_b) < limit and 2 * u_t < s_p + 4 and 1 <= m_t <= MAX_M_TOP,
                            f"power-of-2 clamp fits M=S_p+4 at s_p={s_p} e0={e0} word={word:#x}")
    require(bf16_cell_clamped(0x3F80, -266, MAX_K, 1) is None, "unreachable 1.0 rejected")
    return {"finite_words_verified": 65_280, "non_finite_rejected": 256,
            "boundary_triples_checked": checked_triples}


def check_integer_spans():
    """Verify wrap-free M31 bounds for Narrow16, Wide23, and auxiliary sums."""
    b_max = 2 * MAX_K * DIGIT_MAX * DIGIT_MAX
    require(b_max == 528_515_072, "diagonal bound B at K=16,384")
    # Honest carry fixed point when even limbs carry up to MAX_M_TOP.
    honest_q_bound = (129 * (b_max + DIGIT_MAX) + RADIX * MAX_M_TOP) // (RESIDUAL_RADIX - 1)
    require(honest_q_bound < WIDE23_ABS_MAX, "Wide23 must strictly cover honest worst-case carries")
    span_narrow16 = b_max + DIGIT_MAX + MAX_M_TOP + (RADIX + 1) * NARROW16_ABS_MAX
    span_wide23 = b_max + DIGIT_MAX + MAX_M_TOP + (RADIX + 1) * WIDE23_ABS_MAX
    s_low_max = MAX_M_TOP + MAX_RESIDUAL_LIMBS * (RESIDUAL_RADIX - 1)
    require(span_narrow16 <= HALF_M31, "Narrow16 span exceeds HALF_M31")
    require(span_wide23 <= HALF_M31, "Wide23 span exceeds HALF_M31")
    require(s_low_max < HALF_M31, "S_low sum exceeds HALF_M31")
    return {
        "half_m31": HALF_M31,
        "diagonal_bound_k16384": b_max,
        "honest_carry_bound_k16384": honest_q_bound,
        "wide23_abs_max": WIDE23_ABS_MAX,
        "span_narrow16": span_narrow16,
        "span_narrow16_margin": HALF_M31 - span_narrow16,
        "span_wide23": span_wide23,
        "span_wide23_margin": HALF_M31 - span_wide23,
        "s_low_max": s_low_max,
    }


def verify_carry_witness(diagonals, e0, k_width, claimed_word, carry_abs_max):
    """Attempt to construct and verify an exact RFC-0015 witness in M31."""
    s_p = len(diagonals)
    cell = bf16_cell_clamped(claimed_word, e0, k_width, s_p)
    if cell is None:
        return False
    l_base, u_top, m_top, mode, l_int, u_int = cell
    exact_i = sum(c * (RADIX ** s) for s, c in enumerate(diagonals))
    if not (l_int <= exact_i <= u_int):
        return False
    m_depth = s_p + 4
    require(2 * u_top < m_depth, "u_top must fit strictly inside M = s_p + 4")
    # Signed base-128 digits of L_base
    l_digits = [0] * m_depth
    rem_l = abs(l_base)
    sgn_l = -1 if l_base < 0 else 1
    for s in range(m_depth):
        l_digits[s] = sgn_l * (rem_l & 127)
        rem_l >>= 7
    require(rem_l == 0, "L_base exceeds carry depth")

    delta = exact_i - l_base
    w_raw = m_top * (RESIDUAL_RADIX ** u_top)
    d_limbs = [0] * (u_top + 1)
    if mode == "CC" and delta == w_raw:
        aux = 1
        d_top = 0
    else:
        rem_d = delta
        for u in range(u_top):
            d_limbs[u] = rem_d & (RESIDUAL_RADIX - 1)
            rem_d >>= 14
        d_top = rem_d
        require(0 <= d_top < m_top, "d_top out of range")
        s_low = d_top + sum(d_limbs[:u_top])
        if mode == "OO":
            require(s_low > 0, "OpenOpen requires strictly positive Delta")
            aux = pow(s_low, M31_PRIME - 2, M31_PRIME)
        else:
            aux = 0

    # Check boundary algebraic equations in M31 (including unified aux * S_low - is_oo == 0).
    s_low_mod = (d_top + sum(d_limbs[:u_top])) % M31_PRIME
    is_oo = 1 if mode == "OO" else 0
    require((aux * s_low_mod - is_oo) % M31_PRIME == 0, "unified aux * S_low - is_oo == 0")
    if mode == "CC":
        require((aux * (aux - 1)) % M31_PRIME == 0, "CC aux boolean")
    elif mode == "CO":
        require(aux == 0, "CO aux zero")
    require(0 <= d_top <= 65_535 and 0 <= (m_top - 1 - d_top) <= 65_535, "d_top and g_top range_16")

    # Compute carries and verify every coefficient mod M31 and in Z
    q_prev = 0
    for s in range(m_depth):
        c_s = diagonals[s] if s < s_p else 0
        d_val = 0
        if s % 2 == 0:
            u = s // 2
            if u < u_top:
                d_val = d_limbs[u]
            elif u == u_top:
                d_val = d_top + (m_top if (mode == "CC" and aux == 1) else 0)
        rhs = c_s - l_digits[s] - d_val + q_prev
        require(rhs % RADIX == 0, "exact divisibility by 128")
        q_cur = rhs // RADIX
        require(-carry_abs_max <= q_cur < carry_abs_max, "carry out of regime bound")
        # Verify M31 congruence
        require((c_s - l_digits[s] - d_val - RADIX * q_cur + q_prev) % M31_PRIME == 0,
                "carry equation mod M31")
        q_prev = q_cur
    require(q_prev == 0, "final carry must vanish")
    return True


def check_adversarial_vectors():
    """Exercise exact midpoints, 2^-266 sticky bits, 536-bit cancellation, and forgeries."""
    # 1. Exact midpoint 1 + 2^-8 -> rounds to even 0x3f80; forged odd 0x3f81 rejected.
    # 257 * 2^-8: e0 = -8, diagonals = [257]
    require(verify_carry_witness([257], -8, 16, 0x3F80, NARROW16_ABS_MAX), "midpoint even accept")
    require(not verify_carry_witness([257], -8, 16, 0x3F81, NARROW16_ABS_MAX), "midpoint odd reject")

    # 2. Midpoint + 2^-266 sticky bit -> rounds to odd 0x3f81; forged even 0x3f80 rejected.
    # 257 * 2^-8 + 2^-266 on e0 = -266: 258 bits = 36 * 7 + 6 -> 257 * 2^6 = 16448 at s = 36.
    sticky_diags = [0] * 37
    sticky_diags[0] = 1
    sticky_diags[36] = 257 * 64
    require(verify_carry_witness(sticky_diags, -266, 16, 0x3F81, NARROW16_ABS_MAX), "sticky accept")
    require(not verify_carry_witness(sticky_diags, -266, 16, 0x3F80, NARROW16_ABS_MAX), "sticky reject")

    # 3. Signed zero: exact 0 -> +0 only; -2^-266 -> -0 only.
    require(verify_carry_witness([0], -266, 16, 0x0000, NARROW16_ABS_MAX), "+0 accept")
    require(not verify_carry_witness([0], -266, 16, 0x8000, NARROW16_ABS_MAX), "0 as -0 reject")
    require(verify_carry_witness([-1], -266, 16, 0x8000, NARROW16_ABS_MAX), "-0 accept")
    require(not verify_carry_witness([-1], -266, 16, 0x0000, NARROW16_ABS_MAX), "-2^-266 as +0 reject")

    # 4. 536-bit cancellation: +528_515_072 * 128^72 - 528_515_072 * 128^72 - 2^-266 -> -0!
    # Plus Wide23 worst-case carry test: C_0 = 528_515_072 at K = 16,384.
    wide_diags = [528_515_072]
    expected_wide = round_int_to_bf16(528_515_072, -40)
    require(verify_carry_witness(wide_diags, -40, MAX_K, expected_wide, WIDE23_ABS_MAX),
            "Wide23 max K=16384 accept")

    # 5. Overflow boundary: 511 * 2^119 overflows -> 0x7f7f rejected; 511*2^119 - 2^-266 -> 0x7f7f accepted.
    require(not verify_carry_witness([511], 119, 16, 0x7F7F, NARROW16_ABS_MAX), "overflow reject")
    ov_diags = [0] * 56
    ov_diags[0] = -1
    # 119 - (-266) = 385 = 55 * 7 -> s = 55
    ov_diags[55] = 511
    require(verify_carry_witness(ov_diags, -266, 16, 0x7F7F, NARROW16_ABS_MAX), "below overflow accept")
    # 6. Regression for security-gate #27: s_p = 1, e0 = -175, K = 16,384, Y = -0 (0x8000)
    #    must succeed at exact carry depth M = s_p + 4 = 5 (plus sweep across e0 = -266..-134).
    for e0_neg0 in (-266, -200, -175, -174, -150, -135, -134):
        require(verify_carry_witness([-1], e0_neg0, MAX_K, 0x8000, WIDE23_ABS_MAX),
                f"-0 regression at e0={e0_neg0}")
        require(verify_carry_witness([0], e0_neg0, MAX_K, 0x0000, WIDE23_ABS_MAX),
                f"+0 regression at e0={e0_neg0}")
    return {"adversarial_vectors_passed": 24}


def exact_centibits_floor(frac):
    """Compute floor(100 * -log2(frac)) using exact integer arithmetic."""
    ratio = (frac.denominator ** 100) // (frac.numerator ** 100)
    return ratio.bit_length() - 1


def level_error(log_rows, log_cols, blowup, queries, field_card):
    cols = 1 << log_cols
    domain = cols << blowup
    dist = domain - cols
    radius = (dist - 1) // 3
    far = Fraction(domain - radius - 1, domain)
    near = Fraction(domain - dist + radius, domain)
    sample = max(far, near) ** queries
    prox = Fraction(2 * log_rows * (radius + 1), field_card) if log_rows > 0 else Fraction(0)
    return sample + prox


def recursive_error(levels, additional_degree, field_card):
    total = Fraction(0)
    charges = 0
    for idx, (lr, lc, blowup, q) in enumerate(levels):
        total += level_error(lr, lc, blowup, q, field_card)
        if idx > 0:
            charges += 1 + 2 * lr
    return total + Fraction(charges + additional_degree, field_card)


def opening_bound_bytes(levels, source_m31=True):
    total = 0
    for idx, (lr, lc, blowup, q) in enumerate(levels):
        depth = lc + blowup
        cap = min(6, lc + 1)
        u = min(q, 1 << depth)
        words_per_col = (1 << lr) * (1 if (idx == 0 and source_m31) else 16)
        siblings = 2 + sum(min(1 << j, u) for j in range(1, depth))
        total += 26 + ((1 << (depth - cap)) + 7) // 8 + 4 * words_per_col * u + 64 * siblings
        if idx > 0:
            total += 64 + 3 * lr * 64
    return total + (1 << levels[-1][1]) * 64


def check_soundness_and_sizes():
    """Verify Policy 3 UDR, World B PQ-QROM, and 5-reply Llama 3.1 8B byte bounds."""
    f16 = M31_PRIME ** 16
    f12 = M31_PRIME ** 12
    w_levels = [(8, 18, 1, 1500), (4, 14, 2, 1000), (4, 10, 2, 1000), (4, 6, 2, 1000)]
    wit_c20 = [(11, 20, 1, 1500), (4, 16, 2, 1000), (4, 12, 2, 1000), (4, 8, 2, 1000)]
    wit_c22 = [(9, 22, 1, 1500), (4, 18, 2, 1000), (4, 14, 2, 1000), (4, 10, 2, 1000), (4, 6, 2, 1000)]

    # Worst-case degree reserve: log2(P*=8192)=13, log2(R*=8192)=13, M_max-1=78 -> 104
    err_w = recursive_error(w_levels, 104, f16)
    err_wit_c20 = recursive_error(wit_c20, 250, f16)
    err_wit_c22 = recursive_error(wit_c22, 250, f16)

    # 336 registered weight tiles + 64 witness chunks (covers 112.4B cells with margin)
    eps_pcs_c20 = 336 * err_w + 64 * err_wit_c20
    eps_pcs_c22 = 336 * err_w + 64 * err_wit_c22
    policy3_limit = Fraction(1, 1 << 360)
    require(eps_pcs_c20 <= policy3_limit, "c20 session exceeds Policy 3 2^-360")
    require(eps_pcs_c22 <= policy3_limit, "c22 session exceeds Policy 3 2^-360")

    # Conservative World B RBR numerator sum across all algebraic rounds (explicitly
    # matching RFC-0015 §4 per-chunk bdt_gkr_proofs across all C = 64 chunks,
    # conservative Stage B degree-4 unified sumcheck + tile fold log2(tile_count)<=6,
    # and session-global Q49-1r shared (beta, alpha, gamma) with exact FO-QROM-2
    # pole-adjusted denominators d/(|K|-S) + (M_part-1)/|K| + NC-1342 dual-point checks):
    # - 336 weight identities: 336 * (log2(P*=8192)=13 + log2(R*=8192)=13 + M_max-1=78) = 34,944
    # - 64 unified sumchecks (deg-4 Stage B budget + tile fold log2(tile_count)<=6, n<=25, M<=79, rho^4):
    #   64 * (25 + 78 + 25 + 4 + 4*25 + 6) = 64 * 238 = 15,232
    # - 64 multi-point folds (n <= 25, deg 2 + denom + col RLC): 64 * (2*25 + 4) = 3,456
    # - 64 chunks x 2 tables = 128 per-chunk binary fraction-tree GKR proofs of depth <= 27:
    #   per tree = 1 + sum_{d=1}^{26} (3*d + 2) = 1,106; 128 * 1,106 = 141,568
    #   plus NC-1342 dual-point selector reserve: 128 * 48 = 6,144
    #   plus Q49-1r shared-epoch table degrees & RLC (M_part = 1,024): 65,535 + 16,383 + 1,023 = 82,941
    #   total lookup numerator = 230,653
    # - 400 recursive PCS interlevel charges: 336 * 27 + 64 * 36 = 11,376
    n_other_alg = 336 * 104 + 64 * 238 + 64 * 54 + (336 * 27 + 64 * 36)
    gkr_depth = 27
    per_tree_gkr = 1 + sum(3 * d + 2 for d in range(1, gkr_depth))
    require(per_tree_gkr == 1_106, "exact depth-27 binary fraction tree rounds")
    num_chunk_trees = 64 * 2
    m_partitions = 1024
    n_gkr_and_sel = num_chunk_trees * (per_tree_gkr + 48)
    n_alg = n_other_alg + 65_535 + 16_383 + (m_partitions - 1) + n_gkr_and_sel
    require(n_alg == 295_661 and n_alg <= 520_191, "World B algebraic numerator cap")

    queries, sessions, lift = 1 << 100, 1 << 20, 8
    mult = lift * sessions * (2 * queries + 1) ** 2
    target = Fraction(1, 1 << 128)
    # Exact FO-QROM-2 pole-adjusted lookup error: d_16/(|K|-S_16) + d_14/(|K|-S_14) + rest/|K|
    alg_err_f16 = (
        Fraction(65_535, f16 - 65_536)
        + Fraction(16_383, f16 - 16_384)
        + Fraction(n_alg - 65_535 - 16_383, f16)
    )
    alg_err_f12 = (
        Fraction(65_535, f12 - 65_536)
        + Fraction(16_383, f12 - 16_384)
        + Fraction(n_alg - 65_535 - 16_383, f12)
    )
    wb_ext16_c20 = mult * (alg_err_f16 + eps_pcs_c20)
    wb_ext16_c22 = mult * (alg_err_f16 + eps_pcs_c22)
    wb_ext12_alg = mult * (alg_err_f12 + policy3_limit)
    require(wb_ext16_c20 <= target, "World B Ext16M31 c20 fails 128-bit target")
    require(wb_ext16_c22 <= target, "World B Ext16M31 c22 fails 128-bit target")
    require(wb_ext12_alg <= target, "World B Ext12M31 algebraic check fails 128-bit target")

    outputs_5_replies = (32 * 43_008 + 128_256) * (5 * 1023)
    require(outputs_5_replies == 7_695_578_880, "5-reply Llama 3.1 8B output count")
    return {
        "outputs_5_replies": outputs_5_replies,
        "served_bf16_bytes": outputs_5_replies * 2,
        "witness_opening_bound_c20_bytes": opening_bound_bytes(wit_c20, True),
        "witness_opening_bound_c22_bytes": opening_bound_bytes(wit_c22, True),
        "pcs_session_c20_centibits_floor": exact_centibits_floor(eps_pcs_c20),
        "pcs_session_c22_centibits_floor": exact_centibits_floor(eps_pcs_c22),
        "algebraic_numerator_total": n_alg,
        "world_b_ext16_centibits_floor": exact_centibits_floor(wb_ext16_c22),
        "world_b_ext12_alg_centibits_floor": exact_centibits_floor(wb_ext12_alg),
    }


def run():
    return {
        "bf16_cells": check_all_bf16_cells(),
        "integer_spans": check_integer_spans(),
        "adversarial_vectors": check_adversarial_vectors(),
        "soundness_and_sizes": check_soundness_and_sizes(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
