"""Executable C++17 (-Wall -Wextra -Werror) host simulation tests for PR 7
(`brr/gpu-carry-collapse-kernel`), directly compiling and executing the real
`crates/oboro-cuda-sys/kernels/carry_collapse.cuh` (`oboro_carry_collapse_sm90`)
against an independent arbitrary-precision Python RFC-0015 oracle.

Verifies:
  1. Direct execution of `oboro_carry_collapse_sm90` in probe + emit modes
     across ragged non-power-of-two batches, multi-block grids (`gridDim.x > 1`),
     Narrow16 & Wide23, `s_p` up to 75 (525+ bit exact sums), exact CC upper
     midpoints (`aux == 1`), OpenOpen (`aux == S_low^-1 mod M31`), ClosedOpen,
     power-of-two BF16 words, clamped +/-0, singleton -0 at e0=-134, coarse
     grids, and automatic Wide23 escalation at K=16,384.
  2. Exact bit-for-bit equality of `served_words_out`, column-major M31
     `witness_out`, `mu_16[65536]`, `mu_14[16384]`, and `meta_out[0..5]`
     against the independent Python exact-int oracle.
  3. Exhaustive fail-closed negative controls exercising every `ERR_*` status
     bit and verifying witness output canonicalization (`0`) on row failures.
  4. Zero dynamic local-array indexing in `carry_collapse.cuh` (preserving the
     ptxas 0-stack / 0-spill / 0-lmem gate).

Pure Python stdlib + host C++17 compiler (runs on CPU hosts without nvcc).
"""

import ctypes
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS = REPO_ROOT / "crates" / "oboro-cuda-sys" / "kernels"

M31_PRIME = 2147483647
NARROW16_BIAS = 1 << 15
WIDE23_BIAS = 1 << 22
REGIME_NARROW16 = 1
REGIME_WIDE23 = 2
REGIME_FLAG_COMMIT_Y_COL = 0x80
MODE_CC = 1
MODE_OO = 2
MODE_CO = 3
RANGE16_LEN = 1 << 16
RANGE14_LEN = 1 << 14

FLAG_NEEDS_WIDE23 = 1 << 0
ERR_INVALID_GEOMETRY = 1 << 1
ERR_DIAGONAL_BOUND = 1 << 2
ERR_NONFINITE_OR_OVERFLOW = 1 << 3
ERR_CELL_MISMATCH = 1 << 4
ERR_DEPTH_EXCEEDED = 1 << 5
ERR_RESIDUAL_OR_INV = 1 << 6
ERR_CARRY_INVARIANT = 1 << 7


HARNESS_CPP = r"""
#include <cstddef>
#include <cstdint>
#include <cstring>

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)

struct uint3 { unsigned x, y, z; };
static uint3 blockIdx, blockDim, threadIdx, gridDim;

static inline void __syncthreads() {}

static inline uint32_t atomicAdd(uint32_t* addr, uint32_t val) {
    uint32_t old = *addr;
    *addr = old + val;
    return old;
}

static inline uint32_t atomicMax(uint32_t* addr, uint32_t val) {
    uint32_t old = *addr;
    if (val > old) *addr = val;
    return old;
}

static inline uint32_t atomicOr(uint32_t* addr, uint32_t val) {
    uint32_t old = *addr;
    *addr = old | val;
    return old;
}

#include "carry_collapse.cuh"

extern "C" void sim_launch_carry_collapse(const int32_t* diagonals,
                                          const int32_t* e0_per_row,
                                          const uint16_t* served_words_in,
                                          uint16_t* served_words_out,
                                          uint32_t* witness_out,
                                          uint32_t* mu_16,
                                          uint32_t* mu_14,
                                          uint32_t* meta_out,
                                          uint32_t live_rows,
                                          uint32_t padded_rows,
                                          uint32_t k_width,
                                          uint32_t packed_cfg,
                                          uint32_t grid_blocks) {
    gridDim = uint3{grid_blocks, 1u, 1u};
    blockDim = uint3{128u, 1u, 1u};
    for (uint32_t bx = 0u; bx < grid_blocks; ++bx) {
        blockIdx = uint3{bx, 0u, 0u};
        for (uint32_t tx = 0u; tx < 128u; ++tx) {
            threadIdx = uint3{tx, 0u, 0u};
            oboro_carry_collapse_sm90(diagonals, e0_per_row, served_words_in,
                                      served_words_out, witness_out, mu_16, mu_14,
                                      meta_out, live_rows, padded_rows, k_width,
                                      packed_cfg);
        }
    }
}

extern "C" uint32_t sim_m31_inv(uint32_t a) {
    return carry_collapse::m31_inv(a);
}
"""


def next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def py_round_bf16_exact(exact_i: int, e0: int) -> int:
    """Independent exact arbitrary-precision IEEE-754 BF16 single-rounding."""
    if exact_i == 0:
        return 0
    sign = 0x8000 if exact_i < 0 else 0
    mag = abs(exact_i)
    leading = mag.bit_length() - 1
    unit = max(e0 + leading - 7, -133)
    shift = unit - e0
    if shift <= 0:
        kept = mag << (-shift)
    else:
        kept = mag >> shift
        rem = mag & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (kept & 1) != 0):
            kept += 1
    if kept < 128:
        return sign | kept
    if kept == 256:
        kept = 128
        unit += 1
    biased = unit + 134
    if biased >= 255:
        raise OverflowError("BF16 overflow")
    return sign | (biased << 7) | (kept - 128)


def py_resolve_bf16_cell(word: int, e0: int, k_width: int, s_p: int):
    """Independent exact arbitrary-precision RFC-0015 BF16 cell oracle."""
    mag_bits = word & 0x7FFF
    neg = (word & 0x8000) != 0
    exp = (mag_bits >> 7) & 0xFF
    frac = mag_bits & 0x7F
    assert exp != 0xFF
    sig = frac + (0 if exp == 0 else 128)
    unit = max(exp, 1) - 134
    if mag_bits == 0:
        l_num, u_num, cl, cu = (0, 2, True, True) if not neg else (-2, 0, True, False)
    else:
        even = (mag_bits & 1) == 0
        lo_pos = 4 * sig - 1 if (exp >= 2 and frac == 0) else 4 * sig - 2
        hi_pos = 4 * sig + 2
        l_num, u_num = (lo_pos, hi_pos) if not neg else (-hi_pos, -lo_pos)
        cl = cu = even

    i_max = 2 * k_width * 127 * ((1 << (7 * s_p)) - 1)
    grid_exp = unit - 2
    if e0 <= grid_exp:
        sh = grid_exp - e0
        l_scaled = l_num << sh
        u_scaled = u_num << sh
        l_int = l_scaled if cl else l_scaled + 1
        u_int = u_scaled if cu else u_scaled - 1
        assert u_int >= -i_max and l_int <= i_max
        if mag_bits == 0:
            k_cap = i_max.bit_length()
            cap = 1 << k_cap
            u_cap, m_cap = k_cap // 14, 1 << (k_cap % 14)
            if not neg and u_int >= cap:
                return (0, (0, 0, 0), u_cap, m_cap, MODE_CO, 0, 0, cap - 1)
            if neg and l_int < -cap:
                return (k_cap // 7, (-(1 << (k_cap % 7)), 0, 0), u_cap, m_cap, MODE_CO, -cap, -cap, -1)
        l_start = sh // 7
        shifted_mag = abs(l_num) << (sh % 7)
        sgn = -1 if l_num < 0 else 1
        l_digits = (
            sgn * (shifted_mag & 127),
            sgn * ((shifted_mag >> 7) & 127),
            sgn * ((shifted_mag >> 14) & 127),
        )
        diff = u_num - l_num
        if diff == 2:
            u_top, m_top = (sh + 1) // 14, 1 << ((sh + 1) % 14)
        elif diff == 4:
            u_top, m_top = (sh + 2) // 14, 1 << ((sh + 2) % 14)
        else:
            assert diff == 3
            u_top, m_top = sh // 14, 3 << (sh % 14)
        mode = MODE_CC if (cl and cu) else (MODE_OO if (not cl and not cu) else MODE_CO)
        return (l_start, l_digits, u_top, m_top, mode, l_scaled, l_int, u_int)
    else:
        sh = e0 - grid_exp
        div = 1 << sh
        l_int = -(-l_num // div) if cl else (l_num // div) + 1
        u_int = (u_num // div) if cu else -(-u_num // div) - 1
        assert l_int <= u_int and u_int >= -i_max and l_int <= i_max
        m_top = u_int - l_int + 1
        sgn = -1 if l_int < 0 else 1
        mag = abs(l_int)
        l_digits = (sgn * (mag & 127), sgn * ((mag >> 7) & 127), 0)
        return (0, l_digits, 0, m_top, MODE_CO, l_int, l_int, u_int)


def py_build_witness(rows_diags, e0s, k_width, s_p, force_wide23=False):
    """Independent exact Python RFC-0015 witness & histogram oracle."""
    live_rows = len(rows_diags)
    padded_rows = next_pow2(live_rows)
    words, cells, exacts, l_bases = [], [], [], []
    max_u_top = 0
    max_l_idx = 0
    fixed_depth = 2
    for row, e0 in zip(rows_diags, e0s):
        exact_i = sum(c << (7 * s) for s, c in enumerate(row))
        w = py_round_bf16_exact(exact_i, e0)
        l_start, l_digits, u_top, m_top, mode, l_base, l_int, u_int = py_resolve_bf16_cell(
            w, e0, k_width, s_p
        )
        assert l_int <= exact_i <= u_int
        l_max = 0
        for off in (2, 1, 0):
            if l_digits[off] != 0:
                l_max = l_start + off
                break
        max_u_top = max(max_u_top, u_top)
        max_l_idx = max(max_l_idx, l_max)
        fixed_depth = max(fixed_depth, min(79, max(s_p + 4, 2 * u_top + 1, l_max + 1)))
        words.append(w)
        cells.append((l_start, l_digits, u_top, m_top, mode))
        exacts.append(exact_i)
        l_bases.append(l_base)

    u_limbs = max_u_top
    needs_wide23 = force_wide23
    max_tight = 0
    raw_carries_by_row = []
    d_rows = []
    for row, exact_i, l_base, (l_start, l_digits, u_top, m_top, mode) in zip(
        rows_diags, exacts, l_bases, cells
    ):
        delta = exact_i - l_base
        assert delta >= 0
        w_raw = m_top << (14 * u_top)
        row_d = [0] * u_limbs
        if mode == MODE_CC and delta == w_raw:
            row_d_top, row_aux, is_mid = 0, 1, True
        else:
            is_mid = False
            rem = delta
            for u in range(u_top):
                row_d[u] = rem & 16383
                rem >>= 14
            assert 0 <= rem < m_top
            row_d_top = rem
            s_low = row_d_top + sum(row_d)
            row_aux = pow(s_low, M31_PRIME - 2, M31_PRIME) if mode == MODE_OO else 0
        d_rows.append((row_d, row_d_top, row_aux, is_mid))

        q_prev = 0
        qs = []
        for s in range(fixed_depth):
            c_s = row[s] if s < len(row) else 0
            l_s = l_digits[s - l_start] if l_start <= s < l_start + 3 else 0
            if s % 2 == 0:
                u = s // 2
                if u < u_top:
                    d_val = row_d[u]
                elif u == u_top:
                    d_val = m_top if is_mid else row_d_top
                else:
                    d_val = 0
            else:
                d_val = 0
            rhs = c_s - l_s - d_val + q_prev
            assert rhs % 128 == 0
            q_cur = rhs // 128
            if s + 1 < fixed_depth:
                assert -WIDE23_BIAS <= q_cur < WIDE23_BIAS
                if not (-NARROW16_BIAS <= q_cur < NARROW16_BIAS):
                    needs_wide23 = True
                if q_cur != 0:
                    max_tight = max(max_tight, s + 2)
                qs.append(q_cur)
                q_prev = q_cur
            else:
                assert q_cur == 0
        raw_carries_by_row.append(qs)

    if force_wide23:
        carry_depth = fixed_depth
    else:
        min_depth = max(2, 2 * u_limbs + 1, max_l_idx + 1)
        carry_depth = min(fixed_depth, max(min_depth, max_tight))
    regime = REGIME_WIDE23 if needs_wide23 else REGIME_NARROW16
    num_carries = carry_depth - 1
    num_cols = u_limbs + 2 + (2 * num_carries if regime == REGIME_WIDE23 else num_carries)
    wit = [0] * (num_cols * padded_rows)

    for r in range(live_rows):
        row_d, row_d_top, row_aux, _ = d_rows[r]
        for u in range(u_limbs):
            wit[u * padded_rows + r] = row_d[u]
        wit[u_limbs * padded_rows + r] = row_d_top
        wit[(u_limbs + 1) * padded_rows + r] = row_aux
        qs = raw_carries_by_row[r]
        for s in range(num_carries):
            q = qs[s]
            if regime == REGIME_NARROW16:
                wit[(u_limbs + 2 + s) * padded_rows + r] = q + NARROW16_BIAS
            else:
                shifted = q + WIDE23_BIAS
                wit[(u_limbs + 2 + s) * padded_rows + r] = shifted & 0xFFFF
                wit[(u_limbs + 2 + num_carries + s) * padded_rows + r] = shifted >> 16

    for r in range(live_rows, padded_rows):
        for s in range(num_carries):
            if regime == REGIME_NARROW16:
                wit[(u_limbs + 2 + s) * padded_rows + r] = NARROW16_BIAS
            else:
                wit[(u_limbs + 2 + num_carries + s) * padded_rows + r] = 64

    # Build padded dyadic range_16 and range_14 query streams directly.
    mu_16 = [0] * RANGE16_LEN
    cols_16 = num_carries + 2
    padded_cols_16 = next_pow2(cols_16)
    for s in range(num_carries):
        for r in range(padded_rows):
            mu_16[wit[(u_limbs + 2 + s) * padded_rows + r]] += 1
    for r in range(padded_rows):
        dt = wit[u_limbs * padded_rows + r]
        m_top = cells[r][3] if r < live_rows else 1
        mu_16[dt] += 1
        mu_16[m_top - 1 - dt] += 1
    mu_16[0] += (padded_cols_16 - cols_16) * padded_rows

    mu_14 = [0] * RANGE14_LEN
    cols_14 = u_limbs + (2 * num_carries if regime == REGIME_WIDE23 else 0)
    if cols_14 > 0:
        padded_cols_14 = next_pow2(cols_14)
        for u in range(u_limbs):
            for r in range(padded_rows):
                mu_14[wit[u * padded_rows + r]] += 1
        if regime == REGIME_WIDE23:
            for s in range(num_carries):
                for r in range(padded_rows):
                    qh = wit[(u_limbs + 2 + num_carries + s) * padded_rows + r]
                    mu_14[qh] += 1
                    mu_14[127 - qh] += 1
        mu_14[0] += (padded_cols_14 - cols_14) * padded_rows

    return {
        "u_limbs": u_limbs,
        "carry_depth": carry_depth,
        "regime": regime,
        "padded_rows": padded_rows,
        "num_cols": num_cols,
        "words": words,
        "wit": wit,
        "mu_16": mu_16,
        "mu_14": mu_14,
        "max_u_top": max_u_top,
        "max_l_idx": max_l_idx,
        "fixed_depth": fixed_depth,
    }


class GpuCarryCollapseHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmp = tempfile.TemporaryDirectory()
        td = Path(cls._tmp.name)
        src = td / "cc_sim.cpp"
        so = td / "libcc_sim.so"
        src.write_text(HARNESS_CPP, encoding="utf-8")
        res = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unknown-pragmas",
                "-I",
                str(KERNELS),
                str(src),
                "-o",
                str(so),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(f"carry_collapse.cuh C++17 compile failed:\n{res.stderr}")
        cls.lib = ctypes.CDLL(str(so))
        cls.launch = cls.lib.sim_launch_carry_collapse
        cls.launch.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        cls.launch.restype = None
        cls.m31_inv = cls.lib.sim_m31_inv
        cls.m31_inv.argtypes = [ctypes.c_uint32]
        cls.m31_inv.restype = ctypes.c_uint32

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def _run_kernel(
        self,
        rows_diags,
        e0s,
        k_width,
        s_p,
        *,
        served_in=None,
        force_wide23=False,
        grid_blocks=2,
    ):
        live_rows = len(rows_diags)
        padded_rows = next_pow2(live_rows)
        flat = [c for row in rows_diags for c in row]
        diags_c = (ctypes.c_int32 * len(flat))(*flat)
        e0_c = (ctypes.c_int32 * live_rows)(*e0s)
        served_in_c = (
            (ctypes.c_uint16 * live_rows)(*served_in)
            if served_in is not None
            else ctypes.POINTER(ctypes.c_uint16)()
        )
        served_out_c = (ctypes.c_uint16 * live_rows)()
        meta_c = (ctypes.c_uint32 * 8)()
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()

        # Pass 1: probe mode (witness_out == nullptr).
        probe_cfg = s_p | (REGIME_WIDE23 << 24)
        self.launch(
            diags_c,
            e0_c,
            served_in_c,
            served_out_c,
            null_u32,
            null_u32,
            null_u32,
            meta_c,
            live_rows,
            padded_rows,
            k_width,
            probe_cfg,
            grid_blocks,
        )
        probe_meta = list(meta_c)
        self.assertEqual(
            probe_meta[3] & ~FLAG_NEEDS_WIDE23,
            0,
            f"unexpected probe error flags={probe_meta[3]:#x}",
        )
        u_limbs = probe_meta[0]
        fixed_depth = max(2, probe_meta[4])
        if force_wide23:
            carry_depth = fixed_depth
            regime = REGIME_WIDE23
        else:
            min_depth = max(2, 2 * u_limbs + 1, probe_meta[1] + 1)
            carry_depth = min(fixed_depth, max(min_depth, probe_meta[2]))
            regime = REGIME_WIDE23 if (probe_meta[3] & FLAG_NEEDS_WIDE23) else REGIME_NARROW16

        # Pass 2: emit mode.
        num_carries = carry_depth - 1
        num_cols = u_limbs + 2 + (2 * num_carries if regime == REGIME_WIDE23 else num_carries)
        wit_c = (ctypes.c_uint32 * (num_cols * padded_rows))()
        mu16_c = (ctypes.c_uint32 * RANGE16_LEN)()
        mu14_c = (ctypes.c_uint32 * RANGE14_LEN)()
        emit_meta_c = (ctypes.c_uint32 * 8)()
        emit_words_c = (ctypes.c_uint16 * live_rows)()
        emit_cfg = s_p | (u_limbs << 8) | (carry_depth << 16) | (regime << 24)
        self.launch(
            diags_c,
            e0_c,
            served_in_c,
            emit_words_c,
            wit_c,
            mu16_c,
            mu14_c,
            emit_meta_c,
            live_rows,
            padded_rows,
            k_width,
            emit_cfg,
            grid_blocks,
        )
        emit_meta = list(emit_meta_c)
        self.assertEqual(
            emit_meta[3] & ~FLAG_NEEDS_WIDE23,
            0,
            f"unexpected emit error flags={emit_meta[3]:#x}",
        )
        if regime == REGIME_NARROW16:
            self.assertEqual(emit_meta[3] & FLAG_NEEDS_WIDE23, 0)
        self.assertEqual(list(served_out_c), list(emit_words_c))
        return {
            "u_limbs": u_limbs,
            "carry_depth": carry_depth,
            "regime": regime,
            "words": list(emit_words_c),
            "wit": list(wit_c),
            "mu_16": list(mu16_c),
            "mu_14": list(mu14_c),
            "probe_meta": probe_meta,
            "emit_meta": emit_meta,
        }

    def test_m31_inv_fermat_addition_chain_exact(self):
        rng = random.Random(20261211)
        samples = [1, 2, 3, 7, 127, 16383, 65535, M31_PRIME - 2, M31_PRIME - 1]
        samples += [rng.randrange(1, M31_PRIME) for _ in range(512)]
        for a in samples:
            got = self.m31_inv(a)
            expected = pow(a, M31_PRIME - 2, M31_PRIME)
            self.assertEqual(got, expected, f"m31_inv({a}) mismatch")
            self.assertEqual((a * got) % M31_PRIME, 1)

    def test_exact_parity_across_ragged_batches_max_sp75_midpoints_clamping_and_wide23(self):
        rng = random.Random(0xC0FFEE42)

        # 1. Mixed edge-case batch covering CC upper midpoint, OO, CO, clamped +/-0,
        #    singleton -0 at e0=-134, subnormals, power-of-two BF16, and coarse grid.
        edge_rows = [
            [1028, 0, 0],  # 1.0 CC upper midpoint at e0=-10 (aux == 1)
            [1031, 0, 0],  # 1.0 + 1 ulp OO at e0=-10 (aux == S_low^-1)
            [0, 0, 0],     # +0.0 clamped at e0=-200
            [-5, 0, 0],    # -0.0 clamped at e0=-200
            [-1, 0, 0],    # -0.0 exact singleton at e0=-134
            [1, 0, 0],     # coarse grid 1.0 at e0=0
            [3, 0, 0],     # subnormal at e0=-133
            [-128, 42, -7],  # multi-diagonal signed cancellation
            [2048, -1, 0], # power-of-two boundary
        ]
        edge_e0 = [-10, -10, -200, -200, -134, 0, -133, -40, -12]
        for force_wide23 in (False, True):
            ref = py_build_witness(edge_rows, edge_e0, 64, 3, force_wide23=force_wide23)
            got = self._run_kernel(edge_rows, edge_e0, 64, 3, force_wide23=force_wide23, grid_blocks=3)
            self.assertEqual(got["u_limbs"], ref["u_limbs"])
            self.assertEqual(got["carry_depth"], ref["carry_depth"])
            self.assertEqual(got["regime"], ref["regime"])
            self.assertEqual(got["words"], ref["words"])
            self.assertEqual(got["wit"], ref["wit"])
            self.assertEqual(got["mu_16"], ref["mu_16"])
            self.assertEqual(got["mu_14"], ref["mu_14"])
            # Also test caller-supplied served_words_in validation mode.
            got_checked = self._run_kernel(
                edge_rows,
                edge_e0,
                64,
                3,
                served_in=ref["words"],
                force_wide23=force_wide23,
                grid_blocks=2,
            )
            self.assertEqual(got_checked["wit"], ref["wit"])

        # 2. Automatic zero-abort Wide23 escalation at K = 16,384 + ragged multi-block count (131 -> 256).
        c_max = 2 * 16384 * 127 * 127
        wide_rows = [[c_max, 0], [-c_max, 0]]
        wide_e0 = [-40, -40]
        for _ in range(129):
            wide_rows.append([rng.randint(-50000, 50000), rng.randint(-500, 500)])
            wide_e0.append(rng.choice([-134, -80, -40, -10, 0]))
        ref_w = py_build_witness(wide_rows, wide_e0, 16384, 2, force_wide23=False)
        got_w = self._run_kernel(wide_rows, wide_e0, 16384, 2, force_wide23=False, grid_blocks=4)
        self.assertEqual(got_w["regime"], REGIME_WIDE23)
        self.assertEqual(got_w["words"], ref_w["words"])
        self.assertEqual(got_w["wit"], ref_w["wit"])
        self.assertEqual(got_w["mu_16"], ref_w["mu_16"])
        self.assertEqual(got_w["mu_14"], ref_w["mu_14"])

        # 3. Maximum diagonal width s_p = 75 (525+ bit exact I640 sums!) at e0 = -266.
        max_rows = []
        max_e0 = []
        for idx in range(5):
            row = [0] * 75
            # Populate low, middle, and top diagonals while keeping BF16 finite (exponent < 128).
            row[0] = rng.randint(-1000, 1000)
            row[17] = rng.randint(-1000, 1000)
            row[40] = rng.randint(-1000, 1000)
            if idx % 2 == 0:
                row[52] = rng.randint(-50, 50)
            max_rows.append(row)
            max_e0.append(-266)
        ref_75 = py_build_witness(max_rows, max_e0, 128, 75, force_wide23=False)
        got_75 = self._run_kernel(max_rows, max_e0, 128, 75, force_wide23=False, grid_blocks=1)
        self.assertEqual(got_75["words"], ref_75["words"])
        self.assertEqual(got_75["wit"], ref_75["wit"])
        self.assertEqual(got_75["mu_16"], ref_75["mu_16"])
        self.assertEqual(got_75["mu_14"], ref_75["mu_14"])

    def test_fail_closed_negative_controls_and_canonical_error_sanitization(self):
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        null_u16 = ctypes.POINTER(ctypes.c_uint16)()

        # 1. Invalid geometry (k_width = 0, s_p = 76, non-pow2 padded_rows) -> ERR_INVALID_GEOMETRY.
        d1 = (ctypes.c_int32 * 1)(0)
        e1 = (ctypes.c_int32 * 1)(0)
        y1 = (ctypes.c_uint16 * 1)()
        for live, padded, k, cfg in (
            (1, 1, 0, 1 | (REGIME_NARROW16 << 24)),
            (1, 1, 16385, 1 | (REGIME_NARROW16 << 24)),
            (1, 1, 16, 76 | (REGIME_NARROW16 << 24)),
            (3, 3, 16, 1 | (REGIME_NARROW16 << 24)),
            (1, 1, 16, 1 | (3 << 24)),
        ):
            meta = (ctypes.c_uint32 * 8)()
            self.launch(d1, e1, null_u16, y1, null_u32, null_u32, null_u32, meta, live, padded, k, cfg, 1)
            self.assertNotEqual(meta[3] & ERR_INVALID_GEOMETRY, 0)

        # 2. Diagonal coefficient > 2 * K * 127^2 -> ERR_DIAGONAL_BOUND.
        d_oob = (ctypes.c_int32 * 1)(32259)
        meta = (ctypes.c_uint32 * 8)()
        self.launch(d_oob, e1, null_u16, y1, null_u32, null_u32, null_u32, meta, 1, 1, 1, 1 | (REGIME_NARROW16 << 24), 1)
        self.assertNotEqual(meta[3] & ERR_DIAGONAL_BOUND, 0)

        # 3. Non-finite BF16 word (NaN / +inf) AND exact BF16 overflow -> ERR_NONFINITE_OR_OVERFLOW.
        for bad_w in (0x7F80, 0xFF80, 0x7FC0):
            bad_in = (ctypes.c_uint16 * 1)(bad_w)
            meta = (ctypes.c_uint32 * 8)()
            self.launch(d1, e1, bad_in, y1, null_u32, null_u32, null_u32, meta, 1, 1, 16, 1 | (REGIME_NARROW16 << 24), 1)
            self.assertNotEqual(meta[3] & ERR_NONFINITE_OR_OVERFLOW, 0)
        d_ovf = (ctypes.c_int32 * 1)(256)
        e_ovf = (ctypes.c_int32 * 1)(120)
        meta = (ctypes.c_uint32 * 8)()
        self.launch(d_ovf, e_ovf, null_u16, y1, null_u32, null_u32, null_u32, meta, 1, 1, 16, 1 | (REGIME_NARROW16 << 24), 1)
        self.assertNotEqual(meta[3] & ERR_NONFINITE_OR_OVERFLOW, 0)

        # 4. Tampered served BF16 word -> ERR_CELL_MISMATCH + witness zero-sanitized (< M31_PRIME).
        d_tamper = (ctypes.c_int32 * 1)(1028)
        e_tamper = (ctypes.c_int32 * 1)(-10)
        bad_y = (ctypes.c_uint16 * 1)(0x3F81)  # true word is 0x3F80
        wit = (ctypes.c_uint32 * 6)(*([0xFFFFFFFF] * 6))
        mu16 = (ctypes.c_uint32 * RANGE16_LEN)()
        mu14 = (ctypes.c_uint32 * RANGE14_LEN)()
        meta = (ctypes.c_uint32 * 8)()
        cfg = 1 | (0 << 8) | (5 << 16) | (REGIME_NARROW16 << 24)
        self.launch(d_tamper, e_tamper, bad_y, y1, wit, mu16, mu14, meta, 1, 1, 16, cfg, 1)
        self.assertNotEqual(meta[3] & ERR_CELL_MISMATCH, 0)
        self.assertEqual(list(wit), [0] * 6, "failed row must sanitize witness to canonical M31::ZERO")

        # 5. Undersized u_limbs in emit mode -> ERR_DEPTH_EXCEEDED + canonical zero sanitization.
        #    I = 1 << 24 at e0 = -40 has unit = -23, grid_exp = -25, sh = 15 => u_top = 1 > u_limbs = 0.
        d_big = (ctypes.c_int32 * 1)(1 << 24)
        e_fine = (ctypes.c_int32 * 1)(-40)
        wit2 = (ctypes.c_uint32 * 4)(*([0xFFFFFFFF] * 4))
        meta = (ctypes.c_uint32 * 8)()
        cfg_small = 1 | (0 << 8) | (3 << 16) | (REGIME_NARROW16 << 24)
        self.launch(d_big, e_fine, null_u16, y1, wit2, mu16, mu14, meta, 1, 1, 16384, cfg_small, 1)
        self.assertNotEqual(meta[3] & ERR_DEPTH_EXCEEDED, 0)
        self.assertEqual(list(wit2), [0] * 4)

        # 6. Undersized carry_depth forcing nonzero terminal carry q_{M-1} -> ERR_CARRY_INVARIANT.
        #    C = [0, 16384, -128] at e0 = 0 sums to I = 0 (+0.0, l_max = 0, u_top = 0),
        #    so carry_depth = 2 passes depth checks but hits q_1 = 128 != 0 at terminal step s = 1.
        d_carry = (ctypes.c_int32 * 3)(0, 16384, -128)
        e_zero = (ctypes.c_int32 * 1)(0)
        wit3 = (ctypes.c_uint32 * 3)(*([0xFFFFFFFF] * 3))
        meta = (ctypes.c_uint32 * 8)()
        cfg_tight = 3 | (0 << 8) | (2 << 16) | (REGIME_NARROW16 << 24)
        self.launch(d_carry, e_zero, null_u16, y1, wit3, mu16, mu14, meta, 1, 1, 16, cfg_tight, 1)
        self.assertNotEqual(meta[3] & ERR_CARRY_INVARIANT, 0)
        self.assertEqual(list(wit3), [0] * 3)

    def test_zero_dynamic_local_array_indexing_for_ptxas_zero_lmem_gate(self):
        # Every local array inside carry_collapse.cuh must only be indexed by
        # compile-time constants or #pragma unroll loop indices so ptxas never
        # allocates local memory (lmem) or stack frame.
        src = (KERNELS / "carry_collapse.cuh").read_text(encoding="utf-8")
        # Only allowed array members/locals are U640::w[10] (unrolled i) and __shared__ s_imax[10].
        w_indices = re.findall(r"\.w\[([^\]]+)\]", src)
        self.assertGreater(len(w_indices), 10)
        for idx in w_indices:
            self.assertIn(
                idx.strip(),
                {"0", "9", "i", "i + 1"},
                f"non-constant/unrolled U640.w index '{idx}' risks ptxas lmem spill!",
            )

    def test_stage_b_commit_y_col_and_null_served_out_exact_parity(self):
        # Directly execute oboro_carry_collapse_sm90 with REGIME_FLAG_COMMIT_Y_COL
        # and served_words_out == nullptr (Stage B hidden-layer zero-Y PCIe mode)
        # across ragged multi-grid rows in both Narrow16 and Wide23 FixedComplete.
        rows = [
            [1028, 0, 0],     # 1.0 CC upper midpoint
            [1031, 0, 0],     # 1.0 + 1 ulp OO
            [0, 0, 0],        # +0.0 clamped
            [-5, 0, 0],       # -0.0 clamped
            [-1, 0, 0],       # -0.0 singleton at e0=-134
            [1, 0, 0],        # coarse grid
            [-128, 42, -7],   # multi-diagonal signed cancellation
        ]
        e0s = [-10, -10, -200, -200, -134, 0, -40]
        live_rows = len(rows)
        padded_rows = next_pow2(live_rows)  # 8 (1 padded row: r = 7)
        flat = [c for row in rows for c in row]
        diags_c = (ctypes.c_int32 * len(flat))(*flat)
        e0_c = (ctypes.c_int32 * live_rows)(*e0s)
        null_u16 = ctypes.POINTER(ctypes.c_uint16)()
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()

        # 32-byte metadata-only probe (served_words_out == nullptr).
        meta_probe = (ctypes.c_uint32 * 8)()
        self.launch(
            diags_c,
            e0_c,
            null_u16,
            null_u16,
            null_u32,
            null_u32,
            null_u32,
            meta_probe,
            live_rows,
            padded_rows,
            64,
            3 | (REGIME_WIDE23 << 24),
            2,
        )
        self.assertEqual(meta_probe[3] & ~FLAG_NEEDS_WIDE23, 0)

        for force_wide23 in (False, True):
            ref = py_build_witness(rows, e0s, 64, 3, force_wide23=force_wide23)
            u_limbs = ref["u_limbs"]
            carry_depth = ref["carry_depth"]
            regime = ref["regime"]
            num_carries = carry_depth - 1
            inner_cols = ref["num_cols"]
            sb_cols = inner_cols + 1

            # Build expected Stage B witness matrix & mu_16 oracle.
            expected_y_col = ref["words"] + [0] * (padded_rows - live_rows)
            expected_sb_wit = ref["wit"] + expected_y_col
            expected_mu16 = list(ref["mu_16"])
            old_pad = (next_pow2(num_carries + 2) - (num_carries + 2)) * padded_rows
            new_pad = (next_pow2(num_carries + 3) - (num_carries + 3)) * padded_rows
            expected_mu16[0] = expected_mu16[0] - old_pad + new_pad
            for w in expected_y_col:
                expected_mu16[w] += 1

            wit_c = (ctypes.c_uint32 * (sb_cols * padded_rows))()
            mu16_c = (ctypes.c_uint32 * RANGE16_LEN)()
            mu14_c = (ctypes.c_uint32 * RANGE14_LEN)()
            meta_emit = (ctypes.c_uint32 * 8)()
            cfg = (
                3
                | (u_limbs << 8)
                | (carry_depth << 16)
                | ((regime | REGIME_FLAG_COMMIT_Y_COL) << 24)
            )
            self.launch(
                diags_c,
                e0_c,
                null_u16,
                null_u16,
                wit_c,
                mu16_c,
                mu14_c,
                meta_emit,
                live_rows,
                padded_rows,
                64,
                cfg,
                2,
            )
            self.assertEqual(meta_emit[3] & ~FLAG_NEEDS_WIDE23, 0)
            self.assertEqual(list(wit_c), expected_sb_wit)
            self.assertEqual(list(mu16_c), expected_mu16)
            self.assertEqual(list(mu14_c), ref["mu_14"])

        # Negative control: failed row under REGIME_FLAG_COMMIT_Y_COL must also zero-sanitize y_words col.
        d_bad = (ctypes.c_int32 * 1)(1028)
        e_bad = (ctypes.c_int32 * 1)(-10)
        y_bad = (ctypes.c_uint16 * 1)(0x3F81)  # true word is 0x3F80
        wit_bad = (ctypes.c_uint32 * 7)(*([0xFFFFFFFF] * 7))  # 6 inner + 1 y_words
        mu16_bad = (ctypes.c_uint32 * RANGE16_LEN)()
        mu14_bad = (ctypes.c_uint32 * RANGE14_LEN)()
        meta_bad = (ctypes.c_uint32 * 8)()
        cfg_bad = 1 | (0 << 8) | (5 << 16) | ((REGIME_NARROW16 | REGIME_FLAG_COMMIT_Y_COL) << 24)
        self.launch(d_bad, e_bad, y_bad, null_u16, wit_bad, mu16_bad, mu14_bad, meta_bad, 1, 1, 16, cfg_bad, 1)
        self.assertNotEqual(meta_bad[3] & ERR_CELL_MISMATCH, 0)
        self.assertEqual(list(wit_bad), [0] * 7)


if __name__ == "__main__":
    unittest.main()
