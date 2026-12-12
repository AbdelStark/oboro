"""Verify the projection finiteness gate on the actual CUDA norm reduction."""

import ast
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock

if __package__:
    from . import test_generator_attention_tiles as attention
    from . import test_generator_decode_tiles as tiles
else:
    import test_generator_attention_tiles as attention
    import test_generator_decode_tiles as tiles


CHECK = r"""
extern "C" int check() {
    CtaPool pool(256);
    g_active = &pool;
    blockDim.x = 256;
    for (auto &warp : warps) pthread_barrier_init(&warp, nullptr, 32);
    int failures = 0;
    for (unsigned w = 0; w <= 0xffff; ++w) {
        bool finite = (w & 0x7fff) <= 0x7f7f;
        failures += norm_word(w) != (finite ? w : 0x7f80u);
    }
    for (int k : {4096, 14336}) {
        std::vector<uint16_t> row(k);
        for (int i = 0; i < 259; ++i) {
            std::fill(row.begin(), row.end(), i & 1 ? 0x7f7f : 0);
            if (i < 256) {
                // Every NaN payload and both infinities, one per thread,
                // in different K stripes of zero and maximal finite rows.
                row[(257*i) % k] = (i < 128 ? 0x7f80 : 0xff80) | (i & 127);
            } else if (i == 258) {
                row[0] = 0x7f81;
                row[k/2 + 63] = 0xff80;
                row[k-1] = 0x7fff;
            }
            double norm = -1;
            pool.run_cta([&] { row_l2_norms(row.data(), k, k, 1.0, &norm); });
            failures += norm != oboro_bf16_row_l2_host(row.data(), k, 1.0);
            if (i == 256) failures += norm != 0;
            else if (i == 257) failures += !(norm > 0 && norm < 0x1p135);
            else failures += norm != CUDART_INF;
        }
    }
    for (auto &warp : warps) pthread_barrier_destroy(&warp);
    return failures;
}
"""


@unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
class WeightSetupTests(unittest.TestCase):
    def test_setup_groups_checks_and_singleton_reuse(self):
        source = (tiles.FIDELITY.parent / "llama31-device-generate.py").read_text()
        fn = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.FunctionDef) and node.name == "_projection_weights")
        ns = {"ptr": lambda tensor: tensor}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "<generator>", "exec"), ns)
        prepare = ns["_projection_weights"]
        torch, kernels = MagicMock(), MagicMock()
        torch.int16 = "i16"
        torch.empty.return_value.__len__.return_value = 12
        torch.empty.return_value.narrow.side_effect = lambda _, start, n: (start, n)
        finite = torch.isfinite.return_value.all.return_value.item
        finite.return_value = True

        def matrix(rows=2):
            w = MagicMock(dtype="i16", is_cuda=True, shape=(rows, 4096))
            w.data_ptr.return_value = 16
            w.is_contiguous.return_value = True
            w.__len__.return_value = rows
            return w

        torch.cat.side_effect = lambda matrices: matrix(sum(map(len, matrices)))
        slots = [(i, 4096, 2) for i in range(6)]
        raw = {i: matrix() for i in range(6)}
        groups = [3, 1, 2]
        weights, norms = prepare(torch, kernels, 0, raw.copy(), slots, groups)
        self.assertIs(weights[3], raw[3])
        self.assertEqual(norms, {0: (0, 6), 3: (6, 2), 4: (8, 4)})
        self.assertEqual(torch.cat.call_count, 2)
        self.assertEqual(kernels.row_l2.call_count, 3)
        finite.return_value = False
        with self.assertRaisesRegex(ValueError, "nonfinite model weight"):
            prepare(torch, kernels, 0, raw.copy(), slots, groups)
        for attr, value in (("dtype", "bf16"), ("is_cuda", False), ("shape", (4096, 2)),
                            ("is_contiguous.return_value", False), ("data_ptr.return_value", 2)):
            bad = matrix()
            bad.configure_mock(**{attr: value})
            kernels.row_l2.reset_mock()
            with self.assertRaisesRegex(ValueError, "invalid projection tensor"):
                prepare(torch, kernels, 0, raw | {1: bad}, slots, groups)
            kernels.row_l2.assert_not_called()

    def test_all_nonfinite_bf16_words_reach_projection_gate(self):
        source = (tiles.FIDELITY / "bf16_forward.cu").read_text()
        start = source.index("__global__ void row_l2_norms")
        end = source.index("// Certify a (t x rows)", start)
        kernel = "#define __dsqrt_ru host_exact::dsqrt_ru\n" + source[start:end]
        with tempfile.TemporaryDirectory() as directory:
            lib = tiles.compile_lanes(directory, attention.MODEL + kernel + CHECK)
            self.assertEqual(lib.check(), 0)
