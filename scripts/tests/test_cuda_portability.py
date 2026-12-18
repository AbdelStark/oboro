"""Host verification tests for multi-GPU CUDA portability (Hopper and Blackwell)
and `scripts/brr/cpu-bench.sh --compare`.

Pure Python stdlib + host C/C++ compilers (runs on CPU hosts without nvcc).
"""

import ast
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

if __package__:
    from . import cuda_host
else:
    import cuda_host

REPO_ROOT = Path(__file__).resolve().parents[2]


class CudaPortabilityHostTests(unittest.TestCase):
    def test_device_generator_requires_the_matched_numerical_runtime(self):
        tree = ast.parse((REPO_ROOT / "scripts/llama31-device-generate.py").read_text())
        main = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "main")
        guard, = [s for s in main.body if isinstance(s, ast.If)
                  and any(isinstance(c, ast.Constant) and c.value == "unexpected numerical runtime"
                          for c in ast.walk(s))]
        code = compile(ast.Module(body=[guard], type_ignores=[]), "<generator>", "exec")

        def check(version, capability, count=1, numpy="2.1.3"):
            torch, np = Mock(), Mock()
            torch.__version__, np.__version__ = version, numpy
            torch.cuda.device_count.return_value = count
            torch.cuda.get_device_capability.return_value = capability
            exec(code, {"torch": torch, "np": np})

        for version, capability in [("2.6.0+cu124", (9, 0)), ("2.8.0+cu129", (10, 3))]:
            check(version, capability)
            other = (9, 0) if capability == (10, 3) else (10, 3)
            for args in [(version, other), (version, (10, 0)), ("2.8.0+cu128", capability),
                         (version, capability, 2), (version, capability, 1, "2.2.0")]:
                with self.subTest(args=args), self.assertRaisesRegex(ValueError, "numerical runtime"):
                    check(*args)

    def test_driver_c_compiles_cleanly_for_all_supported_sm_targets(self):
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("no host C compiler available")
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Minimal CUDA Driver API stub header covering every symbol in driver.c + direct_io.h.
            (td / "cuda.h").write_text(
                """#pragma once
#include <stddef.h>
#include <stdint.h>
#define CUDAAPI
typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
enum {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2
};
enum {
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
};
enum { CU_CTX_SCHED_BLOCKING_SYNC = 4 };
enum { CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 2 };
CUresult cuInit(unsigned int);
CUresult cuDeviceGet(CUdevice *, int);
CUresult cuDeviceGetAttribute(int *, int, CUdevice);
CUresult cuDeviceGetName(char *, int, CUdevice);
CUresult cuDeviceGetPCIBusId(char *, int, CUdevice);
CUresult cuDeviceTotalMem(size_t *, CUdevice);
CUresult cuCtxDestroy(CUcontext);
CUresult cuCtxPushCurrent(CUcontext);
CUresult cuCtxPopCurrent(CUcontext *);
CUresult cuCtxGetCurrent(CUcontext *);
CUresult cuModuleLoadData(CUmodule *, const void *);
CUresult cuModuleGetFunction(CUfunction *, CUmodule, const char *);
CUresult cuFuncGetAttribute(int *, int, CUfunction);
CUresult cuMemAlloc(CUdeviceptr *, size_t);
CUresult cuMemFree(CUdeviceptr);
CUresult cuMemHostAlloc(void **, size_t, unsigned int);
CUresult cuMemFreeHost(void *);
CUresult cuMemcpyHtoD(CUdeviceptr, const void *, size_t);
CUresult cuMemcpyDtoH(void *, CUdeviceptr, size_t);
CUresult cuMemsetD8(CUdeviceptr, unsigned char, size_t);
CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                        unsigned, CUstream, void **, void **);
""",
                encoding="utf-8",
            )
            driver_c = cuda_host.driver_source(td)
            for major, minor in ((9, 0), (10, 0), (10, 3), (12, 0)):
                obj = td / f"driver_sm{major}{minor}.o"
                res = subprocess.run(
                    [
                        cc,
                        "-std=gnu11",
                        "-O2",
                        "-fPIC",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        f"-DOBORO_TARGET_SM_MAJOR={major}",
                        f"-DOBORO_TARGET_SM_MINOR={minor}",
                        "-I",
                        str(td),
                        "-I",
                        str(cuda_host.DRIVER_C.parent),
                        "-c",
                        str(driver_c),
                        "-o",
                        str(obj),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"driver.c failed to compile for sm_{major}{minor}:\n{res.stderr}",
                )

    def test_gemv_cu_typechecks_for_hopper_and_blackwell_paths(self):
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("no host C++ compiler available")
        kernels_dir = REPO_ROOT / "crates/oboro-cuda-sys/kernels"
        # Replace inline PTX asm blocks with a variadic helper that still type-checks
        # every C++ operand expression inside the asm constraint lists.
        asm_re = re.compile(r"asm\s+volatile\s*\((.*?)\);", re.DOTALL)
        constraint_re = re.compile(r'"[+=]?[rl]"\s*\(')

        def rewrite_asm(match):
            body = match.group(1)
            ops = []
            for m in constraint_re.finditer(body):
                depth, idx = 1, m.end()
                while idx < len(body) and depth > 0:
                    if body[idx] == "(":
                        depth += 1
                    elif body[idx] == ")":
                        depth -= 1
                    idx += 1
                ops.append(body[m.end() : idx - 1].strip())
            return f"_oboro_use({', '.join(ops)});" if ops else "(void)0;"

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            stub = """#pragma once
#include <cstddef>
#include <cstdint>
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __constant__
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; };
extern uint3 blockIdx, blockDim, threadIdx, gridDim;
unsigned __byte_perm(unsigned, unsigned, unsigned);
unsigned __brev(unsigned);
int __clzll(long long);
int __clz(unsigned);
int __popc(unsigned);
unsigned min(unsigned, unsigned);
unsigned max(unsigned, unsigned);
unsigned __reduce_max_sync(unsigned, unsigned);
unsigned __reduce_min_sync(unsigned, unsigned);
unsigned __reduce_add_sync(unsigned, unsigned);
unsigned __ballot_sync(unsigned, bool);
unsigned __shfl_sync(unsigned, unsigned, int);
unsigned __shfl_up_sync(unsigned, unsigned, unsigned);
unsigned atomicExch(unsigned *, unsigned);
uint64_t __cvta_generic_to_shared(const void *);
template <typename T> T __shfl_xor_sync(unsigned, T, int);
template <typename T, typename U> T atomicAdd(T *, U);
template <typename T, typename U> T atomicMax(T *, U);
template <typename T, typename U> T atomicOr(T *, U);
template <typename T> T atomicCAS(T *, T, T);
template <typename... Args> inline void _oboro_use(Args &&...) {}
inline void __syncthreads() {}
inline void __syncwarp(unsigned = 0xffffffffu) {}
"""
            (td / "cuda_stub.h").write_text(stub, encoding="utf-8")
            for p in kernels_dir.iterdir():
                if p.suffix in (".cu", ".cuh"):
                    cleaned = asm_re.sub(rewrite_asm, p.read_text(encoding="utf-8"))
                    (td / p.name).write_text(cleaned, encoding="utf-8")

            for cuda_arch in (900, 1000, 1030, 1200):
                res = subprocess.run(
                    [
                        cxx,
                        "-x",
                        "c++",
                        "-std=c++17",
                        "-O2",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-Wno-unknown-pragmas",
                        "-Wno-unused-parameter",
                        "-include",
                        str(td / "cuda_stub.h"),
                        f"-D__CUDA_ARCH__={cuda_arch}",
                        "-I",
                        str(td),
                        "-fsyntax-only",
                        str(td / "gemv.cu"),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"gemv.cu typecheck failed for __CUDA_ARCH__={cuda_arch}:\n{res.stderr}",
                )

    def test_ptxas_entries_driver_checked_functions_and_kernel_globals_bijection(self):
        kernels_dir = REPO_ROOT / "crates/oboro-cuda-sys/kernels"
        ptxas_rs = (REPO_ROOT / "crates/oboro-cuda-sys/src/ptxas.rs").read_text(encoding="utf-8")
        driver_c = (REPO_ROOT / "crates/oboro-cuda-sys/src/driver.c").read_text(encoding="utf-8")

        ptxas_block = re.search(r"const ENTRIES:.*?=\s*\[(.*?)\];", ptxas_rs, re.DOTALL)
        self.assertIsNotNone(ptxas_block)
        ptxas_entries = set(re.findall(r'"(oboro_[a-z0-9_]+)"', ptxas_block.group(1)))

        driver_entries = set(
            re.findall(r'checked_function\([^,]+,\s*&[^,]+,\s*"(oboro_[a-z0-9_]+)"\)', driver_c)
        )

        kernel_entries = set()
        global_re = re.compile(
            r'extern\s+"C"\s+__global__(?:\s+__launch_bounds__\([^)]*\))?\s+void\s+(oboro_[a-z0-9_]+)\s*\(',
            re.DOTALL,
        )
        for p in kernels_dir.iterdir():
            if p.suffix in (".cu", ".cuh"):
                kernel_entries.update(global_re.findall(p.read_text(encoding="utf-8")))

        self.assertEqual(
            ptxas_entries,
            kernel_entries,
            f"ptxas::ENTRIES != kernel __global__ entrypoints: diff={ptxas_entries ^ kernel_entries}",
        )
        self.assertEqual(
            driver_entries,
            kernel_entries,
            f"driver.c checked_function != kernel __global__ entrypoints: diff={driver_entries ^ kernel_entries}",
        )
        self.assertGreaterEqual(len(ptxas_entries), 38)


class CpuBenchCompareTests(unittest.TestCase):
    def _sample(self, commit, claims_bytes, prove_ms, verify_ms, merkle_mp, *, target_cpu="native"):
        return {
            "schema_version": 1,
            "kind": "oboro_cpu_surrogate_bench",
            "evidence_class": "cpu_host_surrogate",
            "commit_short": commit,
            "host": {
                "target_cpu": target_cpu,
                "sha512_backend": "avx2_x86_64",
            },
            "fixture": {
                "activation_source": "docs/measurements/llama31-8b-layer0-q/input.bf16",
            },
            "receipt_bytes": {
                "claims_frame_bytes": claims_bytes,
                "opening_bytes": 3_665_793,
                "total_bytes": claims_bytes + 3_665_793,
            },
            "prover": {
                "source_build_wall_ms": 880.0,
                "tile_prove_wall_ms": prove_ms,
                "opening_encode_wall_ms": 0.56,
                "profile_wall_ms": {
                    "claims_encode": 0.04,
                    "claims_hash": 0.07,
                    "activation_fold": 1.2,
                    "weight_gemv": 5.5,
                    "ligerito": 400.0,
                },
            },
            "verifier": {
                "replay_wall_ms": verify_ms,
                "claims_decode_wall_ms": 0.30,
                "profile_wall_ms": {
                    "row_fold": 12.0,
                    "rounding_check": 0.20,
                },
            },
            "micro_kernels": {
                "claims_frame_avg_64x": {
                    "encode_ms": 0.035,
                    "hash_ms": 0.066,
                    "decode_ms": 0.270,
                },
                "circle_fft_m31_log19": {"m_elements_per_s": 50.0},
                "circle_fft_ext16_log16": {"m_elements_per_s": 10.0},
                "circle_fft_ext16_log19": {"m_elements_per_s": 8.0},
                "fold_rows": {"m_diagonals_per_s": 100.0},
                "sha512": {
                    "stream_1way_mb_s": 600.0,
                    "parallel_4way_mb_s": 1100.0,
                    "merkle_pairs_mpairs_s": merkle_mp,
                },
            },
            "derived_roofline": {
                "evidence_class": "DerivedRoofline",
                "measured_hardware_claims_permitted": False,
                "estimated_session_claims_bytes": claims_bytes * 1_878_842,
                "estimated_issuer_cpu_s_per_reply_surrogate": 100.0,
            },
        }

    def test_compare_json_and_table_compute_exact_ratios_and_warn_on_mismatch(self):
        script = REPO_ROOT / "scripts/brr/cpu-bench.sh"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            base_p = td / "base.json"
            cand_p = td / "cand.json"
            out_p = td / "diff.json"
            base_p.write_text(
                json.dumps(self._sample("aaa1111", 71_712, 900.0, 260.0, 3.75)),
                encoding="utf-8",
            )
            cand_p.write_text(
                json.dumps(
                    self._sample("bbb2222", 61_895, 500.0, 100.0, 5.25, target_cpu="x86-64-v3")
                ),
                encoding="utf-8",
            )
            res = subprocess.run(
                ["bash", str(script), "--compare", str(base_p), str(cand_p), "--json", "--out", str(out_p)],
                capture_output=True,
                text=True,
                check=True,
            )
            diff = json.loads(res.stdout)
            self.assertEqual(diff["evidence_class"], "cpu_host_surrogate")
            self.assertFalse(diff["measured_hardware_claims_permitted"])
            self.assertTrue(any("target_cpu differs" in w for w in diff["warnings"]))
            by_label = {m["label"]: m for m in diff["metrics"]}
            self.assertAlmostEqual(by_label["prover.tile_prove"]["ratio"], 1.8, places=3)
            self.assertAlmostEqual(by_label["verifier.replay"]["ratio"], 2.6, places=3)
            self.assertAlmostEqual(by_label["sha512_merkle_pairs"]["ratio"], 1.4, places=3)
            self.assertLess(by_label["claims_frame_bytes"]["delta_pct"], -13.0)
            self.assertTrue(out_p.is_file())

            # Also verify human-readable table mode succeeds cleanly.
            tbl = subprocess.run(
                ["bash", str(script), "--compare", str(base_p), str(cand_p)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("CPU surrogate diff (aaa1111 -> bbb2222", tbl.stdout)
            self.assertIn("verifier.replay", tbl.stdout)
            self.assertIn("2.60x", tbl.stdout)

    def test_compare_rejects_untagged_or_permitted_hardware_claims_fail_closed(self):
        script = REPO_ROOT / "scripts/brr/cpu-bench.sh"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            good = td / "good.json"
            bad_cls = td / "bad_cls.json"
            bad_roof = td / "bad_roof.json"
            s = self._sample("aaa1111", 71_712, 900.0, 260.0, 3.75)
            good.write_text(json.dumps(s), encoding="utf-8")

            s_cls = json.loads(json.dumps(s))
            s_cls["evidence_class"] = "measured_gpu"
            bad_cls.write_text(json.dumps(s_cls), encoding="utf-8")

            s_roof = json.loads(json.dumps(s))
            s_roof["derived_roofline"]["measured_hardware_claims_permitted"] = True
            bad_roof.write_text(json.dumps(s_roof), encoding="utf-8")

            for bad in (bad_cls, bad_roof):
                res = subprocess.run(
                    ["bash", str(script), "--compare", str(good), str(bad)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0, f"should reject {bad.name}")


if __name__ == "__main__":
    unittest.main()
