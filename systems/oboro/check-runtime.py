"""Run inside the built adapter image on CPU, before a provider launch."""

import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy
import safetensors
import torch

base = Path("/opt/oboro")
scripts = base / "src/scripts"
sys.path.insert(0, str(scripts))
sys.path.insert(0, str(scripts / "fidelity"))
canonical = importlib.import_module("canonical")
canonical_ops = importlib.import_module("canonical_ops")

spec = importlib.util.spec_from_file_location(
    "numeric", scripts / "llama31-l1-numeric.py"
)
numeric = importlib.util.module_from_spec(spec)
spec.loader.exec_module(numeric)


def check(condition, message):
    if not condition:
        raise ValueError(message)


# The issuer and receiver are built for x86-64-v3.
cpu = Path("/proc/cpuinfo").read_text().splitlines()
flags = set(next(line for line in cpu if line.startswith("flags")).split())
check(
    {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"} <= flags,
    "the host CPU lacks x86-64-v3",
)

check(
    (str(torch.__version__), numpy.__version__, safetensors.__version__)
    == ("2.6.0+cu124", "2.1.3", "0.5.3"),
    "unexpected numerical runtime",
)
check(os.environ.get("OBORO_REPLAY_ARCHIVES") == "1", "expected indexed native replay")
check(os.environ.get("OBORO_PACKED_CLAIMS") == "1", "expected packed OBPC issuance")
gemv = base / "bf16_gemv.so"
check(
    os.environ.get("OBORO_BF16_GEMV") == str(gemv),
    "expected physical BF16 GEMV dispatch",
)
kernels = importlib.import_module("canonical_linear")._kernels(str(gemv))
check(
    callable(kernels.oboro_bf16_gemv) and callable(kernels.oboro_bf16_certify),
    "missing GEMV certification kernels",
)
check(
    callable(kernels.oboro_bf16_lattice_bins)
    and callable(canonical_ops._host_rounder(str(gemv))),
    "missing exact integer fallback or host BF16 rounding",
)
blocked = importlib.import_module("llama31-l1-batch")
check(callable(blocked.block), "missing blocked prefill entry point")
check(
    callable(kernels.oboro_bf16_attention) and callable(blocked.DeviceAttention.open),
    "missing certified causal attention",
)
if os.environ.get("OBORO_BF16_FORWARD"):
    check(os.environ["OBORO_BF16_FORWARD"] == str(gemv), "expected one numerical library")
    device = importlib.import_module("llama31-device-generate")
    device.Kernels(str(gemv))  # Resolves every device graph entry point or raises.
ctl = importlib.import_module("llama31_l1_model_pins")
check(ctl.record()["digest_w_prime"] == "sha512:" + ctl.CHANGED_K, "control digest pin")
numeric.load_kv()
canonical_ops._unaries()  # Reads and authenticates the registered lookup table.
rope = base / "src/crates/oboro/src/public_bf16_singleton"
long = (rope / "rope-positions-0-1023.bin").read_bytes()
check(hashlib.sha512(long).hexdigest() == numeric.ROPE_SHA512, "long RoPE pin")
check(long[:8192] == (rope / "rope-positions-0-31.bin").read_bytes(), "short RoPE pin")
# Exercise the real Model loader until its first external operand. It reads both
# checkpoint metadata documents before this comparison.
with tempfile.TemporaryDirectory() as temp:
    models = Path(temp)
    (models / "tokenizer.json").write_text("{}")
    try:
        canonical.Model(models, rope / "rope-positions-0-31.bin", "canonical-bf16")
    except ValueError as error:
        check(str(error) == "unrecognized tokenizer", "wrong operand rejection")
    else:
        raise ValueError("unexpected tokenizer acceptance")
build = json.loads((base / "build-info.json").read_bytes())
check(
    json.loads(Path("/opt/iproofs/inputs.json").read_bytes()) == build["image_inputs"],
    "info and OCI input records differ",
)
subprocess.run(["strace", "--version"], check=True, stdout=subprocess.DEVNULL)
for name in ("issuer", "receiver"):
    check(
        "not found" not in subprocess.check_output(["ldd", base / name], text=True),
        f"missing runtime library for {name}",
    )
print(
    "Validated numerical dependencies, operand pins, native libraries and input provenance."
)
