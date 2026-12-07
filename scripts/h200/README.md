# Reproduce the H200 numerical inputs

The frozen InferenceProofs workload has fifteen 512-token prompts in three ordered sessions. Each generation emits 512 sequential greedy tokens and captures every projection at 1,023 positions. The model directory uses 16.1 GB and each capture uses 5.6 GB. These commands create the inputs used by the public BF16 issuer.

## Prepare the bundle

Run these commands from the Oboro checkout. Python 3.12 and curl are required. The checkout of InferenceProofs supplies its pinned prompt generator, workload checksums, beacon, corpus and reference replies. `prepare.py` derives the prompts using its tokenizer and checks their ordered digest. It fetches the public tokenizer if it is missing. The RoPE table comes from the registered Oboro constants.

```sh
git clone https://github.com/ai-verification-observatory/inference-proofs.git /tmp/frozen-iproofs
git -C /tmp/frozen-iproofs checkout --detach 89fc6bc9e7c869f08e277cbd8cb3d6080568010d
uv sync --project /tmp/frozen-iproofs --locked --extra prompts --no-dev
root=/workspace/oboro-l1
/tmp/frozen-iproofs/.venv/bin/python scripts/h200/prepare.py \
    /tmp/frozen-iproofs "$root/model" "$root/oboro-h200-numeric"
```

Preparation can also run on a workstation. Transfer the resulting `oboro-h200-numeric` directory to the H200 and place the Oboro checkout at `$root/src`. A separate virtual environment on the board uses the runtime enforced by the numerical implementation.

```sh
cd "$root"
python3.12 -m venv numeric-env
numeric-env/bin/python -m pip install numpy==2.1.3 safetensors==0.5.3
numeric-env/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
python3 oboro-h200-numeric/fetch.py model
```

The downloader checks all ten released model files against their SHA-256 digests and size before publishing them. Existing files are checked on each invocation.

## Generate and check a request

The five-request session driver calls `run.sh` itself. For a standalone diagnostic, run the following command on one H200. Select a fresh output index from `00` through `14`. The output directory appears after generation succeeds and the request has been encoded from the observed tokens. The process timestamps bracket the numerical executable, including its model setup, capture writes and shutdown.

```sh
bash "$root/oboro-h200-numeric/run.sh" "$root" 00
```

After proof release, run the comparison separately. It authenticates every byte of the capture against the recorded H100 computation, checks every input, winner and full-vocabulary digest against the recorded positions, and reports the matched-prefix length against each frozen reference and control. The independent integer audit rechecks selected physical weight rows and all vocabulary winners directly from the capture.

```sh
bundle="$root/oboro-h200-numeric"
out="$root/numeric/00"
"$root/numeric-env/bin/python" "$bundle/compare.py" "$root/src" "$out" 0
"$root/numeric-env/bin/python" "$root/src/scripts/llama31-l1-numeric-check.py" \
    "$root/model" "$bundle/rope-1024.bin" "$bundle/batch-prompts/00.json" \
    "$out" "$out/independent.json"
```

The numerical comparison and CPU audit operate on public intermediates. Acceptance of a proof requires separate replay by the checkpoint-free verifier.

On one 143,771 MiB H200 the numerical process for request 00 took 436.47 s. The capture matched the recorded H100 bytes, including every vocabulary digest. The independent audit checked all 230,175 digit grids, 1,350 selected integer projections and 18 attention heads. The first 46 output tokens matched the frozen publisher reference. This host used Linux 5.15. [Timing, runtime and audit records](../../docs/measurements/llama31-8b-h200-generation.json)

After a durable proof release, replay its public parts on one CPU and retain the adapter verdict, command trace and the comparison of all 1,023 vocabulary digests. [Public receipt replay and changed-model controls](verify/README.md)

## Certified CUDA projections

For the optional H200 projection path, compile the device library from the same
source checkout as the numerical generator. Run the rounding tests on that
device before running the capture.

```sh
nvcc -arch=sm_90 -std=c++17 -O3 --ftz=false -Xcompiler -fPIC --shared \
  scripts/fidelity/bf16_gemv.cu -o /tmp/oboro-bf16-gemv.so
export OBORO_BF16_GEMV=/tmp/oboro-bf16-gemv.so
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/fidelity/test_canonical_linear.py
python scripts/fidelity/test_device_attention.py
```

For one decoder row the device reads compact BF16 weights directly. For prefill it checks the binary64 matrix product on the device. Both paths enclose each sum before rounding.
It returns a BF16 word when both endpoints round to that word. An ambiguous
result uses the existing exact integer dot product on the host. The tests
exercise both signs of every adjacent finite BF16 midpoint, a minimum-subnormal
product on either side, signed zero, cancellation and overflow.
For batch-one generation the same library keeps the causal attention prefix on the device.
When a dot or softmax ratio has ambiguous BF16 rounding, the host recomputes that context from the original words.
The GPU test checks causal prefixes against the host oracle and forces an overflowing score.


## Whole-step device generation

`scripts/llama31-device-generate.py` runs every canonical operation of a request on the GPU: norms, rotary positions, SiLU, residual additions, certified projections and causal attention. A projection output whose binary64 enclosure crosses a BF16 rounding boundary is resolved on the exact product lattice on the device. A decode step with an uncertified attention context replays with that context from the host oracle. It writes the same per-request files as `llama31-l1-batch.py --sequential-requests`. The adapter selects it when `OBORO_BF16_FORWARD` names the library built from `bf16_forward.cu`, which also contains every `bf16_gemv.cu` entry point.

```sh
nvcc -arch=sm_90 -std=c++17 -O3 --ftz=false -Xcompiler -fPIC --shared \
  scripts/fidelity/bf16_forward.cu -o /tmp/oboro-bf16-forward.so
export OBORO_BF16_FORWARD=/tmp/oboro-bf16-forward.so
python scripts/fidelity/test_bf16_forward.py
bash scripts/h200/device_generation_check.sh . MODEL PYTHON WORK RECORDED_OUTPUT...
```

The check regenerates each recorded request in one process and compares its capture, activation grid, final KV, reply and position records. On one H100 all five frozen slot-1 requests matched their recorded runs, at about 12 s per request after a 22 s model load. [Measurement](../../docs/measurements/llama31-8b-h100-device-graph-generation.json)

## Compare issuer builds on one full reply

`scripts/h200/issuer_full_reply.sh` issues every tile of one recorded reply with the hosted lane layout for each `NAME=SOURCE=RUSTFLAGS` build given. It then runs a second pass, which verifies every saved opening before reusing it. For each pass it prints wall time and summed phase times, and it prints each build's claims digest. Successor salts are fresh, so opening bytes differ between runs but claims must not. On one H100 with 16 CPUs, the faster row fold and level encoder with an x86-64-v3 build cut issuance from 102.3 s to 91.3 s. Accumulating digit diagonals on the device then brought it to 83.3 s. The claims were identical in every build. [Measurement](../../docs/measurements/llama31-8b-h100-full-reply-issuance-ab.json)

## Reduce the completed hosted sessions

Keep each slot's original `io/prompts.jsonl` before the runner clears its staging directory. Pass each tape alongside its completed run directory. The reducer checks the token order and the manifest's tape digest. It identifies the session by its manifest slot, which lets three independently allocated result roots reuse a run ID. It uses the frozen harness's recorded monotonic release timestamps, generation marks and bound GPU count.

```sh
PYTHONPATH="$frozen/harness/src" "$frozen/.venv/bin/python" scripts/h200/hosted_metrics.py "$frozen" \
  --session "$slot1_run" "$slot1_prompts" \
  --session "$slot2_run" "$slot2_prompts" \
  --session "$slot3_run" "$slot3_prompts"
```

RFC-0018 CO-9 pools summed GPU-seconds over summed replies and prints one-time work separately. The output also preserves CO-1, CO-2 and CO-3. It scores all 15 accepted replies against the FI-1 reference, reconstructs the FI-5 bar from the seven archived control reply tapes, and reports paired one-sided sign-flip tests against that bar and the honest controls. A missing generation split or failed steady-state check carries the upstream reason. To report reference USD costs, add `--price-lock sha256:HEX` with the digest of the frozen price file identified by all three manifests. Actual provider charges are accounted separately.
