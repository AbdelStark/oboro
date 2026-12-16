# Measurements

[Documentation](../README.md) / Measurements

There are three different experiments here. The H100 runs ask how cheaply we can issue **one shared receipt for five replies**. The hosted H200 runs price **individually released replies** under a frozen external workload. The Maverick run checks **one forward pass**.

[H100](#five-replies-on-one-h100) · [Hosted H200](#hosted-h200-runs) · [Fidelity](#how-often-do-the-tokens-match) · [Maverick](#one-maverick-token) · [Experiment index](experiments.md)

## Five replies on one H100

The fastest measured format cost **21.01 GPU-seconds per reply**. It wrote almost 100 GB to prove the session. Shrinking that receipt to 15 GB took just over nine minutes on the GPU.

![Complete, indexed and windowed receipts trade 21.01, 42.29 and 108.28 GPU-seconds per reply for 99.63, 53.44 and 15.01 GB per five replies, respectively.](../assets/h100.svg)

All three runs use Llama 3.1 8B Instruct, five 512-token prompts and 512 greedy output tokens per prompt. Their capture hashes and verified position hashes agree. The CPU replayed [5,115 positions](../architecture.md#where-the-first-reply-token-comes-from), including 163,680 transformer blocks, and checked all 2,560 output choices.

### What the clocks include

| Receipt | Register once | Generate and publish | GPU-s / reply | CPU verification | Archive |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Complete](llama31-8b-h100-obpc-2115.json) | 87.38 s | 105.06 s | **21.01** | 337.45 s | 99.63 GB |
| [Indexed](llama31-8b-h100-indexed-2492.json) | 174.32 s | 211.46 s | 42.29 | **309.40 s** | 53.44 GB |
| [Windowed](llama31-8b-h100-windowed-lanes-2060.json) | 86.68 s | 541.38 s | 108.28 | 502.60 s | **15.01 GB** |

All seconds and bytes in this table cover the whole session except the per-reply column. GPU-seconds per reply equal elapsed time from generation through durable publication, times the number of GPUs, divided by five. A request cannot be verified independently after 21 seconds. The five replies share one set of openings.

- The prover used one NVIDIA H100 80 GB HBM3 on `h100-sxm-1` with driver 580.196.07. The host had an Intel Xeon Platinum 8480CL. Of 16 allocated logical CPUs, 15 were available to the workload.
- Registration includes separate norm enrollment for the indexed format. The generation and publication clock includes host work and flushing the archives to Ceph. The CPU clock includes the adapter and the independent verifier.
- Sizes include the group archives and `openings.tar`. They exclude one-time registration files. GB means 1,000,000,000 bytes. Quoted GiB elsewhere means 1,073,741,824 bytes.

### Which runs are these?

These are the fastest measured configurations in the three cited experiments. The table uses the median of each reported field. With two observations that is their arithmetic mean. A single observation cannot tell us about variance.

| Format and source | Observations, zero-based | Tile workers | Both session times, where available | Rejected changes per run |
| :--- | :--- | ---: | :--- | ---: |
| Complete [`d13b1d2`](https://github.com/AbdelStark/oboro/commit/d13b1d2087a793b3bf1b0065b7e88d14d660e7af) | 2115, B at 1 and 2 | 10 | 105.06, 105.06 s | 7 |
| Indexed [`5b856a3`](https://github.com/AbdelStark/oboro/commit/5b856a3770b25870e9ac249db33fe12304cdc77a) | 2492, D at 3 and 4 | 9 | 212.36, 210.56 s | 14 |
| Windowed [`410c536`](https://github.com/AbdelStark/oboro/commit/410c53638f5447c61f86703ad143ec2dcebd6a11) | 2060, arm 1 | 11 | 541.38 s | 9 |

The complete issuer starts prompt work during generation. Indexed issuance starts afterward. Their generation clocks were 36.54 s and 21.96 s respectively. The windowed run spent 22.40 s generating. Subtracting these numbers from the totals would give inconsistent estimates of proving work.

The [complete](llama31-8b-h100-public-session.md#syncing-archive-parts-while-issuers-write) and [indexed](obpc-indexed-sessions.md#reusing-device-buffers-across-indexed-frames) sessions report 386.16 interactive bits. The [windowed](llama31-8b-h100-public-session.md#what-the-verifier-checked) session reports 364.47. These are conditional estimates for interactive checks with binding commitments. [What they leave open](../verification.md#how-to-read-the-security-numbers)

### Where the bytes go

Of the complete receipt's 99.63 GB, **97.34 GB** are integer claims. The archive of shared openings is about 2.20 GB. An optimization that made the openings free would still leave nearly all the traffic.

The indexed format reduces those claims to **51.14 GB** by proving only enough of each sum to fix the rounded output. In a separate [same-revision comparison](llama31-8b-h100-indexed-2252.json) at `dcbe77c`, it reduced total bytes by **46.37%**. That first implementation cost 71.54 GPU-s/reply against 21.20 for complete claims. [Later work](obpc-indexed-sessions.md) brought the indexed cost down to 42.29.

The windowed format publishes BF16 outputs and proves the rounding constraints separately. Its [extra witness and weight checks](../rfcs/RFC-0017-windowed-bf16-rounding.md) explain why the smallest receipt has the longest proving time.

### Recalculate the H100 table

Run this from the repository root with Python 3. It reads the checked-in observations and verifies the workload, matching position digests, acceptance and rejection controls. The records contain measurements and hashes. Replaying a receipt requires the [archive parts](../USAGE.md#replay-a-model-receipt).

```sh
python3 - <<'PY'
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median

base = Path("docs/measurements")
positions = None
def two(x):
    return Decimal(x).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

for name, indices in [("obpc-2115", [1, 2]), ("indexed-2492", [3, 4]),
                      ("windowed-lanes-2060", [1])]:
    path = base / f"llama31-8b-h100-{name}.json"
    run = json.loads(path.read_bytes(), parse_float=Decimal)
    shape = run["workload"]
    assert (shape["requests"], shape["verified_positions"]) == (5, 5115)
    hashes = run["common_verified_values"]["verified_positions_sha256"]
    assert positions is None or hashes == positions
    positions = hashes
    rows = [run["observations"][i] for i in indices]
    for row in rows:
        assert row["gates_pass"] and row["verify"]["verdict"] == "accept"
        assert all(c["verdict"] == "reject" for c in row["controls"].values())
    total = median(r["prove_s"] for r in rows)
    fields = [median(r["commit_s"] for r in rows), total,
              total * run["bound_gpus"] / shape["requests"],
              median(r["verify"]["wall_s"] for r in rows),
              median(Decimal(r["proof_bytes"]) for r in rows) / 10**9]
    print(name, *map(two, fields))
PY
```

[Repeat H100 issuance](llama31-8b-h100-public-session.md#repeat-the-comparison) · [Repeat indexed issuance](obpc-indexed-sessions.md#repeat-the-comparison)

## Hosted H200 runs

Here each reply had its own 33 archive parts. We ran three five-request sessions per version on the [frozen Inference Proofs workload](https://github.com/OpenLabAIVerification/inference-proofs/tree/89fc6bc9e7c869f08e277cbd8cb3d6080568010d). Each session bound one H200. The harness recorded acceptance for all 15 replies per version.

| Version | Generation | Proving | Total | One-time work | Mean size per reply |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [V2](llama31-8b-h200-hosted-v2-rfc0018.json) | 408.51 | 165.29 | 573.81 | 171.13 | 61.29 GB |
| [V4](llama31-8b-h200-hosted-v4-rfc0018.json) | 200.55 | 113.28 | 313.83 | 192.87 | 31.69 GB |

The first three numbers are mean GPU-seconds per additional reply under CO-9. The one-time column is GPU-seconds per registration. The V4 session means ranged from 310.69 to 318.94 GPU-s/reply. All 15 token sequences stayed identical between versions.

**These are project measurements outside the published ranking.** All six manifests failed the driver check. The harness compared driver `620.70.10` with the literal profile value `unpinned`. It also left 69 relative file opens unresolved per trace. Some runs overlapped on shared machines. The [run notes](llama31-8b-h200-hosted-rfc0018.md) give the conditions and session clocks. The [comparison](../comparison.md) explains why dividing the H200 time by the H100 time would mix several changes.

## How often do the tokens match?

Three tests ask different questions. Numerical agreement is useful evidence of fidelity. It cannot replace a proof, and a valid proof cannot guarantee agreement with another engine.

| Test | Result | Interpretation |
| :--- | :--- | :--- |
| Same graph on different hardware | [15 of 15 complete replies](llama31-8b-h200-hosted-rfc0018.md#fidelity-and-measurement-conditions) | H200 V4 and the H100 reference produced identical token sequences. |
| Next token from the same prefix | [999 of 1,008](llama31-8b-fidelity/RESULTS.md#held-out-predictions-and-greedy-continuations) against Hugging Face, 1,001 against vLLM | All disagreements had a reference gap of at most 0.125 between the top two logits. The two stock engines agreed 1,002 times. |
| Free-running 512-token reply | [2 of 15 full matches](llama31-8b-h200-hosted-v4-rfc0018.json) against the benchmark BF16 reference | The mean matching prefix was 100.87 tokens and the median was 36. |

Once a single token differs, the next comparison uses two different histories. The [held-out study](llama31-8b-fidelity/PROTOCOL.md) also tested 36 shorter rollouts of 16 steps. Oboro matched the entire rollout 29 times against Hugging Face and 32 against vLLM.

## One Maverick token

The [single H200 record](maverick-single-h200-public-singleton-proof.json) covers the text graph of Llama 4 Maverick 17B-128E from the beginning-of-sequence token 200000, with an empty cache. It checked 48 blocks, 24 routing decisions, all 202,048 logits and winning token **3668**.

| Phase | Wall time |
| :--- | ---: |
| Capture | 347.63 s |
| Register | 143.69 s |
| Prove | 595.64 s |
| Verify on Linux, Xeon Platinum 8568Y+ | 672.44 s |
| Replay on a separate Apple M4 Max | 588.01 s |

The public package occupied 7.86 GB, including 914 receipts, the registry and embedding evidence. All seven altered cases failed, including swapped experts and a missing head. The `MoeActiveTouch` profile discloses the route. This experiment provides no timing for a 512-token Maverick continuation or a private mixture-of-experts proof.

[All experiments](experiments.md) · [Compare with FlashProve and SASH](../comparison.md) · [Back to the model](../architecture.md)
