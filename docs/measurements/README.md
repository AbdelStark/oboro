# Measurements

[Documentation](../README.md) / Measurements

On an H100 we measured **one receipt for five replies**. On a hosted H200 we measured **one receipt per reply** under the Inference Proofs workload. Both experiments use Llama 3.1 8B Instruct. The Maverick result covers **one forward pass**.

[H100](#five-replies-on-one-h100) · [Hosted H200](#hosted-h200-runs) · [Fidelity](#how-often-do-the-tokens-match) · [Maverick](#one-maverick-token) · [Experiment index](experiments.md)

## Five replies on one H100

In [job 4135](obpc-indexed-sessions.md#eight-concurrent-workers-for-the-final-file-sync), the indexed prover used 16 lanes and took **13.452 GPU-seconds per reply**. Arms 0 and 3 at `bf76a12` took 67.78 and 66.74 seconds for five replies. The median setup time was 164.49 seconds and the independent CPU check took 209.01 seconds. Each receiver accepted the session and rejected all 14 altered inputs. The [concrete post-quantum bound remains open](#reading-the-checks).

### Earlier comparison with 9 to 11 lanes

The chart and tables below compare the earlier nine-lane indexed build with the complete and windowed formats. The indexed receipt stayed at 53.44 GB as the implementation and scheduling changed.

![Complete, indexed and windowed receipts trade 21.01, 42.29 and 108.28 GPU-seconds per reply for 99.63, 53.44 and 15.01 GB per five replies, respectively.](../assets/h100.svg)

All three formats use Llama 3.1 8B Instruct, five 512-token prompts and 512 greedy output tokens per prompt. Their capture hashes and verified position hashes agree. The CPU replayed [5,115 positions](../architecture.md#where-the-first-reply-token-comes-from), including 163,680 transformer blocks, and checked all 2,560 output choices.

### What the clocks include

| Cost | [All sums](llama31-8b-h100-obpc-2115.json) | [Indexed](llama31-8b-h100-indexed-2492.json) | [Windowed](llama31-8b-h100-windowed-lanes-2060.json) |
| :--- | ---: | ---: | ---: |
| Setup, s | 87.38 | 174.32 | 86.68 |
| Full prove, s | 105.06 | 211.46 | 541.38 |
| GPU-s / reply | **21.01** | 42.29 | 108.28 |
| CPU check, s | 337.45 | **309.40** | 502.60 |
| Files, GB | 99.63 | 53.44 | **15.01** |

Setup registers the model once. The [full proving clock](../../scripts/brr/e2e.py) includes staging, generation, preparing requests and embeddings, issuing proofs, flushing archives to Ceph and counting their bytes. Multiply this interval by the number of bound GPUs and divide by five to get the resource cost per reply. For example, 105.06 seconds on one GPU gives 21.01 GPU-seconds per reply. The verifier still needs all five replies and the shared openings before it can accept any one of them.

- The prover used one NVIDIA H100 80 GB HBM3 on `h100-sxm-1` with driver 580.196.07. The host had an Intel Xeon Platinum 8480CL. Of 16 allocated logical CPUs, 15 were available to the workload.
- Registration includes separate norm enrollment for the indexed format. The full proving clock includes host work. The CPU clock includes the adapter and the independent verifier.
- Sizes include the group archives and `openings.tar`. They exclude one-time registration files. GB means 1,000,000,000 bytes. Quoted GiB elsewhere means 1,073,741,824 bytes.

### Which runs are these?

These are the fastest measured configurations in the three cited experiments. The table uses the median of each reported field. With two observations that is their arithmetic mean. A single observation cannot tell us about variance.

| Runs | All sums | Indexed | Windowed |
| :--- | ---: | ---: | ---: |
| Job | 2115 | 2492 | 2060 |
| Arm | B | D | 1 |
| Row indices | 1 and 2 | 3 and 4 | 1 |
| Lanes | 10 | 9 | 11 |
| First time, s | 105.06 | 212.36 | 541.38 |
| Repeat, s | 105.06 | 210.56 | No repeat |
| Invalid inputs | 7 | 14 | 9 |

The source revisions were [`d13b1d2`](https://github.com/AbdelStark/oboro/commit/d13b1d2087a793b3bf1b0065b7e88d14d660e7af) for complete sums, [`5b856a3`](https://github.com/AbdelStark/oboro/commit/5b856a3770b25870e9ac249db33fe12304cdc77a) for indexed sums and [`410c536`](https://github.com/AbdelStark/oboro/commit/410c53638f5447c61f86703ad143ec2dcebd6a11) for windowed rounding. A lane is a worker issuing proofs for weight tiles. The row indices start at zero in the linked JSON records. Each rejection is a check that a deliberately altered input failed verification.

Among the selected runs, the highest GPU memory samples were **68,345 MiB** for complete sums and **48,354 MiB** for both indexed sums and windowed rounding. Each job sampled `nvidia-smi` about every three seconds. The first two formats were sampled from staging to verifier startup. The windowed run started sampling during earlier rejection tests and included the build and registration. Short-lived peaks can fall between samples.

The complete issuer starts prompt work during generation. Indexed issuance starts afterward. Their generation clocks were 36.54 s and 21.96 s respectively. The windowed run spent 22.40 s generating. Subtracting these numbers from the totals would give inconsistent estimates of proving work.

The [complete](llama31-8b-h100-public-session.md#syncing-archive-parts-while-issuers-write) and [indexed](obpc-indexed-sessions.md#reusing-device-buffers-across-indexed-frames) sessions report 386.16 interactive bits. The [windowed](llama31-8b-h100-public-session.md#what-the-verifier-checked) session reports 364.47. These are conditional estimates for interactive checks with binding commitments. [What they leave open](../verification.md#how-to-read-the-security-numbers)

### Where the bytes go

Of the complete receipt's 99.63 GB, **97.34 GB** are integer claims. The archive of shared openings is about 2.20 GB. An optimization that made the openings free would still leave nearly all the traffic.

The indexed format reduces those claims to **51.14 GB** by proving only enough of each sum to fix the rounded output. In a separate [same-revision comparison](llama31-8b-h100-indexed-2252.json) at `dcbe77c`, it reduced total bytes by **46.37%**. That first implementation cost 71.54 GPU-s/reply against 21.20 for complete claims. [Later work](obpc-indexed-sessions.md) brought the indexed median down to 42.29. In a newer [paired test](obpc-indexed-sessions.md#keeping-signed-products-on-the-h100), keeping the signed products on the H100 lowered that to 27.714 for a single run.

The windowed format publishes BF16 outputs and proves the rounding constraints separately. Its [extra witness and weight checks](../rfcs/RFC-0017-windowed-bf16-rounding.md) explain why the smallest receipt has the longest proving time.

### Reading the checks

The [session driver](../../scripts/brr/e2e.py) checks all 53,760
claim frames against a frozen SHA-512 digest for each format, including
the first run in a new directory. A caller-supplied digest is an
additional check. The independently salted openings must verify afresh.

Older records call the public replay and mutation checks `gates_pass`.
The current [runner](../../scripts/brr/e2e.py) reports them as
`public_session_checks_pass`. Their interactive bound assumes binding
commitments and authenticated registration. The [formal obligations](../../formal/README.md)
for concrete post-quantum security remain open, so the runner emits
`gate_status: unverified` and `milestone_counted: false`.

### Recalculate the H100 table

Run this from the repository root with Python 3. It checks matching position digests for the earlier comparison and the same ordered claim digest for both indexed builds. It also checks acceptance and rejection controls. Replaying a receipt requires the [archive parts](../USAGE.md#replay-a-model-receipt).

```sh
python3 - <<'PY'
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median

base = Path("docs/measurements")
reference = None
indexed_pins = set()

def two(x):
    return Decimal(x).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

trials = [
    ("obpc-2115", [1, 2], 7),
    ("indexed-2492", [3, 4], 14),
    ("indexed-4135", [0, 3], 14),
    ("windowed-lanes-2060", [1], 9),
]
for name, indices, controls in trials:
    path = base / f"llama31-8b-h100-{name}.json"
    run = json.loads(path.read_bytes(), parse_float=Decimal)
    rows = [run["observations"][i] for i in indices]
    if name == "indexed-4135":
        for row in rows:
            assert row["identical_replies_to_2042"] and row["lanes"] == 16
            assert row["fresh_openings"] == 336 and row["reused_openings"] == 0
            assert row["public_session_checks_pass"] and row["gate_status"] == "unverified"
    else:
        shape = run["workload"]
        assert (shape["requests"], shape["verified_positions"]) == (5, 5115)
        assert shape["prompt_tokens_each"] == shape["output_tokens_each"] == 512
        assert (shape["tiles"], shape["groups"], shape["archives"]) == (336, 160, 161)
        values = run["common_verified_values"]
        hashes = values["capture_sha512"], values["verified_positions_sha256"]
        assert reference is None or hashes == reference
        reference = hashes
        assert all(row["gates_pass"] for row in rows)
    for row in rows:
        if name.startswith("indexed-"):
            assert row["claims"]["frames"] == 53760 and row["claims"]["status"] == "match"
            indexed_pins.add(row["claims"]["sha512"])
        assert row["verify"]["verdict"] == "accept"
        assert len(row["controls"]) == controls
        assert all(c["verdict"] == "reject" for c in row["controls"].values())
    total = median(r["prove_s"] for r in rows)
    fields = [median(r["commit_s"] for r in rows), total,
              total * run["bound_gpus"] / 5,
              median(r["verify"]["wall_s"] for r in rows),
              median(Decimal(r["proof_bytes"]) for r in rows) / 10**9]
    print(name, *map(two, fields))
assert len(indexed_pins) == 1
PY
```

[Repeat H100 issuance](llama31-8b-h100-public-session.md#repeat-the-comparison) · [Repeat indexed issuance](obpc-indexed-sessions.md#repeat-the-comparison)

## Hosted H200 runs

Here each reply had its own 33 archive parts. We ran three five-request sessions per version on the [frozen Inference Proofs workload](https://github.com/OpenLabAIVerification/inference-proofs/tree/89fc6bc9e7c869f08e277cbd8cb3d6080568010d). Each session bound one H200. The harness recorded acceptance for all 15 replies per version.

| Measure | [V2](llama31-8b-h200-hosted-v2-rfc0018.json) | [V4](llama31-8b-h200-hosted-v4-rfc0018.json) |
| :--- | ---: | ---: |
| Generate, GPU-s / reply | 408.51 | 200.55 |
| Prove, GPU-s / reply | 165.29 | 113.28 |
| Total, GPU-s / reply | 573.81 | 313.83 |
| One-time work, GPU-s | 171.13 | 192.87 |
| Files, GB / reply | 61.29 | 31.69 |

The harness starts the total clock after registration and stops it when it observes the last proof file. We divide the combined GPU time across the three sessions by 15 replies. The V4 session means ranged from 310.69 to 318.94 GPU-s/reply. All 15 token sequences stayed identical between versions.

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
