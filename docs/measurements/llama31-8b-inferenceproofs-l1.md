# Llama 3.1 8B on the InferenceProofs Level 1 workload

The frozen v1.0 serving baseline used one H200 at concurrency 256. The interval from the last warmup release to the last release of the third timed batch was 33.109624703 seconds for 768 complete replies. That gives **0.04311149049869792 H200 GPU-seconds per reply**. A 10,000× cost target would allow 431.115 H200 GPU-seconds per further reply. A measured Oboro numerator requires a full proving session. [Board](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/releases/v1.0/board.json) · [Raw serving record](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/results/v1.0/ref-serve/2026-11-11-ref-serve-l1-l31-8b-p512-o512-serving-h200x1-hosted-1/run.json)

## Can the current public format carry this workload?

One empty-KV request needs 512 prompt tokens and 512 greedy decisions, including decisions following EOS. For Oboro this is 1,023 evaluated positions. Position 511 predicts the first reply token and position 1,022 predicts the last. The harness counts all 1,024 prompt and output tokens. [Frozen workload](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/levels/L1.yaml)

Consider using a single OBPR v2 opening per registered tile across all positions. Each frame has 80 fixed bytes. At each position, each output row requires two bytes for the served BF16 word and four bytes for each digit diagonal. A tile with `w` registered weight digits requires at least `w` diagonals because the activation uses at least one digit. Applying that lower bound to the 336 registered tiles gives these sizes before recursive openings. [Wire layout](../../crates/oboro/src/public_bf16_projection/joint.rs) · [Registered tile inventory](llama31-8b-joint-resource-bounds.json)

| Quantity for one complete reply | Derived wire requirement |
| --- | ---: |
| Frame prefixes that already exceed the 33,554,432-byte cap | 272 of 336 |
| Largest individual frame prefix, minimum | 251,412,560 B |
| All frame prefixes, minimum | 39,560,304,384 B |
| Public projection input sidecars | 2,556,026,880 B |

These are encoding requirements with the registered layout and a full vocabulary projection at every position. They exclude recursive openings, embeddings and the registry. The SDK separately enforces a 32-position limit on each joint opening. The complete request therefore needs a different composition even if it runs on an H200. An option is to authenticate the exact KV and request lineage across position groups, verify all greedy feedback and account for the union of all their security errors. Publication of a 512+512 overhead requires the complete run. [Marginal append tracker](https://github.com/AbdelStark/oboro/issues/197) · [Full rehearsal tracker](https://github.com/AbdelStark/oboro/issues/198)

## Reproduce the calculation

Check out the benchmark at `89fc6bc9e7c869f08e277cbd8cb3d6080568010d` and run the following command from Oboro. The script authenticates the level, workload, serving model, board, raw timing record and Oboro's tile inventory by SHA-256. It recomputes the serving cost from release timestamps and checks agreement with the board.

```sh
python3 scripts/size-inferenceproofs-8b.py /path/to/inference-proofs
```

For a prospective composition of 31 groups of 32 positions and one of 31, pass
`--group-layout PATH/records/T32/size-preflight.jsonl` from the sealed public
continuation measurement. The script checks the 336 registered tiles and sizes
each group before any query draws. One reply requires at least 42,317,911,217
bytes under the modeled public wire format. With fresh uniform draws, five
batch-one releases together require at least 510.137 GiB except with probability
less than 2⁻¹⁴², even at the minimum activation width. The frozen harness hashes
all five releases after the prover exits. Its 500 GiB minimum free disk applies
to the entire work directory. The receiver would also need bounded multipart
framing and an authenticated KV handoff between groups. [Group sizing](llama31-8b-l1-group-sizing.json)
· [Release and part limits](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0005-adapter-contract.md#proof-release-protocol)
· [Hosted H200 requirements](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0006-reference-hardware-and-cost.md)

The numerical run for slot 1, prompt 0 recorded all 230,175 activation widths
on an H100 SXM. Adding `--slot1-widths PATH/activation-grid-widths.u8` checks
the recorded digest and reproduces all 32 group preflights. Every frame fits
the 32 MiB cap for every possible query draw. The largest is bounded by
20,899,585 bytes. This one reply has 55,997,898,240 bytes of numerical prefixes
and at most 149,003,281,585 bytes across the modeled public components.
The grouped proof and its H200 issuance cost remain unmeasured. [Captured-width calculation](llama31-8b-l1-group-sizing.json)

The 8B rung uses five requests per session and three counted sessions. The frozen rung lists SASH. An operator-counted Oboro row also requires admission. The harness checks the honest run, model binding, prompt binding, reply binding, weight-free replay and fidelity against its registered reference and controls. The v1.0 steady-release calculation and subsequent releases' separate proving-only and generation-plus-proving costs have distinct accounting. [Adapter contract](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0005-adapter-contract.md) · [Accounting and six checks](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0018-level-1-ladder.md)
