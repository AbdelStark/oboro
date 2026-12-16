# 08. Software architecture

[Specification](../../SPEC.md)  /  Previous · [GPU cost models](07-gpu-prover-and-roofline-benchmarks.md)  /  Next · [API](09-public-api.md)

[How Oboro checks a reply](../architecture.md) follows the computation. This chapter maps the same path to the code that runs in each process.

## Where verification lives

For a Llama reply, start in [`oboro::public_bf16_model`](../../crates/oboro/src/public_bf16_model.rs). The crate called [`oboro-verifier`](../../crates/oboro-verifier/src/lib.rs) checks the smaller public matrix example. Passing that example says nothing about a particular reply.

| Boundary | Code that owns it | What crosses the boundary |
| :--- | :--- | :--- |
| Checkpoint → registrar | [Layout](../../crates/oboro/src/public_bf16_model/layout.rs) and [registry](../../crates/oboro/src/public_bf16_model/registry.rs) | Projection roots, an embedding root and the normalization vectors. The caller needs an independent digest of this registry. |
| Inference → issuer | [Generator](../../scripts/llama31-device-generate.py) and [issuer](../../crates/oboro/examples/support/llama_joint_issuer.rs) | Public token sequences and the operands for each registered projection |
| Issuer → storage | [Receiver](../../crates/oboro/examples/support/llama_block_receiver.rs) | Archives of embedding evidence, projection claims and openings |
| Storage → replay | [Part reader](../../crates/oboro/examples/support/reply_parts.rs) and [replay executable](../../crates/oboro/examples/replay_llama_pair.rs) | Bounded member reads. The caller supplies the expected request digests in order. |
| Replay → decision | [Session verifier](../../crates/oboro/src/public_bf16_model/reply.rs) and [joint opening](../../crates/oboro/src/public_bf16_projection/joint.rs) | A verdict on the whole session after both passes |

The verifier derives the projection inputs itself. It needs the public registry, request data and proof files, but no local checkpoint or GPU. An indexed session also needs the [norm catalog](../../crates/oboro/src/public_bf16_projection/slices.rs) and a trusted digest of that catalog.

The [Maverick verifier](../../crates/oboro/src/public_bf16_maverick_model.rs) has its own inventory and graph. It covers one position. Reusing the BF16 projection machinery does not extend the Llama session verifier to a sequence of routed layers.

## What to build

The Cargo workspace has nine domain crates and four support crates. The [dependency table](../../CONTRIBUTING.md#crates-and-dependency-direction) lists every direct edge. Choose a build by deciding which side of the proof the process handles.

| Process | Cargo selection | Dependencies to expect |
| :--- | :--- | :--- |
| CPU reader | `-p oboro --no-default-features --features verifier-only` | SDK, matrix verifier, operator and model code, commitments and core types |
| CPU issuer | `-p oboro` | Default `proving` feature, including the prover and CPU references in `oboro-cuda` |
| Device issuer | `-p oboro --features cuda` | Proving plus the CUDA driver boundary in `oboro-cuda-sys` |
| Matrix demo | `-p oboro-cli --bin oboro` | Command parser, fixture issuer and verifier |

Cargo features add together. Selecting `verifier-only` alone leaves the default `proving` dependency enabled. Check the actual build with

```sh
cargo tree --locked --offline -p oboro --no-default-features --features verifier-only
python3 scripts/check-workspace-dag.py
```

The [manifest](../../crates/oboro/Cargo.toml) also offers parallel replay and SIMD SHA-512. These change execution on the host. A verifier still checks the same ordered claims, digests and roots. The [C bridge](../../crates/oboro-bridge-ffi/Cargo.toml) and [fuzz targets](../../fuzz/Cargo.toml) build separately.

## Lifetime of the data

**Across sessions.** The registrar commits to a particular checkpoint and layout. An application can reuse a trusted registry digest for that model. The public `OBLR` v1 reader also pins the [raw tensor inventory](../architecture.md#registration). A different checkpoint requires a new trusted inventory in the reader as well as fresh registration. Keep the source of the digest separate from untrusted proof storage.

**Within a session.** The generator and issuer can overlap. The archive producer can finish a group before all openings exist. On the first pass, the CPU retains derived inputs and hashes of the claims. On the second pass it rereads the claims for one tile across all groups. The [reader](../../crates/oboro/examples/support/reply_parts.rs) uses a seekable source, so the entire receipt need not fit in RAM. The proof size still determines how many bytes must be stored and read.

**Within a request.** Only positions of that request contribute to its attention history. Requests share authentication work for a weight tile. Combining their histories would change the function being proved. A saved [reply prefix](../../crates/oboro/src/public_bf16_model/reply.rs) needs its own trusted digest to resume.

## Boundaries for confidential proving

A private deployment would also have to protect captured operands, committed mask rows, the source of randomness and the durable state that prevents their reuse. The [epoch store](../../crates/oboro-prover/src/epoch.rs) and [mask ledger](../../crates/oboro-pcs/src/mask_ledger.rs) address parts of that problem. The [security chapter](13-security-engineering.md) records the remaining obligations.

Host-cached codewords, streamed weights and synchronized batches have different storage and access costs. Their [scan counts](04-single-pass-weights-and-maverick-moe.md) and [device budgets](07-gpu-prover-and-roofline-benchmarks.md#memory-and-time-budgets) describe the proposed layouts. For allocations and elapsed time observed on a specific machine, use the [experiment records](../measurements/experiments.md).
