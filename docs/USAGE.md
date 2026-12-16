# Run Oboro

[Documentation](README.md) / Commands

For a first run, all you need is a CPU, a Rust toolchain with Cargo (1.80 or newer) and a checkout of this repository. The Rust workspace has no external crate dependencies. Run these commands from the repository root in one shell. Python 3 is useful for the rejection example and the model adapter.

| Goal | Start with | Extra data |
| :--- | :--- | :--- |
| See a proof pass and fail | [Matrix example](#prove-one-matrix-product) | None |
| Check a Llama reply | [CPU replay](#replay-a-model-receipt) | Issued archive parts and an independently trusted job |
| Generate a Llama session | [Hardware runs](#issue-a-model-receipt) | Licensed model files, a Linux GPU host and the appropriate harness |
| Check the published numbers | [Read the run records](measurements/README.md#recalculate-the-h100-table) | Only the JSON files in this checkout |

## Prove one matrix product

```sh
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/oboro-target"
cargo run --locked --offline -p oboro-cli --bin oboro -- demo
```

Look for `Verified: OK` and `872 paired Circle query draws`. The demo registers a small matrix, proves a contraction and verifies it in one process. Its reported 128.58 bits come from a numerical model for this fixture. The CLI reports that transcript privacy is uncertified. The host chooses the demo token. The proof covers one matrix product. The verifier treats the [public I/O digest](spec/09-public-api.md) as opaque, so it cannot infer a link between the prompt and the chosen token.

### Save the three files

Build the three CLI programs and create a fresh directory. In this example **`--weights` is an output path**. Keep it separate from any real checkpoint.

```sh
cargo build --locked --offline -p oboro-cli --bins
bin="$CARGO_TARGET_DIR/debug"
work=$(mktemp -d)
"$bin/oboro-prove" \
  --weights "$work/model.obm" \
  --out "$work/proof.obp" \
  --out-statement "$work/statement.json"
"$bin/oboro" inspect --artifact "$work/proof.obp" --format json
```

| File | Data | Role |
| :--- | :--- | :--- |
| `model.obm` | Model, magic `OBRM` | Names the committed matrix |
| `proof.obp` | Proof, magic `OBRO` | Evidence supplied by the prover |
| `statement.json` | Claim | The caller pins the manifest, epoch, budget and public I/O digest |

Inspection checks the encoding and reports `structural_only`. A `zk_tv0` flag describes what the header declares. Only the verifier checks a proof against a statement, and no confidential profile is admitted.

### Verify the expected statement

```sh
"$bin/oboro-verify" --public-fixture \
  --obm "$work/model.obm" --proof "$work/proof.obp" \
  --statement "$work/statement.json"
```

The expected result is `VERIFIED public matrix fixture` and exit status 0. For convenience the demo generated all three files. In an independent check, get the expected statement from a trusted source. Otherwise the prover could choose the question as well as the answer.

### Change the question

Keep the exact same proof and ask the verifier about the next epoch.

```sh
python3 - "$work" <<'PY'
import json
import sys
from pathlib import Path

directory = Path(sys.argv[1])
expected = json.loads((directory / "statement.json").read_bytes())
expected["epoch_index"] += 1
(directory / "other.json").write_text(json.dumps(expected))
PY
"$bin/oboro-verify" --public-fixture \
  --obm "$work/model.obm" --proof "$work/proof.obp" \
  --statement "$work/other.json"
```

Expect exit status **1** and `OBR-VRFY-008`. The statement no longer matches. With the original statement, omitting `--public-fixture` requests confidential verification. That path rejects with `OBR-VRFY-013`.

<details>
<summary>Statement fields, exit codes and older artifacts</summary>

The UTF-8 statement is limited to 16 KiB. It has six required fields. Set `schema_version` to 1 and `statement_kind` to `"public_matrix"`. Both `epoch_index` and `world_b_numerator` are unsigned integers. The `model_manifest_digest` and `public_io_digest` values are SHA-512 digests of 128 hex digits each.

The CLI reports errors on stderr. Status 1 means rejection, 2 usage, 3 malformed bytes, 4 I/O or invalid statement JSON, 5 a resource limit and 6 a backend error. See the [error registry](spec/11-error-model.md). Add `--format json` to a report for schema version 1. The compatibility flag `--strict-qrom-128` retains the default numerical threshold.

The current fixture uses a 250-byte single-source manifest, a 144-byte anchor and two compact Q44 segments. Regenerate the old 102-byte flat certificates, fixed-path proofs and 360-draw fixtures. Roots now bind the 128-byte `OBORO-VZP1` prefix. Older sumcheck masks could reveal a partial contraction. Reissuing a proof cannot undo prior disclosure. Use public inputs and weights.

</details>

## Replay a model receipt

The full Llama verifier has a separate executable. Its session files differ from the demo's `.obp` and `.obm` files. Build a verifier without the prover.

```sh
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/oboro-target"
cargo build --release --locked --offline -p oboro \
  --no-default-features \
  --features verifier-only,simd-sha512,parallel-reply \
  --example replay_llama_pair
export OBORO_REPLAY="$CARGO_TARGET_DIR/release/examples/replay_llama_pair"
```

Despite its historical name, the example can check [a whole session](architecture.md#two-passes-over-the-same-evidence). The repository includes measurements and hashes. The large receipts themselves are separate. A five-reply complete run requires about 100 GB just for the archive parts.

For a standard `adapter/1` verification job, set `IPROOFS_IO` to the absolute path of a fresh writable job directory. The caller must trust `job.json`, including its registry digest, prompt IDs and expected replies. A five-reply job has this layout.

```text
job.json
verifier/registry.bin
proof/openings.tar
proof/00/group-00.tar … group-31.tar
proof/01/ … proof/04/     (same group names)
```

```sh
python3 scripts/inferenceproofs-verify.py verify /io/job.json /io/out.json
cat "$IPROOFS_IO/out.json"
```

The two literal `/io` paths are part of the adapter command. The script resolves them under `IPROOFS_IO`. It validates the archives, makes temporary member indexes and calls the CPU verifier. Require **`"verdict": "accept"`** in the new output. A completed adapter process can report a rejected proof.

For the [indexed experiment](measurements/obpc-indexed-sessions.md#repeat-the-comparison), use its own `oboro-indexed-experiment/1` job. It also needs `verifier/norms.bin` and an independent lowercase SHA-512 digest for this catalog in `CATALOG_PIN`. Use a fresh directory without an existing `out.json`.

```sh
python3 scripts/brr/verify-indexed.py "$CATALOG_PIN"
cat "$IPROOFS_IO/out.json"
```

[Adapter source](../scripts/inferenceproofs-verify.py) · [Native receiver](../crates/oboro/examples/support/llama_block_receiver.rs) · [Archive checks](../crates/oboro/examples/support/reply_parts.rs)

## Issue a model receipt

Start with the [checkpoint and workload instructions](../scripts/h200/README.md#prepare-the-bundle). The [hosted adapter](../systems/oboro/README.md) describes the harness image. The [H100 experiment](measurements/llama31-8b-h100-public-session.md#repeat-the-comparison) has its own generation and publication schedule. Record the model revision, receipt format and host configuration with any timings.

To inventory a checkpoint, run `oboro inspect-checkpoint` with one `--shard FILE` per SafeTensors shard. It reads all 226 matrices and 65 normalization vectors. Inventory checks alone cannot authenticate a checkpoint. The CLI's `prove` command generates the small fixture. Full-model issuance uses the research drivers above.

## Explore the SDK

- [Public matrix](../crates/oboro/src/lib.rs) exposes `prove_public_fixture_single_pass` and `verify_public_fixture_obp_bytes` for the CPU fixture.
- [Model registry](../crates/oboro/src/public_bf16_model/reply.rs) exposes `ModelRegistry::verify_session` for public BF16 replies.
- [CLI reports](spec/09-public-api.md) include `oboro models` for geometry and `oboro compare-flashprove` for a static comparison. For hardware runs see the [comparison guide](comparison.md).
- [Workspace tests](spec/14-testing-strategy.md) include the constructive negative controls. Run `cargo test --locked --offline --workspace`.

[Documentation](README.md) · [Contributing](../CONTRIBUTING.md) · [Security policy](../SECURITY.md)
