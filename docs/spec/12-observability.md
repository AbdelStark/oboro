# 12. Observability and audit records

[Specification](../../SPEC.md)  /  Previous · [Errors](11-error-model.md)  /  Next · [Security engineering](13-security-engineering.md)

A receipt, a performance measurement and an audit log answer different questions. Replay checks the computation. A timer measures a particular run. A log records what a process says it did. Keep those conclusions separate when investigating a run.

## What the public example records

The [metrics snapshot](../../crates/oboro-core/src/observability.rs) takes an explicit set of fields from the statement, header and registered metadata.

| Available | How to read it |
| :--- | :--- |
| Eight-byte model root prefix, profile and flags | Labels for grouping reports. Use the full trusted digest for authentication. |
| Batch size, epoch and remaining slots | Position within the registered window, independent of whether the store has spent other slots |
| World B numerator and optional margin | Declared budget and distance from the cap when applicable |
| Proof bytes | Header plus payload. The [matrix constructor](../../crates/oboro-core/src/observability/public_matrix.rs) checks the actual file length. |
| Session ID, when present | Public statement metadata. A single-matrix fixture has none. |

The snapshot returns `None` for peak device memory, host transfer bytes and stage durations. Preserve that as missing data. Writing zero would claim a measurement. The [public experiment reports](../measurements/README.md) collect their own clocks and describe which phases they cover.

The [fixture prover](../../crates/oboro-prover/src/observed.rs) reports ten stage dispositions together on success. A stage is `Executed` or `NotApplicable`. This lets a reader distinguish a matrix product from a full inference pipeline without inferring cost from the stage names. A sink can accept a duration only when the interval is public and independent of private data.

## Redaction

A sequence of log entries can disclose a private route even if each entry omits the expert ID. For example, emitting an event only when a particular expert is evaluated discloses a routing decision through the event count. A confidential design must control **which events occur, how often and when**, as well as their fields.

Keep prompts, I/O descriptors, logits, activation buffers, router selections, mask rows, unused salts and entropy out of operational logs. Avoid paths and free-form error details. Use a [stable error code](11-error-model.md) and a public operation label. The public BF16 receipt itself exposes intermediate values. Redacting the logs cannot make that receipt private.

### Debug output

[`Redacted<T>`](../../crates/oboro-core/src/redact.rs) prints a type marker and clears its owned value on drop. A caller that copies a value through an explicit accessor owns the copy's lifetime. Compact and pretty debug output should reveal the same fields.

| Type | Public debug information |
| --- | --- |
| `MaskLedger` | Active epoch |
| `SteleUMask` | Type name |
| `SaltedMerkleTree512` | Public tree geometry and commitment metadata |
| `PrivateStepWitness` | Type name |
| `MoeStepWitness` | Fixed router width |
| `CertifiedModelArtifact` | Public certificate geometry |

The [redaction control](../../crates/oboro/tests/negative_controls.rs) checks formatted output for known secret values. The [snapshot test](../../crates/oboro/tests/observability.rs) changes private I/O commitments and compares the resulting public metrics. These checks cover specific projections of the data. A proof of transcript privacy would need the [joint distribution of all observations](13-security-engineering.md).

## Inspect a public audit log

On Linux or macOS, use a fresh directory for this local demonstration. The explicit local write-ahead log option accepts the [snapshot rollback limitation](13-security-engineering.md).

```sh
work=$(mktemp -d)
cargo run --locked --offline -p oboro-cli --bin oboro -- demo \
  --init-epoch-store "$work/epochs" --allow-local-epoch-wal \
  --audit-log "$work/audit.jsonl" --out-obp "$work/proof.obp" \
  --format json > "$work/report.json"
```

A successful run produces two records. The durable reservation comes first (`EpochAllocated`). The store then acknowledges the SHA-512 digest of the proof (`EpochCommitted`). The CLI verifies and writes the public artifacts after that acknowledgement. A failed operation can therefore consume an epoch without publishing a proof.

This short check compares the stored digest with the file and the log tip with the CLI report.

```sh
python3 - "$work" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = [json.loads(line) for line in (root / "audit.jsonl").read_text().splitlines()]
report = json.loads((root / "report.json").read_text())
assert report["verified"]
assert [row["kind"] for row in rows] == ["EpochAllocated", "EpochCommitted"]
assert rows[-1]["artifact_sha512"] == hashlib.sha512((root / "proof.obp").read_bytes()).hexdigest()
assert report["audit_checkpoint"] == {"records": len(rows), "event_hash": rows[-1]["event_hash"]}
print("The proof digest and log tip match the report.")
PY
```

### What a checkpoint protects

For a complete check, [`verify_audit_chain`](../../crates/oboro-core/src/observability/audit_chain.rs) reads the canonical JSON lines from sequence 1. Each event binds the ordered fields and the previous 64-byte digest. The first predecessor is all zeros.

```text
event_hash = SHA-512("OBORO-AUDIT-V1:" || canonical_fields || previous_hash_bytes)
```

Here `canonical_fields` is the compact UTF-8 JSON object before its two chain fields. The writer appends the previous and current digests in lowercase hex and ends the record with a single line feed. A durable sink must finish its required writes before acknowledging the record.

Retain the record count and final digest **independently of the log**. With a trusted checkpoint the verifier detects a deleted suffix. Without one even an empty log is a consistent prefix. A consistent chain alone cannot vouch for a timestamp or for the truth of an event.

[RFC-0012](../rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md) gives the proposed monitoring and epoch interfaces.
