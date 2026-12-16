# 09. Public API

[Specification](../../SPEC.md)  /  Previous · [Architecture](08-architecture.md)  /  Next · [Encodings](10-data-model.md)

Choose the entry point by the statement you need to verify. [Run Oboro](../USAGE.md) gives complete shell commands. For the API of the exact checkout, build the local reference with `cargo doc --locked --offline --workspace --no-deps`.

## A Llama 3.1 reply

Start with token IDs from the calling application. Building a [`ReplyRequest`](../../crates/oboro/src/public_bf16_model/reply.rs) fixes both the sequence and the boundary between prompt and reply. Even if the concatenated sequence is identical, shifting that boundary changes the statement.

```rust
use oboro::public_bf16_model::ReplyRequest;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let expected = ReplyRequest::new(&[1, 2], &[3, 4])?;
    let shifted = ReplyRequest::new(&[1], &[2, 3, 4])?;

    assert_eq!(expected.inputs(), &[1, 2, 3]);
    assert_eq!(expected.inputs(), shifted.inputs());
    assert_ne!(expected.digest(), shifted.digest());
    assert!(ReplyRequest::decode(&shifted.encode(), expected.digest()).is_err());
    Ok(())
}
```

The example checks the encoding. Only replay can tell whether token 3 wins after `[1, 2]` and token 4 wins after `[1, 2, 3]`. Each side of a request holds 1 to 512 tokens. The final predicted token has no successor to compute.

1. Authenticate the registry digest independently. Call [`ModelRegistry::decode`](../../crates/oboro/src/public_bf16_model/registry.rs) with the registry bytes and that digest.
2. Build each expected request locally or decode it against a trusted request digest. Pair the request with its embedding rows and authentication paths in a `SessionReply`. Preserve the order of the one to five requests.
3. Supply a function that opens a group by request and group index, a source for the openings, and `WireLimits`. Implement [`SingletonReceipts`](../../crates/oboro/src/public_bf16_model.rs) so each read respects its size limit and `finish` checks exhaustion. The [archive adapter](../../crates/oboro/examples/support/reply_parts.rs) is a working example.
4. Select the method below from the expected format. Treat any error as failure of the session, including failures after the last predicted token.

| Method on `ModelRegistry` | Inputs beyond the requests and registry | Success result |
| :--- | :--- | :--- |
| [`verify_session`](../../crates/oboro/src/public_bf16_model/reply.rs) | Complete digit claims and joint openings | Position results grouped by request |
| [`verify_indexed_session`](../../crates/oboro/src/public_bf16_model/reply/indexed.rs) | Indexed claims and openings, plus the norm catalog and its trusted digest | Position results and a conditional interactive bound in bits |
| [`verify_windowed_session`](../../crates/oboro/src/public_bf16_model/succinct_session.rs) | BF16 outputs and openings with a rounding argument | Position results and a `WindowedBudget` |

For complete claims use `session_interactive_bits` with the same requests to compute the corresponding bound. The [accounting](03-pq-qrom-security-accounting.md) explains what that number covers. Neither a digest match nor a large bit count authenticates a reply on its own.

## One public matrix product

The [SDK example](../../crates/oboro/src/lib.rs) uses a certificate, an independently authorized public statement and proof bytes. The authorizing application chooses what its 64-byte public I/O digest means. The verifier treats that digest as opaque.

| Step | Rust call | Purpose |
| :--- | :--- | :--- |
| Decode | `ObmCertificate::from_obm_bytes`, `parse_public_matrix_anchor_json` | Read the verifier manifest and the expected statement fields |
| Bind | [`bind_public_matrix_anchor`](../../crates/oboro-verifier/src/statement_json.rs) | Require the expected certificate digest to match |
| Verify | [`verify_public_fixture_obp_bytes`](../../crates/oboro-verifier/src/lib.rs) | Check the contraction, transcript, openings and public policy |
| Request confidentiality | `verify_obp_bytes` | Currently returns `ConfidentialProfileUnavailable` |

If the application requires confidentiality, propagate the last error. Retrying under the public policy changes the requested assurance.

## Commands and exit codes

The [parser](../../crates/oboro-cli/src/args.rs) and [dispatcher](../../crates/oboro-cli/src/command.rs) serve `oboro`, `oboro-prove` and `oboro-verify`. Run each with `--help` for its grammar.

- `demo` and the fixture form of `prove` create public matrix artifacts. `verify --public-fixture` checks them. The full-model reader is the separate [replay example](../../crates/oboro/examples/replay_llama_pair.rs).
- `inspect` reads artifact structure. `inspect-checkpoint` examines Llama shards. The proposed general `commit-model` command is unavailable.
- `models` reports model geometry. `bench --mode roofline` and `compare-flashprove` report analytical comparisons. Use the [measurements](../measurements/README.md) for recorded hardware runs.

| Exit | Meaning |
| ---: | :--- |
| 0 | Requested operation succeeded. An inspection only confirms inspection. |
| 1 | Verification, policy or arithmetic rejection |
| 2 | Usage or argument error |
| 3 | Malformed wire data or a decoding limit |
| 4 | I/O or persistence error |
| 5 | Resource, budget or configuration limit |
| 6 | Backend or runtime failure |

Use the [error registry](11-error-model.md) for the exact cause. Process status alone does not distinguish an unavailable confidential verifier from a failed public proof.

## C and Python bridge

The [Python adapter](../../python/oboro_bridge/README.md) calls a [standalone C ABI](../../crates/oboro-bridge-ffi/) for one **16 × 32 signed-byte matrix**. A worker callback or PyTorch hook supplies 32 signed 16-bit activations, 16 signed 64-bit logits and the served token. The host checks them against the authorized projection and greedy tie rule.

Calls synchronously borrow contiguous host buffers. The session copies retained inputs. It accepts one successful capture, caches the proof and supports repeated close. The application controls callback placement and any device transfers. Only use public data. A successful callback cannot attest to the rest of a serving engine.

The [API proposal](../rfcs/RFC-0011-rust-public-api-and-error-taxonomy.md) describes longer-term stability goals. Pin the source revision, enabled features and [format versions](../NAMING.md) when embedding this research code.
