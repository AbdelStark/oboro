# Names and file identifiers

[Documentation](README.md) / Names

Use **Oboro** (朧) in prose, `oboro` in commands and `oboro-*` for Cargo packages. Rust imports replace hyphens with underscores. For example, package `oboro-core` exports `oboro_core`. See the [workspace map](spec/08-architecture.md) for all crates.

## Which tool reads this file?

The first four bytes of an Oboro binary identify its family. A file extension is a convenience. The verifier still checks the version, length, context and expected statement.

### Public matrix example

| Magic | Typical file | Reader |
| :--- | :--- | :--- |
| `OBRM` | `model.obm` | `oboro inspect` or `oboro-verify --obm` |
| `OBRO` | `proof.obp` | `oboro inspect` or `oboro-verify --proof` |
| JSON | `statement.json` | `oboro-verify --statement` |

The [matrix example](USAGE.md#save-the-three-files) uses version 1. The separate version 2 private prefix has its own admission checks. Parsing a header never authorizes confidential verification. See [wire encodings](spec/10-data-model.md).

### Llama 3.1 registry and requests

| Magic | Meaning | Authority |
| :--- | :--- | :--- |
| [`OBLR`](../crates/oboro/src/public_bf16_model/registry.rs) | Model registry, usually `registry.bin` | Trusted registrar |
| [`OBRQ`](../crates/oboro/src/public_bf16_model/reply.rs) | Prompt IDs and complete expected reply, `request.bin` | Application |
| [`OBRK`](../crates/oboro/src/public_bf16_model/reply.rs) | Saved prefix state for linked groups | Caller pins the result of earlier verification |
| [`OBNX`](../crates/oboro/src/public_bf16_projection/slices.rs) | Digit-plane norm catalog, `norms.bin` | Separately trusted norm registrar |

### Llama 3.1 evidence

The [archive reader](../crates/oboro/examples/support/reply_parts.rs) reads uncompressed USTAR parts. Group files contain the embedding evidence and claim frames. A shared `openings.tar` contains the evidence used on the second pass. The local `.idx` files describe archive members and are checked against the archive itself.

| Format in the measured runs | Group frames | Evidence checked across groups |
| :--- | :--- | :--- |
| [Complete](../crates/oboro/src/public_bf16_projection/joint.rs) | `OBPC` v3, packed integer diagonals | `OBPO` v4 for one reply or v5 for a session |
| [Indexed](../crates/oboro/src/public_bf16_projection/slices/opening/indexed.rs) | `OBIC` v1, indices and grouped sums | `OBIO` v1, indexed reduction and opening |
| [Windowed](../crates/oboro/src/public_bf16_projection/succinct.rs) | `OBRY` v2, packed BF16 outputs | `OBRS` v6 rounding evidence with an `OBPO` v3 weight opening |

These version numbers belong to individual formats. For instance, a v3 weight opening from a windowed run cannot serve as a complete session opening. Earlier [standalone projection receipts](../crates/oboro/src/public_bf16_projection/wire.rs) use `OBPA` anchors and `OBPR` evidence.

### Maverick at position zero

[`OBMI`](../crates/oboro/src/public_bf16_maverick_model/inventory.rs) names the inventory. [`OBMR`](../crates/oboro/src/public_bf16_maverick_model/registry.rs) binds that inventory, 24 expert choices, the embedding commitment, 97 gain rows and the registered projections. The measured profile is `MoeActiveTouch`. The chosen experts are public.

## Citing a design

Use the full filename for [RFCs](rfcs/README.md) where a number alone is ambiguous. Two documents share 0009. One specifies native floating-point semantics and the other defines public BF16 joint openings. A number prefixed with `Stele RFC` refers to an earlier project.

[Glossary](spec/17-glossary.md) · [Commands](USAGE.md) · [Model architecture](architecture.md)
