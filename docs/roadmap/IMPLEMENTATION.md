# Implementation status

[Documentation](../README.md) / Roadmap

The public verifier can check a complete greedy Llama 3.1 8B reply from a registered checkpoint. The main open questions are how much evidence a prover has to send, what an independent verifier can afford to check and how to keep the computation private.

## What has run

| Capability | Evidence | Current boundary |
| :--- | :--- | :--- |
| CPU matrix proof | [Generate and verify one proof](../USAGE.md#prove-one-matrix-product) | One dense contraction under the public fixture policy |
| Llama 3.1 8B replies | [Five replies and 5,115 verified positions](../measurements/README.md#five-replies-on-one-h100) | One to five requests, each with at most 512 prompt and 512 reply tokens, greedy decoding, public inputs |
| Smaller receipts | [Indexed groups](../measurements/obpc-indexed-sessions.md) and [rounding proofs](../measurements/llama31-8b-h100-public-session.md#windowed-rounding) | More proving work. Indexed verification also needs a trusted norm catalog. |
| Hardware replay | [A separate Mac checks an H200 reply](../measurements/llama31-8b-h200-m4-replay.md) | The verifier sees public evidence and trusts model registration. |
| Llama 4 Maverick | [48 blocks and all logits on one H200](../measurements/README.md#one-maverick-token) | One text position from empty history, with active experts disclosed |
| Hosted evaluation | [Three sessions per version](../measurements/llama31-8b-h200-hosted-rfc0018.md) | The driver check failed in all six sessions. These results have no official ranking. |

## Where a stronger claim would need more evidence

### Smaller proofs at the same precision

The default five-reply receipt spends about 97 GB on integer sums alone. Indexed sums save almost half the bytes, but need more proving time and an extra trusted input. The [windowed argument](../rfcs/RFC-0017-windowed-bf16-rounding.md) gets down to 15 GB with a different cost profile.

An informative next comparison would hold the model, token tapes, job order, CPU allocation, durability boundary and verifier checks fixed. Report registration, generation, proof release, bytes and CPU verification independently. The [public inference tracker](https://github.com/AbdelStark/oboro/issues/189) and [benchmark tracker](https://github.com/AbdelStark/oboro/issues/198) cover this work.

### Independent model identity and serving

A receipt answers a question about a registry. Someone still has to check the original checkpoint bytes, digit grids and encoding against the registered roots. An application must also authenticate the requested token IDs. Even perfect execution of that computation does not establish when the provider ran it.

[Certification](https://github.com/AbdelStark/oboro/issues/47) · [Serving bridge](https://github.com/AbdelStark/oboro/issues/48) · [Model and I/O binding](https://github.com/AbdelStark/oboro/issues/70)

### Confidential verification

Public replay derives the next projection input from values visible to the verifier. Hiding them requires proof obligations for the operations in between, including attention and nonlinear functions. The protocol also needs a simulator for the whole transcript, safe handling of repeated openings and durable protection against epoch reuse. The strict matrix API rejects with `OBR-VRFY-013`.

[Mask accounting](https://github.com/AbdelStark/oboro/issues/62) · [Private nonlinear checks](https://github.com/AbdelStark/oboro/issues/67) · [Native floating point](https://github.com/AbdelStark/oboro/issues/68) · [Rollback protection](https://github.com/AbdelStark/oboro/issues/57)

### Security of the noninteractive protocol

The [interactive analysis](../verification.md#how-to-read-the-security-numbers) assumes binding commitments and independent verifier challenges. A concrete post-quantum claim for the deployed transcript requires a composition argument, complete round accounting and a check that the implementation enforces the theorem's conditions.

[PCS composition](https://github.com/AbdelStark/oboro/issues/61) · [Round accounting](https://github.com/AbdelStark/oboro/issues/11) · [Formal obligations](../../formal/README.md)

### More positions and private routing

Long-context attention needs a proof of causal history across blocks. A private mixture-of-experts proof also has to hide routing while binding all expert commitments. The measured Maverick run discloses the route.

[Attention and cache](https://github.com/AbdelStark/oboro/issues/66) · [Maverick routing](https://github.com/AbdelStark/oboro/issues/65) · [Batching and weight access](https://github.com/AbdelStark/oboro/issues/64)

## Tracking a change

[Open issues](https://github.com/AbdelStark/oboro/issues?q=is%3Aissue%20is%3Aopen) carry current ownership and status. An accepted [RFC](../rfcs/README.md) records a design decision. Look for an executable verifier, a rejection test and a run record before treating a capability as measured.

The [original dependency plan](https://github.com/AbdelStark/oboro/blob/7ad766a1d9d6740edd5a5c86e53032641ad4c76f/docs/roadmap/IMPLEMENTATION.md) preserves the initial milestone assignments and issue graph. The [release requirements](../spec/16-release-and-versioning.md) describe what has to hold at a tagged release.
