# Oboro SHA-512 compression

Q44 hashes internal nodes as SHA-512 over the byte `0x01` followed by the two 64-byte child digests in left-to-right order. Enable `simd-sha512` on `oboro-pcs`, `oboro-verifier` or `oboro-prover` to select the compressor on the machine that runs the proof. A default verifier uses the core scalar implementation and omits this crate.

| CPU and toolchain | Consecutive blocks | Independent Merkle pairs |
| --- | --- | --- |
| AArch64 with Rust's `sha3` CPU feature | SHA512H, H2, SU0 and SU1 | Same compressor per pair |
| x86-64 with AVX2 and SHA512, Rust 1.89 or newer | Dedicated SHA-512 instructions | Same compressor per pair |
| x86-64 with AVX2 on Rust 1.80 or newer | AVX2 message schedule | Four pairs in AVX2 lanes, remaining pairs use the block compressor |
| Other CPUs, Miri's public dispatch or a feature-disabled build | Core scalar | Core scalar |

`RuntimeSha512::backend()` reports the block compressor. The public trait accepts possibly unaligned byte blocks and requires exactly one output per input pair. Tree construction and verification produce the same wire bytes with every backend.

## Safety boundary

`oboro-core` always forbids unsafe code. This crate also forbids unsafe code with its feature off. With the feature on, its safe dispatcher checks CPU capabilities before calling architecture-specific functions. Their bounds follow from fixed-size blocks, state arrays and four-pair batches. Both crates have zero external dependencies. The workspace uses its existing local `oboro-zeroize` crate for volatile erasure of memory-backed scratch space.

Run `cargo test --locked --offline -p oboro-sha512-simd --features simd-sha512` for the NIST known answers, Monte Carlo chain, all prefix lengths through 16,384 bytes, and batched Merkle comparisons. The full verifier latency target requires a separate representative benchmark.
