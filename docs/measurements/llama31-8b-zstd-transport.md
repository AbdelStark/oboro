# Lossless transport of a complete public reply

Zstandard level 3 reduced the 33-part packed Llama 3.1 8B reply from 31,691,304,960 to 27,021,650,285 bytes, a 14.73% decrease. Import restored every original USTAR byte and matched all 33 SHA-256 values. The native verifier continues to receive the original OBPC v2 proof, registry and request. The source package was independently issued on the dedicated H200 for the frozen 512-prompt, 512-reply request 00. [Source issuance and native verification](llama31-8b-h200-packed-issuance.json) [Per-part lengths, hashes and measurement conditions](llama31-8b-zstd-transport.json)

| Source encoding | Canonical USTAR parts, bytes | Level-3 transport, bytes | Sum of single-core compression, byte counting and SHA-256, s |
|---|---:|---:|---:|
| Original v1 | 61,301,360,640 | 33,060,656,958 | 242.97 |
| Packed v2 | 31,691,304,960 | 27,021,650,285 | 107.48 |

The transport utility exported the complete v2 package in 117.26 seconds and imported it in 63.36 seconds on one logical CPU. Those times include hashing the original bytes and synchronizing the output parts to disk. A separate read of every finalized part verified the restored bytes and the compressed frame hashes. The host ran Zstandard 1.5.6 on an Intel Xeon Platinum 8558P. Each measurement used ordinary OS caching and shared storage. [Export and import procedure](../../scripts/h200/verify/README.md#transport-an-original-public-package-with-zstandard)

## What the real diagonals compress

A deterministic sample across all 32 cohorts, 225 projection slots and 336 row tiles per cohort covered 413,119,360 signed words in 3,227,495 diagonal blocks. OBPC v2 uses 728,462,423 bytes for those blocks. The following candidate sizes include the mode, parameter and padding costs. Each block keeps v2 whenever its candidate costs more. [Reproducible block-size calculation](../../scripts/h200/measure_diagonal_transport.py)

| Candidate block encoding | Sampled bytes | Reduction from v2 diagonal bytes |
|---|---:|---:|
| Constant blocks | 728,454,576 | 0.001% |
| Signed minimum and packed differences | 720,432,884 | 1.102% |
| Four 32-row subblocks | 692,112,775 | 4.990% |
| Rice-coded zigzag integers | 665,822,091 | 8.599% |
| Packed low bits and sparse high exceptions | 659,024,241 | 9.532% |
| Minimum of bit-indexed exceptions and Rice | 646,507,220 | 11.250% |

Three complete experimental cohorts (0, 16 and 31) checked every original i32 against an independently decoded value, covering 4,924,926,976 bytes of signed diagonals. The sparse-exception layout reduced their combined USTAR size from 2,693,457,920 to 2,486,323,200 bytes. Applying level-3 transport to each reduced the additional gain to 2.06% over ordinary v2 transport. Reordering the occupied bits into planes gained 1.30% on the same three groups. Increasing the level-3 window to 128 MiB on the original v2 gained 1.04%. These experimental layouts had no native proof-verifier implementation. The shipped transport keeps the existing v2 wire and direct indexed verification path.

A full inventory found 3,072 byte-identical repeated activation members (804,519,936 bytes) and 686 repeated embedding members (6,412,728 bytes). SHA-512 grouped candidate duplicates, then a byte comparison confirmed each match. These are counts in the original parts before transport compression. They are reported separately from the compressed sizes.

A single compressed part can be reproduced with `zstd -q -3 -T1 -c group-00.tar > group-00.tar.zst`. The transfer utility accepts the corresponding checked manifest for either the raw v1 or packed v2 package.

To reproduce the sampled comparison from the original OBPC v1 parts, use the NumPy environment from the retained-reply repacker.

```sh
python3 scripts/h200/measure_diagonal_transport.py original-v1-parts > diagonal-block-sizes.json
```
