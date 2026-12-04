# One changed BF16 weight in a Llama 3.1 8B proof

Changing one BF16 word in the first attention block caused the original issuer to refuse the checkpoint, even when it could retry a previously valid receipt. On a separate CPU, the original public package verified all eight positions of the 2+7 continuation. The same package failed under a registry containing a genuine new commitment to the changed matrix. This is an internal short model-binding diagnostic for the InferenceProofs rehearsal. [Measured identities and outcomes](llama31-8b-changed-k.json) · [Original full proof and numerical oracle](llama31-8b-public-continuation.md) · [Full Level 1 workload](llama31-8b-inferenceproofs-l1.md)

The change was fixed before reading the tensor. In `model.layers.0.self_attn.k_proj.weight`, advance word `[0,0]` one finite BF16 step toward positive infinity. The stored little-endian word went from `0xbdd6` to `0xbdd5` at byte 1,403,020,592 of shard one. A full comparison of all four shards found that one changed word. The H100 SXM registered both original and modified 1,024 × 4,096 matrices with fresh salts. A CPU reconstructed each salted root from every cell. Rebuilding the original words with the modified matrix's salts produced a third distinct root, isolating the effect of the changed word.

| Verifier or issuer input | Observed outcome |
| --- | --- |
| Original issuer, original weights, original registry and existing K receipt | Reverified one receipt. Generated zero. |
| Same issuer, receipt and registry, modified weights | Rejected the physical SHA-512 before receipt reuse. |
| Original weights, freshly registered original K, empty receipt directory | Created and published one new receipt. A retry verified it. Modified weights were refused under the same registry. |
| Original CPU verifier and complete original package | Accepted all 336 receipts and eight full-logit digests. The replay JSON matched the earlier honest run byte for byte. |
| Original package and correctly hashed registry with modified K | Rejected at the release verifier's fixed 291-tensor inventory check, `OBR-VRFY-011`. |
| Original package and a fresh genuine registration of the unchanged K matrix | Accepted the physical inventory, then rejected the stale receipt context with `OBR-WIRE-009`. |
| Stock K-tile verifier, original context, receipt and eight activations | The original anchor verified all eight independent K output digests. Both freshly registered anchors rejected that same receipt with `OBR-WIRE-009`. |

The full-registry and isolated-tile checks exercise different boundaries. The full verifier authenticates the supplied registry against both its external digest and the release inventory. The tile verifier checks the receipt against a particular public anchor and context. Each modified registry kept all 335 other matrix roots, the registered embedding, and all 65 normalization vectors. The byte-identical original issuer and receiver executables repeated the original-registry checks. Their SHA-256 digests and raw verdicts are in the measurement record. [Registry encoding and admission](https://github.com/AbdelStark/oboro/blob/a1813eab3dd333120f984ea80698e53f2afaa806/crates/oboro/src/public_bf16_model/registry.rs) · [Joint issuer checks](https://github.com/AbdelStark/oboro/blob/a1813eab3dd333120f984ea80698e53f2afaa806/crates/oboro/examples/support/llama_joint_issuer.rs)

## Reproduce the controls

Use Python 3.11+, GNU/Linux, the four authenticated BF16 checkpoint shards, and the complete 2+7 public package and eight-position captures from the continuation recipe. Build `prove_llama_singleton` with `cuda,simd-sha512` and `replay_llama_pair` with `--no-default-features --features verifier-only,simd-sha512` at commit `a1813eab3dd333120f984ea80698e53f2afaa806`. Set `ISSUER` and `RECEIVER` to those executables, `WEIGHTS`, `BASE`, `CAPTURES` and `EXPECTED` to the absolute paths for the source directory, genuine public directory, captures and independent oracle file. Set `R`, `Q` and `E` to the externally authenticated registry, request and oracle SHA-512 pins. Use a fresh private `RUN` directory. [Continuation recipe](llama31-8b-public-continuation.md) · [Copy and registry helper](../../scripts/llama31-changed-k.py)

From the checkout containing the helper, create the changed shard and obtain both real registrations. Each fresh registration samples its own salts, so use the registry pins printed by your run.

```bash
tool="$PWD/scripts/llama31-changed-k.py"
mkdir -p "$RUN/changed-model"
first=model-00001-of-00004.safetensors
python3 "$tool" shard "$WEIGHTS/$first" "$RUN/changed-model/$first"
for f in "$WEIGHTS"/model-0000[234]-of-00004.safetensors; do
  ln -s "$f" "$RUN/changed-model/"
done
"$ISSUER" register "$RUN/reg-W" 128000 1 2 "$WEIGHTS"/model-*.safetensors
"$ISSUER" register "$RUN/reg-changed" 128000 1 2 "$RUN/changed-model"/model-*.safetensors
for variant in W changed; do
  python3 "$tool" candidate "$BASE/registry.bin" "$R" \
    "$RUN/reg-$variant/registration/001/0.obpa" "$RUN/registry-$variant.bin"
done
```

For the exact original registry, give the issuer the existing genuine K receipt. The first call rechecks it against the captures. The second call must exit with `checkpoint weight differs from sealed joint source`. The original receipt and the private registration stay intact.

```bash
mkdir -p "$RUN/retry/public/receipts"
cp "$BASE/registry.bin" "$BASE/request.bin" "$RUN/retry/public/"
cp "$BASE/receipts/001-000000.obpr" "$RUN/retry/public/receipts/"
issue() {
  "$ISSUER" generation "$1" "$2" "$CAPTURES" "$3" 7 "$Q" 1 2 "$4"/model-*.safetensors
}
issue "$RUN/retry" "$RUN/unused" "$R" "$WEIGHTS"
! issue "$RUN/retry" "$RUN/unused" "$R" "$RUN/changed-model"
```

To produce the fresh honest K receipt, set `RW` to the digest printed for `registry-W.bin`. Create an empty `$RUN/fresh/public`, copy that registry there as `registry.bin`, and copy the genuine `request.bin`. Run `issue "$RUN/fresh" "$RUN/reg-W/registration" "$RW" "$WEIGHTS"` twice. Expect one new receipt and then one verified retry. Repeat with the modified checkpoint and require the same physical-weight refusal.

For the checkpoint-free CPU test, transfer the complete original public package and both public candidate registries. Set `RC` to the independently reproduced `registry-changed.bin` digest. The following overlays use separate inodes for their registry files and hard links for the genuine proof material.

```bash
for variant in W changed; do
  cp -al "$BASE" "$RUN/public-$variant"
  cp --remove-destination "$RUN/registry-$variant.bin" "$RUN/public-$variant/registry.bin"
done
replay() { "$RECEIVER" generation "$1" "$2" 7 "$Q" "$EXPECTED" "$E"; }
replay "$BASE" "$R"
! replay "$RUN/public-changed" "$RC"  # OBR-VRFY-011
! replay "$RUN/public-W" "$RW"       # OBR-WIRE-009
```

The isolated tile check uses `ModelRegistry::generation_context(&request, 1, 0)` from the original authenticated registry and `receipts/001-000000.obpr`. Decode `activations/001.bf16` as eight rows of 4,096 little-endian words. Call `anchor.verify_joint_receipt(&context, &rows, &receipt, &WireLimits::default())` first with the original K tile and then with each new `Bf16ProjectionAnchor::decode` result. Keep the context fixed across these three calls. The compact record pins the eight accepted output digests, the decoded descriptors, and the evidence archive. [Stock receipt implementation](https://github.com/AbdelStark/oboro/blob/a1813eab3dd333120f984ea80698e53f2afaa806/crates/oboro/src/public_bf16_projection/joint.rs)
