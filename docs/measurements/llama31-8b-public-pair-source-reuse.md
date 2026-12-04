# Reproduce the two-position source-reuse measurement

The workload is the public Llama 3.1 8B forward for tokens `[128000, 9906]`. The registrar and captures come from the earlier two-position run. The two measured issuers construct fresh receipts for both complete positions, including both vocabulary heads. See the [original registry, checkpoint identities and inference evidence](llama31-8b-public-pair-proof.json).

1. Build the baseline at `a95140c61d5d7c9effc4cec6bdf56b261fc94f64` and the candidate at `63ee6b5e6a6ab3e9e718058d89d14f98047442bc` into separate target directories. Use `RUSTUP_TOOLCHAIN=1.90.0`, `OBORO_CUDA_ARCH=sm_90a` and `cargo build --locked --offline --release -p oboro --features cuda,simd-sha512 --example prove_llama_singleton`. On the receiver build `replay_llama_pair` from the baseline with `cargo build --locked --offline --release -p oboro --no-default-features --features verifier-only,simd-sha512 --example replay_llama_pair`.
2. Allocate one H100 NVL, 16 CPUs and 58 GiB. Keep a separate private run directory per issuer. Copy the registered public `registry.bin`, both position-specific `embedding.bin` files and the original `captures-128000-9906` into each run. Both receipts directories must start empty. Read the four full checkpoint shards and compare their SHA-256 digests with the pinned inventory. Read all 336 registration salt files and all 450 input/output pairs in both arms. Check the activation and output SHA-512 digests against the independent numerical reference. The measured registry pin and both output hashes are in the [measurement](llama31-8b-public-pair-source-reuse.json).
3. Reuse the lane assignment in the evidence file `lanes.json` for both runs. Launch the same 129 disjoint half-open slot ranges across four pinned worker lanes. For each range run the command below, replacing its uppercase operands with the matched sources. Start the wall timer before the first process and stop it once every issued file has closed. Hash complete public files after timing.

   ```sh
   prove_llama_singleton pair prove RUN PRIVATE_REGISTRATION 128000 9906 FIRST END SHARD1 SHARD2 SHARD3 SHARD4
   ```

4. Transfer only the 675 public files for each arm to a separate CPU node. Verify each received path, size and SHA-256 against its issuer manifest. Supply the registry pin from the registrar. Record the full CPU verifier result for each fresh package.

   ```sh
   replay_llama_pair RUN/public REGISTRY_SHA512 128000 9906 11
   ```

5. Run `python3 scripts/compare-llama-pair-reuse.py EVIDENCE` on the two-arm evidence directory described in the JSON record. It checks matching execution plans and input fingerprints, all expected paths, fresh randomized receipts, source counts, both reference logits, sampled memory, and the two issuance intervals. The baseline count comes from the pinned issuer's control flow, fresh files and completion logs. The candidate reports its own counters.

The warm issuance interval excludes preflight, registration, capture, transport and CPU verification. Slurm's GPU allocation elapsed time includes preflight. The result contains one full run of each arm in baseline-then-candidate order. The two-second board samples bound the observed peaks only at the sampled instants. [Measurement and source identities](llama31-8b-public-pair-source-reuse.json)
