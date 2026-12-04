# Register Llama 3.1 8B before a prompt arrives

The public greedy-continuation experiment saved embedding paths for 32 known positions. A benchmark commitment must also serve prompts selected after registration. The issuer can now save the opening data for the full embedding table in prover-only state. Registration has no prompt or token argument. [Full continuation](llama31-8b-public-continuation.md) · [InferenceProofs commitment boundary](https://github.com/ai-verification-observatory/inference-proofs/blob/89fc6bc9e7c869f08e277cbd8cb3d6080568010d/rfcs/0005-adapter-contract.md)

Given the prior authorized registry and original checkpoint, the issuer checks the raw SHA-512 of all 225 projection tensors and the exact BF16 words of all 65 normalization rows. It streams the complete embedding tensor, authenticates the released bytes against the prior raw embedding digest and creates a fresh salted tree for all 128,256 vocabulary rows, padded to 131,072. It saves the existing matrix registrations and the new embedding commitment in `public/registry.bin`. Proving still requires the retained private matrix registrations associated with those commitments.

The private index contains a 152-byte header, 131,072 independent 64-byte leaf salts and 262,143 64-byte node hashes. It occupies **25,165,912 bytes**. Its SHA-512 authenticates the entire local file. Only a selected 8,192-byte BF16 row, its leaf index, its salt and its 17 siblings are needed to open one token. A fresh process reads the selected row from the actual shard and verifies the opening against the committed root.

```sh
prove_llama_singleton enroll-full-embedding NEW_REGDIR PRIOR_REGISTRY PRIOR_REGISTRY_PIN SHARDS...
prove_llama_singleton open-enrolled-embedding REGDIR REGISTRY_PIN INDEX_PIN NEW_OUTDIR TOKEN... -- SHARDS...
```

Save the returned registry and private-index pins at registration. The opener writes `NEW_OUTDIR/{position}/embedding.bin` in the requested token order, including repeated tokens. Supply the new registry digest recorded at enrollment to later verifiers through an independent channel. Keep `private/embedding-index.bin` with the prover's private state. Enrollment establishes the request-independent commitment needed by a release adapter. The current short public proof sizes, long-context composition and H200 session requirements are tracked separately. [Full-reply tracker](https://github.com/AbdelStark/oboro/issues/198)
