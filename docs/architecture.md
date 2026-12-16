# How Oboro checks a reply

[Documentation](README.md) / Architecture

Almost all of the 8 billion parameters in Llama 3.1 8B belong to weight matrices. Oboro splits the work at each matrix product. A prover supplies evidence for the product. A verifier runs the rest of the model, so it knows which vector each matrix should have multiplied. A commitment ties every product to the same registered checkpoint.

This page follows the public Llama 3.1 8B Instruct session. Use the [verification guide](verification.md) for the arithmetic and the [crate map](spec/08-architecture.md) for library boundaries.

![The registrar supplies the registry and its trusted fingerprint. The application supplies the token sequence. The issuer supplies evidence for the verifier.](assets/session.svg)

## What crosses the trust boundary

A **pin** is a SHA-512 digest that the caller already trusts. It names exact bytes. Accepting a registry and a pin from the same untrusted server would let that server substitute its own model.

| Who | Supplies | What the verifier does |
| :--- | :--- | :--- |
| Model registrar | Registry and an independent pin | Checks its digest, model layout, tile geometry and roots |
| Application | Ordered prompt and reply token IDs for each request | Checks the request pins and every greedy choice |
| GPU prover and host | Embedding rows with paths, product claims and openings | Reconstructs the computation and checks the claims against the registered roots |
| Norm registrar, indexed format only | Bounds on the size of weight digits, with a second trusted pin | Checks the catalog against the pin and registry before using the bounds |

The registrar has the checkpoint. The verifier needs neither its files nor a GPU. The verifier still learns a great deal about the weights and activations. All four roles must treat these artifacts as public.

## Registration

A Llama block has seven weight matrices. There are four attention projections and three feed-forward projections. With 32 blocks and a vocabulary head, that gives **32 × 7 + 1 = 225**. The embedding table makes 226 matrix tensors. The checkpoint also contains 65 normalization vectors, two per block and one before the head.

For each projection the registrar fixes the tensor's raw hash and a common grid of binary exponents. It encodes the weights as signed digits, partitions consecutive output rows into tiles, and commits to each encoded tile with a salted SHA-512 Merkle tree. Tile sizes depend on the input width and digit grid. This checkpoint has **336 tiles**.

The [registry](../crates/oboro/src/public_bf16_model/registry.rs) stores those roots, the embedding commitment and the 65 normalization vectors themselves.

The verifier checks two fingerprints. It first authenticates the registry bytes, including the salted roots, against the independently supplied pin. It also checks the 291 raw tensor digests against an inventory built into the code for checkpoint revision `4699cc75`. A prover could copy the expected tensor digests next to unrelated roots. That is why the verifier still needs a pin from a registrar it trusts.

The indexed receipt adds a [catalog of digit-plane norms](rfcs/RFC-0023-indexed-public-diagonals.md). These norms bound omitted arithmetic. They have a different job from RMSNorm in the network.

## Where the first reply token comes from

Take a 512-token prompt. Number positions from zero. The first 511 evaluations build the history that position 511 will attend to. At position 511 the verifier does the following.

1. Check the 4,096-element embedding of the last prompt token against its index and the registered embedding root.
2. For attention, normalize the residual, then use that same vector for the query, key and value projections. Apply the specified rotary embedding to queries and keys. Each of the 32 query heads uses one of eight key/value heads, with 128 coordinates per head. Attend only to positions 0 through 511. Apply the output projection and add the residual.
3. For the feed-forward layer, normalize again. The gate and up projections share this input. Apply SiLU to the gate, multiply by the up result, project the 14,336 coordinates back to 4,096 and add the residual.
4. Repeat for all 32 blocks, keeping a separate key/value history for each. Then apply the final RMSNorm and the vocabulary head. Compare all 128,256 scores. The smallest token ID wins an exact tie.
5. Check that the winner at position 511 is the supplied token at 512. Its authenticated embedding starts the next step.

The final predicted token is already an output. Feeding it back would answer a different question.

| Input positions | Count | What they establish |
| :--- | ---: | :--- |
| 0 to 510 | 511 | Prompt history. The supplied prompt need not be greedy. |
| 511 | 1 | Reply token 1 |
| 512 to 1,022 | 511 | Reply tokens 2 to 512 |
| **One request** | **1,023** | **512 checked choices** |

The [request](../crates/oboro/src/public_bf16_model/reply.rs) fixes between 1 and 512 tokens on each side. Its length determines where verification ends. The benchmark keeps going after an end-of-sequence token. Each of the one to five requests starts with empty history.

## Two passes over the same evidence

A **claim** says what a projection produced. An **opening** lets the verifier check a collection of claims against one committed weight tile. The expensive opening can cover positions from many requests, although their attention histories stay separate.

The issuer groups up to 32 adjacent positions. A 1,023-position request fills 31 groups of 32 and one of 31. Five requests produce 160 groups. For each group the issuer writes a frame of claims for each tile, giving **160 × 336 = 53,760 frames**.

![Rows represent groups of positions. Reading across a row replays the model. Reading down a column checks one weight tile over every group.](assets/claim-grid.svg)

**First pass, in execution order.** The CPU checks the embeddings and replays each request. When the graph calls a projection, the verifier derives the input from the computation so far and decodes that position's output from the claim. It saves the inputs and a digest of each frame. At this point even a perfectly matching reply is provisional.

**Second pass, in weight order.** For each tile, the CPU reads that tile's frames across every group in request order. It checks the digests against the first pass, binds the contexts and claims into the transcript, then checks the joint opening against the registered root. A server cannot swap in easier claims for this pass without changing a digest.

The [archive reader](../crates/oboro/examples/support/reply_parts.rs) expects one file per group plus `openings.tar`. That is 161 files for this run. Verification succeeds only after every input is consumed and all 336 openings pass. A failure at tile 336 invalidates all five replies.

## What changes between receipts

| Format | Evidence per group and tile | Work that changes |
| :--- | :--- | :--- |
| [Complete](rfcs/RFC-0009-public-bf16-joint-opening.md) | Every integer digit sum, packed losslessly | The CPU reconstructs the exact dot product and rounds it. This is the default. |
| [Indexed](rfcs/RFC-0024-indexed-public-sessions.md) | Groups of sums and the indices of retained digits | A trusted norm bound must put every possible result in the same BF16 rounding interval. The opening checks the chosen groups. |
| [Windowed](rfcs/RFC-0017-windowed-bf16-rounding.md) | BF16 output words | The prover supplies a separate rounding argument over windows of positions and links it to the weights. |

The network, token IDs and greedy rule stay fixed. The [measured trade-off](measurements/README.md#five-replies-on-one-h100) is between bytes, prover work and verifier work. Indexed verification also changes what the caller must trust.

## Follow the implementation

| Stage | Start here |
| :--- | :--- |
| Fix roles and row ranges | [Model layout](../crates/oboro/src/public_bf16_model/layout.rs) |
| Capture the forward pass | [Device generator](../scripts/llama31-device-generate.py) and [hosted adapter](../systems/oboro/README.md) |
| Issue projection evidence | [Joint issuer](../crates/oboro/examples/support/llama_joint_issuer.rs) and [CUDA backend](../crates/oboro-cuda/src/) |
| Check attention and position order | [Causal graph](../crates/oboro/src/public_bf16_singleton/pair.rs) and [rounding routines](../crates/oboro/src/public_bf16_singleton/arithmetic.rs) |
| Verify the whole receipt | [Complete](../crates/oboro/src/public_bf16_model/reply.rs), [indexed](../crates/oboro/src/public_bf16_model/reply/indexed.rs) and [windowed](../crates/oboro/src/public_bf16_model/succinct_session.rs) sessions |
| Bind products to weights | [Joint projection](../crates/oboro/src/public_bf16_projection/joint.rs), [recursive openings](../crates/oboro-pcs/src/interlevel.rs) and [transcript](../crates/oboro-core/src/transcript.rs) |

[Next, check one dot product](verification.md#why-rounding-once-matters) · [Replay a receipt](USAGE.md#replay-a-model-receipt)
