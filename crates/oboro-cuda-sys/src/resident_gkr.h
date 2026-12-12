// Private to driver.c. Rust serializes each call and checks the causal order.
// No host pointer or current context survives a step. Only the dedicated
// allocation survives, with its process-wide HBM ticket held by the driver.
enum gkr_op { GKR_BUILD, GKR_BEGIN, GKR_ROUND, GKR_FOLD, GKR_CHILDREN, GKR_RELEASE };

static CUresult gkr_dispatch(struct session *s, uint32_t op, CUdeviceptr a, CUdeviceptr b,
                             CUdeviceptr dst, uint32_t x, uint32_t y, uint32_t z) {
    CUdeviceptr buffers[5] = { a, b, dst, 0, 0 };
    // Only the optional eta flag and the cubic accumulator need byte counts.
    size_t sizes[5] = { 0 };
    if (op == CC_GKR_LAYER_JOIN && b) sizes[1] = 64u;
    if (op == CC_GKR_CUBIC) sizes[2] = (y == 2u ? 9u : 3u) * 64u;
    return dispatch(s, op, buffers, sizes, x, y, z, 0);
}

// A field is 16 canonical M31 limbs. The bottom-up tree occupies 2*(N-1)
// fields. Recycle *only* levels already consumed by the top-down proof.
// The final 36 fields hold up to 26 point coordinates + eta and 9 accumulators.
int oboro_hopper_gkr(void *handle, CUdeviceptr *base, size_t capacity, uint32_t n,
                     uint32_t layer, uint32_t round, uint32_t op,
                     const uint32_t *queries, size_t query_words,
                     const uint32_t *input, size_t input_fields,
                     uint32_t *out, size_t out_fields, void *ticket, account_change account) {
    const size_t field = 16u * sizeof(uint32_t);
    struct session *s = handle;
    if (!s || !base || !ticket || !account || n < 2u || n > (1u << 27) || (n & (n - 1u))
        || capacity != 132ull * n + 36u * field || layer > 26u || round > layer
        || ((1u << layer) >= n) || (op == GKR_BUILD) != (*base == 0)
        || (input_fields && !input) || (out_fields && !out)
        || (op != GKR_BUILD && query_words != 0)) return LAUNCH;

    const uint32_t w = 1u << layer;
    const uint32_t half = (w >> round) / 2u;
    const int leaf = 2u * w == n;
    const int first_leaf = leaf && round == 0;
    switch (op) {
    case GKR_BUILD:
        if (layer || !queries || query_words != n || input_fields != 2u || out_fields != 2u) return LAUNCH;
        break;
    case GKR_BEGIN:
        if (!layer || round || input_fields != layer + 1u || out_fields) return LAUNCH;
        break;
    case GKR_ROUND:
        if (!half || input_fields != (first_leaf ? 3u : 0u) || out_fields != 3u) return LAUNCH;
        break;
    case GKR_FOLD:
        if (!half || input_fields != (first_leaf ? 5u : 1u) || out_fields) return LAUNCH;
        break;
    case GKR_CHILDREN:
        if (n == 2u || round != layer || input_fields || out_fields != (leaf ? 2u : 4u)) return LAUNCH;
        break;
    case GKR_RELEASE:
        if (input_fields || out_fields) return LAUNCH;
        break;
    default:
        return LAUNCH;
    }

    CUcontext previous;
    int result = push_context(s, &previous);
    if (result != OK) return result;
    result = LAUNCH;
    struct buffer_change change = { s, base, capacity };
    if (op == GKR_RELEASE) {
        // Keep unconfirmed memory charged to the retired private context.
        // Never return a slab to the allocator before confirming its wipe.
        if (s->clear(*base, 0, capacity) != CUDA_SUCCESS ||
            s->sync() != CUDA_SUCCESS ||
            account(ticket, capacity, 1, free_buffer, &change) != CUDA_SUCCESS) goto done;
        *base = 0;
        result = OK;
        goto done;
    }
    if (op == GKR_BUILD) {
        CUdeviceptr ptr = 0;
        change.ptr = &ptr;
        CUresult allocated = account(ticket, capacity, 0, allocate_buffer, &change);
        if (allocated != CUDA_SUCCESS) {
            if (allocated == CUDA_ERROR_OUT_OF_MEMORY) result = ALLOCATION;
            goto done;
        }
        *base = ptr;
    }

    CUdeviceptr control = *base + 2ull * n * field;
    CUdeviceptr acc = control + 27u * field;
    const CUdeviceptr q = acc + 9u * field;
    if (input_fields && s->h2d(control, input, input_fields * field) != CUDA_SUCCESS) goto done;

    // Internal layers use [2N-8w,2N-4w) for the current 4w child
    // fields, and [2N-4w,2N-2w) for the first fold. At the leaf all
    // tree levels are retired. Fold from queries to [0,3N/4), then
    // alternate with [3N/4,9N/8). Eq always uses [2N-3w/2,2N).
    CUdeviceptr state[2], eq[2];
    if (leaf) {
        state[1] = *base;
        state[0] = *base + (3ull * n / 4u) * field;
    } else {
        state[0] = *base + (2ull * n - 8ull * w) * field;
        state[1] = state[0] + 4ull * w * field;
    }
    eq[0] = control - (3ull * w / 2u) * field;
    eq[1] = eq[0] + (uint64_t)w * field;
    const unsigned cur = round & 1u, next = cur ^ 1u;
    CUdeviceptr read_from = 0;
    switch (op) {
    case GKR_BUILD:
        if (s->h2d(q, queries, n * sizeof(uint32_t)) != CUDA_SUCCESS ||
            gkr_dispatch(s, CC_GKR_LEAF_JOIN, q, control, *base, n / 2u, 1, 0) != CUDA_SUCCESS) goto done;
        read_from = control - 4u * field;
        break;
    case GKR_BEGIN: {
        uint32_t prefix = layer < 8u ? layer : 8u;
        void *args[] = { &eq[0], &control, &prefix };
        if (launch(s, s->cc_gkr_eq_prefix, 1, 128, args) != CUDA_SUCCESS) goto done;
        if (prefix < layer && gkr_dispatch(s, CC_EXPAND_EQ, control, 0, eq[0], layer,
                                          prefix, 0) != CUDA_SUCCESS) goto done;
        // With eta present each CTA stages exactly the 64 words it will
        // overwrite, then synchronizes. There is no cross-CTA aliasing.
        if (!leaf && gkr_dispatch(s, CC_GKR_LAYER_JOIN, state[0], control + layer * field,
                                   state[0], w, 0, 0) != CUDA_SUCCESS) goto done;
        break;
    }
    case GKR_ROUND:
        if (gkr_dispatch(s, CC_GKR_CUBIC, eq[cur], first_leaf ? q : state[cur],
                         acc, half, first_leaf ? 2u : (unsigned)leaf, 0) != CUDA_SUCCESS) goto done;
        if (first_leaf) {
            void *args[] = { &acc, &control };
            if (launch(s, s->cc_gkr_leaf_message, 3, 64, args) != CUDA_SUCCESS) goto done;
        }
        read_from = acc;
        break;
    case GKR_FOLD:
        if (first_leaf) {
            // Only the first leaf fold reads M31 queries instead of child lanes.
            if (half > 1u && gkr_dispatch(s, CC_FOLD_EXT16, eq[cur], control + field, eq[next],
                                         1u, half, 1u) != CUDA_SUCCESS) goto done;
            if (gkr_dispatch(s, CC_GKR_LEAF_FOLD0, q, control, state[next], half, 0, 0) != CUDA_SUCCESS) goto done;
        } else {
            uint32_t lanes = leaf ? 3u : 4u;
            uint32_t rows = half;
            uint32_t fields = half * lanes + (half > 1u ? half : 0u);
            void *args[] = { &eq[cur], &state[cur], &control, &eq[next], &state[next], &rows, &lanes };
            if (launch(s, s->cc_gkr_fold, grid((fields + 127u) / 128u), 128, args) != CUDA_SUCCESS) goto done;
        }
        break;
    case GKR_CHILDREN:
        read_from = state[cur];
        break;
    }
    // Same-context default stream orders all launches. Only synchronous
    // message/endpoint downloads and slab teardown have to wait for results.
    if (out_fields && s->d2h(out, read_from, out_fields * field) != CUDA_SUCCESS) goto done;
    result = OK;
done: {
    int restored = restore(s, previous);
    return restored != OK ? restored : result;
}
}
