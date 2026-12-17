// RFC-0018 public products. Share the fraction tree's call boundary and
// HBM ownership, with no independent fold call. The preceding challenge
// enters the next message (or the final children) under the session lock.
enum { PRODUCT_PREFIX = GKR_RELEASE + 1 };

// Each block contributes one canonical M31 residue per limb, at most
// 1024 * (p - 1) < 2^41 in total. Check the actual grid before reducing.
static int product_reduce(const uint64_t *sums, uint32_t *out, size_t words, unsigned blocks) {
    const uint64_t p = 2147483647;
    for (size_t i = 0; i < words; ++i)
        if (sums[i] > blocks * (p - 1)) return LAUNCH;
    for (size_t i = 0; i < words; ++i) out[i] = (uint32_t)(sums[i] % p);
    return OK;
}

int oboro_hopper_product(void *handle, CUdeviceptr *base, size_t capacity, uint32_t n,
                         uint32_t layer, uint32_t round, uint32_t op,
                         const uint32_t *queries, size_t query_words,
                         const uint32_t *input, size_t input_fields,
                         uint32_t *out, size_t out_fields, void *ticket, account_change account) {
    const size_t field = 16u * sizeof(uint32_t);
    struct session *s = handle;
    // Require explicit opt-in to a partial upload. A truncated dense build
    // still fails before allocation, as does any empty or overlong prefix.
    const int prefix = op == PRODUCT_PREFIX;
    if (prefix) op = GKR_BUILD;
    if (!s || !base || !ticket || !account || n < 2u || n > (1u << 27) || (n & (n - 1u))
        || capacity != 68ull * n + 30u * field || layer > 26u || round > layer
        || ((1u << layer) >= n) || (op == GKR_BUILD) != (*base == 0)
        || (input_fields && !input) || (out_fields && !out)
        || (op != GKR_BUILD && query_words != 0)) return LAUNCH;
    const uint32_t w = 1u << layer;
    uint32_t active = w >> round;
    const int leaf = 2u * w == n;
    const int first_leaf = leaf && round == 0;
    switch (op) {
    case GKR_BUILD:
        if (layer || !queries || !query_words || (prefix ? query_words >= n : query_words != n) ||
            input_fields != 2u || out_fields != 1u) return LAUNCH;
        break;
    case GKR_BEGIN:
        if (!layer || round || input_fields != layer - 1u || out_fields) return LAUNCH;
        break;
    case GKR_ROUND:
        if (active < 2u || input_fields != (round != 0) || out_fields != (first_leaf ? 3u : 2u))
            return LAUNCH;
        break;
    case GKR_CHILDREN:
        if (n == 2u || round != layer || input_fields != (round != 0) || out_fields != 2u) return LAUNCH;
        break;
    default:
        return LAUNCH;
    }

    CUcontext previous;
    int result = push_context(s, &previous);
    if (result != OK) return result;
    if (op == GKR_BUILD) {
        result = resident_allocate(s, base, capacity, ticket, account);
        if (result != OK) goto done;
    }
    result = LAUNCH;
    // The 28 fields after alpha^2 hold up to 25 suffix coordinates at
    // GKR_BEGIN. GKR_ROUND needs only r and up to six fields of u64 sums.
    CUdeviceptr alpha = *base + (uint64_t)n * field;
    CUdeviceptr param = alpha + 2u * field;
    CUdeviceptr q = param + 28u * field;
    if (input_fields && measured_upload(s, OTHER, op == GKR_BUILD ? alpha : param, input, input_fields * field) != CUDA_SUCCESS)
        goto done;

    // At depth d the 2w unconsumed children occupy [N-4w,N-2w).
    // First fold into [N-2w,N-w), alternating with the retired children.
    // The suffix heap uses [N-w,N). At the leaf all internal levels are
    // retired. Use [0,w) for suffixes, [w,N) for the first fold and then
    // [w/2,w) for the second fold, after consuming the largest suffix.
    CUdeviceptr eq = leaf ? *base : alpha - w * field;
    // At d >= 18, factor the suffix into the lowest d-9 bits and the
    // highest eight. Both heaps fit below w/2, even on the last layer:
    // low [0, w/256), high [w/256, w/256 + 512). In either heap the
    // current level of length l occupies [l, 2l).
    const int split = layer >= 18u;
    CUdeviceptr high = eq + (w >> 8u) * field;
    CUdeviceptr state[2] = {
        leaf ? *base + (w / 2u) * field : alpha - 4ull * w * field,
        leaf ? *base + w * field : alpha - 2ull * w * field
    };
    const unsigned cur = round & 1u;
    CUdeviceptr download = 0;
    if (op == GKR_BUILD || (op == GKR_CHILDREN && leaf && round == 1u)) {
        const int build = op == GKR_BUILD;
        CUdeviceptr dst = build ? *base : state[1];
        CUdeviceptr bind = build ? 0 : param;
        uint32_t count = n / 2u;
        void *args[] = { &q, &alpha, &bind, &dst, &count };
        if (build) {
            const size_t bytes = query_words * sizeof(uint32_t);
            if (measured_upload(s, OTHER, q, queries, bytes) != CUDA_SUCCESS) goto done;
            if (prefix && s->clear(q + bytes, 0, (n - query_words) * sizeof(uint32_t)) != CUDA_SUCCESS)
                goto done;
        }
        if (launch(s, s->cc_product_queries, grid((count + 7u) / 8u), 128, args) != CUDA_SUCCESS)
            goto done;
    } else if (op == GKR_CHILDREN && round &&
               resident_dispatch(s, CC_FOLD_EXT16, state[cur ^ 1u], param,
                                 state[cur], 1u, active, 2u) != CUDA_SUCCESS) {
        goto done;
    }
    switch (op) {
    case GKR_BUILD:
        for (uint32_t count = n / 4u; count; count >>= 1u) {
            CUdeviceptr src = alpha - 4ull * count * field;
            CUdeviceptr dst = alpha - 2ull * count * field;
            void *args[] = { &src, &dst, &count };
            if (launch(s, s->cc_product_join, grid((count + 127u) / 128u), 128, args) != CUDA_SUCCESS)
                goto done;
        }
        download = alpha - 2u * field;
        break;
    case GKR_BEGIN: {
        const uint32_t bits = layer - 1u - (split ? 8u : 0u);
        if (bits && resident_expand_eq(s, param, eq + (1ull << bits) * field, bits) != CUDA_SUCCESS)
            goto done;
        if (split && resident_expand_eq(s, param + bits * field, high + 256u * field, 8u) != CUDA_SUCCESS)
            goto done;
        break;
    }
    case GKR_ROUND: {
        uint32_t h = active / 2u;
        // Bind the previous coordinate while computing the next message.
        // On the first binding of a leaf the source is still immutable M31.
        const int from_queries = leaf && round <= 1u;
        CUdeviceptr src = from_queries ? q : state[round ? cur ^ 1u : cur];
        CUdeviceptr bind = round ? param : 0;
        CUdeviceptr shift = from_queries && round ? alpha : 0;
        CUdeviceptr folded = round ? state[cur] : 0;
        // After the last low bit is consumed the high table is exactly
        // the next dense suffix. No join, copy, or inversion is needed.
        CUdeviceptr heap = split && h <= 256u ? high : eq;
        CUdeviceptr scale = split && h > 256u ? high + 256u * field : 0;
        CUdeviceptr acc = q - 2u * out_fields * field;
        void *args[] = { &src, &heap, &scale, &acc, &h, &bind, &shift, &folded };
        unsigned blocks = first_leaf ? (h + 7u) / 8u : h;
        if (blocks > 1024u) blocks = 1024u;
        uint64_t sums[3 * 16];
        const size_t words = out_fields * 16u;
        if (s->clear(acc, 0, words * sizeof(uint64_t)) != CUDA_SUCCESS ||
            launch(s, first_leaf ? s->cc_product_leaf : s->cc_product_round,
                   blocks, first_leaf ? 128u : 64u, args) != CUDA_SUCCESS)
            goto done;
        if (measured_download(s, OTHER, sums, acc, words * sizeof(uint64_t)) == CUDA_SUCCESS)
            result = product_reduce(sums, out, words, blocks);
        for (size_t i = 0; i < words; ++i) ((volatile uint64_t *)sums)[i] = 0;
        goto done;
    }
    case GKR_CHILDREN:
        download = state[cur];
        break;
    }
    if (out_fields && measured_download(s, OTHER, out, download, out_fields * field) != CUDA_SUCCESS) goto done;
    result = OK;
done: {
    int restored = restore(s, previous);
    return restored != OK ? restored : result;
}
}
