// Public Stage A unified sumcheck. A holds the full Ext16 tables. B initially
// stages q_lo, q_hi and the compact cells. After round zero they are dead, so
// the first half-size fold reuses B. Keep just the M31 cubic witness prefix
// [d_top, aux, d_limbs] immediately before B until that fold has consumed it.
enum unified_op { UNIFIED_BUILD, UNIFIED_ROUND, UNIFIED_FOLD, UNIFIED_TERMINAL };

struct unified_layout {
    uint32_t rows, ext, wit, params;
    size_t first, second, witness, cells;
};

static size_t unified_plan(const uint32_t shape[5], struct unified_layout *p) {
    if (!shape) return 0;
    uint32_t d = shape[0], live = shape[1], u = shape[2], depth = shape[3], cols = shape[4];
    if (!d || d > 25u || depth < 2u || depth > 79u || u > (depth - 1u) / 2u) return 0;
    uint32_t rows = 1u << d, wit = u + 2u, ext = 8u + 2u * u;
    if (live <= rows / 2u || live > rows ||
        (cols != wit + depth - 1u && cols != wit + 2u * (depth - 1u))) return 0;
    // The power-of-two row count makes the partition cap exact even before
    // rounding the number of query columns up to a power of two.
    uint32_t q14 = cols == wit + depth - 1u ? u : u + 2u * (depth - 1u);
    if (depth + 1u > (1u << 27) / rows || q14 > (1u << 27) / rows) return 0;
    p->rows = rows;
    p->ext = ext;
    p->wit = wit;
    p->params = 2u * d + depth + cols + 1u;
    p->first = 64ull * (p->params + (depth > 15u ? depth : 15u));
    size_t m31 = 4ull * wit * rows;
    p->second = p->first + 64ull * ext * rows + ((m31 + 63u) & ~(size_t)63u);
    p->witness = p->second - m31;
    p->cells = p->witness + 4ull * cols * rows;
    size_t initial = p->cells + 8ull * live;
    size_t folded = p->second + 32ull * (ext + wit) * rows;
    return initial > folded ? initial : folded;
}

// Use exactly the same checked layout for Rust HBM admission and execution.
size_t oboro_hopper_unified_bytes(const uint32_t shape[5]) {
    struct unified_layout p;
    return unified_plan(shape, &p);
}

int oboro_hopper_unified(void *handle, CUdeviceptr *base, size_t capacity,
                         const uint32_t shape[5], uint32_t op, uint32_t round,
                         const uint32_t *cells, size_t cell_count,
                         const uint32_t *const *columns, size_t col_count,
                         const uint32_t *input, size_t input_fields,
                         uint32_t *out, size_t out_fields, void *ticket, account_change account) {
    struct session *s = handle;
    struct unified_layout p;
    if (!s || !base || !capacity || !ticket || !account || unified_plan(shape, &p) != capacity ||
        (op == UNIFIED_BUILD) != (*base == 0) || (input_fields && !input) ||
        (out_fields && !out) || (op != UNIFIED_BUILD && (cell_count || col_count))) return LAUNCH;
    uint32_t d = shape[0], live = shape[1], u = shape[2], depth = shape[3], cols = shape[4];
    switch (op) {
    case UNIFIED_BUILD:
        if (round || !cells || cell_count != live || !columns || col_count != cols ||
            input_fields != p.params || out_fields != depth) return LAUNCH;
        for (unsigned c = 0; c < cols; ++c) if (!columns[c]) return LAUNCH;
        break;
    case UNIFIED_ROUND:
        if (round >= d || input_fields || out_fields != 15u) return LAUNCH;
        break;
    case UNIFIED_FOLD:
        if (round >= d || input_fields != 1u || out_fields) return LAUNCH;
        break;
    case UNIFIED_TERMINAL:
        if (round != d || input_fields || out_fields != p.ext) return LAUNCH;
        break;
    default:
        return LAUNCH;
    }

    CUcontext previous;
    int result = push_context(s, &previous);
    if (result != OK) return result;
    if (op == UNIFIED_BUILD) {
        result = resident_allocate(s, base, capacity, ticket, account);
        if (result != OK) goto done;
    }
    result = LAUNCH;
    CUdeviceptr params = *base, acc = *base + 64ull * p.params;
    CUdeviceptr raw = *base + p.witness;
    CUdeviceptr buffers[] = { *base + p.first, *base + p.second };
    CUdeviceptr src = buffers[round & 1u], dst = buffers[(round & 1u) ^ 1u];
    const uint32_t half = (p.rows >> round) / 2u;
    if (input_fields && measured_upload(s, OTHER, params, input, 64u * input_fields) != CUDA_SUCCESS) goto done;

    switch (op) {
    case UNIFIED_BUILD: {
        CUdeviceptr desc = *base + p.cells;
        CUdeviceptr tau = params + 64ull * d;
        CUdeviceptr z = tau + 64ull * d;
        CUdeviceptr linear = z + 64ull * depth;
        if (measured_upload(s, OTHER, desc, cells, 8ull * live) != CUDA_SUCCESS) goto done;
        size_t pitch = 4ull * p.rows;
        for (unsigned c = 0; c < cols; ++c) {
            if (measured_upload(s, OTHER, raw + pitch * c, columns[c], pitch) != CUDA_SUCCESS) goto done;
        }
        if (resident_expand_eq(s, params, src, d) != CUDA_SUCCESS ||
            resident_expand_eq(s, tau, src + 7ull * p.rows * 64u, d) != CUDA_SUCCESS ||
            s->clear(acc, 0, depth * 64u) != CUDA_SUCCESS) goto done;
        void *args[] = { &desc, &raw, &z, &linear, &src, &acc, &p.rows, &live, &u, &depth, &cols };
        uint32_t blocks = (p.rows + 127u) / 128u;
        if (launch(s, s->cc_unified_tables, blocks < 1024u ? blocks : 1024u, 128, args)
            != CUDA_SUCCESS) goto done;
        break;
    }
    case UNIFIED_ROUND: {
        CUdeviceptr wit = round ? src + 128ull * half * p.ext : raw;
        if (resident_dispatch(s, CC_UNIFIED_CUBIC, src, wit, acc, half, u, round == 0)
            != CUDA_SUCCESS) goto done;
        break;
    }
    case UNIFIED_FOLD: {
        // After the first fold both kinds of tables are adjacent Ext16
        // columns. The last fold only needs the public oracle endpoints.
        uint32_t count = p.ext + (round && half > 1u ? p.wit : 0u);
        if (resident_dispatch(s, CC_FOLD_EXT16, src, params, dst, count, half, 1)
            != CUDA_SUCCESS) goto done;
        if (!round && half > 1u && resident_dispatch(s, CC_FOLD_M31_TO_EXT16, raw, params,
                dst + 64ull * half * p.ext, p.wit, half, 0) != CUDA_SUCCESS) goto done;
        break;
    }
    case UNIFIED_TERMINAL:
        acc = src;
        break;
    }
    if (out_fields && measured_download(s, OTHER, out, acc, 64u * out_fields) != CUDA_SUCCESS) goto done;
    result = OK;
done: {
    int restored = restore(s, previous);
    return restored != OK ? restored : result;
}
}
