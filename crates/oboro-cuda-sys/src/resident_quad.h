// One immutable W and two ping-pong regions. Denote the number of fields
// in all windows by T. Round zero has A = [eq:T, W:T], B = [scratch:T].
// The first fold writes both tables into B. Every later write to A fits
// in its first T/2 fields, leaving W intact for the post-gamma opening.
// A resident indexed pair can bind twice within its own source groups.
// Its third binding needs just two tables of T/8 cells each.
#define QUAD_QUARTER (1u << 31)
enum quad_op { QUAD_BUILD, QUAD_ROUND, QUAD_TERMINALS, QUAD_COMBINE, QUAD_EXPAND };

struct quad_layout {
    uint32_t rows, stored, low, high, quarter;
    size_t controls, table, scratch;
};

static size_t quad_plan(const uint32_t shape[4], struct quad_layout *p) {
    if (!shape) return 0;
    uint32_t d = shape[0], windows = shape[1], cols = shape[2];
    p->quarter = shape[3] & QUAD_QUARTER;
    const uint32_t prefix = shape[3] & ~QUAD_QUARTER;
    // A dense pair has no source columns. Reserve m(0), m(2) and the binding.
    if (!cols && windows == 1u && d >= 12u && d <= 26u) {
        p->rows = 1u << d;
        p->controls = 3u * 64u;
        // A prefix greater than half covers every live position. Require
        // full pairs through the sixth binding and leave room for staging.
        if (prefix && (prefix < 4096u || prefix <= p->rows / 2u || prefix >= p->rows ||
                       prefix % 128u)) return 0;
        p->stored = prefix ? prefix : p->rows;
        p->table = 64ull * p->stored;
        p->scratch = p->quarter ? p->table / 4u : p->table;
        return p->controls + 2u * p->table + p->scratch;
    }
    if (shape[3] || !d || d > 21u || !windows || windows > 20u || !cols || cols > 197u) return 0;
    p->rows = 1u << d;
    uint32_t low = (d + 1u) / 2u;
    if (low < 7u) low = d < 7u ? d : 7u;
    p->low = 1u << low;
    p->high = p->rows / p->low;
    p->controls = 64ull * (cols + 3u * windows * (p->low + p->high));
    p->table = 64ull * windows * p->rows;
    // The alternate buffer also stages one window of unpadded M31 columns.
    size_t stage = 4ull * cols * p->rows;
    return p->controls + 2u * p->table + (stage > p->table ? stage : p->table);
}

size_t oboro_hopper_quad_bytes(const uint32_t shape[4]) {
    struct quad_layout p;
    return quad_plan(shape, &p);
}

// RFC 0023. Check every position extent before reserving a slab. The
// packed words occupy the alternate buffer until the first binding.
// Return the complete device length, including any borrowed product blocks.
// The host metadata omits those blocks but keeps the same device offsets.
static size_t quad_index_words(const uint32_t *src, size_t words, const struct quad_layout *p,
                               const uint32_t *lengths, const uint32_t *const *products, size_t blocks) {
    if (words < 4u || words > p->table / 4u) return 0;
    const uint32_t stride = src[0], rows = src[1], count = src[2], powers = src[3];
    if (stride < 8u || stride > 8192u || (stride & (stride - 1u)) ||
        rows <= stride / 2u || rows > stride || !powers || powers > 15u ||
        count > 8192u || count <= (p->rows / stride) / 2u || count > p->stored / stride || p->stored % stride)
        return 0;
    const size_t directory = 4u + 16u * (stride + powers);
    size_t cursor = directory + 3u * count;
    if (cursor > words || (blocks && (blocks != count || !lengths || !products))) return 0;
    size_t borrowed = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t *entry = src + directory + 3u * i;
        const uint32_t width = entry[1], groups = entry[2];
        if (entry[0] != cursor || !width || width > powers || !groups || groups > rows)
            return 0;
        if (blocks) {
            if (!products[i] || lengths[i] != rows * width) return 0;
            borrowed += lengths[i];
        }
        cursor += 16u * groups + rows * (1u + width);
        if (cursor > p->table / 4u) return 0;
    }
    return cursor - borrowed == words ? cursor : 0;
}

// Keep whole positions together. Even the directory plus the largest
// first position needs at most 418,036 words under quad_index_words.
static int quad_index_upload(struct session *s, CUdeviceptr dst, const uint32_t *src,
                             size_t words, const uint32_t *lengths,
                             const uint32_t *const *products, size_t blocks) {
    if (!blocks) return measured_upload(s, QUAD, dst, src, 4ull * words) == CUDA_SUCCESS ? OK : LAUNCH;
    const size_t limit = 1u << 19; // 2 MiB
    const size_t capacity = words < limit ? words : limit;
    uint32_t *batch = malloc(4u * capacity);
    if (!batch) return ALLOCATION;
    const uint32_t *entry = src + 4u + 16u * (src[0] + src[3]);
    size_t start = 0, at = 0, host = 0;
    int result = LAUNCH;
    for (size_t i = 0; i < blocks; ++i, entry += 3) {
        size_t end = entry[0] + 16u * entry[2] + src[1];
        size_t next = end + lengths[i];
        if (next - at > capacity) goto done;
        if (next - start > capacity) {
            if (measured_upload(s, QUAD, dst + 4ull * start, batch, 4u * (at - start)) != CUDA_SUCCESS) goto done;
            start = at;
        }
        memcpy(batch + (at - start), src + host, 4u * (end - at));
        memcpy(batch + (end - start), products[i], 4u * lengths[i]);
        host += end - at;
        at = next;
    }
    if (at == words && measured_upload(s, QUAD, dst + 4ull * start, batch, 4u * (at - start)) == CUDA_SUCCESS)
        result = OK;
done:
    for (size_t j = 0; j < capacity; ++j) ((volatile uint32_t *)batch)[j] = 0;
    free(batch);
    return result;
}

int oboro_hopper_quad(void *handle, CUdeviceptr *base, size_t capacity,
                      const uint32_t shape[4], uint32_t op, uint32_t round,
                      const uint32_t *layout, size_t window_count,
                      const uint32_t *const *columns, size_t col_count,
                      // QUAD_EXPAND counts u32 words, all other ops count Ext16 fields.
                      const uint32_t *input, size_t input_count,
                      uint32_t *out, size_t out_fields, void *ticket, account_change account) {
    struct session *s = handle;
    struct quad_layout p;
    const int building = op == QUAD_BUILD || op == QUAD_EXPAND;
    if (!s || !base || !capacity || !ticket || !account || quad_plan(shape, &p) != capacity ||
        building != (*base == 0) || (input_count && !input) ||
        (out_fields && !out) || (!building && (window_count || col_count))) return LAUNCH;
    size_t expanded = 0;
    const uint32_t d = shape[0], windows = shape[1], cols = shape[2];
    switch (op) {
    case QUAD_BUILD: {
        if (shape[3]) return LAUNCH;
        if (!cols) {
            if (round || window_count || col_count || out_fields || input_count != 2u * p.rows)
                return LAUNCH;
            break;
        }
        if (round || !layout || window_count != windows || !columns || out_fields) return LAUNCH;
        size_t count = 0, fields = cols;
        for (unsigned w = 0; w < windows; ++w) {
            uint32_t c = layout[2u * w], terms = layout[2u * w + 1u];
            if (!c || c > cols || terms < 2u || terms > 3u) return LAUNCH;
            count += c;
            fields += terms * (p.low + p.high);
        }
        if (count != col_count || fields != input_count) return LAUNCH;
        for (size_t i = 0; i < count; ++i) if (!columns[i]) return LAUNCH;
        break;
    }
    case QUAD_EXPAND:
        // For expansion, layout is one actual length per borrowed column.
        if (p.quarter || cols || round || out_fields || window_count != col_count) return LAUNCH;
        expanded = quad_index_words(input, input_count, &p, layout, columns, col_count);
        if (!expanded) return LAUNCH;
        break;
    case QUAD_ROUND:
        if (round >= d || input_count != (size_t)(round != 0) || out_fields != 2u * windows)
            return LAUNCH;
        break;
    case QUAD_TERMINALS:
        if (round != d || input_count != 1u || out_fields != windows) return LAUNCH;
        break;
    case QUAD_COMBINE:
        if (!cols || round != d || !out_fields || out_fields > p.rows || p.rows % out_fields ||
            input_count != windows * (p.rows / out_fields)) return LAUNCH;
        break;
    default:
        return LAUNCH;
    }

    CUcontext previous;
    int result = push_context(s, &previous);
    if (result != OK) return result;
    if (building) {
        result = resident_allocate(s, base, capacity, ticket, account);
        if (result != OK) goto done;
    }
    result = LAUNCH;
    CUdeviceptr controls = *base, arena = controls + p.controls;
    CUdeviceptr a = p.quarter ? arena + p.scratch : arena;
    CUdeviceptr original = a + p.table, b = p.quarter ? arena : original + p.table;
    if (op == QUAD_EXPAND) {
        uint32_t words = (uint32_t)expanded;
        uint32_t first = 0;
        void *args[] = { &b, &a, &p.stored, &words, &first };
        result = quad_index_upload(s, b, input, expanded, layout, columns, col_count);
        if (result == OK &&
            s->launch(s->cc_quad_indexed, input[0] / 8u, p.stored / input[0], 1,
                      128, 1, 1, 0, NULL, args, NULL) != CUDA_SUCCESS) result = LAUNCH;
        goto done;
    }
    CUdeviceptr read_from = controls;
    CUdeviceptr upload = op == QUAD_COMBINE ? b : controls;
    if (op == QUAD_BUILD && !cols) upload = a;
    // The round accumulator is cleared before launch. The previous
    // challenge occupies the next field, within the retired controls.
    if (op == QUAD_ROUND && round) upload += 128ull * windows;
    if (input_count && measured_upload(s, QUAD, upload, input, 64ull * input_count) != CUDA_SUCCESS) goto done;

    if (op == QUAD_BUILD) {
        if (!cols) {
            result = OK;
            goto done;
        }
        CUdeviceptr low = controls + 64ull * cols;
        size_t col = 0, pitch = 4ull * p.rows;
        for (unsigned w = 0; w < windows; ++w) {
            uint32_t count = layout[2u * w], terms = layout[2u * w + 1u];
            CUdeviceptr eq = a + 64ull * w * p.rows, batched = original + 64ull * w * p.rows;
            CUdeviceptr high = low + 64ull * terms * p.low;
            for (unsigned j = 0; j < count; ++j) {
                if (measured_upload(s, QUAD, b + pitch * j, columns[col++], pitch) != CUDA_SUCCESS) goto done;
            }
            void *batch[] = { &b, &controls, &batched, &p.rows, &count };
            void *mix[] = { &low, &high, &eq, &p.low, &p.high, &terms };
            if (launch(s, s->cc_quad_columns, (p.rows + 31u) / 32u, 128, batch) != CUDA_SUCCESS ||
                launch(s, s->cc_quad_mix, (p.rows + 127u) / 128u, 128, mix) != CUDA_SUCCESS)
                goto done;
            low = high + 64ull * terms * p.high;
        }
    } else if (op == QUAD_COMBINE) {
        uint32_t width = (uint32_t)out_fields, height = 1u, terms = (uint32_t)input_count;
        void *mix[] = { &original, &b, &a, &width, &height, &terms };
        if (launch(s, s->cc_quad_mix, (width + 127u) / 128u, 128, mix) != CUDA_SUCCESS) goto done;
        read_from = a;
    } else {
        // Both multilinear tables are identically zero past the stored
        // extent. Round six restores those zeros in the next dense layout.
        const int compact = shape[3] && round <= 6u;
        const uint32_t active = (compact ? p.stored : p.rows) >> round;
        CUdeviceptr dst = (round & 1u) ? b : a, src = (round & 1u) ? a : b;
        if (op == QUAD_TERMINALS) {
            if (resident_dispatch(s, CC_FOLD_EXT16, src, controls, dst, 2u * windows, active, 1)
                != CUDA_SUCCESS) goto done;
            read_from = dst + 64ull * windows * active;
        } else {
            uint32_t half = active / 2u, blocks = half < 1024u ? half : 1024u;
            CUdeviceptr eq = round ? src : dst;
            CUdeviceptr batched = eq + (round ? 128ull : 64ull) * windows * active;
            CUdeviceptr bind = round ? upload : 0, folded = round ? dst : 0;
            uint32_t sparse = p.quarter && round <= 3u ? round : 0;
            if (sparse) {
                eq = a;
                batched = original;
                folded = round < 3u ? a : b;
            }
            uint32_t pitch = compact && round ? (round == 6u ? p.rows / 128u : half) : 0;
            // Restoring both tables takes N/32 fields, below even T/4.
            if (pitch > half && s->clear(dst, 0, 256ull * pitch) != CUDA_SUCCESS) goto done;
            void *args[] = { &eq, &batched, &controls, &half, &bind, &folded, &pitch, &sparse };
            if (s->clear(controls, 0, 64u * out_fields) != CUDA_SUCCESS ||
                s->launch(s->cc_quad_round, blocks, windows, 1, 64, 1, 1, 0, NULL, args, NULL)
                != CUDA_SUCCESS) goto done;
        }
    }
    if (out_fields && measured_download(s, QUAD, out, read_from, 64u * out_fields) != CUDA_SUCCESS) goto done;
    result = OK;
done: {
    int restored = restore(s, previous);
    return restored != OK ? restored : result;
}
}
