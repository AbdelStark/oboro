// RFC 0023. W holds grouped values, B raw products. In quarter mode
// [B:T, scratch:T/4, W:T] becomes [scratch:T/4, A:T, W:T].
struct indexed_shape {
    uint32_t quad[4], header[4], words, k, planes, lanes;
};
enum indexed_op { INDEX_CONTRACT, INDEX_PACK, INDEX_FOLD, INDEX_EXPAND, INDEX_DOWNLOAD };

int oboro_hopper_indexed(void *handle, CUdeviceptr *base, size_t capacity,
                         const struct indexed_shape *q, uint32_t op,
                         const void *x, size_t nx, const void *y, size_t ny,
                         const void *z, size_t nz, void *out, size_t bytes,
                         void *ticket, account_change account) {
    struct session *s = handle;
    struct quad_layout p;
    if (!s || !base || !q || !capacity || !ticket || !account ||
        q->quad[2] || quad_plan(q->quad, &p) != capacity ||
        (*base == 0) != (op == INDEX_CONTRACT) || !x ||
        (ny && !y) || (nz && !z) || (bytes && !out)) return LAUNCH;
    const uint32_t stride = q->header[0], rows = q->header[1];
    const uint32_t count = q->header[2], powers = q->header[3];
    uint32_t words = q->words;
    const size_t directory = 16ull + 64ull * (stride + powers);
    const size_t weights = directory + 12ull * count;
    if (rows < 8u || rows > stride || stride > 8192u || (stride & (stride - 1u)) ||
        rows <= stride / 2u || !count || count > 8192u || p.stored % stride ||
        count <= (p.rows / stride) / 2u || count > p.stored / stride ||
        !powers || powers > 15u || words > UINT32_MAX / 4u ||
        4ull * words > p.table || weights + 64ull * OBIC_MASKS * count > 4ull * words) return LAUNCH;

    CUcontext previous;
    int result = push_context(s, &previous);
    if (result != OK) return result;
    if (op == INDEX_CONTRACT) {
        result = resident_allocate(s, base, capacity, ticket, account);
        if (result != OK) goto done;
    }
    result = LAUNCH;
    CUdeviceptr arena = *base + p.controls;
    CUdeviceptr a = p.quarter ? arena + p.table : arena;
    CUdeviceptr w = a + p.scratch, b = p.quarter ? arena : w + p.table;
    switch (op) {
    case INDEX_CONTRACT: {
        const uint32_t k = q->k, planes = q->planes, lanes = q->lanes;
        if (!k || k > 16384u || k % 16 || !planes || planes > 8u ||
            lanes < 2u || lanes > 1u + 8u * count ||
            nx != (size_t)lanes * k || ny != ((size_t)(planes - 1) * stride + rows) * k ||
            nz != 16ull * (lanes - 1) || bytes || nx + ny + nz > p.scratch + p.table) goto done;
        size_t plane = (size_t)k * rows;
        CUdeviceptr buffers[5] = { a, a + nx, b, a + nx + plane * planes, 0 };
        size_t sizes[5] = { nx, plane * planes, 4ull * words, nz, 0 };
        if (s->h2d(buffers[0], x, nx) != CUDA_SUCCESS ||
            s->h2d(buffers[3], z, nz) != CUDA_SUCCESS) goto done;
        for (unsigned d = 0; d < planes; ++d)
            if (s->h2d(buffers[1] + d * plane, (const uint8_t *)y + (size_t)d * k * stride,
                       plane) != CUDA_SUCCESS) goto done;
        if (dispatch(s, DIAGONALS, buffers, sizes, k, rows, lanes,
                     k | ((uint64_t)planes << 32)) != CUDA_SUCCESS ||
            s->clear(w, 0, 4ull * words) != CUDA_SUCCESS) goto done;
        break;
    }
    case INDEX_PACK: {
        if (!nx || nx % 72 || nx > OBIC_RESIDENT_POSITIONS * 72u || ny != 4 || nz) goto done;
        uint32_t n = nx / 72, pitch;
        memcpy(&pitch, y, sizeof(pitch));
        size_t offsets = 4u * OBIC_MASKS * n;
        if (pitch < 8 || pitch > (1u << 20) || bytes != 4u * n + offsets) goto done;
        size_t slots = (size_t)n * pitch, raw = slots + offsets;
        if (nx + raw + slots > p.scratch) goto done;
        CUdeviceptr buffers[5] = { b, a, a + nx, a + nx + raw, w };
        size_t sizes[5] = { 4ull * words, nx, raw, slots, p.table };
        // Only return the directory. Rust bounds the compact payload before any read.
        if (s->h2d(a, x, nx) != CUDA_SUCCESS ||
            dispatch(s, INDEXED_CLAIMS, buffers, sizes, rows, n, pitch, 0) != CUDA_SUCCESS ||
            s->d2h(out, buffers[2], 4u * n) != CUDA_SUCCESS ||
            s->d2h((uint8_t *)out + 4u * n, buffers[2] + slots, offsets) != CUDA_SUCCESS) goto done;
        break;
    }
    case INDEX_DOWNLOAD: {
        size_t at;
        if (nx != sizeof(at) || ny || nz || !bytes) goto done;
        memcpy(&at, x, sizeof(at));
        if (at > p.scratch || bytes > p.scratch - at ||
            s->d2h(out, a + at, bytes) != CUDA_SUCCESS) goto done;
        break;
    }
    case INDEX_FOLD: {
        if (nx != 64ull * stride || ny != 12ull * count || nz != 4 ||
            bytes != 64ull * (OBIC_MASKS + 1u) * count * powers || bytes > p.scratch) goto done;
        void *args[] = { &b, &w, &a, &words, (void *)z };
        if (s->h2d(b, q->header, 16u) != CUDA_SUCCESS ||
            s->h2d(b + 16u, x, nx) != CUDA_SUCCESS ||
            s->h2d(b + directory, y, ny) != CUDA_SUCCESS ||
            s->launch(s->cc_quad_rank_fold, powers, count, 1, 128, 1, 1, 0, NULL,
                      args, NULL) != CUDA_SUCCESS ||
            s->d2h(out, a, bytes) != CUDA_SUCCESS) goto done;
        break;
    }
    case INDEX_EXPAND: {
        if (nx != 64ull * powers || ny != 64ull * OBIC_MASKS * count || nz || bytes) goto done;
        CUdeviceptr dst = p.quarter ? arena + p.scratch : arena;
        uint32_t end = p.stored / stride, step = end, first;
        if (p.quarter) {
            // Each remaining position uses <= stride * 64 raw bytes.
            // Retire high positions first. Even the current stripe ends
            // below its first output byte, with all metadata still live.
            size_t header = weights + ny, row = 64ull * stride;
            if (header + row > p.scratch) goto done;
            step = (uint32_t)((p.scratch - header) / row);
        }
        void *args[] = { &b, &dst, &p.stored, &words, &first };
        if (s->h2d(b + 16u + 64ull * stride, x, nx) != CUDA_SUCCESS ||
            s->h2d(b + weights, y, ny) != CUDA_SUCCESS) goto done;
        while (end) {
            first = end > step ? end - step : 0;
            if (s->launch(s->cc_quad_indexed, stride / 8u, end - first, 1,
                          128, 1, 1, 0, NULL, args, NULL) != CUDA_SUCCESS) goto done;
            end = first;
        }
        break;
    }
    default:
        goto done;
    }
    result = OK;
done: {
    int restored = restore(s, previous);
    return restored != OK ? restored : result;
}
}
