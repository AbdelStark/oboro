// RFC 0023. W holds grouped values, B raw products. In quarter mode
// [B:T, scratch:T/4, W:T] becomes [scratch:T/4, A:T, W:T].
struct indexed_shape {
    uint32_t quad[4], header[4], words, k, planes, lanes;
};
enum indexed_op { INDEX_CONTRACT, INDEX_PACK, INDEX_FOLD, INDEX_EXPAND };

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
        if (measured_upload(s, INPUTS, buffers[0], x, nx) != CUDA_SUCCESS ||
            measured_upload(s, LAYOUT, buffers[3], z, nz) != CUDA_SUCCESS) goto done;
        for (unsigned d = 0; d < planes; ++d)
            if (measured_upload(s, WEIGHTS, buffers[1] + d * plane, (const uint8_t *)y + (size_t)d * k * stride,
                       plane) != CUDA_SUCCESS) goto done;
        if (dispatch(s, DIAGONALS, buffers, sizes, k, rows, lanes,
                     k | ((uint64_t)planes << 32)) != CUDA_SUCCESS ||
            s->clear(w, 0, 4ull * words) != CUDA_SUCCESS) goto done;
        break;
    }
    case INDEX_PACK: {
        if (!nx || nx % 72 || nx > OBIC_RESIDENT_POSITIONS * 72u || ny || nz) goto done;
        uint32_t n = nx / 72;
        // Bound the row pitch separately from the per-mask offset directory.
        size_t offsets = 4u * OBIC_MASKS * n;
        if (bytes <= offsets || bytes % n) goto done;
        size_t slots = bytes - offsets;
        if (slots / n > (1u << 20) || nx + bytes + slots > p.scratch) goto done;
        uint32_t pitch = slots / n;
        CUdeviceptr buffers[5] = { b, a, a + nx, a + nx + bytes, w };
        size_t sizes[5] = { 4ull * words, nx, bytes, slots, p.table };
        if (measured_upload(s, BOUNDS, a, x, nx) != CUDA_SUCCESS ||
            dispatch(s, INDEXED_CLAIMS, buffers, sizes, rows, n, pitch, 0) != CUDA_SUCCESS ||
            download_obic(s, buffers[2], buffers[3], slots, n, pitch, out) != CUDA_SUCCESS ||
            measured_download(s, OFFSETS, (uint8_t *)out + slots, buffers[2] + slots, offsets) != CUDA_SUCCESS) goto done;
        break;
    }
    case INDEX_FOLD: {
        if (nx != 64ull * stride || ny != 12ull * count || nz != 4 ||
            bytes != 64ull * (OBIC_MASKS + 1u) * count * powers || bytes > p.scratch) goto done;
        void *args[] = { &b, &w, &a, &words, (void *)z };
        if (measured_upload(s, FOLD, b, q->header, 16u) != CUDA_SUCCESS ||
            measured_upload(s, FOLD, b + 16u, x, nx) != CUDA_SUCCESS ||
            measured_upload(s, FOLD, b + directory, y, ny) != CUDA_SUCCESS ||
            s->launch(s->cc_quad_rank_fold, powers, count, 1, 128, 1, 1, 0, NULL,
                      args, NULL) != CUDA_SUCCESS ||
            measured_download(s, FOLD, out, a, bytes) != CUDA_SUCCESS) goto done;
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
        if (measured_upload(s, EXPAND, b + 16u + 64ull * stride, x, nx) != CUDA_SUCCESS ||
            measured_upload(s, EXPAND, b + weights, y, ny) != CUDA_SUCCESS) goto done;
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
