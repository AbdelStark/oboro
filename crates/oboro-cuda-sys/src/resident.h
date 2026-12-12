// Shared private helpers for resident proof sessions. Rust serializes
// individual calls and retains an HBM ticket for each active slab.
static int resident_allocate(struct session *s, CUdeviceptr *base, size_t capacity,
                             void *ticket, account_change account) {
    CUdeviceptr ptr = 0;
    struct buffer_change change = { s, &ptr, capacity };
    CUresult rc = account(ticket, capacity, 0, allocate_buffer, &change);
    if (rc != CUDA_SUCCESS) return rc == CUDA_ERROR_OUT_OF_MEMORY ? ALLOCATION : LAUNCH;
    *base = ptr;
    return OK;
}

int oboro_hopper_resident_release(void *handle, CUdeviceptr *base, size_t capacity,
                                  void *ticket, account_change account) {
    struct session *s = handle;
    if (!s || !base || !*base || !capacity || !ticket || !account) return LAUNCH;
    CUcontext previous;
    int result = push_context(s, &previous);
    if (result != OK) return result;
    // Keep unconfirmed memory charged to the retired private context.
    // Never return a slab to the allocator before confirming its wipe.
    struct buffer_change change = { s, base, capacity };
    if (s->clear(*base, 0, capacity) != CUDA_SUCCESS ||
        s->sync() != CUDA_SUCCESS ||
        account(ticket, capacity, 1, free_buffer, &change) != CUDA_SUCCESS) {
        result = LAUNCH;
    } else {
        *base = 0;
    }
    int restored = restore(s, previous);
    return restored != OK ? restored : result;
}

static CUresult resident_dispatch(struct session *s, uint32_t op, CUdeviceptr a, CUdeviceptr b,
                                  CUdeviceptr dst, uint32_t x, uint32_t y, uint32_t z) {
    CUdeviceptr buffers[5] = { a, b, dst, 0, 0 };
    size_t sizes[5] = { 0 };
    if (op == CC_GKR_LAYER_JOIN && b) sizes[1] = 64u;
    if (op == CC_GKR_CUBIC) sizes[2] = (y == 2u ? 9u : 3u) * 64u;
    if (op == CC_UNIFIED_CUBIC) sizes[2] = 15u * 64u;
    return dispatch(s, op, buffers, sizes, x, y, z, 0);
}

static CUresult resident_expand_eq(struct session *s, CUdeviceptr point,
                                   CUdeviceptr dst, uint32_t dims) {
    uint32_t prefix = dims < 8u ? dims : 8u;
    void *args[] = { &dst, &point, &prefix };
    CUresult rc = launch(s, s->cc_gkr_eq_prefix, 1, 128, args);
    if (rc != CUDA_SUCCESS || prefix == dims) return rc;
    return resident_dispatch(s, CC_EXPAND_EQ, point, 0, dst, dims, prefix, 0);
}
