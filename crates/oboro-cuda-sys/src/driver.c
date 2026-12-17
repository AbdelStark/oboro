#define _GNU_SOURCE
// Private Linux CUDA Driver bridge. All sizes and scalar types are fixed by
// the checked Rust entrypoints. No host buffers or borrowed names are retained.
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <inttypes.h>
#include <stdio.h>
#include <time.h>

// Diagnostic build. Sites below 40 are enum kernel values.
enum transfer_kind { UPLOAD, DOWNLOAD, SYNC, ALLOCATE, FREE_BUFFER, TRANSFERS };
enum transfer_site { INPUTS = 40, WEIGHTS, LAYOUT, BOUNDS, LENGTHS, OFFSETS,
    BODIES, FOLD, EXPAND, QUAD, OTHER, WIPE, STORAGE, SITES };
struct traffic { uint64_t calls, bytes, ns, errors; };


// Resolve stable versioned driver ABI names. ctx_create and sync explicitly
// select signatures that predate cuCtxCreate_v4 and cuCtxSynchronize_v2.
struct session {
    int timing;
    struct traffic traffic[TRANSFERS][SITES];
    void *lib;
    CUcontext context;
    CUmodule module;
    uint32_t sm_count;
    CUdeviceptr scratch_base;
    size_t scratch_capacity;
    CUfunction gemv, pack_challenge, gemv_packed, gemv_splitk, gemv_splitk_packed, gemv_splitk_reduce;
    CUfunction dot, leaves, parents, sha512_subtree, witness_tile;
    CUfunction circle_local, circle_upper, circle_sparse, circle_stage, circle_reverse;
    CUfunction circle_ext16_fft, circle_ext16_upper, circle_ext16_reverse;
    CUfunction ext16_fold_rows, ext16_row_round, ext16_scatter, ext16_add_prefix;
    CUfunction lift, lift_m31, gather, gemm, gemm_diagonals, diagonal_add, diagonal_narrow;
    CUfunction pack_obpc, obpc_offsets, obpc_gather, pack_obic, gather_obic;
    CUfunction carry_collapse;
    CUfunction cc_expand_eq, cc_eval_m31_cols, cc_eval_m31_points, cc_fold_ext16, cc_fold_m31_to_ext16;
    CUfunction cc_unified_cubic, cc_unified_tables, cc_gkr_leaf_join, cc_gkr_layer_join;
    CUfunction cc_product_queries, cc_product_join, cc_product_leaf, cc_product_round;
    CUfunction cc_quad_columns, cc_quad_mix, cc_quad_indexed, cc_quad_rank_fold;
    CUfunction cc_gkr_cubic, cc_gkr_leaf_message, cc_gkr_leaf_fold0, cc_quad_round;
    CUfunction cc_gkr_eq_prefix, cc_gkr_fold;
    __typeof__(&cuInit) init;
    __typeof__(&cuDeviceGet) device;
    __typeof__(&cuDeviceGetAttribute) attr;
    __typeof__(&cuDeviceGetName) name;
    __typeof__(&cuDeviceGetPCIBusId) pci;
    __typeof__(&cuDeviceTotalMem) total;
    CUresult (CUDAAPI *ctx_create)(CUcontext *, unsigned, CUdevice);
    __typeof__(&cuCtxDestroy) destroy;
    __typeof__(&cuCtxPushCurrent) push;
    __typeof__(&cuCtxPopCurrent) pop;
    __typeof__(&cuCtxGetCurrent) current;
    __typeof__(&cuModuleLoadData) load;
    __typeof__(&cuModuleGetFunction) function;
    __typeof__(&cuFuncGetAttribute) function_attr;
    __typeof__(&cuMemAlloc) alloc;
    __typeof__(&cuMemFree) release;
    __typeof__(&cuMemHostAlloc) host_alloc;
    __typeof__(&cuMemFreeHost) host_free;
    __typeof__(&cuMemcpyHtoD) h2d;
    __typeof__(&cuMemcpyDtoH) d2h;
    __typeof__(&cuMemsetD8) clear;
    __typeof__(&cuLaunchKernel) launch;
    CUresult (CUDAAPI *sync)(void);
};

enum { OK, UNAVAILABLE, ARCH, IMAGE, ALLOCATION, LAUNCH, CONTEXT_UNCERTAIN, DIRECT_IO };

// Time the original calls without inserting a stream or context barrier.
// In particular, a download can also wait for an earlier launch.
static uint64_t tick(struct session *s) {
    struct timespec t;
    if (!s->timing || clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static CUresult measured(struct session *s, unsigned kind, unsigned site,
                         size_t bytes, uint64_t start, CUresult rc) {
    if (s->timing) {
        uint64_t end = tick(s);
        struct traffic *t = &s->traffic[kind][site < SITES ? site : OTHER];
        __atomic_fetch_add(&t->calls, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&t->bytes, bytes, __ATOMIC_RELAXED);
        if (!start || end < start || rc != CUDA_SUCCESS)
            __atomic_fetch_add(&t->errors, 1, __ATOMIC_RELAXED);
        else
            __atomic_fetch_add(&t->ns, end - start, __ATOMIC_RELAXED);
    }
    return rc;
}

static CUresult measured_upload(struct session *s, unsigned site, CUdeviceptr dst, const void *src, size_t n) {
    uint64_t t = tick(s);
    return measured(s, UPLOAD, site, n, t, s->h2d(dst, src, n));
}

static CUresult measured_download(struct session *s, unsigned site, void *dst, CUdeviceptr src, size_t n) {
    uint64_t t = tick(s);
    return measured(s, DOWNLOAD, site, n, t, s->d2h(dst, src, n));
}

static CUresult measured_barrier(struct session *s, unsigned site) {
    uint64_t t = tick(s);
    return measured(s, SYNC, site, 0, t, s->sync());
}

static CUresult measured_free(struct session *s, CUdeviceptr ptr, size_t bytes) {
    uint64_t t = tick(s);
    return measured(s, FREE_BUFFER, STORAGE, bytes, t, s->release(ptr));
}

static void report_traffic(const struct session *s) {
    if (!s->timing) return;
    for (unsigned i = 0; i < TRANSFERS; ++i) {
        for (unsigned j = 0; j < SITES; ++j) {
            const struct traffic *t = &s->traffic[i][j];
            if (t->calls)
                fprintf(stderr, "traffic %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                        i, j, t->calls, t->bytes, t->ns, t->errors);
        }
    }
    fputs("traffic end\n", stderr);
}

// A successful enqueue alone is insufficient to return storage to CUDA's
// allocator. Even after an enqueue error, drain any earlier submitted writes.
static int wipe_confirmed(struct session *s, CUdeviceptr ptr, size_t bytes) {
    const int cleared = s->clear(ptr, 0, bytes) == CUDA_SUCCESS;
    return measured_barrier(s, WIPE) == CUDA_SUCCESS && cleared;
}

int oboro_hopper_close(void *handle) {
    struct session *s = handle;
    if (s == NULL) return OK;
    int wipe_ok = 1;
    if (s->context != NULL && s->scratch_base != 0) {
        CUcontext previous = NULL;
        int pushed = (s->current(&previous) == CUDA_SUCCESS && s->push(s->context) == CUDA_SUCCESS);
        if (pushed) {
            if (!wipe_confirmed(s, s->scratch_base, s->scratch_capacity) ||
                measured_free(s, s->scratch_base, s->scratch_capacity) != CUDA_SUCCESS) wipe_ok = 0;
            CUcontext popped = NULL;
            (void)s->pop(&popped);
        } else {
            wipe_ok = 0;
        }
        s->scratch_base = 0;
        s->scratch_capacity = 0;
    }
    const int confirmed = s->context == NULL || s->destroy(s->context) == CUDA_SUCCESS;
    report_traffic(s);
    if (s->lib != NULL) dlclose(s->lib);
    free(s);
    return (confirmed && wipe_ok) ? OK : LAUNCH;
}

static int resolve(struct session *s) {
#define GET(field, symbol) do { s->field = dlsym(s->lib, symbol); if (!s->field) return UNAVAILABLE; } while (0)
    GET(init, "cuInit");
    GET(device, "cuDeviceGet");
    GET(attr, "cuDeviceGetAttribute");
    GET(name, "cuDeviceGetName");
    GET(pci, "cuDeviceGetPCIBusId");
    GET(total, "cuDeviceTotalMem_v2");
    GET(ctx_create, "cuCtxCreate_v2");
    GET(destroy, "cuCtxDestroy_v2");
    GET(push, "cuCtxPushCurrent_v2");
    GET(pop, "cuCtxPopCurrent_v2");
    GET(current, "cuCtxGetCurrent");
    GET(load, "cuModuleLoadData");
    GET(function, "cuModuleGetFunction");
    GET(function_attr, "cuFuncGetAttribute");
    GET(alloc, "cuMemAlloc_v2");
    GET(release, "cuMemFree_v2");
    GET(host_alloc, "cuMemHostAlloc");
    GET(host_free, "cuMemFreeHost");
    GET(h2d, "cuMemcpyHtoD_v2");
    GET(d2h, "cuMemcpyDtoH_v2");
    GET(clear, "cuMemsetD8_v2");
    GET(launch, "cuLaunchKernel");
    GET(sync, "cuCtxSynchronize");
#undef GET
    return OK;
}

static int checked_function(struct session *s, CUfunction *function, const char *name) {
    int local_bytes;
    return s->function(function, s->module, name) == CUDA_SUCCESS
        && s->function_attr(&local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, *function) == CUDA_SUCCESS
        && local_bytes == 0;
}

// A driver error may leave the change of current context unresolved. Only
// retry a pop after positively identifying our own context at the stack top.
// Replacing the top with cuCtxSetCurrent could corrupt the application stack.
static int restore(struct session *s, CUcontext previous) {
    CUcontext popped, current;
    CUresult result = s->pop(&popped);
    if (s->current(&current) != CUDA_SUCCESS) return CONTEXT_UNCERTAIN;
    if (current == previous) {
        return result == CUDA_SUCCESS && popped == s->context ? OK : LAUNCH;
    }
    if (current != s->context) return CONTEXT_UNCERTAIN;
    s->pop(&popped);
    if (s->current(&current) != CUDA_SUCCESS || current != previous) return CONTEXT_UNCERTAIN;
    return LAUNCH;
}

static int push_context(struct session *s, CUcontext *previous) {
    if (s->current(previous) != CUDA_SUCCESS) return LAUNCH;
    if (s->push(s->context) == CUDA_SUCCESS) return OK;
    CUcontext current;
    if (s->current(&current) != CUDA_SUCCESS) return CONTEXT_UNCERTAIN;
    if (current == *previous) return LAUNCH;
    if (current != s->context) return CONTEXT_UNCERTAIN;
    return restore(s, *previous) == CONTEXT_UNCERTAIN ? CONTEXT_UNCERTAIN : LAUNCH;
}

#ifndef OBORO_TARGET_SM_MAJOR
#define OBORO_TARGET_SM_MAJOR 9
#endif
#ifndef OBORO_TARGET_SM_MINOR
#define OBORO_TARGET_SM_MINOR 0
#endif

int oboro_hopper_open(int ordinal, const unsigned char *image, void **handle, uint64_t *total, uint32_t *sm_out, uint32_t *sm_count_out, unsigned char *name, unsigned char *pci) {
    struct session *s = calloc(1, sizeof(*s));
    if (s == NULL) return ALLOCATION;
    s->timing = getenv("OBORO_DRIVER_TIMING") != NULL;
    int result = UNAVAILABLE;
    s->lib = dlopen("libcuda.so.1", RTLD_LOCAL | RTLD_NOW);
    if (!s->lib || resolve(s) != OK || s->init(0) != CUDA_SUCCESS) goto fail;
    CUdevice device;
    int major, minor, sms = 0;
    size_t bytes;
    if (s->device(&device, ordinal) != CUDA_SUCCESS
        || s->attr(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS
        || s->attr(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS
        || s->attr(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) != CUDA_SUCCESS
        || s->pci((char *)pci, 32, device) != CUDA_SUCCESS
        || s->total(&bytes, device) != CUDA_SUCCESS
        || s->name((char *)name, 256, device) != CUDA_SUCCESS) goto fail;
    if (major != OBORO_TARGET_SM_MAJOR || minor != OBORO_TARGET_SM_MINOR) { result = ARCH; goto fail; }
    s->sm_count = sms > 0 ? (uint32_t)sms : 1u;

    CUcontext previous, context;
    if (s->current(&previous) != CUDA_SUCCESS) goto fail;
    // Sleep, not spin, while waiting for the device: many issuer processes share
    // the CPUs (job 10263: 0.25 GPU-s per reply over spinning).
    CUresult created = s->ctx_create(&context, CU_CTX_SCHED_BLOCKING_SYNC, device);
    if (created != CUDA_SUCCESS) {
        result = created == CUDA_ERROR_OUT_OF_MEMORY ? ALLOCATION : UNAVAILABLE;
        CUcontext current;
        if (s->current(&current) != CUDA_SUCCESS || current != previous) result = CONTEXT_UNCERTAIN;
        goto fail;
    }
    s->context = context;
    result = IMAGE;
    if (s->load(&s->module, image) == CUDA_SUCCESS
        && checked_function(s, &s->gemv, "oboro_gemv_sm90")
        && checked_function(s, &s->pack_challenge, "oboro_pack_challenge_sm90")
        && checked_function(s, &s->gemv_packed, "oboro_gemv_packed_sm90")
        && checked_function(s, &s->gemv_splitk, "oboro_gemv_splitk_sm90")
        && checked_function(s, &s->gemv_splitk_packed, "oboro_gemv_splitk_packed_sm90")
        && checked_function(s, &s->gemv_splitk_reduce, "oboro_gemv_splitk_reduce_sm90")
        && checked_function(s, &s->dot, "oboro_dot_m31_sm90")
        && checked_function(s, &s->leaves, "oboro_sha512_leaves_sm90")
        && checked_function(s, &s->witness_tile, "oboro_sha512_witness_tile_sm90")
        && checked_function(s, &s->parents, "oboro_sha512_parents_sm90")
        && checked_function(s, &s->sha512_subtree, "oboro_sha512_subtree_sm90")
        && checked_function(s, &s->circle_local, "oboro_circle_local_sm90")
        && checked_function(s, &s->circle_upper, "oboro_circle_upper_sm90")
        && checked_function(s, &s->circle_sparse, "oboro_circle_sparse_sm90")
        && checked_function(s, &s->circle_stage, "oboro_circle_stage_sm90")
        && checked_function(s, &s->circle_reverse, "oboro_circle_reverse_sm90")
        && checked_function(s, &s->circle_ext16_fft, "oboro_circle_ext16_fft_sm90")
        && checked_function(s, &s->circle_ext16_upper, "oboro_circle_ext16_upper_sm90")
        && checked_function(s, &s->circle_ext16_reverse, "oboro_circle_ext16_reverse_sm90")
        && checked_function(s, &s->ext16_fold_rows, "oboro_ext16_fold_rows_sm90")
        && checked_function(s, &s->ext16_row_round, "oboro_ext16_row_round_sm90")
        && checked_function(s, &s->ext16_scatter, "oboro_ext16_batched_weights_scatter_sm90")
        && checked_function(s, &s->ext16_add_prefix, "oboro_ext16_add_prefix_sm90")
        && checked_function(s, &s->lift, "oboro_source_lift_sm90")
        && checked_function(s, &s->lift_m31, "oboro_source_lift_m31_sm90")
        && checked_function(s, &s->gather, "oboro_source_gather_sm90")
        && checked_function(s, &s->gemm, "oboro_gemm_sm90")
        && checked_function(s, &s->gemm_diagonals, "oboro_gemm_diagonals_sm90")
        && checked_function(s, &s->diagonal_add, "oboro_diagonal_add_sm90")
        && checked_function(s, &s->diagonal_narrow, "oboro_diagonal_narrow_sm90")
        && checked_function(s, &s->pack_obpc, "oboro_pack_obpc_sm90")
        && checked_function(s, &s->pack_obic, "oboro_pack_obic_sm90")
        && checked_function(s, &s->gather_obic, "oboro_gather_obic_sm90")
        && checked_function(s, &s->obpc_offsets, "oboro_obpc_offsets_sm90")
        && checked_function(s, &s->obpc_gather, "oboro_obpc_gather_sm90")
        && checked_function(s, &s->carry_collapse, "oboro_carry_collapse_sm90")
        && checked_function(s, &s->cc_expand_eq, "oboro_cc_expand_eq_sm90")
        && checked_function(s, &s->cc_eval_m31_cols, "oboro_cc_eval_m31_cols_sm90")
        && checked_function(s, &s->cc_eval_m31_points, "oboro_cc_eval_m31_points_sm90")
        && checked_function(s, &s->cc_fold_ext16, "oboro_cc_fold_ext16_sm90")
        && checked_function(s, &s->cc_fold_m31_to_ext16, "oboro_cc_fold_m31_to_ext16_sm90")
        && checked_function(s, &s->cc_unified_cubic, "oboro_cc_unified_cubic_sm90")
        && checked_function(s, &s->cc_unified_tables, "oboro_cc_unified_tables_sm90")
        && checked_function(s, &s->cc_gkr_leaf_join, "oboro_cc_gkr_leaf_join_sm90")
        && checked_function(s, &s->cc_gkr_layer_join, "oboro_cc_gkr_layer_join_sm90")
        && checked_function(s, &s->cc_gkr_cubic, "oboro_cc_gkr_cubic_sm90")
        && checked_function(s, &s->cc_gkr_leaf_message, "oboro_cc_gkr_leaf_message_sm90")
        && checked_function(s, &s->cc_gkr_eq_prefix, "oboro_cc_gkr_eq_prefix_sm90")
        && checked_function(s, &s->cc_gkr_fold, "oboro_cc_gkr_fold_sm90")
        && checked_function(s, &s->cc_gkr_leaf_fold0, "oboro_cc_gkr_leaf_fold0_sm90")
        && checked_function(s, &s->cc_product_queries, "oboro_cc_product_queries_sm90")
        && checked_function(s, &s->cc_product_join, "oboro_cc_product_join_sm90")
        && checked_function(s, &s->cc_product_leaf, "oboro_cc_product_leaf_sm90")
        && checked_function(s, &s->cc_product_round, "oboro_cc_product_round_sm90")
        && checked_function(s, &s->cc_quad_indexed, "oboro_cc_quad_indexed_sm90")
        && checked_function(s, &s->cc_quad_rank_fold, "oboro_cc_quad_rank_fold_sm90")
        && checked_function(s, &s->cc_quad_columns, "oboro_cc_quad_columns_sm90")
        && checked_function(s, &s->cc_quad_mix, "oboro_cc_quad_mix_sm90")
        && checked_function(s, &s->cc_quad_round, "oboro_cc_quad_round_sm90")) result = OK;
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    if (result != OK) goto fail;
    *handle = s;
    *total = bytes;
    *sm_out = (uint32_t)(major * 10 + minor);
    if (sm_count_out != NULL) *sm_count_out = s->sm_count;
    return OK;
fail:
    oboro_hopper_close(s);
    return result;
}

enum kernel {
    GEMV,
    DOT,
    LEAVES,
    PARENTS,
    CIRCLE,
    SOURCE_LEAVES,
    SOURCE_COLUMNS,
    GEMM,
    DIAGONALS,
    WITNESS_LEAVES,
    WITNESS_COLUMNS,
    CARRY_COLLAPSE,
    CARRY_COLLAPSE_LEAVES,
    SHA512_SUBTREE,
    CIRCLE_EXT16,
    EXT16_FOLD_ROWS,
    EXT16_ROW_ROUND,
    EXT16_BATCHED_WEIGHTS,
    CC_EXPAND_EQ,
    CC_EVAL_M31_COLS,
    CC_FOLD_EXT16,
    CC_FOLD_M31_TO_EXT16,
    CC_UNIFIED_CUBIC,
    CC_GKR_LEAF_JOIN,
    CC_GKR_LAYER_JOIN,
    CC_GKR_CUBIC,
    CC_GKR_LEAF_FOLD0,
    CC_QUAD_ROUND,
    WITNESS_STRIP_LEAVES,
    WITNESS_STRIP_COLUMNS,
    CC_EVAL_M31_POINTS,
    PACKED_DIAGONALS,
    INDEXED_CLAIMS,
};

_Static_assert((unsigned)INDEXED_CLAIMS < INPUTS, "overlapping traffic counters");

static unsigned grid(uint64_t blocks) {
    // All Circle kernels use grid strides, including the block-per-tile ones.
    return blocks < 65535 ? (unsigned)blocks : 65535u;
}

static CUresult launch(struct session *s, CUfunction kernel, unsigned blocks, unsigned threads, void **args) {
    return s->launch(kernel, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL);
}

static CUresult launch_circle_upper(struct session *s, CUdeviceptr data, CUdeviceptr tw,
                                    uint32_t log_n, uint32_t rows, uint32_t start_stage,
                                    uint32_t k_stages, uint32_t inverse) {
    const uint64_t tiles = (uint64_t)rows << (log_n - k_stages - 6u);
    void *args[] = { &data, &tw, &log_n, &rows, &start_stage, &k_stages, &inverse };
    return launch(s, s->circle_upper, grid(tiles), 256, args);
}

// Work and twiddles stay resident. The context's single default stream orders
// the coalesced reversal, SMEM tiles, and fused multi-stage upper SMEM passes.
// For log_n <= 13: 1 HBM pass. For log_n = 14..20: 2 HBM passes (local + 1 upper).
// For log_n = 21..23: 3 HBM passes (local + 2 balanced upper).
// When pre_reversed is nonzero (for forward source/witness lifts with log_n > 13),
// data is already in bit-reversed order and oboro_circle_reverse_sm90 is skipped.
static CUresult circle(struct session *s, CUdeviceptr data, CUdeviceptr tw,
                       uint32_t log_n, uint32_t rows, uint32_t inverse,
                       int pre_reversed, uint32_t zero_tail_log) {
    const uint32_t n = 1u << log_n;
    void *local[] = { &data, &tw, &log_n, &rows, &inverse, &zero_tail_log };
    if (log_n <= 13u) return launch(s, s->circle_local, grid(rows), 256, local);
    const uint64_t words = (uint64_t)rows * n;
    void *reverse[] = { &data, &log_n, &rows };
    const unsigned transpose_grid = grid(words / 1024ull);
    const unsigned local_grid = grid(words / 8192ull);
    const uint32_t rem = log_n - 13u;
    CUresult rc;
    if (!inverse) {
        if (!pre_reversed) {
            rc = launch(s, s->circle_reverse, transpose_grid, 256, reverse);
            if (rc != CUDA_SUCCESS) return rc;
        }
        rc = launch(s, s->circle_local, local_grid, 256, local);
        if (rc != CUDA_SUCCESS) return rc;
        if (rem <= 7u) {
            return launch_circle_upper(s, data, tw, log_n, rows, 13u, rem, 0u);
        }
        const uint32_t k1 = rem / 2u;
        const uint32_t k2 = rem - k1;
        rc = launch_circle_upper(s, data, tw, log_n, rows, 13u, k1, 0u);
        if (rc != CUDA_SUCCESS) return rc;
        return launch_circle_upper(s, data, tw, log_n, rows, 13u + k1, k2, 0u);
    }
    if (rem <= 7u) {
        rc = launch_circle_upper(s, data, tw, log_n, rows, 13u, rem, 1u);
    } else {
        const uint32_t k1 = rem / 2u;
        const uint32_t k2 = rem - k1;
        rc = launch_circle_upper(s, data, tw, log_n, rows, 13u + k1, k2, 1u);
        if (rc == CUDA_SUCCESS) {
            rc = launch_circle_upper(s, data, tw, log_n, rows, 13u, k1, 1u);
        }
    }
    if (rc != CUDA_SUCCESS) return rc;
    rc = launch(s, s->circle_local, local_grid, 256, local);
    if (rc != CUDA_SUCCESS) return rc;
    return launch(s, s->circle_reverse, transpose_grid, 256, reverse);
}

static CUresult launch_circle_ext16_upper(struct session *s, CUdeviceptr data, CUdeviceptr tw,
                                          uint32_t log_n, uint32_t rows, uint32_t start_stage,
                                          uint32_t k_stages, uint32_t mode) {
    const uint64_t tiles = (uint64_t)rows << (log_n - k_stages - 1u);
    void *args[] = { &data, &tw, &log_n, &rows, &start_stage, &k_stages, &mode };
    return launch(s, s->circle_ext16_upper, grid(tiles), 256, args);
}

// Ext16M31 Circle FFT (mode 0 = Forward, 1 = Inverse, 2 = Transpose G^T).
// log_n <= 9: 1 HBM pass; log_n = 10..17: 2 passes; log_n = 18..20: 3 passes.
static CUresult circle_ext16(struct session *s, CUdeviceptr data, CUdeviceptr tw,
                             uint32_t log_n, uint32_t rows, uint32_t mode,
                             uint32_t zero_tail_log) {
    void *local[] = { &data, &tw, &log_n, &rows, &mode, &zero_tail_log };
    if (log_n <= 9u) return launch(s, s->circle_ext16_fft, grid(rows), 256, local);
    const uint64_t elems = (uint64_t)rows << log_n;
    const unsigned rev_grid = grid((elems + 15ull) / 16ull);
    const unsigned local_grid = grid((uint64_t)rows << (log_n - 9u));
    const uint32_t rem = log_n - 9u;
    void *reverse[] = { &data, &log_n, &rows };
    CUresult rc;
    if (mode == 0u) {
        rc = launch(s, s->circle_ext16_reverse, rev_grid, 256, reverse);
        if (rc != CUDA_SUCCESS) return rc;
        rc = launch(s, s->circle_ext16_fft, local_grid, 256, local);
        if (rc != CUDA_SUCCESS) return rc;
        if (rem <= 8u) {
            return launch_circle_ext16_upper(s, data, tw, log_n, rows, 9u, rem, 0u);
        }
        const uint32_t k1 = rem / 2u;
        const uint32_t k2 = rem - k1;
        rc = launch_circle_ext16_upper(s, data, tw, log_n, rows, 9u, k1, 0u);
        if (rc != CUDA_SUCCESS) return rc;
        return launch_circle_ext16_upper(s, data, tw, log_n, rows, 9u + k1, k2, 0u);
    }
    if (rem <= 8u) {
        rc = launch_circle_ext16_upper(s, data, tw, log_n, rows, 9u, rem, mode);
    } else {
        const uint32_t k1 = rem / 2u;
        const uint32_t k2 = rem - k1;
        rc = launch_circle_ext16_upper(s, data, tw, log_n, rows, 9u + k1, k2, mode);
        if (rc == CUDA_SUCCESS) {
            rc = launch_circle_ext16_upper(s, data, tw, log_n, rows, 9u, k1, mode);
        }
    }
    if (rc != CUDA_SUCCESS) return rc;
    rc = launch(s, s->circle_ext16_fft, local_grid, 256, local);
    if (rc != CUDA_SUCCESS) return rc;
    return launch(s, s->circle_ext16_reverse, rev_grid, 256, reverse);
}

// lanes[z][stride] times weights[rows][stride] into out[z][rows], by byte products.
static CUresult gemm(struct session *s, CUdeviceptr lanes_base, CUdeviceptr weights,
                     CUdeviceptr out_base, uint32_t k, uint32_t rows, uint32_t lanes, uint64_t stride) {
    // A CTA owns a 64-row by 64-lane tile. Batch both dimensions, splitting
    // launches only at the CUDA grid-y limit.
    const uint32_t max_width = 65535u * 64;
    for (uint64_t g = 0; g < lanes; g += max_width) {
        CUdeviceptr lane_ptr = lanes_base + g * stride;
        CUdeviceptr out = out_base + g * rows * sizeof(int32_t);
        uint32_t width = lanes - g < max_width ? (uint32_t)(lanes - g) : max_width;
        void *args[] = { &lane_ptr, &weights, &out, &k, &rows, &width, &stride };
        CUresult rc = s->launch(s->gemm, 1 + (rows - 1) / 64, 1 + (width - 1) / 64, 1,
                                128, 1, 1, 0, NULL, args, NULL);
        if (rc != CUDA_SUCCESS) return rc;
    }
    return CUDA_SUCCESS;
}

// The count of arguments, byte layout and kernel agree with the checked Rust
// callers. x/y/z are the scalar fields named in the corresponding kernel ABI.
// b holds the two inputs, the output, a third input and device-only scratch.
// A zero count requests the complete codeword for a commitment. For
// selection only, produce the requested cells directly in output order.
static CUresult source_fft(struct session *s, CUdeviceptr data, CUdeviceptr tw, CUdeviceptr codeword,
                           uint32_t log_n, uint32_t rows, uint32_t width, int witness,
                           uint32_t count, CUdeviceptr indices, CUdeviceptr out, uint32_t stride) {
    if (!log_n || log_n > 23u || !rows || !width || width > (1u << log_n) ||
        (count && (!indices || !out || stride < rows))) return CUDA_ERROR_INVALID_VALUE;
    const uint64_t words = (uint64_t)rows << log_n;
    const unsigned blocks = log_n > 13 ? grid(words / 1024) : grid((words + 255) / 256);
    void *args[] = { &data, &codeword, &log_n, &width, &rows };
    CUresult rc = launch(s, witness ? s->lift_m31 : s->lift, blocks, 256, args);
    if (rc != CUDA_SUCCESS) return rc;
    const uint32_t n = 1u << log_n;
    uint32_t zero_tail_log = width <= (n >> 2) ? 2u : width <= (n >> 1) ? 1u : 0u;
    // Each sparse query reads one word per 8192-word subtransform.
    // Cap at a quarter of that width for the irregular loads. Dense
    // queries and all commitment passes keep the full transform.
    if (log_n > 13u && count && count <= 2048u) {
        uint32_t inverse = 0;
        void *local[] = { &codeword, &tw, &log_n, &rows, &inverse, &zero_tail_log };
        rc = launch(s, s->circle_local, grid(words / 8192u), 256, local);
        if (rc != CUDA_SUCCESS) return rc;
        unsigned groups = log_n < 22u ? 1u << (22u - log_n) : 1u;
        void *sparse[] = { &codeword, &tw, &indices, &out, &log_n, &rows, &count, &stride };
        return launch(s, s->circle_sparse, grid(((uint64_t)count * rows + groups - 1u) / groups),
                      256, sparse);
    }
    rc = circle(s, codeword, tw, log_n, rows, 0, log_n > 13, zero_tail_log);
    if (rc != CUDA_SUCCESS || !count) return rc;
    void *gather[] = { &codeword, &indices, &out, &log_n, &rows, &count, &stride };
    return launch(s, s->gather, grid(((uint64_t)count * rows + 255u) / 256u), 256, gather);
}

// Copy each borrowed column once. The CTA grid shares it across all points.
static CUresult eval_m31_points(struct session *s, CUdeviceptr b[5], const size_t sizes[5],
                                uint32_t width, uint32_t height, uint32_t cols, uint64_t count,
                                const uint32_t *const *columns, size_t pointer_bytes) {
    if (!width || (width & (width - 1u)) || width > 2048u ||
        !height || (height & (height - 1u)) || height > 1024u ||
        !cols || cols > 198u || !count || count > 3u || !columns ||
        pointer_bytes != cols * sizeof(*columns) ||
        sizes[1] != 64ull * count * (width + height) || sizes[2] != 64ull * count * cols ||
        sizes[3] || sizes[4] != 4ull * cols * width * height) return CUDA_ERROR_INVALID_VALUE;
    const size_t pitch = 4ull * width * height;
    for (unsigned c = 0; c < cols; ++c) {
        if (!columns[c]) return CUDA_ERROR_INVALID_VALUE;
        CUresult rc = measured_upload(s, CC_EVAL_M31_POINTS, b[4] + c * pitch, columns[c], pitch);
        if (rc != CUDA_SUCCESS) return rc;
    }
    CUresult rc = s->clear(b[2], 0, sizes[2]);
    if (rc != CUDA_SUCCESS) return rc;
    uint32_t points = (uint32_t)count;
    void *args[] = { &b[4], &b[1], &b[2], &width, &height, &cols, &points };
    return s->launch(s->cc_eval_m31_points, height, cols, 1, 128, 1, 1, 0, NULL, args, NULL);
}

// Host row pointers are borrowed for this call only. Each tile reuses both
// the packed coefficient buffer and the FFT codeword. The default stream
// orders the next upload after consumption of the previous tile.
static CUresult witness_strips(struct session *s, uint32_t op, CUdeviceptr b[5], const size_t sizes[5],
                               uint32_t log_n, uint32_t live, uint32_t width, uint64_t param,
                               const uint32_t *const *strips, size_t pointer_bytes) {
    if (log_n < 1 || log_n > 23 || !live || live > 65536 || !strips ||
        pointer_bytes != live * sizeof(*strips) || param > UINT32_MAX) return CUDA_ERROR_INVALID_VALUE;
    uint32_t n = 1u << log_n, rows = 1, arg = (uint32_t)param;
    while (rows < live) rows <<= 1;
    const int leaves = op == WITNESS_STRIP_LEAVES;
    if (!width || width > n || (!leaves && !arg) || sizes[1] != 4ull * (n - 1) ||
        sizes[2] != (leaves ? 64ull * n : 4ull * live * arg) ||
        sizes[3] != (leaves ? 64ull * n : 4ull * arg)) return CUDA_ERROR_INVALID_VALUE;
    const size_t row_bytes = 4ull * width;
    const size_t stride = row_bytes + 4ull * n;
    const size_t tile = sizes[4] / stride;
    if (!tile || tile > live || (tile < live && tile % 32) || sizes[4] % stride)
        return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr codeword = b[4] + tile * row_bytes;
    for (uint32_t first = 0; first < live; first += tile) {
        uint32_t active = live - first < tile ? live - first : (uint32_t)tile;
        for (uint32_t i = 0; i < active; ++i) {
            CUresult rc = measured_upload(s, op, b[4] + i * row_bytes, strips[first + i], row_bytes);
            if (rc != CUDA_SUCCESS) return rc;
        }
        CUresult rc = source_fft(s, b[4], b[1], codeword, log_n, active, width, 1,
                                 leaves ? 0u : arg, b[3], b[2] + 4ull * first, live);
        if (rc != CUDA_SUCCESS) return rc;
        if (leaves) {
            void *args[] = { &codeword, &b[3], &b[2], &arg, &rows, &n, &first, &active, &live };
            rc = launch(s, s->witness_tile, 1 + (n - 1) / 128, 128, args);
            if (rc != CUDA_SUCCESS) return rc;
        }
    }
    return CUDA_SUCCESS;
}

#include "../kernels/obic_limits.cuh"
#define OBIC_RESIDENT_POSITIONS 256u

static CUresult dispatch(struct session *s, uint32_t op, CUdeviceptr b[5], const size_t sizes[5],
                         uint32_t x, uint32_t y, uint32_t z, uint64_t first_index) {
    switch (op) {
    case INDEXED_CLAIMS: {
        // x rows, y positions, z bytes per output position. Rust validates
        // every cell extent and integer bound before this synchronous call.
        int save = sizes[3] != 0;
        if (!x || x > 8192 || !y || y > (save ? OBIC_RESIDENT_POSITIONS : 32u) || z < 8 || z > (1u << 20) || z % 4 ||
            !sizes[0] || sizes[0] > UINT32_MAX || sizes[1] != 18ull * y * 4 ||
            sizes[2] != (uint64_t)y * (z + (save ? 4u * OBIC_MASKS : 0u)) ||
            (save && (sizes[3] != (uint64_t)y * z || !b[4] || sizes[4] < sizes[0])))
            return CUDA_ERROR_INVALID_VALUE;
        CUresult rc = s->clear(b[2], 0, sizes[2]);
        CUdeviceptr grouped = save ? b[4] : 0;
        void *args[] = { &b[0], &b[1], &b[2], &x, &z, &grouped };
        if (rc == CUDA_SUCCESS) rc = launch(s, s->pack_obic, y, 256, args);
        uint32_t capacity = (uint32_t)sizes[save ? 3 : 0];
        void *gather[] = { &b[2], &z, &b[save ? 3 : 0], &capacity };
        return rc == CUDA_SUCCESS ? launch(s, s->gather_obic, y, 256, gather) : rc;
    }
    case PACKED_DIAGONALS:
    case DIAGONALS: {
        // x = K, y = weight rows per plane, z = lanes including the final ones lane.
        // first_index holds the K stride (bits 0-31), the plane count (32-39) and
        // log2 of the host rows between planes (40-47). Device planes are
        // packed. b[3] holds z - 1 cell bases, then z - 1 pitches.
        // Plain diagonals use b[2] with a trailing overflow word. Packed
        // diagonals use the proved direct i32 path into b[4], then gather
        // group payloads and their inclusive ends into the smaller b[2].
        uint64_t stride = first_index & 0xffffffffu;
        const uint64_t planes = (first_index >> 32) & 0xff;
        const int packed = op == PACKED_DIAGONALS;
        const int dst = packed ? 4 : 2;
        if (packed && (sizes[2] < 4 || sizes[2] > UINT32_MAX || sizes[4] < 1024 ||
                       sizes[4] > UINT32_MAX || sizes[4] % 1024)) return CUDA_ERROR_INVALID_VALUE;
        CUresult rc = s->clear(b[dst], 0, sizes[dst]);
        if (packed || sizes[4] == 0) {
            if (z < 2 || z - 1 > 65535u * 63) return CUDA_ERROR_INVALID_VALUE;
            uint32_t width = z - 1;
            for (uint32_t d = 0; rc == CUDA_SUCCESS && d < planes; ++d) {
                CUdeviceptr weights = b[1] + d * stride * y;
                void *args[] = { &b[0], &weights, &b[dst], &x, &y, &width, &stride, &b[3], &d };
                rc = s->launch(s->gemm_diagonals, 1 + (y - 1) / 64, 1 + (width - 1) / 63, 1,
                               128, 1, 1, 0, NULL, args, NULL);
            }
            if (rc != CUDA_SUCCESS || op == DIAGONALS) return rc;
            // The descriptors follow both lane tables, one per position.
            const uint64_t skip = 2ull * width * sizeof(uint64_t);
            if (!y || y % 256 || sizes[3] <= skip || sizes[3] % 8 ||
                (sizes[3] - skip) / 8 > width) return CUDA_ERROR_INVALID_VALUE;
            const uint64_t count = (sizes[3] - skip) / 8 * (y / 256);
            if (count > sizes[4] / 1024 || 4 * (count + 1) >= sizes[2])
                return CUDA_ERROR_INVALID_VALUE;
            CUdeviceptr positions = b[3] + skip;
            uint32_t groups = y / 256, blocks = (uint32_t)count;
            uint32_t capacity = (uint32_t)sizes[2] - 4 * (blocks + 1);
            void *args[] = { &b[4], &positions, &groups, &b[2] };
            void *scan[] = { &b[2], &blocks, &capacity };
            rc = s->clear(b[2], 0, 4);
            if (rc == CUDA_SUCCESS) rc = launch(s, s->pack_obpc, blocks, 512, args);
            if (rc == CUDA_SUCCESS) rc = launch(s, s->obpc_offsets, 1, 256, scan);
            if (rc == CUDA_SUCCESS) rc = launch(s, s->obpc_gather, blocks, 256, args);
            return rc;
        }
        // Wide fallback: b[4] = raw products [z][y], then i64 cells.
        const uint64_t count = sizes[2] / sizeof(int32_t) - 1;
        const uint64_t raw_bytes = ((uint64_t)z * y * sizeof(int32_t) + 7) / 8 * 8;
        CUdeviceptr raw = b[4], cells = b[4] + raw_bytes;
        CUdeviceptr base = b[3], pitch = b[3] + (uint64_t)(z - 1) * sizeof(uint64_t);
        if (rc == CUDA_SUCCESS) rc = s->clear(cells, 0, count * sizeof(int64_t));
        for (uint32_t d = 0; rc == CUDA_SUCCESS && d < planes; ++d) {
            rc = gemm(s, b[0], b[1] + d * stride * y, raw, x, y, z, stride);
            if (rc != CUDA_SUCCESS) break;
            void *add[] = { &raw, &base, &pitch, &cells, &y, &z, &d };
            rc = launch(s, s->diagonal_add, grid(((uint64_t)(z - 1) * y + 255) / 256), 256, add);
        }
        if (rc != CUDA_SUCCESS) return rc;
        uint64_t n = count;
        void *narrow[] = { &cells, &b[2], &n };
        return launch(s, s->diagonal_narrow, grid((n + 255) / 256), 256, narrow);
    }
    case GEMM:
        // x = K, y = weight rows, z = lanes; first_index is the K stride of both
        // b[0] = lanes[z][stride] and b[1] = weights[y][stride]. b[2] = out[z][y].
        return gemm(s, b[0], b[1], b[2], x, y, z, first_index);
    case GEMV: {
        // first_index bits [0..7] = split_k (0 or 1 => unsplit; 2..=32 => Split-K),
        // bit 8 = packed challenge tiles, bit 9 = weights encoded as signed digit + 128.
        // Scratch layout in b[4]: [packed_challenge (256B-aligned)] || [split_k partials].
        uint32_t split_k = (uint32_t)(first_index & 0xffu);
        if (split_k == 0u) split_k = 1u;
        if (split_k > 32u) return CUDA_ERROR_INVALID_VALUE;
        const int use_packed = (int)((first_index >> 8) & 1u);
        if (first_index >> 10) return CUDA_ERROR_INVALID_VALUE;
        uint32_t biased = (uint32_t)(first_index >> 9);
        const size_t pack_bytes = use_packed
            ? ((((size_t)((x + 31u) / 32u) * 2048u) + 255u) & ~(size_t)255u)
            : 0u;
        const uint64_t elems = (uint64_t)y * (uint64_t)z;
        if (split_k > 1u && elems > SIZE_MAX / (sizeof(uint32_t) * (size_t)split_k)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        const size_t partials_bytes = split_k > 1u
            ? (size_t)split_k * (size_t)elems * sizeof(uint32_t)
            : 0u;
        if (pack_bytes > sizes[4] || partials_bytes > sizes[4] - pack_bytes) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if ((use_packed || split_k > 1u) && b[4] == 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        CUdeviceptr ch_ptr = b[0];
        if (use_packed) {
            void *pack[] = { &b[0], &b[4], &x, &z };
            CUresult rc = launch(s, s->pack_challenge, 1u + (x - 1u) / 32u, 128, pack);
            if (rc != CUDA_SUCCESS) return rc;
            ch_ptr = b[4];
        }
        const unsigned col_blocks = 1u + (y - 1u) / 64u;
        if (split_k > 1u) {
            CUdeviceptr partials = b[4] + pack_bytes;
            void *args[] = { &ch_ptr, &b[1], &partials, &x, &y, &z, &biased };
            CUfunction fn = use_packed ? s->gemv_splitk_packed : s->gemv_splitk;
            CUresult rc = s->launch(fn, col_blocks, split_k, 1, 128, 1, 1, 0, NULL, args, NULL);
            if (rc != CUDA_SUCCESS) return rc;
            uint64_t count = elems;
            void *red[] = { &partials, &b[2], &count, &split_k };
            return launch(s, s->gemv_splitk_reduce, grid((elems + 255ull) / 256ull), 256, red);
        }
        void *args[] = { &ch_ptr, &b[1], &b[2], &x, &y, &z, &biased };
        return launch(s, use_packed ? s->gemv_packed : s->gemv, col_blocks, 128, args);
    }
    case DOT: {
        void *args[] = { &b[0], &b[1], &b[2], &x, &y, &z };
        return launch(s, s->dot, 1, 128, args);
    }
    case LEAVES: {
        uint64_t col_stride = y, row_stride = 1;
        void *args[] = { &b[0], &b[1], &b[2], &x, &y, &first_index, &z, &col_stride, &row_stride };
        return launch(s, s->leaves, 1 + (z - 1) / 128, 128, args);
    }
    case SOURCE_LEAVES:
    case SOURCE_COLUMNS:
    case WITNESS_LEAVES:
    case WITNESS_COLUMNS: {
        // x = log2 of the codeword width, y = rows, z = coefficients per source row.
        // b: i8 digit rows (or u32 M31 witness rows), twiddles, output, salts/indices, codeword.
        const int is_witness = (op == WITNESS_LEAVES || op == WITNESS_COLUMNS);
        const int is_leaves = (op == SOURCE_LEAVES || op == WITNESS_LEAVES);
        if (first_index > UINT32_MAX || (!is_leaves && !first_index)) return CUDA_ERROR_INVALID_VALUE;
        CUresult rc = source_fft(s, b[0], b[1], b[4], x, y, z, is_witness,
                                 is_leaves ? 0u : (uint32_t)first_index, b[3], b[2], y);
        if (rc != CUDA_SUCCESS || !is_leaves) return rc;
        // first_index carries the source id. Every leaf of the tree is hashed.
        uint32_t source = (uint32_t)first_index, count = 1u << x;
        uint64_t first = 0, col_stride = 1, row_stride = 1ull << x;
        void *args[] = { &b[4], &b[3], &b[2], &source, &y, &first, &count, &col_stride, &row_stride };
        return launch(s, s->leaves, 1 + (count - 1) / 128, 128, args);
    }
    case PARENTS: {
        void *args[] = { &b[0], &b[2], &x };
        return launch(s, s->parents, 1 + (x - 1) / 128, 128, args);
    }
    case CIRCLE:
        return circle(s, b[0], b[1], x, y, z, 0, 0);
    case CARRY_COLLAPSE: {
        // x = live_rows, y = k_width,
        // z = s_p | (u_limbs << 8) | (carry_depth << 16) | ((regime | commit_y_flag) << 24).
        // first_index = padded_rows[0..31] | omit_served_out[32].
        // b[0] = diagonals, b[1] = e0_per_row, b[3] = optional served_words_in.
        // b[2] = meta[8] || optional served_words_out[live_rows] (u32-padded) || [mu_16 || mu_14 || witness_out].
        uint32_t padded_rows = (uint32_t)(first_index & 0xffffffffull);
        const int omit_served_out = (int)((first_index >> 32) & 1u);
        const uint32_t carry_depth = (z >> 16) & 0xffu;
        const int emit = carry_depth != 0u;
        const uint64_t y_words = omit_served_out ? 0ull : (((uint64_t)x + 1ull) / 2ull);
        CUresult rc = s->clear(b[2], 0, sizes[2]);
        if (rc != CUDA_SUCCESS) return rc;
        CUdeviceptr served_in = sizes[3] ? b[3] : 0;
        CUdeviceptr meta = b[2];
        CUdeviceptr served_out = omit_served_out ? 0 : (b[2] + 8ull * sizeof(uint32_t));
        CUdeviceptr mu16 = emit ? (b[2] + (8ull + y_words) * sizeof(uint32_t)) : 0;
        CUdeviceptr mu14 = emit ? (mu16 + 65536ull * sizeof(uint32_t)) : 0;
        CUdeviceptr wit = emit ? (mu14 + 16384ull * sizeof(uint32_t)) : 0;
        void *args[] = {
            &b[0], &b[1], &served_in, &served_out, &wit, &mu16, &mu14, &meta,
            &x, &padded_rows, &y, &z
        };
        const uint64_t limit = emit ? (uint64_t)padded_rows : (uint64_t)x;
        return launch(s, s->carry_collapse, grid((limit + 127ull) / 128ull), 128, args);
    }
    case CARRY_COLLAPSE_LEAVES: {
        // Fused zero-PCIe-round-trip HBM pipeline (Stage A and Stage B committed-Y):
        //   oboro_carry_collapse_sm90 -> oboro_source_lift_m31_sm90 -> Circle FFT -> oboro_sha512_leaves_sm90.
        // W_wit (including Stage B y_words) and codeword remain strictly in device scratch b[4].
        // When omit_served_out (bit 49) is set (Stage B hidden layers), Y[p,o] is never copied D2H either!
        // x = live_rows, y = k_width, z = packed_cfg.
        // first_index = source_id[0..31] | log_n[32..39] | log_padded_rows[40..47] | has_served_in[48] | omit_served_out[49].
        uint32_t source_id = (uint32_t)(first_index & 0xffffffffull);
        uint32_t log_n = (uint32_t)((first_index >> 32) & 0xffu);
        uint32_t log_pr = (uint32_t)((first_index >> 40) & 0xffu);
        const int has_served_in = (int)((first_index >> 48) & 1u);
        const int omit_served_out = (int)((first_index >> 49) & 1u);
        uint32_t padded_rows = 1u << log_pr;
        const uint32_t u_limbs = (z >> 8) & 0xffu;
        const uint32_t carry_depth = (z >> 16) & 0xffu;
        const uint32_t regime_raw = (z >> 24) & 0xffu;
        const uint32_t regime = regime_raw & 0x7fu;
        const uint32_t commit_y = (regime_raw & 0x80u) != 0u ? 1u : 0u;
        const uint32_t num_carries = carry_depth - 1u;
        uint32_t num_cols = u_limbs + 2u + (regime == 2u ? 2u * num_carries : num_carries) + commit_y;
        const uint64_t e0_aligned = ((uint64_t)x * sizeof(int32_t) + 63ull) & ~63ull;
        const uint64_t salts_bytes = (1ull << log_n) * 64ull;
        CUdeviceptr e0 = b[3];
        CUdeviceptr salts = b[3] + e0_aligned;
        CUdeviceptr served_in = has_served_in ? (salts + salts_bytes) : 0;

        const uint64_t hdr_bytes =
            omit_served_out ? 64ull : ((32ull + (uint64_t)x * sizeof(uint16_t) + 63ull) & ~63ull);
        const uint64_t mu_end = hdr_bytes + (65536ull + 16384ull) * sizeof(uint32_t);
        CUdeviceptr meta = b[2];
        CUdeviceptr served_out = omit_served_out ? 0 : (b[2] + 32ull);
        CUdeviceptr mu16 = b[2] + hdr_bytes;
        CUdeviceptr mu14 = mu16 + 65536ull * sizeof(uint32_t);
        CUdeviceptr leaves = b[2] + mu_end;

        const uint64_t wit_bytes = (uint64_t)num_cols * padded_rows * sizeof(uint32_t);
        const uint64_t wit_aligned = (wit_bytes + 63ull) & ~63ull;
        CUdeviceptr d_wit = b[4];
        CUdeviceptr d_cw = b[4] + wit_aligned;

        CUresult rc = s->clear(b[2], 0, mu_end);
        if (rc != CUDA_SUCCESS) return rc;
        void *cc_args[] = {
            &b[0], &e0, &served_in, &served_out, &d_wit, &mu16, &mu14, &meta,
            &x, &padded_rows, &y, &z
        };
        rc = launch(s, s->carry_collapse, grid(((uint64_t)padded_rows + 127ull) / 128ull), 128, cc_args);
        if (rc != CUDA_SUCCESS) return rc;

        const uint64_t words = (uint64_t)num_cols << log_n;
        const unsigned lift_grid = log_n > 13u ? grid(words / 1024ull) : grid((words + 255ull) / 256ull);
        void *lift_args[] = { &d_wit, &d_cw, &log_n, &padded_rows, &num_cols };
        rc = launch(s, s->lift_m31, lift_grid, 256, lift_args);
        if (rc != CUDA_SUCCESS) return rc;

        const uint32_t n = 1u << log_n;
        uint32_t zero_tail_log = 0u;
        if (log_n >= 2u && padded_rows <= (n >> 2)) zero_tail_log = 2u;
        else if (padded_rows <= (n >> 1)) zero_tail_log = 1u;
        rc = circle(s, d_cw, b[1], log_n, num_cols, 0, log_n > 13u, zero_tail_log);
        if (rc != CUDA_SUCCESS) return rc;

        uint32_t count = 1u << log_n;
        uint64_t first = 0, col_stride = 1, row_stride = 1ull << log_n;
        void *leaf_args[] = {
            &d_cw, &salts, &leaves, &source_id, &num_cols, &first, &count, &col_stride, &row_stride
        };
        return launch(s, s->leaves, 1 + (count - 1u) / 128u, 128, leaf_args);
    }
    case SHA512_SUBTREE: {
        // x = num_subtrees, y = levels (1..=6), z = emit_all_levels (0 or 1).
        if (y < 1u || y > 6u || x == 0u) return CUDA_ERROR_INVALID_VALUE;
        const uint32_t max_subtrees = 256u >> y;
        const uint64_t blocks = ((uint64_t)x + max_subtrees - 1ull) / max_subtrees;
        void *args[] = { &b[0], &b[2], &x, &y, &z };
        return launch(s, s->sha512_subtree, grid(blocks), 128, args);
    }
    case CIRCLE_EXT16:
        return circle_ext16(s, b[0], b[1], x, y, z, 0u);
    case EXT16_FOLD_ROWS: {
        // x = pairs, y = width; b[0] = src, b[1] = challenge[16], b[2] = dst.
        const uint64_t total = (uint64_t)x * y;
        void *args[] = { &b[0], &b[1], &b[2], &x, &y };
        return launch(s, s->ext16_fold_rows, grid((total + 127ull) / 128ull), 128, args);
    }
    case EXT16_ROW_ROUND: {
        // x = pairs, y = width; b[0] = data, b[1] = weights, b[2] = out[48].
        CUresult rc = s->clear(b[2], 0, sizes[2]);
        if (rc != CUDA_SUCCESS) return rc;
        const uint64_t total = (uint64_t)x * y;
        const uint64_t tiles = (total + 7ull) / 8ull;
        const unsigned blocks = tiles < 1024ull ? (unsigned)tiles : 1024u;
        void *args[] = { &b[0], &b[1], &b[2], &x, &y };
        return launch(s, s->ext16_row_round, blocks, 128, args);
    }
    case EXT16_BATCHED_WEIGHTS: {
        // x = log_domain, y = prefix_len, z = q_count, first_index = betas_offset in b[3].
        // b[0] = running, b[1] = fwd_twiddles, b[2] = out, b[3] = indices || betas, b[4] = d_dense.
        CUresult rc = s->clear(b[4], 0, sizes[4]);
        if (rc != CUDA_SUCCESS) return rc;
        if (z > 0u) {
            CUdeviceptr idx_ptr = b[3];
            CUdeviceptr beta_ptr = b[3] + first_index;
            uint32_t domain_size = 1u << x;
            void *scatter_args[] = { &idx_ptr, &beta_ptr, &b[4], &z, &domain_size };
            rc = launch(s, s->ext16_scatter, grid(((uint64_t)z + 15ull) / 16ull), 256, scatter_args);
            if (rc != CUDA_SUCCESS) return rc;
            rc = circle_ext16(s, b[4], b[1], x, 1u, 2u, 0u);
            if (rc != CUDA_SUCCESS) return rc;
        }
        void *add_args[] = { &b[0], &b[4], &b[2], &y };
        return launch(s, s->ext16_add_prefix, grid(((uint64_t)y * 16ull + 255ull) / 256ull), 256, add_args);
    }
    case CC_EXPAND_EQ: {
        // The resident GKR leaf layer reaches 26 variables (64-bit indexing).
        // y is the number of stages already expanded by the resident prefix.
        if (x == 0u || x > 26u || y >= x) return CUDA_ERROR_INVALID_VALUE;
        for (uint32_t stage = y; stage < x; ++stage) {
            CUdeviceptr r_ptr = b[0] + (uint64_t)stage * 16ull * sizeof(uint32_t);
            uint32_t stride = stage == 0u ? 0u : (1u << stage);
            unsigned blocks = stage == 0u ? 1u : grid(((uint64_t)stride + 127ull) / 128ull);
            void *args[] = { &b[2], &r_ptr, &stride };
            CUresult rc = launch(s, s->cc_expand_eq, blocks, 128, args);
            if (rc != CUDA_SUCCESS) return rc;
        }
        return CUDA_SUCCESS;
    }
    case CC_EVAL_M31_COLS: {
        // x = num_cols (<= 65535 for CUDA gridDim.y), y = padded_rows;
        // b[0] = w_cols, b[1] = eq_words, b[2] = out_evals[x][16].
        if (x == 0u || x > 65535u || y == 0u) return CUDA_ERROR_INVALID_VALUE;
        CUresult rc = s->clear(b[2], 0, sizes[2]);
        if (rc != CUDA_SUCCESS) return rc;
        uint64_t tiles = ((uint64_t)y + 63ull) / 64ull;
        unsigned bx = tiles < 64ull ? (unsigned)tiles : 64u;
        if (bx == 0u) bx = 1u;
        void *args[] = { &b[0], &b[1], &b[2], &x, &y };
        return s->launch(s->cc_eval_m31_cols, bx, x, 1, 256, 1, 1, 0, NULL, args, NULL);
    }
    case CC_FOLD_EXT16: {
        // x = num_tables (<= 65535 for CUDA gridDim.y), y = half, z = lanes;
        // b[0] = src, b[1] = r_words[16], b[2] = dst.
        if (x == 0u || x > 65535u || y == 0u || z == 0u || z > 8u) return CUDA_ERROR_INVALID_VALUE;
        unsigned bx = grid(((uint64_t)y * z + 127ull) / 128ull);
        void *args[] = { &b[0], &b[1], &b[2], &x, &y, &z };
        return s->launch(s->cc_fold_ext16, bx, x, 1, 128, 1, 1, 0, NULL, args, NULL);
    }
    case CC_FOLD_M31_TO_EXT16: {
        // x = num_tables (<= 65535 for CUDA gridDim.y), y = half;
        // b[0] = src_m31, b[1] = r_words[16], b[2] = dst_ext16.
        if (x == 0u || x > 65535u || y == 0u) return CUDA_ERROR_INVALID_VALUE;
        unsigned bx = grid(((uint64_t)y + 15ull) / 16ull);
        void *args[] = { &b[0], &b[1], &b[2], &x, &y };
        return s->launch(s->cc_fold_m31_to_ext16, bx, x, 1, 256, 1, 1, 0, NULL, args, NULL);
    }
    case CC_UNIFIED_CUBIC: {
        // x = half, y = u_limbs, z = flags (bit0 = is_round0, bit1 = is_v3);
        // b[0] = ext_tables, b[1] = wit_tables, b[2] = out[240 or 288].
        if (x == 0u || y > 40u || z > 3u) return CUDA_ERROR_INVALID_VALUE;
        CUresult rc = s->clear(b[2], 0, sizes[2]);
        if (rc != CUDA_SUCCESS) return rc;
        unsigned bx = x < 1024u ? x : 1024u;
        void *args[] = { &b[0], &b[1], &b[2], &x, &y, &z };
        return launch(s, s->cc_unified_cubic, bx, 64, args);
    }
    case CC_GKR_LEAF_JOIN: {
        // x = leaf_pairs, y = build_full_tree (0 or 1);
        // b[0] = queries_m31, b[1] = alpha_pair[32], b[2] = dst_pairs, b[3] = optional weights.
        if (x == 0u || y > 1u) return CUDA_ERROR_INVALID_VALUE;
        if (y == 1u && (x & (x - 1u)) != 0u) return CUDA_ERROR_INVALID_VALUE;
        CUdeviceptr w_ptr = sizes[3] ? b[3] : 0;
        unsigned bx = sizes[3]
            ? grid(((uint64_t)x + 127ull) / 128ull)
            : grid(((uint64_t)x + 7ull) / 8ull);
        void *leaf_args[] = { &b[0], &w_ptr, &b[1], &b[2], &x };
        CUresult rc = launch(s, s->cc_gkr_leaf_join, bx, 128, leaf_args);
        if (rc != CUDA_SUCCESS || y == 0u) return rc;
        // Build all internal levels bottom-up strictly inside HBM.
        CUdeviceptr src_p = b[2];
        CUdeviceptr dst_p = b[2] + (uint64_t)x * 32ull * sizeof(uint32_t);
        CUdeviceptr null_eta = 0;
        uint32_t cur_pairs = x >> 1;
        while (cur_pairs > 0u) {
            void *join_args[] = { &src_p, &null_eta, &dst_p, &cur_pairs };
            rc = launch(s, s->cc_gkr_layer_join, grid(cur_pairs), 64, join_args);
            if (rc != CUDA_SUCCESS) return rc;
            src_p = dst_p;
            dst_p += (uint64_t)cur_pairs * 32ull * sizeof(uint32_t);
            cur_pairs >>= 1;
        }
        return CUDA_SUCCESS;
    }
    case CC_GKR_LAYER_JOIN: {
        // x = pairs; b[0] = src_pairs, b[1] = optional eta_words[16], b[2] = dst.
        if (x == 0u) return CUDA_ERROR_INVALID_VALUE;
        CUdeviceptr eta_ptr = sizes[1] ? b[1] : 0;
        void *args[] = { &b[0], &eta_ptr, &b[2], &x };
        return launch(s, s->cc_gkr_layer_join, grid(x), 64, args);
    }
    case CC_GKR_CUBIC: {
        // x = half, y = mode (0=internal, 1=leaf>=1, 2=leaf r0);
        // b[0] = eq_tbl, b[1] = state_or_queries, b[2] = out_acc.
        if (x == 0u || y > 2u) return CUDA_ERROR_INVALID_VALUE;
        CUresult rc = s->clear(b[2], 0, sizes[2]);
        if (rc != CUDA_SUCCESS) return rc;
        uint64_t work = (y == 2u) ? (((uint64_t)x + 3ull) / 4ull) : (uint64_t)x;
        unsigned bx = work < 1024ull ? (unsigned)work : 1024u;
        if (bx == 0u) bx = 1u;
        void *args[] = { &b[0], &b[1], &b[2], &x, &y };
        return launch(s, s->cc_gkr_cubic, bx, 64, args);
    }
    case CC_GKR_LEAF_FOLD0: {
        // x = quads; b[0] = queries_m31, b[1] = params[80], b[2] = leaf_state[quads*48].
        if (x == 0u) return CUDA_ERROR_INVALID_VALUE;
        void *args[] = { &b[0], &b[1], &b[2], &x };
        return launch(s, s->cc_gkr_leaf_fold0, grid(((uint64_t)x + 15ull) / 16ull), 256, args);
    }
    case CC_QUAD_ROUND: {
        // x = half; b[0] = eq_comb, b[1] = w_batched, b[2] = out_m02[32].
        if (x == 0u) return CUDA_ERROR_INVALID_VALUE;
        CUresult rc = s->clear(b[2], 0, sizes[2]);
        if (rc != CUDA_SUCCESS) return rc;
        unsigned bx = x < 1024u ? x : 1024u;
        CUdeviceptr no_bind = 0;
        uint32_t pitch = 0;
        void *args[] = { &b[0], &b[1], &b[2], &x, &no_bind, &no_bind, &pitch, &pitch };
        return launch(s, s->cc_quad_round, bx, 64, args);
    }
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
}

// All application cuMemAlloc/cuMemFree calls pass through the Rust arena. It
// serializes just the native allocator operation and its accounting update.
struct buffer_change {
    struct session *s;
    CUdeviceptr *ptr;
    size_t bytes;
};
static int allocate_buffer(void *arg) {
    struct buffer_change *c = arg;
    uint64_t t = tick(c->s);
    return measured(c->s, ALLOCATE, STORAGE, c->bytes, t, c->s->alloc(c->ptr, c->bytes));
}
static int free_buffer(void *arg) {
    struct buffer_change *c = arg;
    return measured_free(c->s, *c->ptr, c->bytes);
}
typedef int (*account_change)(void *, size_t, int, int (*)(void *), void *);

#include "resident.h"
#include "resident_gkr.h"
#include "resident_product.h"
#include "resident_unified.h"
#include "resident_quad.h"

static int align256_checked(size_t n, size_t *out) {
    if (n > (SIZE_MAX - 255u)) return 0;
    *out = (n + 255u) & ~(size_t)255u;
    return 1;
}

// Pre-allocate one contiguous 256-byte-aligned persistent GPU HBM scratch slab
// accounted through the process-wide HbmArena. Eliminates per-call cuMemAlloc /
// cuMemFree driver stalls while preserving unconditional secret zeroization.
int oboro_hopper_arena_reserve(void *handle, size_t bytes, void *ticket, account_change account) {
    struct session *s = handle;
    if (s == NULL || bytes == 0 || (bytes & 255u) != 0 || s->scratch_base != 0) return LAUNCH;
    CUcontext previous;
    int pushed = push_context(s, &previous);
    if (pushed != OK) return pushed;
    CUdeviceptr slab = 0;
    struct buffer_change change = { s, &slab, bytes };
    int result = LAUNCH;
    CUresult allocated = account(ticket, bytes, 0, allocate_buffer, &change);
    if (allocated != CUDA_SUCCESS) {
        result = allocated == CUDA_ERROR_OUT_OF_MEMORY ? ALLOCATION : LAUNCH;
        goto out;
    }
    if (!wipe_confirmed(s, slab, bytes)) goto out;
    s->scratch_base = slab;
    s->scratch_capacity = bytes;
    result = OK;
out: {
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    return result;
}
}

// Unconditionally zeroize and release the persistent HBM scratch slab.
int oboro_hopper_arena_release(void *handle, void *ticket, account_change account) {
    struct session *s = handle;
    if (s == NULL || s->scratch_base == 0) return OK;
    CUcontext previous;
    int pushed = push_context(s, &previous);
    if (pushed != OK) return pushed;
    int result = OK;
    CUdeviceptr slab = s->scratch_base;
    size_t cap = s->scratch_capacity;
    struct buffer_change rel = { s, &slab, cap };
    if (!wipe_confirmed(s, slab, cap) ||
        account(ticket, cap, 1, free_buffer, &rel) != CUDA_SUCCESS) result = LAUNCH;
    s->scratch_base = 0;
    s->scratch_capacity = 0;
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    return result;
}

// Keep the directory after the host payload so Rust can truncate without a copy.
static CUresult download_obic(struct session *s, CUdeviceptr slots, CUdeviceptr packed,
                              size_t capacity, uint32_t count, uint32_t pitch, uint8_t *out) {
    if (!count || count > OBIC_RESIDENT_POSITIONS || pitch < 8) return CUDA_ERROR_INVALID_VALUE;
    uint32_t lengths[OBIC_RESIDENT_POSITIONS];
    size_t dir = count * sizeof(uint32_t), total = 0;
    CUresult rc = measured_download(s, LENGTHS, lengths, slots, dir);
    if (rc != CUDA_SUCCESS) return rc;
    // Rust checks the whole directory. A rejected row is not a driver failure.
    memcpy(out + (size_t)count * (pitch - 4), lengths, dir);
    for (unsigned i = 0; i < count; ++i) {
        if (!lengths[i] || lengths[i] > pitch - 4) return CUDA_SUCCESS;
        total += lengths[i];
    }
    if (total <= capacity) return measured_download(s, BODIES, out, packed, total);
    // A tiny raw matrix can be smaller than its valid masks and rank stream.
    for (unsigned i = 0; i < count; ++i) {
        rc = measured_download(s, BODIES, out, slots + dir + (size_t)i * (pitch - 4), lengths[i]);
        if (rc != CUDA_SUCCESS) return rc;
        out += lengths[i];
    }
    return CUDA_SUCCESS;
}

#include "resident_indexed.h"

int oboro_hopper_run(void *handle, uint32_t op, const void *a, size_t a_bytes,
                     const void *b, size_t b_bytes, void *out, size_t out_bytes,
                     uint32_t x, uint32_t y, uint32_t z, uint64_t first_index,
                     const void *c, size_t c_bytes, size_t work_bytes,
                     void *ticket, account_change account) {
    // A row chunk of a multi-plane projection is strided in the host
    // registration. Do not copy all intervening rows for every chunk.
    size_t b_chunk = b_bytes, b_pitch = b_bytes, b_copies = 1;
    if (op == DIAGONALS || op == PACKED_DIAGONALS) {
        const size_t stride = first_index & 0xffffffffu;
        const unsigned shift = (first_index >> 40) & 0xff;
        b_copies = (first_index >> 32) & 0xff;
        if (!stride || !b_copies || !y || shift >= 8 * sizeof(size_t)
            || stride > (SIZE_MAX >> shift) || y > ((size_t)1 << shift)) return LAUNCH;
        b_chunk = y * stride;
        b_pitch = stride << shift;
        if (b_chunk > b_bytes || (b_bytes - b_chunk) % b_pitch != 0
            || (b_bytes - b_chunk) / b_pitch != b_copies - 1) return LAUNCH;
        if (b_chunk == b_pitch) {
            b_copies = 1;
            b_chunk = b_bytes;
        }
    }
    struct session *s = handle;
    CUcontext previous;
    int pushed = push_context(s, &previous);
    if (pushed != OK) return pushed;
    const int inplace = (op == CIRCLE || op == CIRCLE_EXT16);
    const int tiled = (op == WITNESS_STRIP_LEAVES || op == WITNESS_STRIP_COLUMNS);
    const int borrowed = tiled || op == CC_EVAL_M31_POINTS;
    const size_t sizes[] = { borrowed ? 0 : a_bytes, b_chunk * b_copies, inplace ? 0 : out_bytes, c_bytes, work_bytes };
    CUdeviceptr buffers[] = { 0, 0, 0, 0, 0 };
    int result = LAUNCH;

    // Slice from the persistent pre-allocated HBM scratch arena when it fits,
    // eliminating per-call cuMemAlloc/cuMemFree stalls while zeroizing on exit.
    size_t arena_used = 0;
    int fits_arena = s->scratch_base != 0;
    if (fits_arena) {
        for (unsigned i = 0; i < 5; ++i) {
            if (sizes[i] == 0) continue;
            size_t aligned = 0;
            if (!align256_checked(sizes[i], &aligned) || aligned > s->scratch_capacity - arena_used) {
                fits_arena = 0;
                break;
            }
            arena_used += aligned;
        }
    }

    if (fits_arena) {
        size_t offset = 0;
        for (unsigned i = 0; i < 5; ++i) {
            if (sizes[i] == 0) continue;
            size_t aligned = 0;
            (void)align256_checked(sizes[i], &aligned);
            buffers[i] = s->scratch_base + offset;
            offset += aligned;
        }
    } else {
        for (unsigned i = 0; i < 5; ++i) {
            if (sizes[i] == 0) continue;
            CUdeviceptr buffer;
            struct buffer_change change = { s, &buffer, sizes[i] };
            CUresult allocated = account(ticket, sizes[i], 0, allocate_buffer, &change);
            if (allocated != CUDA_SUCCESS) {
                result = allocated == CUDA_ERROR_OUT_OF_MEMORY ? ALLOCATION : LAUNCH;
                goto cleanup;
            }
            buffers[i] = buffer;
        }
    }
    if (!borrowed && a_bytes && measured_upload(s, op, buffers[0], a, a_bytes) != CUDA_SUCCESS) goto cleanup;
    for (size_t d = 0; b_chunk && d < b_copies; ++d) {
        if (measured_upload(s, op, buffers[1] + d * b_chunk, (const uint8_t *)b + d * b_pitch,
                   b_chunk) != CUDA_SUCCESS) goto cleanup;
    }
    if (c_bytes && measured_upload(s, op, buffers[3], c, c_bytes) != CUDA_SUCCESS) goto cleanup;

    CUresult rc;
    if (op == CC_EVAL_M31_POINTS)
        rc = eval_m31_points(s, buffers, sizes, x, y, z, first_index, a, a_bytes);
    else if (tiled)
        rc = witness_strips(s, op, buffers, sizes, x, y, z, first_index, a, a_bytes);
    else
        rc = dispatch(s, op, buffers, sizes, x, y, z, first_index);
    if (rc != CUDA_SUCCESS || measured_barrier(s, op) != CUDA_SUCCESS) goto cleanup;
    if (op == INDEXED_CLAIMS) {
        if (download_obic(s, buffers[2], buffers[0], sizes[0], y, z, out) != CUDA_SUCCESS)
            goto cleanup;
        out_bytes = 0;
    } else if (op == PACKED_DIAGONALS) {
        uint32_t used;
        if (measured_download(s, op, &used, buffers[2], sizeof(used)) != CUDA_SUCCESS ||
            used > out_bytes || (used && used < sizeof(used))) goto cleanup;
        // A zero extent requests a retry. The full allocation is still wiped below.
        out_bytes = used ? used : sizeof(used);
    }
    if (out_bytes && measured_download(s, op, out, buffers[inplace ? 0 : 2], out_bytes) != CUDA_SUCCESS) goto cleanup;
    result = OK;
cleanup:
    // Unconditionally zeroize all live/touched device buffers (including secret
    // salts, witnesses, and challenges) before returning or freeing.
    if (fits_arena) {
        if (arena_used > 0 && s->clear(s->scratch_base, 0, arena_used) != CUDA_SUCCESS) {
            result = LAUNCH;
        }
        if (measured_barrier(s, WIPE) != CUDA_SUCCESS) result = LAUNCH;
    } else {
        // A failed clear quarantines that allocation. A failed barrier
        // quarantines the entire batch. Skipping the free callback keeps
        // those bytes charged until the private context is destroyed.
        for (unsigned i = 0; i < 5; ++i) {
            if (buffers[i] && s->clear(buffers[i], 0, sizes[i]) != CUDA_SUCCESS) {
                buffers[i] = 0;
                result = LAUNCH;
            }
        }
        if (measured_barrier(s, WIPE) != CUDA_SUCCESS) {
            result = LAUNCH;
        } else {
            for (unsigned i = 0; i < 5; ++i) {
                struct buffer_change change = { s, &buffers[i], sizes[i] };
                if (buffers[i] && account(ticket, sizes[i], 1, free_buffer, &change) != CUDA_SUCCESS)
                    result = LAUNCH;
            }
        }
    }
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    return result;
}

#include "direct_io.h"
