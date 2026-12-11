#define _GNU_SOURCE
// Private Linux CUDA Driver bridge. All sizes and scalar types are fixed by
// the checked Rust entrypoints. No host buffers or borrowed names are retained.
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>

// Resolve stable versioned driver ABI names. ctx_create and sync explicitly
// select signatures that predate cuCtxCreate_v4 and cuCtxSynchronize_v2.
struct session {
    void *lib;
    CUcontext context;
    CUmodule module;
    CUfunction gemv, pack_challenge, gemv_packed, dot, leaves, parents;
    CUfunction circle_local, circle_stage, circle_reverse;
    CUfunction lift, lift_m31, gather, gemm, diagonal_add, diagonal_narrow;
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

int oboro_hopper_close(void *handle) {
    struct session *s = handle;
    if (s == NULL) return OK;
    const int confirmed = s->context == NULL || s->destroy(s->context) == CUDA_SUCCESS;
    if (s->lib != NULL) dlclose(s->lib);
    free(s);
    return confirmed ? OK : LAUNCH;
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

#ifndef OBORO_TARGET_SM_MAJOR
#define OBORO_TARGET_SM_MAJOR 9
#endif
#ifndef OBORO_TARGET_SM_MINOR
#define OBORO_TARGET_SM_MINOR 0
#endif

int oboro_hopper_open(int ordinal, const unsigned char *image, void **handle, uint64_t *total, uint32_t *sm_out, unsigned char *name, unsigned char *pci) {
    struct session *s = calloc(1, sizeof(*s));
    if (s == NULL) return ALLOCATION;
    int result = UNAVAILABLE;
    s->lib = dlopen("libcuda.so.1", RTLD_LOCAL | RTLD_NOW);
    if (!s->lib || resolve(s) != OK || s->init(0) != CUDA_SUCCESS) goto fail;
    CUdevice device;
    int major, minor;
    size_t bytes;
    if (s->device(&device, ordinal) != CUDA_SUCCESS
        || s->attr(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS
        || s->attr(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS
        || s->pci((char *)pci, 32, device) != CUDA_SUCCESS
        || s->total(&bytes, device) != CUDA_SUCCESS
        || s->name((char *)name, 256, device) != CUDA_SUCCESS) goto fail;
    if (major != OBORO_TARGET_SM_MAJOR || minor != OBORO_TARGET_SM_MINOR) { result = ARCH; goto fail; }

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
        && checked_function(s, &s->dot, "oboro_dot_m31_sm90")
        && checked_function(s, &s->leaves, "oboro_sha512_leaves_sm90")
        && checked_function(s, &s->parents, "oboro_sha512_parents_sm90")
        && checked_function(s, &s->circle_local, "oboro_circle_local_sm90")
        && checked_function(s, &s->circle_stage, "oboro_circle_stage_sm90")
        && checked_function(s, &s->circle_reverse, "oboro_circle_reverse_sm90")
        && checked_function(s, &s->lift, "oboro_source_lift_sm90")
        && checked_function(s, &s->lift_m31, "oboro_source_lift_m31_sm90")
        && checked_function(s, &s->gather, "oboro_source_gather_sm90")
        && checked_function(s, &s->gemm, "oboro_gemm_sm90")
        && checked_function(s, &s->diagonal_add, "oboro_diagonal_add_sm90")
        && checked_function(s, &s->diagonal_narrow, "oboro_diagonal_narrow_sm90")) result = OK;
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    if (result != OK) goto fail;
    *handle = s;
    *total = bytes;
    *sm_out = (uint32_t)(major * 10 + minor);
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
};

static unsigned grid(uint64_t blocks) {
    // All Circle kernels use grid strides, including the block-per-tile ones.
    return blocks < 65535 ? (unsigned)blocks : 65535u;
}

static CUresult launch(struct session *s, CUfunction kernel, unsigned blocks, unsigned threads, void **args) {
    return s->launch(kernel, blocks, 1, 1, threads, 1, 1, 0, NULL, args, NULL);
}

// Work and twiddles stay resident. The context's single default stream orders
// the coalesced reversal, SMEM tiles, and all dependent global stages.
// When pre_reversed is nonzero (for forward source/witness lifts with log_n > 13),
// data is already in bit-reversed order and oboro_circle_reverse_sm90 is skipped.
static CUresult circle(struct session *s, CUdeviceptr data, CUdeviceptr tw,
                       uint32_t log_n, uint32_t rows, uint32_t inverse,
                       int pre_reversed, uint32_t zero_tail_log) {
    const uint32_t n = 1u << log_n;
    void *local[] = { &data, &tw, &log_n, &rows, &inverse, &zero_tail_log };
    if (log_n <= 13) return launch(s, s->circle_local, grid(rows), 256, local);
    const uint64_t words = (uint64_t)rows * n;
    void *reverse[] = { &data, &log_n, &rows };
    const unsigned transpose_grid = grid(words / 1024);
    const unsigned local_grid = grid(words / 8192);
    // Each lane in a large stage handles a pair of mirrored butterflies.
    const unsigned stage_grid = grid((words / 4 + 255) / 256);
    CUresult rc;
    if (!inverse) {
        if (!pre_reversed) {
            rc = launch(s, s->circle_reverse, transpose_grid, 256, reverse);
            if (rc != CUDA_SUCCESS) return rc;
        }
        rc = launch(s, s->circle_local, local_grid, 256, local);
        if (rc != CUDA_SUCCESS) return rc;
    }
    uint32_t half = inverse ? n / 2 : 8192;
    void *stage[] = { &data, &tw, &log_n, &rows, &half, &inverse };
    while (half >= 8192 && half < n) {
        rc = launch(s, s->circle_stage, stage_grid, 256, stage);
        if (rc != CUDA_SUCCESS) return rc;
        half = inverse ? half / 2 : half * 2;
    }
    if (inverse) {
        rc = launch(s, s->circle_local, local_grid, 256, local);
        if (rc != CUDA_SUCCESS) return rc;
        return launch(s, s->circle_reverse, transpose_grid, 256, reverse);
    }
    return CUDA_SUCCESS;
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
static CUresult dispatch(struct session *s, uint32_t op, CUdeviceptr b[5], const size_t sizes[5],
                         uint32_t x, uint32_t y, uint32_t z, uint64_t first_index) {
    switch (op) {
    case DIAGONALS: {
        // x = K, y = weight rows per plane, z = lanes including the final ones lane.
        // first_index holds the K stride (bits 0-31), the plane count (32-39) and
        // log2 of the rows between planes (40-47): plane d starts d * stride << that
        // many bytes into b[1]. b[3] holds z - 1 cell bases, then z - 1 pitches.
        // b[4] = raw products [z][y], then i64 cells. b[2] = i32 cells and one
        // trailing count of cells outside i32.
        const uint64_t stride = first_index & 0xffffffffu, planes = (first_index >> 32) & 0xff;
        const uint64_t padded = 1ull << ((first_index >> 40) & 0xff);
        const uint64_t count = sizes[2] / sizeof(int32_t) - 1;
        const uint64_t raw_bytes = ((uint64_t)z * y * sizeof(int32_t) + 7) / 8 * 8;
        CUdeviceptr raw = b[4], cells = b[4] + raw_bytes;
        CUdeviceptr base = b[3], pitch = b[3] + (uint64_t)(z - 1) * sizeof(uint64_t);
        CUresult rc = s->clear(cells, 0, count * sizeof(int64_t));
        if (rc == CUDA_SUCCESS) rc = s->clear(b[2], 0, sizes[2]);
        for (uint32_t d = 0; rc == CUDA_SUCCESS && d < planes; ++d) {
            rc = gemm(s, b[0], b[1] + d * stride * padded, raw, x, y, z, stride);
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
    case GEMV:
        if (b[4]) {
            void *pack[] = { &b[0], &b[4], &x, &z };
            CUresult rc = launch(s, s->pack_challenge, 1 + (x - 1) / 32, 128, pack);
            if (rc != CUDA_SUCCESS) return rc;
            void *args[] = { &b[4], &b[1], &b[2], &x, &y, &z };
            return launch(s, s->gemv_packed, 1 + (y - 1) / 64, 128, args);
        }
        // fall through
    case DOT: {
        void *args[] = { &b[0], &b[1], &b[2], &x, &y, &z };
        return launch(s, op == GEMV ? s->gemv : s->dot, op == GEMV ? 1 + (y - 1) / 64 : 1, 128, args);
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
        const uint64_t words = (uint64_t)y << x;
        const int is_witness = (op == WITNESS_LEAVES || op == WITNESS_COLUMNS);
        const int is_leaves = (op == SOURCE_LEAVES || op == WITNESS_LEAVES);
        const unsigned lift_grid = x > 13 ? grid(words / 1024) : grid((words + 255) / 256);
        void *lift[] = { &b[0], &b[4], &x, &z, &y };
        CUresult rc = launch(s, is_witness ? s->lift_m31 : s->lift, lift_grid, 256, lift);
        if (rc != CUDA_SUCCESS) return rc;
        const uint32_t n = 1u << x;
        uint32_t zero_tail_log = 0;
        if (x >= 2 && z <= (n >> 2)) zero_tail_log = 2;
        else if (z <= (n >> 1)) zero_tail_log = 1;
        rc = circle(s, b[4], b[1], x, y, 0, x > 13, zero_tail_log);
        if (rc != CUDA_SUCCESS) return rc;
        if (is_leaves) {
            // first_index carries the source id. Every leaf of the tree is hashed.
            uint32_t source = (uint32_t)first_index, count = 1u << x;
            uint64_t first = 0, col_stride = 1, row_stride = 1ull << x;
            void *args[] = { &b[4], &b[3], &b[2], &source, &y, &first, &count, &col_stride, &row_stride };
            return launch(s, s->leaves, 1 + (count - 1) / 128, 128, args);
        }
        uint32_t count = (uint32_t)first_index;
        void *args[] = { &b[4], &b[3], &b[2], &x, &y, &count };
        return launch(s, s->gather, grid(((uint64_t)count * y + 255) / 256), 256, args);
    }
    case PARENTS: {
        void *args[] = { &b[0], &b[2], &x };
        return launch(s, s->parents, 1 + (x - 1) / 128, 128, args);
    }
    case CIRCLE:
        return circle(s, b[0], b[1], x, y, z, 0, 0);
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
    return c->s->alloc(c->ptr, c->bytes);
}
static int free_buffer(void *arg) {
    struct buffer_change *c = arg;
    return c->s->release(*c->ptr);
}
typedef int (*account_change)(void *, size_t, int, int (*)(void *), void *);

int oboro_hopper_run(void *handle, uint32_t op, const void *a, size_t a_bytes,
                     const void *b, size_t b_bytes, void *out, size_t out_bytes,
                     uint32_t x, uint32_t y, uint32_t z, uint64_t first_index,
                     const void *c, size_t c_bytes, size_t work_bytes,
                     void *ticket, account_change account) {
    struct session *s = handle;
    CUcontext previous;
    if (s->current(&previous) != CUDA_SUCCESS) return LAUNCH;
    if (s->push(s->context) != CUDA_SUCCESS) {
        CUcontext current;
        if (s->current(&current) != CUDA_SUCCESS) return CONTEXT_UNCERTAIN;
        if (current == previous) return LAUNCH;
        if (current != s->context) return CONTEXT_UNCERTAIN;
        return restore(s, previous) == CONTEXT_UNCERTAIN ? CONTEXT_UNCERTAIN : LAUNCH;
    }
    const size_t sizes[] = { a_bytes, b_bytes, op == CIRCLE ? 0 : out_bytes, c_bytes, work_bytes };
    CUdeviceptr buffers[] = { 0, 0, 0, 0, 0 };
    int result = LAUNCH;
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
    if ((a_bytes && s->h2d(buffers[0], a, a_bytes) != CUDA_SUCCESS)
        || (b_bytes && s->h2d(buffers[1], b, b_bytes) != CUDA_SUCCESS)
        || (c_bytes && s->h2d(buffers[3], c, c_bytes) != CUDA_SUCCESS)) goto cleanup;

    if (dispatch(s, op, buffers, sizes, x, y, z, first_index) != CUDA_SUCCESS
        || s->sync() != CUDA_SUCCESS
        || s->d2h(out, buffers[op == CIRCLE ? 0 : 2], out_bytes) != CUDA_SUCCESS) goto cleanup;
    result = OK;
cleanup:
    // The Rust result is released only after all live temporary buffers
    // are erased and freed. A hard device error retires this handle.
    for (unsigned i = 0; i < 5; ++i) {
        if (buffers[i] && s->clear(buffers[i], 0, sizes[i]) != CUDA_SUCCESS) result = LAUNCH;
    }
    if (s->sync() != CUDA_SUCCESS) result = LAUNCH;
    for (unsigned i = 0; i < 5; ++i) {
        struct buffer_change change = { s, &buffers[i], sizes[i] };
        if (buffers[i] && account(ticket, sizes[i], 1, free_buffer, &change) != CUDA_SUCCESS) result = LAUNCH;
    }
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    return result;
}

#include "direct_io.h"
