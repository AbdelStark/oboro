// Private Linux CUDA Driver bridge. All sizes and scalar types are fixed by
// the checked Rust entrypoints. No host buffers or borrowed names are retained.
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>

// Resolve stable versioned driver ABI names. ctx_create and sync explicitly
// select signatures that predate cuCtxCreate_v4 and cuCtxSynchronize_v2.
struct session {
    void *lib;
    CUcontext context;
    CUmodule module;
    CUfunction gemv, dot;
    __typeof__(&cuInit) init;
    __typeof__(&cuDeviceGet) device;
    __typeof__(&cuDeviceGetAttribute) attr;
    __typeof__(&cuDeviceGetName) name;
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
    __typeof__(&cuMemcpyHtoD) h2d;
    __typeof__(&cuMemcpyDtoH) d2h;
    __typeof__(&cuMemsetD8) clear;
    __typeof__(&cuLaunchKernel) launch;
    CUresult (CUDAAPI *sync)(void);
};

enum { OK, UNAVAILABLE, ARCH, IMAGE, ALLOCATION, LAUNCH, CONTEXT_UNCERTAIN };

void oboro_hopper_close(void *handle) {
    struct session *s = handle;
    if (s == NULL) return;
    if (s->context != NULL) s->destroy(s->context);  // releases private module and allocations
    if (s->lib != NULL) dlclose(s->lib);
    free(s);
}

static int resolve(struct session *s) {
#define GET(field, symbol) do { s->field = dlsym(s->lib, symbol); if (!s->field) return UNAVAILABLE; } while (0)
    GET(init, "cuInit");
    GET(device, "cuDeviceGet");
    GET(attr, "cuDeviceGetAttribute");
    GET(name, "cuDeviceGetName");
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

int oboro_hopper_open(int ordinal, const unsigned char *image, void **handle, uint64_t *total, unsigned char *name) {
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
        || s->total(&bytes, device) != CUDA_SUCCESS
        || s->name((char *)name, 256, device) != CUDA_SUCCESS) goto fail;
    if (major != 9 || minor != 0) { result = ARCH; goto fail; }

    CUcontext previous, context;
    if (s->current(&previous) != CUDA_SUCCESS) goto fail;
    CUresult created = s->ctx_create(&context, 0, device);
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
        && checked_function(s, &s->dot, "oboro_dot_m31_sm90")) result = OK;
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    if (result != OK) goto fail;
    *handle = s;
    *total = bytes;
    return OK;
fail:
    oboro_hopper_close(s);
    return result;
}

int oboro_hopper_run(void *handle, uint32_t op, const uint32_t *a, size_t a_bytes,
                     const void *b, size_t b_bytes, uint32_t *out, size_t out_bytes,
                     uint32_t k, uint32_t cols, uint32_t degree) {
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
    const size_t sizes[] = { a_bytes, b_bytes, out_bytes };
    CUdeviceptr buffers[] = { 0, 0, 0 };
    int result = LAUNCH;
    for (unsigned i = 0; i < 3; ++i) {
        CUdeviceptr buffer;
        CUresult allocated = s->alloc(&buffer, sizes[i]);
        if (allocated != CUDA_SUCCESS) {
            result = allocated == CUDA_ERROR_OUT_OF_MEMORY ? ALLOCATION : LAUNCH;
            goto cleanup;
        }
        buffers[i] = buffer;
    }
    if (s->h2d(buffers[0], a, a_bytes) != CUDA_SUCCESS
        || s->h2d(buffers[1], b, b_bytes) != CUDA_SUCCESS) goto cleanup;

    // Dot consumes the first four arguments; GEMV also reads cols and degree.
    void *arguments[] = { &buffers[0], &buffers[1], &buffers[2], &k, &cols, &degree };
    unsigned blocks = op == 0 ? 1 + (cols - 1) / 64 : 1;
    CUfunction function = op == 0 ? s->gemv : s->dot;
    if (s->launch(function, blocks, 1, 1, 128, 1, 1, 0, NULL, arguments, NULL) != CUDA_SUCCESS
        || s->sync() != CUDA_SUCCESS || s->d2h(out, buffers[2], out_bytes) != CUDA_SUCCESS) goto cleanup;
    result = OK;
cleanup:
    // The Rust result is released only after all three live temporary buffers
    // are erased and freed. A hard device error retires this handle.
    for (unsigned i = 0; i < 3; ++i) {
        if (buffers[i] && s->clear(buffers[i], 0, sizes[i]) != CUDA_SUCCESS) result = LAUNCH;
    }
    if (s->sync() != CUDA_SUCCESS) result = LAUNCH;
    for (unsigned i = 0; i < 3; ++i) {
        if (buffers[i] && s->release(buffers[i]) != CUDA_SUCCESS) result = LAUNCH;
    }
    int restored = restore(s, previous);
    if (restored != OK) result = restored;
    return result;
}
