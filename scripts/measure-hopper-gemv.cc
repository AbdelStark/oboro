// Standalone diagnostic for the shipped sm_90a GEMV. Build with the CUDA
// headers and -lcuda. Pass the oboro-hopper.fatbin produced by the native
// oboro-cuda-sys build. CUDA event intervals include packing and GEMV.
// --counter-sample runs the same warmup followed by one contraction for an
// external profiler. See docs/measurements/h100-nvl-split-gemv.json.
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr uint32_t rows = 2048, cols = 131072, limbs = 12, prime = 2147483647;
constexpr unsigned warmup = 32, samples = 21, batch = 8;

void checked(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        std::fprintf(stderr, "CUDA %d: %s\n", static_cast<int>(status), message ? message : "unknown");
        std::exit(1);
    }
}

uint64_t mix(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

// Direct signed integer contraction without byte splitting. Even the maximum
// 2048 * 128 * (p-1) is below 2^50, so int64_t is exact throughout.
std::vector<uint32_t> reference(const std::vector<uint32_t>& x, const std::vector<int8_t>& w) {
    std::vector<uint32_t> expected(size_t{cols} * limbs);
    std::vector<int64_t> sum(cols);
    for (unsigned d = 0; d < limbs; ++d) {
        std::fill(sum.begin(), sum.end(), 0);
        for (unsigned k = 0; k < rows; ++k) {
            const int64_t factor = x[k * limbs + d];
            const int8_t* row = w.data() + size_t{k} * cols;
            for (unsigned c = 0; c < cols; ++c) sum[c] += factor * row[c];
        }
        for (unsigned c = 0; c < cols; ++c) {
            const int64_t value = sum[c] % prime;
            expected[c * limbs + d] = static_cast<uint32_t>(value < 0 ? value + prime : value);
        }
    }
    return expected;
}

int attribute(CUdevice dev, CUdevice_attribute key) {
    int value;
    checked(cuDeviceGetAttribute(&value, key, dev));
    return value;
}
} // namespace

int main(int argc, char** argv) {
    const bool profiling = argc == 3 && std::strcmp(argv[2], "--counter-sample") == 0;
    const bool raw = argc == 3 && std::strcmp(argv[2], "--raw-challenge") == 0;
    if (argc != 2 && !profiling && !raw) {
        std::fprintf(stderr, "usage: measure-hopper-gemv FATBIN [--counter-sample|--raw-challenge]\n");
        return 2;
    }
    checked(cuInit(0));
    CUdevice dev;
    checked(cuDeviceGet(&dev, 0));
    char name[256], bus[32];
    size_t total_bytes;
    int driver_version;
    checked(cuDeviceGetName(name, sizeof(name), dev));
    checked(cuDeviceGetPCIBusId(bus, sizeof(bus), dev));
    checked(cuDeviceTotalMem(&total_bytes, dev));
    checked(cuDriverGetVersion(&driver_version));
    const int cache = attribute(dev, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
    const bool supported = std::strcmp(name, "NVIDIA H100 NVL") == 0
                        || std::strcmp(name, "NVIDIA H200") == 0;
    if (!supported || size_t{rows} * cols <= static_cast<size_t>(cache)) {
        std::fprintf(stderr, "expected H100 NVL or H200 with L2 smaller than the weight matrix\n");
        return 1;
    }

    std::vector<uint32_t> x(rows * limbs);
    std::vector<int8_t> weights(size_t{rows} * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = mix(UINT64_C(0x1234500000000000) + i) % prime;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<int>(mix(i) >> 56) - 128;
    const auto expected = reference(x, weights);
    std::vector<uint32_t> actual(expected.size());

    CUcontext context;
    CUmodule module;
    CUfunction kernel, pack;
    checked(cuCtxCreate_v2(&context, 0, dev));
    checked(cuModuleLoad(&module, argv[1]));
    checked(cuModuleGetFunction(&kernel, module, raw ? "oboro_gemv_sm90" : "oboro_gemv_packed_sm90"));
    CUdeviceptr dx, dw, dy, packed = 0;
    constexpr unsigned tiles = (rows + 31) / 32;
    if (!raw) {
        checked(cuModuleGetFunction(&pack, module, "oboro_pack_challenge_sm90"));
        checked(cuMemAlloc(&packed, tiles * 2048));
    }
    checked(cuMemAlloc(&dx, 4 * x.size()));
    checked(cuMemAlloc(&dw, weights.size()));
    checked(cuMemAlloc(&dy, 4 * actual.size()));
    checked(cuMemcpyHtoD(dx, x.data(), 4 * x.size()));
    checked(cuMemcpyHtoD(dw, weights.data(), weights.size()));
    checked(cuMemsetD32(dy, UINT32_MAX, actual.size()));
    uint32_t k = rows, c = cols, n = limbs;
    void* pack_args[] = {&dx, &packed, &k, &n};
    void* args[] = {raw ? &dx : &packed, &dw, &dy, &k, &c, &n};
    auto launch = [&]() {
        if (!raw) checked(cuLaunchKernel(pack, tiles, 1, 1, 128, 1, 1, 0, nullptr, pack_args, nullptr));
        checked(cuLaunchKernel(kernel, cols / 64, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
    };
    CUevent begin, end;
    checked(cuEventCreate(&begin, CU_EVENT_DEFAULT));
    checked(cuEventCreate(&end, CU_EVENT_DEFAULT));
    for (unsigned i = 0; i < warmup; ++i) launch();
    checked(cuCtxSynchronize());
    std::vector<double> elapsed;
    if (profiling) {
        launch();
        checked(cuCtxSynchronize());
    } else {
        for (unsigned i = 0; i < samples; ++i) {
            checked(cuEventRecord(begin, nullptr));
            for (unsigned j = 0; j < batch; ++j) launch();
            checked(cuEventRecord(end, nullptr));
            checked(cuEventSynchronize(end));
            float ms;
            checked(cuEventElapsedTime(&ms, begin, end));
            elapsed.push_back(static_cast<double>(ms) / batch);
        }
    }
    checked(cuMemcpyDtoH(actual.data(), dy, 4 * actual.size()));
    if (actual != expected) {
        const auto m = std::mismatch(actual.begin(), actual.end(), expected.begin());
        std::fprintf(stderr, "mismatch at %zu: got %u expected %u\n",
                     static_cast<size_t>(m.first - actual.begin()), *m.first, *m.second);
        return 1;
    }
    checked(cuEventDestroy(begin));
    checked(cuEventDestroy(end));
    if (!raw) checked(cuMemFree(packed));
    checked(cuMemFree(dx));
    checked(cuMemFree(dw));
    checked(cuMemFree(dy));
    checked(cuModuleUnload(module));
    checked(cuCtxDestroy(context));
    std::printf("{\"challenge_packing_kernel_included\":%s,", raw ? "false" : "true");
    std::printf("\"device\":\"%s\",\"pci\":\"%s\",\"driver_api_version\":%d,"
                "\"device_memory_bytes\":%zu,\"l2_bytes\":%d,\"driver_sm_clock_khz\":%d,"
                "\"driver_memory_clock_khz\":%d,\"memory_bus_bits\":%d,\"multiprocessors\":%d,"
                "\"verified_output_words\":%zu,\"warmup_launches\":%u,\"launches_per_sample\":%u,"
                "\"sample_mean_kernel_ms\":[", name, bus, driver_version, total_bytes, cache,
                attribute(dev, CU_DEVICE_ATTRIBUTE_CLOCK_RATE), attribute(dev, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE),
                attribute(dev, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH),
                attribute(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT), actual.size(), warmup, profiling ? 1u : batch);
    for (size_t i = 0; i < elapsed.size(); ++i) std::printf("%s%.9f", i ? "," : "", elapsed[i]);
    std::puts("]}");
}
