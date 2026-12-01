// Single-process persistent projection context for isolated Windows qualification.
// No Python, XRT, or device access in --check mode. The guarded Python
// harness authenticates the local compile receipt before launching this CLI.
#include "hrx_amdxdna.h"
#include "hrx_runtime.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;

static Bytes read_bytes(const std::filesystem::path &path, size_t maximum) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open input");
    auto n = f.tellg();
    if (n <= 0 || static_cast<uint64_t>(n) > maximum)
        throw std::runtime_error("invalid input size");
    Bytes b(static_cast<size_t>(n));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(b.data()), n))
        throw std::runtime_error("short read");
    return b;
}

static void check(hrx_status_t s, const char *what) {
    if (!hrx_status_is_ok(s)) {
        const int code = hrx_status_code(s);
        hrx_status_ignore(s);
        throw std::runtime_error(std::string(what) + " status " + std::to_string(code));
    }
}

struct Buffer {
    hrx_buffer_t handle = nullptr;
    void *ptr = nullptr;
    size_t bytes = 0;

    void allocate(hrx_stream_t stream, size_t n) {
        bytes = n;
        check(hrx_buffer_allocate(stream, n, HRX_MEMORY_TYPE_HOST_VISIBLE |
            HRX_MEMORY_TYPE_HOST_CACHED | HRX_MEMORY_TYPE_DEVICE_VISIBLE,
            HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_PERSISTENT, &handle), "allocate");
        check(hrx_buffer_map_with_mode(handle, HRX_MAPPING_MODE_PERSISTENT,
            HRX_MAP_READ | HRX_MAP_WRITE, 0, n, &ptr), "map");
        if (!ptr) throw std::runtime_error("null mapping");
    }
    void flush() { check(hrx_buffer_flush_range(handle, 0, bytes), "flush"); }
    void invalidate() { check(hrx_buffer_invalidate_range(handle, 0, bytes), "invalidate"); }
    void release() { if (handle) hrx_buffer_release(handle); handle = nullptr; }
};



using Clock = std::chrono::steady_clock;
static int64_t ns(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count();
}

struct Context {
    hrx_device_t dev = nullptr;
    hrx_stream_t stream = nullptr;
    hrx_executable_t exe = nullptr;
    uint32_t ordinal = 0;
    std::array<Buffer,3> bo;
    std::array<hrx_buffer_ref_t,3> refs{};
    hrx_dispatch_config_t cfg{};
    unsigned calls = 0;
    unsigned max_calls = 0;
    int64_t setup_ns = 0;
};

// The disposable child owns this context. No retry after any runtime error.
// Never reuse a context after close, nor open two contexts in one child.
static Context *active = nullptr;
static bool used = false;

static void fatal(const std::exception &e) {
    std::cerr << "persistent HRX failed: " << e.what() << std::endl;
    std::_Exit(1);
}

extern "C" __declspec(dllexport) void *dg_persist_open(
        const char *xclbin_path, const char *insts_path, unsigned rounds, unsigned max_calls,
        int64_t *setup_ns) {
    if (used || !xclbin_path || !insts_path || !setup_ns ||
            (rounds != 32 && rounds != 280) || max_calls < 1 || max_calls > 5) return nullptr;
    used = true;
    try {
        const auto xclbin = read_bytes(xclbin_path, 8*1024*1024);
        const auto insts = read_bytes(insts_path, 1024*1024);
        if (xclbin.size() < 8 || std::memcmp(xclbin.data(), "xclbin2\0", 8) || insts.size()%4)
            throw std::runtime_error("invalid compiled artifact");
        const auto start = Clock::now();
    hrx_device_t dev = nullptr;
    hrx_stream_t stream = nullptr;
#ifdef _WIN32
    const char *driver = std::getenv("HRX_GPU_DRIVER");
    if (!driver || std::string(driver) != "amdxdna")
        throw std::runtime_error("require explicit HRX_GPU_DRIVER=amdxdna");
#endif
    check(hrx_gpu_initialize(0), "initialize");
#ifdef _WIN32
    int count = 0;
    check(hrx_gpu_device_count(&count), "device_count");
    if (count != 1) throw std::runtime_error("expected exactly one HRX XDNA accelerator");
#endif
    check(hrx_gpu_device_get(0, &dev), "device_get");
    check(hrx_stream_create(dev, 0, &stream), "stream_create");

    const char name[] = "MLIR_AIE";
    hrx_amdxdna_executable_run_t run{};
    run.record_length = sizeof(run);
    run.abi_version = HRX_AMDXDNA_EXECUTABLE_RUN_ABI_VERSION_0;
    run.transaction.data = insts.data();
    run.transaction.data_length = insts.size();
    hrx_amdxdna_executable_entry_point_t entry{};
    entry.record_length = sizeof(entry);
    entry.abi_version = HRX_AMDXDNA_EXECUTABLE_ENTRY_POINT_ABI_VERSION_0;
    entry.name.data = name;
    entry.name.size = sizeof(name)-1;
    entry.context_mode = HRX_AMDXDNA_CONTEXT_MODE_CREATE;
    entry.runs = &run;
    entry.run_count = 1;
    hrx_const_byte_span_t span{};
    span.data = xclbin.data();
    span.data_length = xclbin.size();
    hrx_amdxdna_executable_create_params_t params{};
    params.record_length = sizeof(params);
    params.abi_version = HRX_AMDXDNA_EXECUTABLE_CREATE_PARAMS_ABI_VERSION_0;
    params.xclbins = &span;
    params.xclbin_count = 1;
    params.entry_points = &entry;
    params.entry_point_count = 1;
    hrx_executable_t exe = nullptr;
    uint32_t ordinal = 0;
    check(hrx_amdxdna_executable_create(dev, &params, &exe), "executable_create");
    check(hrx_executable_lookup_export_by_name(exe, name, &ordinal), "lookup_export");



        // On failure deliberately exit the child; no cleanup of in-flight buffers.
        auto *ctx = new Context;
        ctx->dev = dev;
        ctx->stream = stream;
        ctx->exe = exe;
        ctx->ordinal = ordinal;
        ctx->max_calls = max_calls;
        size_t slots = 4 * rounds;
        ctx->bo[0].allocate(stream, slots*16384);
        ctx->bo[1].allocate(stream, 2048);
        ctx->bo[2].allocate(stream, slots*2048);
        for (size_t i = 0; i < 3; ++i) {
            ctx->refs[i].buffer = ctx->bo[i].handle;
            ctx->refs[i].offset = 0;
            ctx->refs[i].length = ctx->bo[i].bytes;
            ctx->cfg.workgroup_count[i] = 1;
            ctx->cfg.workgroup_size[i] = 1;
        }
        ctx->setup_ns = ns(start, Clock::now());
        *setup_ns = ctx->setup_ns;
        active = ctx;
        return ctx;
    } catch (const std::exception &e) { fatal(e); }
    return nullptr;
}

extern "C" __declspec(dllexport) int dg_persist_dispatch(
        void *handle, const uint8_t *weights, size_t weight_bytes,
        const int8_t *act, size_t act_bytes, int32_t *out, size_t out_words,
        int64_t *times, size_t time_count) {
    auto *ctx = static_cast<Context *>(handle);
    if (!ctx || ctx != active || !weights || !act || !out || !times || time_count != 4 ||
            ctx->calls >= ctx->max_calls || weight_bytes != ctx->bo[0].bytes ||
            act_bytes != ctx->bo[1].bytes || out_words != ctx->bo[2].bytes/4) return -1;
    try {
        ++ctx->calls;
        const auto start = Clock::now();
        // Always update weights here: successive K chunks carry different matrices.
        std::memcpy(ctx->bo[0].ptr, weights, weight_bytes);
        ctx->bo[0].flush();
        std::memcpy(ctx->bo[1].ptr, act, act_bytes);
        ctx->bo[1].flush();
        std::memset(ctx->bo[2].ptr, 0xa5, ctx->bo[2].bytes);
        ctx->bo[2].flush();
        const auto submit = Clock::now();
        check(hrx_stream_dispatch(ctx->stream, ctx->exe, ctx->ordinal, &ctx->cfg, nullptr, 0,
            ctx->refs.data(), ctx->refs.size(), HRX_DISPATCH_FLAG_NONE), "dispatch");
        check(hrx_stream_synchronize(ctx->stream), "synchronize");
        const auto end = Clock::now();
        ctx->bo[2].invalidate();
        std::memcpy(out, ctx->bo[2].ptr, ctx->bo[2].bytes);
        for (size_t j = 0; j < out_words; ++j) {
            if (out[j] < -122880 || out[j] > 122880)
                throw std::runtime_error("invalid group dot or unwritten output");
        }
        const auto read = Clock::now();
        times[0] = ns(start, submit);
        times[1] = ns(submit, end);
        times[2] = ns(end, read);
        times[3] = ns(start, read);
        return 0;
    } catch (const std::exception &e) { fatal(e); }
    return -1;
}

extern "C" __declspec(dllexport) int dg_persist_close(void *handle) {
    auto *ctx = static_cast<Context *>(handle);
    if (!ctx || ctx != active) return -1;
    // Called only after synchronized successful dispatches. Process owns stream/device.
    for (auto &buf : ctx->bo) buf.release();
    hrx_executable_release(ctx->exe);
    active = nullptr;
    delete ctx;
    return 0;
}
