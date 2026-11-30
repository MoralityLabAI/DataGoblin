// Standalone host-side HRX dispatch through the public C ABI.
// No Python, XRT, or device access in --check mode. The guarded Python
// harness authenticates the local compile receipt before launching this CLI.
#include "hrx_amdxdna.h"
#include "hrx_runtime.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;

static Bytes read_bytes(const char *path, size_t maximum) {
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

static void execute(const Bytes &xclbin, const Bytes &insts, const Bytes &weights,
                    const Bytes &input, const Bytes &expected, unsigned repeats) {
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

    std::array<Buffer, 3> bo;
    bo[0].allocate(stream, weights.size());
    bo[1].allocate(stream, input.size());
    bo[2].allocate(stream, expected.size());
    std::memcpy(bo[0].ptr, weights.data(), weights.size());
    std::memcpy(bo[1].ptr, input.data(), input.size());
    bo[0].flush();
    bo[1].flush();
    std::array<hrx_buffer_ref_t, 3> refs{};
    for (size_t i = 0; i < bo.size(); ++i) {
        refs[i].buffer = bo[i].handle;
        refs[i].offset = 0;
        refs[i].length = bo[i].bytes;
    }
    hrx_dispatch_config_t cfg{};
    for (unsigned i = 0; i < 3; ++i) {
        cfg.workgroup_count[i] = 1;
        cfg.workgroup_size[i] = 1;
    }
    std::vector<int64_t> timings;
    for (unsigned i = 0; i < repeats; ++i) {
        std::memset(bo[2].ptr, 0xa5, bo[2].bytes);
        bo[2].flush();
        const auto t = std::chrono::steady_clock::now();
        check(hrx_stream_dispatch(stream, exe, ordinal, &cfg, nullptr, 0, refs.data(),
            refs.size(), HRX_DISPATCH_FLAG_NONE), "dispatch");
        check(hrx_stream_synchronize(stream), "synchronize");
        const auto end = std::chrono::steady_clock::now();
        bo[2].invalidate();
        if (std::memcmp(bo[2].ptr, expected.data(), expected.size()) != 0)
            throw std::runtime_error("full output packet differs from CPU oracle");
        timings.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end-t).count());
    }
    for (auto &buf : bo) buf.release();
    hrx_executable_release(exe);
    // As with the upstream process-wide example, device/stream lifetime ends at process exit.
    std::cout << "{\"status\":\"passed\",\"backend\":\"libhrx_requested\",\"repeats\":" << repeats
              << ",\"dispatch_wait_ns\":[";
    for (size_t i = 0; i < timings.size(); ++i) std::cout << (i ? "," : "") << timings[i];
    std::cout << "]}\n";
}

int main(int argc, char **argv) {
    if (argc != 9 || (std::string(argv[1]) != "--check" &&
                      std::string(argv[1]) != "--allow-device-execution")) {
        std::cerr << "usage: hrx-native --check|--allow-device-execution design xclbin insts weights input expected repeats\n";
        return 2;
    }
    try {
        const bool dispatch = std::string(argv[1]) == "--allow-device-execution";
        const std::string design(argv[2]);
        const size_t wbytes = design == "tile64" ? 4096 : design == "session256" ? 65536 : 0;
        const size_t pbytes = design == "tile64" ? 512 : design == "session256" ? 4352 : 0;
        if (!wbytes) throw std::runtime_error("unknown design");
        size_t parsed = 0;
        const std::string repeat_arg(argv[8]);
        const auto repeats = std::stoul(repeat_arg, &parsed);
        if (parsed != repeat_arg.size() || repeats < 1 || repeats > 5)
            throw std::runtime_error("invalid repeat count");
        const auto x = read_bytes(argv[3], 8*1024*1024), i = read_bytes(argv[4], 1024*1024);
        const auto w = read_bytes(argv[5], wbytes), p = read_bytes(argv[6], pbytes);
        const auto e = read_bytes(argv[7], pbytes);
        if (x.size() < 8 || std::memcmp(x.data(), "xclbin2\0", 8) || i.size()%4 ||
            w.size()!=wbytes || p.size()!=pbytes || e.size()!=pbytes)
            throw std::runtime_error("artifact or packet shape mismatch");
        if (!dispatch) {
            std::cout << "{\"status\":\"passed\",\"backend\":\"offline_packet_check\"}\n";
            return 0;
        }
        execute(x, i, w, p, e, static_cast<unsigned>(repeats));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "HRX qualification failed: " << e.what() << std::endl;
        // No retries or library cleanup of potentially in-flight buffers after failure.
        // Process exit is not a guarantee of device cancellation.
        std::_Exit(1);
    }
}
