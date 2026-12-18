// Standalone Windows Q4P16 stream dispatcher through the public HRX C ABI.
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
                    const Bytes &input, size_t output_bytes, const char *output_path) {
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
    bo[2].allocate(stream, output_bytes);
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
    std::memset(bo[2].ptr, 0xa5, bo[2].bytes);
    bo[2].flush();
    const auto t = std::chrono::steady_clock::now();
    check(hrx_stream_dispatch(stream, exe, ordinal, &cfg, nullptr, 0, refs.data(),
        refs.size(), HRX_DISPATCH_FLAG_NONE), "dispatch");
    check(hrx_stream_synchronize(stream), "synchronize");
    const auto end = std::chrono::steady_clock::now();
    bo[2].invalidate();
    Bytes result(output_bytes);
    std::memcpy(result.data(), bo[2].ptr, output_bytes);
    for (size_t off = 0; off < output_bytes; off += 4) {
        int32_t value;
        std::memcpy(&value, result.data()+off, 4);
        if (value < -122880 || value > 122880)
            throw std::runtime_error("invalid or unwritten group dot");
    }
    for (auto &buf : bo) buf.release();
    hrx_executable_release(exe);
    if (std::filesystem::exists(output_path)) throw std::runtime_error("output already exists");
    std::ofstream output(output_path, std::ios::binary | std::ios::out);
    if (!output.write(reinterpret_cast<const char *>(result.data()), result.size()))
        throw std::runtime_error("output write failed");
    output.close();
    if (!output) throw std::runtime_error("output close failed");
    std::cout << "{\"status\":\"passed\",\"backend\":\"libhrx_requested\",\"output_bytes\":" << output_bytes
              << ",\"dispatch_wait_ns\":"
              << std::chrono::duration_cast<std::chrono::nanoseconds>(end-t).count() << "}\n";
}

int main(int argc, char **argv) {
    if (argc != 8 || (std::string(argv[1]) != "--check" &&
                      std::string(argv[1]) != "--allow-device-execution")) {
        std::cerr << "usage: dg-win-stream --check|--allow-device-execution rounds xclbin insts weights activation output\n";
        return 2;
    }
    try {
        const std::string rounds(argv[2]);
        size_t slots = rounds == "8" ? 32 : rounds == "32" ? 128 : rounds == "280" ? 1120 : 0;
        if (!slots) throw std::runtime_error("unsupported stream length");
        const auto x = read_bytes(argv[3], 8*1024*1024), i = read_bytes(argv[4], 1024*1024);
        const auto w = read_bytes(argv[5], slots*16384), act = read_bytes(argv[6], 2048);
        if (x.size() < 8 || std::memcmp(x.data(), "xclbin2\0", 8) || i.size()%4 ||
            w.size()!=slots*16384 || act.size()!=2048 || std::filesystem::exists(argv[7]))
            throw std::runtime_error("artifact or packet shape mismatch");
        if (std::string(argv[1]) == "--check") {
            std::cout << "{\"status\":\"passed\",\"backend\":\"offline_packet_check\"}\n";
            return 0;
        }
        execute(x, i, w, act, slots*2048, argv[7]);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "HRX stream qualification failed: " << e.what() << std::endl;
        std::_Exit(1);
    }
}
