// Bounded repeated-dispatch qualification through the pinned HRX C ABI.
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

struct Fixture {
    unsigned weight_id;
    Bytes activation;
    Bytes expected;
};

static Bytes read_exact(const std::filesystem::path &path, size_t size) {
    auto b = read_bytes(path, size);
    if (b.size() != size) throw std::runtime_error("incorrect fixture length");
    return b;
}

static void execute(const Bytes &xclbin, const Bytes &insts,
                    const std::array<Bytes, 2> &weights, const std::vector<Fixture> &fixtures,
                    size_t output_bytes) {
    const auto begin = Clock::now();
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
    bo[0].allocate(stream, weights[0].size());
    bo[1].allocate(stream, fixtures[0].activation.size());
    bo[2].allocate(stream, output_bytes);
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
    const auto ready = Clock::now();
    int current_weight = -1;
    unsigned reloads = 0;
    unsigned index = 0;
    for (const auto &fixture : fixtures) {
        const auto start = Clock::now();
        bool reload = current_weight != static_cast<int>(fixture.weight_id);
        if (reload) {
            std::memcpy(bo[0].ptr, weights[fixture.weight_id].data(), bo[0].bytes);
            bo[0].flush();
            current_weight = static_cast<int>(fixture.weight_id);
            ++reloads;
        }
        std::memcpy(bo[1].ptr, fixture.activation.data(), bo[1].bytes);
        bo[1].flush();
        std::memset(bo[2].ptr, 0xa5, bo[2].bytes);
        bo[2].flush();
        const auto submit = Clock::now();
        check(hrx_stream_dispatch(stream, exe, ordinal, &cfg, nullptr, 0, refs.data(),
            refs.size(), HRX_DISPATCH_FLAG_NONE), "dispatch");
        check(hrx_stream_synchronize(stream), "synchronize");
        const auto complete = Clock::now();
        bo[2].invalidate();
        const auto readback = Clock::now();
        // Every word, including padded lanes, must be overwritten and correct.
        if (std::memcmp(bo[2].ptr, fixture.expected.data(), output_bytes) != 0)
            throw std::runtime_error("repeated dispatch parity failed at case " + std::to_string(index));
        const auto verified = Clock::now();
        std::cout << "{\"case\":" << index << ",\"weight_id\":" << fixture.weight_id
                  << ",\"weight_reload\":" << (reload ? "true" : "false")
                  << ",\"prepare_ns\":" << ns(start, submit)
                  << ",\"dispatch_wait_ns\":" << ns(submit, complete)
                  << ",\"readback_ns\":" << ns(complete, readback)
                  << ",\"verify_ns\":" << ns(readback, verified)
                  << ",\"total_ns\":" << ns(start, verified)
                  << ",\"bitwise_mismatches\":0}" << std::endl;
        ++index;
    }
    for (auto &buf : bo) buf.release();
    hrx_executable_release(exe);
    std::cout << "{\"status\":\"passed\",\"backend\":\"libhrx_requested\","
              << "\"setup_ns\":" << ns(begin, ready) << ",\"cases\":" << index
              << ",\"weight_reloads\":" << reloads << ",\"logical_group_dots\":"
              << (output_bytes/4)*index << "}" << std::endl;
}

int main(int argc, char **argv) {
    if (argc != 6 || (std::string(argv[1]) != "--check" &&
                      std::string(argv[1]) != "--allow-device-execution")) {
        std::cerr << "usage: dg-win-repeat --check|--allow-device-execution rounds xclbin insts fixture_dir\n";
        return 2;
    }
    try {
        const std::string rounds(argv[2]);
        size_t slots = rounds == "8" ? 32 : rounds == "32" ? 128 : rounds == "280" ? 1120 : 0;
        if (!slots) throw std::runtime_error("unsupported stream length");
        const auto x = read_bytes(argv[3], 8*1024*1024), i = read_bytes(argv[4], 1024*1024);
        if (x.size() < 8 || std::memcmp(x.data(), "xclbin2\0", 8) || i.size()%4)
            throw std::runtime_error("artifact shape mismatch");
        const std::filesystem::path folder(argv[5]);
        const size_t wbytes = slots*16384, obytes = slots*2048;
        const std::array<Bytes, 2> weights = {
            read_exact(folder/"w0.bin", wbytes), read_exact(folder/"w1.bin", wbytes)};
        if (weights[0] == weights[1]) throw std::runtime_error("identical weight fixtures");
        const std::array<unsigned, 6> ids = {0, 0, 0, 1, 1, 0};
        std::vector<Fixture> fixtures;
        for (unsigned n = 0; n < ids.size(); ++n) {
            const unsigned act = n == 5 ? 0 : n;
            fixtures.push_back({ids[n], read_exact(folder/("x"+std::to_string(act)+".bin"), 2048),
                read_exact(folder/("y"+std::to_string(n)+".bin"), obytes)});
        }
        if (fixtures.front().expected != fixtures.back().expected)
            throw std::runtime_error("return-to-original oracle mismatch");
        for (unsigned n = 1; n < fixtures.size(); ++n)
            if (fixtures[n].expected == fixtures[n-1].expected)
                throw std::runtime_error("consecutive oracles must differ");
        if (std::string(argv[1]) == "--check") {
            std::cout << "{\"status\":\"passed\",\"backend\":\"offline_packet_check\",\"cases\":6}" << std::endl;
            return 0;
        }
        execute(x, i, weights, fixtures, obytes);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "HRX repeat qualification failed: " << e.what() << std::endl;
        std::_Exit(1);
    }
}
