// Persistent multi-op Windows AMD NPU2 HRX execution session (NPU-RESIDENT-02..10).
// Supports multiple executables (stream-8/32/280), cached resident weight buffers,
// immutable dispatch descriptors, async chunk batching, HRX graph exec caching,
// double-buffered pipelined reduction, strict FP32 reduction, and full telemetry.

#include "hrx_amdxdna.h"
#include "hrx_runtime.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifdef _WIN32
#define DG_EXPORT __declspec(dllexport)
#else
#define DG_EXPORT __attribute__((visibility("default")))
#endif

extern "C" void dg_q4p16_dots(const uint8_t *, const int8_t *, int32_t *);

// Same ABI as Rust shadow_projection::Request / resident_projection::Request, version 1.
struct Request {
    uint32_t abi_version, struct_bytes, physical, visit, position, op, first_row;
    uint32_t rows, cols, k_pad, full_rows, fused, split_active;
    const uint8_t *weights;
    const uint16_t *scales;
    const int8_t *qx;
    const float *sx, *bx;
};

enum ResidentFlags : uint32_t {
    DG_RES_OPT_WEIGHT_CACHE = 1u << 0,
    DG_RES_OPT_ASYNC_BATCH = 1u << 1,
    DG_RES_OPT_GRAPH_EXEC = 1u << 2,
    DG_RES_OPT_DOUBLE_BUFFER = 1u << 3,
    DG_RES_MODE_OFFLINE_CPU = 1u << 4,
    DG_RES_MODE_PRODUCTION = 1u << 5,
};

enum PolicyMode : uint32_t {
    DG_POLICY_ALL_ENABLED = 0,
    DG_POLICY_LATENCY_AUTO = 1,
    DG_POLICY_HYBRID_MLP = 2,
};

static constexpr int DG_RES_POLICY_SKIP_TO_CPU = 10;

struct ResidentConfig {
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t flags;
    uint32_t max_weight_cache_mb;
    uint32_t policy_mode;
    uint32_t recurrent_depth;
    uint32_t cpu_isa; // 1=scalar, 3=avx512
    uint32_t inject_fault_call;
};

struct ResidentStats {
    uint64_t setup_total_ns;
    uint64_t setup_init_ns;
    uint64_t setup_exe_ns;
    uint64_t setup_alloc_ns;
    uint64_t npu_calls;
    uint64_t offline_calls;
    uint64_t cpu_policy_skips;
    uint64_t cpu_fallbacks;
    uint64_t weight_cache_hits;
    uint64_t weight_cache_misses;
    uint64_t graph_cache_hits;
    uint64_t graph_cache_misses;
    uint64_t buffer_alloc_count;
    uint64_t weight_alloc_bytes;
    uint64_t weight_upload_bytes;
    uint64_t act_upload_bytes;
    uint64_t output_readback_bytes;
    uint64_t packet_ns;
    uint64_t weight_upload_ns;
    uint64_t act_prep_ns;
    uint64_t dispatch_submit_ns;
    uint64_t sync_wait_ns;
    uint64_t readback_ns;
    uint64_t reduce_ns;
    uint64_t calls_by_op[5];
    uint64_t npu_ns_by_op[5];
};

namespace {

using Clock = std::chrono::steady_clock;

int64_t ns_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

int64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

float half_to_f32(uint16_t bits) {
    const unsigned e = (bits >> 10) & 31u, m = bits & 1023u;
    uint32_t f = uint32_t(bits & 0x8000u) << 16;
    if (e == 31) f |= 0x7f800000u | (m << 13);
    else if (e) f |= ((e + 112u) << 23) | (m << 13);
    else if (m) {
        unsigned v = m, exp = 113;
        while (!(v & 1024u)) { v <<= 1; --exp; }
        f |= (exp << 23) | ((v & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

std::vector<uint8_t> read_file_bounded(const std::filesystem::path &path, size_t max_bytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open bundle file: " + path.string());
    const auto n = f.tellg();
    if (n <= 0 || static_cast<uint64_t>(n) > max_bytes)
        throw std::runtime_error("invalid bundle file size: " + path.string());
    std::vector<uint8_t> b(static_cast<size_t>(n));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(b.data()), n))
        throw std::runtime_error("short read: " + path.string());
    return b;
}

void hrx_check(hrx_status_t s, const char *what) {
    if (!hrx_status_is_ok(s)) {
        const int code = hrx_status_code(s);
        hrx_status_ignore(s);
        throw std::runtime_error(std::string(what) + " status " + std::to_string(code));
    }
}

struct MappedBuffer {
    hrx_buffer_t handle = nullptr;
    uint8_t *ptr = nullptr;
    size_t bytes = 0;

    void allocate(hrx_stream_t stream, size_t n) {
        bytes = n;
        hrx_check(hrx_buffer_allocate(
            stream, n,
            HRX_MEMORY_TYPE_HOST_VISIBLE | HRX_MEMORY_TYPE_HOST_CACHED | HRX_MEMORY_TYPE_DEVICE_VISIBLE,
            HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_PERSISTENT,
            &handle), "buffer_allocate");
        void *mapped = nullptr;
        hrx_check(hrx_buffer_map_with_mode(
            handle, HRX_MAPPING_MODE_PERSISTENT, HRX_MAP_READ | HRX_MAP_WRITE, 0, n, &mapped), "buffer_map");
        if (!mapped) throw std::runtime_error("null persistent mapping");
        ptr = static_cast<uint8_t *>(mapped);
    }

    void flush_range(size_t offset, size_t len) const {
        if (len) hrx_check(hrx_buffer_flush_range(handle, offset, len), "flush_range");
    }

    void invalidate_range(size_t offset, size_t len) const {
        if (len) hrx_check(hrx_buffer_invalidate_range(handle, offset, len), "invalidate_range");
    }

    void release() {
        if (handle) {
            hrx_buffer_release(handle);
            handle = nullptr;
        }
        ptr = nullptr;
        bytes = 0;
    }
};

struct ExeSlot {
    unsigned rounds = 0;
    hrx_executable_t exe = nullptr;
    uint32_t ordinal = 0;
};

using WeightKey = std::tuple<uintptr_t, uint32_t, uint32_t, uint32_t, unsigned>;

struct WeightEntry {
    size_t arena_index = 0;
    size_t offset = 0;
    size_t total_bytes = 0;
    size_t chunk_bytes = 0;
    size_t chunks = 0;
    std::vector<hrx_buffer_ref_t> refs;
};

using GraphKey = std::tuple<WeightKey, uint32_t>;

static constexpr size_t kMaxChunks = 8;
static constexpr size_t kMaxSlots = 4 * 280;
static constexpr size_t kMaxChunkWeightBytes = kMaxSlots * 16384; // 18,350,080 B
static constexpr size_t kMaxChunkOutBytes = kMaxSlots * 2048;     // 2,293,760 B
static constexpr size_t kArenaSlabBytes = 32u * 1024u * 1024u;    // 32 MiB slabs

unsigned choose_rounds(uint32_t tiles) {
    if (tiles <= 32) return 8;
    if (tiles <= 256) return 32;
    return 280;
}

bool policy_prefers_cpu(const Request *q, const ResidentConfig &cfg) {
    if (cfg.policy_mode == DG_POLICY_ALL_ENABLED) return false;
    if (cfg.policy_mode == DG_POLICY_HYBRID_MLP) {
        // Offload MLP (gate_up=1, down=2), keep smaller attention projections (qkv=3, o=4) on CPU.
        return q->op == 3 || q->op == 4;
    }
    if (cfg.policy_mode == DG_POLICY_LATENCY_AUTO) {
        // Measured on Ryzen AI 9 365:
        // - With AVX-512 VNNI (isa=3), batch=1 Q4P16 GEMV on 8T CPU (0.07-0.42 ms)
        //   outperforms 4-col NPU2 DMA/dispatch (0.54-1.98 ms) across all batch=1 shapes.
        // - With Scalar CPU (isa=1), NPU2 wins on large MLP ops (gate_up, down)
        //   while small/low-tile ops (rows <= 512 or qkv/o <= 3072x2048 at R=1) stay on CPU.
        if (cfg.cpu_isa == 3) return true;
        const uint64_t macs = uint64_t(q->rows) * uint64_t(q->cols);
        if (q->rows <= 512 || macs < 8ull * 1024ull * 1024ull) return true;
        return false;
    }
    return false;
}

struct ResidentSession {
    ResidentConfig cfg{};
    bool live_hrx = false;
    std::array<float, 65536> f16_lut{};
    hrx_device_t dev = nullptr;
    hrx_stream_t stream = nullptr;
    std::array<ExeSlot, 3> exes{}; // 8, 32, 280 rounds

    // Double-buffered activation & output staging buffers; each holds up to kMaxChunks slices.
    std::array<MappedBuffer, 2> act_bo{};
    std::array<MappedBuffer, 2> out_bo{};
    std::array<hrx_event_t, 2> events{};

    // Single reusable transient weight buffer for uncached mode or cache-full fallback.
    MappedBuffer transient_w_bo{};

    // Persistent resident weight arena slabs + cached entries.
    struct ArenaSlab {
        MappedBuffer buf;
        size_t used = 0;
    };
    std::vector<ArenaSlab> weight_slabs;
    size_t max_weight_cache_bytes = 480ull * 1024ull * 1024ull;
    std::map<WeightKey, WeightEntry> weight_cache;
    std::map<GraphKey, hrx_graph_exec_t> graph_cache;

    hrx_dispatch_config_t dispatch_cfg{};
    std::vector<uint8_t> scratch_packet;
    std::vector<int32_t> scratch_dots;
    std::vector<float> scratch_candidate;
    uint64_t attempt_seq = 0;
    ResidentStats stats{};

    const ExeSlot &exe_for_rounds(unsigned rounds) const {
        for (const auto &s : exes) {
            if (s.rounds == rounds) return s;
        }
        throw std::runtime_error("missing executable for rounds");
    }

    void pack_chunk(const Request *q, size_t g0, size_t ng, size_t t0, size_t nt,
                    size_t stride, size_t weight_bytes, uint8_t *dst_buf) const {
        const size_t groups = q->k_pad / 64;
        std::memset(dst_buf, 0, weight_bytes);
        if (groups == 32 && nt == weight_bytes / 16384 && g0 == 0) {
            std::memcpy(dst_buf, q->weights + t0 * stride, weight_bytes);
            return;
        }
        for (size_t t = 0; t < nt; ++t) {
            uint8_t *dest = dst_buf + t * 16384;
            std::memcpy(dest, q->weights + (t0 + t) * stride + g0 * 512, ng * 512);
            if (ng < 32) {
                std::memset(dest + ng * 512, 0x88, (32 - ng) * 512);
            }
        }
    }

    bool allocate_from_arena(size_t total_bytes, size_t &out_slab, size_t &out_offset) {
        const size_t aligned = (total_bytes + 4095) & ~size_t(4095);
        for (size_t idx = 0; idx < weight_slabs.size(); ++idx) {
            if (weight_slabs[idx].used + aligned <= weight_slabs[idx].buf.bytes) {
                out_slab = idx;
                out_offset = weight_slabs[idx].used;
                weight_slabs[idx].used += aligned;
                return true;
            }
        }
        const size_t remaining = (stats.weight_alloc_bytes < max_weight_cache_bytes)
            ? (max_weight_cache_bytes - stats.weight_alloc_bytes) : 0;
        if (remaining < aligned) return false;
        const size_t alloc_sz = std::min(remaining, std::max(kArenaSlabBytes, aligned));
        ArenaSlab slab;
        slab.buf.allocate(stream, alloc_sz);
        slab.used = aligned;
        ++stats.buffer_alloc_count;
        stats.weight_alloc_bytes += alloc_sz;
        weight_slabs.push_back(std::move(slab));
        out_slab = weight_slabs.size() - 1;
        out_offset = 0;
        return true;
    }

    const WeightEntry *get_or_upload_weights(const Request *q, unsigned rounds, size_t chunks,
                                             size_t chunk_weight_bytes) {
        const WeightKey key{reinterpret_cast<uintptr_t>(q->weights), q->op, q->rows, q->cols, rounds};
        auto it = weight_cache.find(key);
        if (it != weight_cache.end()) {
            ++stats.weight_cache_hits;
            return &it->second;
        }
        const size_t total_bytes = chunks * chunk_weight_bytes;
        size_t slab_idx = 0, base_off = 0;
        if (!allocate_from_arena(total_bytes, slab_idx, base_off)) {
            return nullptr;
        }
        ++stats.weight_cache_misses;
        const auto t_up = Clock::now();
        const size_t groups = q->k_pad / 64;
        const size_t tiles = (q->rows + 15) / 16;
        const size_t slots = 4 * rounds;
        const size_t stride = q->k_pad * 8;

        WeightEntry entry;
        entry.arena_index = slab_idx;
        entry.offset = base_off;
        entry.total_bytes = total_bytes;
        entry.chunk_bytes = chunk_weight_bytes;
        entry.chunks = chunks;
        entry.refs.resize(chunks);

        auto &slab = weight_slabs[slab_idx].buf;
        size_t c = 0;
        for (size_t g0 = 0; g0 < groups; g0 += 32) {
            const size_t ng = std::min(size_t(32), groups - g0);
            for (size_t t0 = 0; t0 < tiles; t0 += slots) {
                const size_t nt = std::min(slots, tiles - t0);
                const size_t off = base_off + c * chunk_weight_bytes;
                pack_chunk(q, g0, ng, t0, nt, stride, chunk_weight_bytes, slab.ptr + off);
                entry.refs[c] = hrx_buffer_ref_t{slab.handle, off, chunk_weight_bytes};
                ++c;
            }
        }
        slab.flush_range(base_off, total_bytes);
        stats.weight_upload_bytes += total_bytes;
        stats.weight_upload_ns += ns_since(t_up);
        auto [inserted, _] = weight_cache.emplace(key, std::move(entry));
        return &inserted->second;
    }

    hrx_graph_exec_t get_or_build_graph(const WeightKey &wkey, const WeightEntry &wentry,
                                        uint32_t act_slot, const ExeSlot &exe,
                                        size_t chunk_out_bytes) {
        const GraphKey gkey{wkey, act_slot};
        auto it = graph_cache.find(gkey);
        if (it != graph_cache.end()) {
            ++stats.graph_cache_hits;
            return it->second;
        }
        ++stats.graph_cache_misses;
        hrx_graph_t g = nullptr;
        hrx_check(hrx_graph_create(dev, 0, &g), "graph_create");
        hrx_graph_node_t prev = nullptr;
        try {
            for (size_t c = 0; c < wentry.chunks; ++c) {
                hrx_buffer_ref_t refs[3] = {
                    wentry.refs[c],
                    hrx_buffer_ref_t{act_bo[act_slot].handle, c * 2048, 2048},
                    hrx_buffer_ref_t{out_bo[act_slot].handle, c * chunk_out_bytes, chunk_out_bytes},
                };
                hrx_graph_kernel_node_attrs_t ka{
                    exe.exe, exe.ordinal, dispatch_cfg, nullptr, 0, refs, 3, HRX_DISPATCH_FLAG_NONE
                };
                hrx_graph_node_t cur = nullptr;
                hrx_check(hrx_graph_add_kernel_node(g, prev ? &prev : nullptr, prev ? 1 : 0, &ka, &cur),
                          "graph_add_kernel_node");
                prev = cur;
            }
            hrx_graph_exec_t gx = nullptr;
            hrx_check(hrx_graph_instantiate(g, 0, &gx), "graph_instantiate");
            hrx_graph_release(g);
            graph_cache.emplace(gkey, gx);
            return gx;
        } catch (...) {
            hrx_graph_release(g);
            throw;
        }
    }

    void reduce_chunk(const Request *q, size_t g0, size_t ng, size_t t0, size_t nt,
                      size_t slots, const int32_t *dots, std::vector<float> &candidate) {
        const size_t groups = q->k_pad / 64;
        for (size_t t = 0; t < slots; ++t) {
            for (size_t g = 0; g < 32; ++g) {
                for (size_t r = 0; r < 16; ++r) {
                    const int32_t v = dots[t * 512 + g * 16 + r];
                    if (v < -122880 || v > 122880 || ((t >= nt || g >= ng) && v != 0)) {
                        throw std::runtime_error("invalid NPU dot word or nonzero padding");
                    }
                    if (t >= nt || g >= ng) continue;
                    const size_t row = (t0 + t) * 16 + r;
                    const size_t group = g0 + g;
                    const float d = f16_lut[q->scales[((t0 + t) * groups + group) * 16 + r]];
                    if (q->fused) {
                        const float z = std::fma(float(v), q->sx[group], q->bx[group]);
                        candidate[row] = std::fma(d, z, candidate[row]);
                    } else {
                        candidate[row] += d * (float(v) * q->sx[group] + q->bx[group]);
                    }
                }
            }
        }
    }

    void close() {
        for (auto &kv : graph_cache) {
            if (kv.second) hrx_graph_exec_release(kv.second);
        }
        graph_cache.clear();
        weight_cache.clear();
        for (auto &slab : weight_slabs) slab.buf.release();
        weight_slabs.clear();
        transient_w_bo.release();
        for (auto &b : act_bo) b.release();
        for (auto &b : out_bo) b.release();
        for (auto &ev : events) {
            if (ev) { hrx_event_release(ev); ev = nullptr; }
        }
        for (auto &es : exes) {
            if (es.exe) { hrx_executable_release(es.exe); es.exe = nullptr; }
        }
        if (stream) { hrx_stream_release(stream); stream = nullptr; }
        if (dev) { hrx_device_release(dev); dev = nullptr; }
    }
};

} // namespace

extern "C" DG_EXPORT void *dg_resident_open(
        const char *bundles_dir, const ResidentConfig *cfg, ResidentStats *out_stats) {
    if (!cfg || cfg->abi_version != 1 || cfg->struct_bytes != sizeof(ResidentConfig)) return nullptr;
    auto *sess = new ResidentSession();
    for (uint32_t b = 0; b < 65536; ++b) {
        sess->f16_lut[b] = half_to_f32(static_cast<uint16_t>(b));
    }
    sess->cfg = *cfg;
    if (cfg->max_weight_cache_mb > 0) {
        sess->max_weight_cache_bytes = size_t(cfg->max_weight_cache_mb) * 1024ull * 1024ull;
    }
    for (int i = 0; i < 3; ++i) {
        sess->dispatch_cfg.workgroup_count[i] = 1;
        sess->dispatch_cfg.workgroup_size[i] = 1;
    }

    const bool offline = (cfg->flags & DG_RES_MODE_OFFLINE_CPU) != 0;
    if (offline) {
        sess->live_hrx = false;
        if (out_stats) *out_stats = sess->stats;
        return sess;
    }

    if (!bundles_dir) { delete sess; return nullptr; }
    try {
        const auto t0 = Clock::now();
#ifdef _WIN32
        const char *driver = std::getenv("HRX_GPU_DRIVER");
        if (!driver || std::string(driver) != "amdxdna")
            throw std::runtime_error("require explicit HRX_GPU_DRIVER=amdxdna");
#endif
        hrx_check(hrx_gpu_initialize(0), "initialize");
        int count = 0;
        hrx_check(hrx_gpu_device_count(&count), "device_count");
        if (count != 1) throw std::runtime_error("expected exactly one HRX XDNA accelerator");
        hrx_check(hrx_gpu_device_get(0, &sess->dev), "device_get");
        hrx_check(hrx_stream_create(sess->dev, 0, &sess->stream), "stream_create");
        const auto t1 = Clock::now();

        const std::filesystem::path bdir(bundles_dir);
        const std::array<unsigned, 3> rounds_list{8, 32, 280};
        const char ep_name[] = "MLIR_AIE";
        for (size_t i = 0; i < 3; ++i) {
            const auto dir = bdir / ("npu2_4col-stream-" + std::to_string(rounds_list[i]));
            const auto xcl = read_file_bounded(dir / "design.xclbin", 8 * 1024 * 1024);
            const auto inst = read_file_bounded(dir / "design.insts.bin", 1024 * 1024);
            if (xcl.size() < 8 || std::memcmp(xcl.data(), "xclbin2\0", 8) || inst.size() % 4)
                throw std::runtime_error("invalid compiled bundle");
            hrx_amdxdna_executable_run_t run{};
            run.record_length = sizeof(run);
            run.abi_version = HRX_AMDXDNA_EXECUTABLE_RUN_ABI_VERSION_0;
            run.transaction.data = inst.data();
            run.transaction.data_length = inst.size();
            hrx_amdxdna_executable_entry_point_t ep{};
            ep.record_length = sizeof(ep);
            ep.abi_version = HRX_AMDXDNA_EXECUTABLE_ENTRY_POINT_ABI_VERSION_0;
            ep.name.data = ep_name;
            ep.name.size = sizeof(ep_name) - 1;
            ep.context_mode = HRX_AMDXDNA_CONTEXT_MODE_CREATE;
            ep.runs = &run;
            ep.run_count = 1;
            hrx_const_byte_span_t span{xcl.data(), xcl.size()};
            hrx_amdxdna_executable_create_params_t params{};
            params.record_length = sizeof(params);
            params.abi_version = HRX_AMDXDNA_EXECUTABLE_CREATE_PARAMS_ABI_VERSION_0;
            params.xclbins = &span;
            params.xclbin_count = 1;
            params.entry_points = &ep;
            params.entry_point_count = 1;

            hrx_executable_t exe = nullptr;
            uint32_t ord = 0;
            hrx_check(hrx_amdxdna_executable_create(sess->dev, &params, &exe), "executable_create");
            hrx_check(hrx_executable_lookup_export_by_name(exe, ep_name, &ord), "lookup_export");
            sess->exes[i] = ExeSlot{rounds_list[i], exe, ord};
        }
        const auto t2 = Clock::now();

        for (size_t s = 0; s < 2; ++s) {
            sess->act_bo[s].allocate(sess->stream, kMaxChunks * 2048);
            sess->out_bo[s].allocate(sess->stream, kMaxChunks * kMaxChunkOutBytes);
            hrx_check(hrx_event_create(sess->dev, HRX_EVENT_FLAG_NONE, &sess->events[s]), "event_create");
            sess->stats.buffer_alloc_count += 2;
        }
        // Single transient weight buffer for uncached mode (max 1 * 18.35 MiB or 5 * 2.10 MiB <= 18.35 MiB).
        sess->transient_w_bo.allocate(sess->stream, kMaxChunkWeightBytes);
        ++sess->stats.buffer_alloc_count;
        const auto t3 = Clock::now();

        sess->live_hrx = true;
        sess->stats.setup_init_ns = ns_between(t0, t1);
        sess->stats.setup_exe_ns = ns_between(t1, t2);
        sess->stats.setup_alloc_ns = ns_between(t2, t3);
        sess->stats.setup_total_ns = ns_between(t0, t3);
        if (out_stats) *out_stats = sess->stats;
        return sess;
    } catch (...) {
        sess->close();
        delete sess;
        return nullptr;
    }
}

extern "C" DG_EXPORT int dg_resident_set_config(void *handle, const ResidentConfig *cfg) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess || !cfg || cfg->abi_version != 1 || cfg->struct_bytes != sizeof(ResidentConfig)) return -1;
    // Keep offline/live mode immutable per session.
    const bool was_offline = (sess->cfg.flags & DG_RES_MODE_OFFLINE_CPU) != 0;
    const bool req_offline = (cfg->flags & DG_RES_MODE_OFFLINE_CPU) != 0;
    if (was_offline != req_offline) return -1;
    sess->cfg = *cfg;
    sess->attempt_seq = 0;
    return 0;
}

extern "C" DG_EXPORT int dg_resident_get_stats(void *handle, ResidentStats *out) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess || !out) return -1;
    *out = sess->stats;
    return 0;
}

extern "C" DG_EXPORT int dg_resident_reset_stats(void *handle) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess) return -1;
    sess->attempt_seq = 0;
    const auto setup_total = sess->stats.setup_total_ns;
    const auto setup_init = sess->stats.setup_init_ns;
    const auto setup_exe = sess->stats.setup_exe_ns;
    const auto setup_alloc = sess->stats.setup_alloc_ns;
    const auto alloc_cnt = sess->stats.buffer_alloc_count;
    const auto w_alloc = sess->stats.weight_alloc_bytes;
    sess->stats = ResidentStats{};
    sess->stats.setup_total_ns = setup_total;
    sess->stats.setup_init_ns = setup_init;
    sess->stats.setup_exe_ns = setup_exe;
    sess->stats.setup_alloc_ns = setup_alloc;
    sess->stats.buffer_alloc_count = alloc_cnt;
    sess->stats.weight_alloc_bytes = w_alloc;
    return 0;
}

extern "C" DG_EXPORT int dg_resident_project(void *handle, const Request *q, float *out, size_t count) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess || !q || !out || q->abi_version != 1 || q->struct_bytes != sizeof(Request) ||
        q->first_row || q->rows != q->full_rows || !q->rows || q->rows > 32768 || count != q->rows ||
        !q->cols || q->cols > 16384 || q->k_pad != (q->cols + 63) / 64 * 64 ||
        q->op < 1 || q->op > 4 || q->fused > 1 || q->split_active > q->fused ||
        !q->weights || !q->scales || !q->qx || !q->sx || !q->bx) {
        return -1;
    }

    if (policy_prefers_cpu(q, sess->cfg)) {
        ++sess->stats.cpu_policy_skips;
        return DG_RES_POLICY_SKIP_TO_CPU;
    }

    const auto call_start = Clock::now();
    ++sess->attempt_seq;
    if (sess->cfg.inject_fault_call != 0 && sess->attempt_seq == sess->cfg.inject_fault_call) {
        ++sess->stats.cpu_fallbacks;
        return -3;
    }

    const size_t groups = q->k_pad / 64;
    const size_t tiles = (q->rows + 15) / 16;
    const unsigned rounds = choose_rounds(static_cast<uint32_t>(tiles));
    const size_t slots = 4 * size_t(rounds);
    const size_t stride = q->k_pad * 8;
    const size_t chunk_weight_bytes = slots * 16384;
    const size_t chunk_out_words = slots * 512;
    const size_t chunk_out_bytes = chunk_out_words * sizeof(int32_t);
    const size_t chunks = ((tiles + slots - 1) / slots) * ((groups + 31) / 32);

    if (tiles * stride + tiles * groups * 32 > 32 * 1024 * 1024 || chunks == 0 || chunks > kMaxChunks) {
        return -1;
    }

    try {
        for (size_t k = 0; k < q->k_pad; ++k) {
            if (q->qx[k] == -128 || (k >= q->cols && q->qx[k])) return -2;
        }
        for (size_t g = 0; g < groups; ++g) {
            if (!std::isfinite(q->sx[g]) || q->sx[g] < 0 || !std::isfinite(q->bx[g])) return -2;
        }
        for (size_t j = 0; j < tiles * groups * 16; ++j) {
            const float dv = half_to_f32(q->scales[j]);
            if (!std::isfinite(dv) || dv < 0) return -2;
        }

        sess->scratch_candidate.assign(tiles * 16, 0.0f);
        auto &candidate = sess->scratch_candidate;

        if (!sess->live_hrx) {
            // Offline CPU emulation path (zero HRX hardware calls).
            sess->scratch_packet.resize(chunk_weight_bytes);
            sess->scratch_dots.resize(chunk_out_words);
            for (size_t g0 = 0; g0 < groups; g0 += 32) {
                const size_t ng = std::min(size_t(32), groups - g0);
                int8_t act[2048]{};
                std::memcpy(act, q->qx + g0 * 64, ng * 64);
                for (size_t t0 = 0; t0 < tiles; t0 += slots) {
                    const size_t nt = std::min(slots, tiles - t0);
                    const auto tp = Clock::now();
                    sess->pack_chunk(q, g0, ng, t0, nt, stride, chunk_weight_bytes, sess->scratch_packet.data());
                    sess->stats.packet_ns += ns_since(tp);
                    const auto td = Clock::now();
                    for (size_t t = 0; t < slots; ++t) {
                        dg_q4p16_dots(sess->scratch_packet.data() + t * 16384, act, sess->scratch_dots.data() + t * 512);
                    }
                    sess->stats.dispatch_submit_ns += ns_since(td);
                    const auto tr = Clock::now();
                    sess->reduce_chunk(q, g0, ng, t0, nt, slots, sess->scratch_dots.data(), candidate);
                    sess->stats.reduce_ns += ns_since(tr);
                }
            }
            ++sess->stats.offline_calls;
            ++sess->stats.calls_by_op[q->op];
            sess->stats.npu_ns_by_op[q->op] += ns_since(call_start);
            if (std::any_of(candidate.begin(), candidate.end(), [](float v) { return !std::isfinite(v); }))
                return -4;
            std::memcpy(out, candidate.data(), count * sizeof(float));
            return 0;
        }

        const auto &exe = sess->exe_for_rounds(rounds);
        const bool use_cache = (sess->cfg.flags & DG_RES_OPT_WEIGHT_CACHE) != 0;
        const bool use_async = (sess->cfg.flags & DG_RES_OPT_ASYNC_BATCH) != 0;
        const bool use_graph = (sess->cfg.flags & DG_RES_OPT_GRAPH_EXEC) != 0;
        const bool use_double = (sess->cfg.flags & DG_RES_OPT_DOUBLE_BUFFER) != 0;

        const WeightEntry *wentry = use_cache
            ? sess->get_or_upload_weights(q, rounds, chunks, chunk_weight_bytes)
            : nullptr;

        struct ChunkMeta { size_t g0, ng, t0, nt; };
        std::array<ChunkMeta, kMaxChunks> metas{};
        size_t c_idx = 0;
        for (size_t g0 = 0; g0 < groups; g0 += 32) {
            const size_t ng = std::min(size_t(32), groups - g0);
            for (size_t t0 = 0; t0 < tiles; t0 += slots) {
                const size_t nt = std::min(slots, tiles - t0);
                metas[c_idx++] = ChunkMeta{g0, ng, t0, nt};
            }
        }

        if (wentry && use_graph) {
            // Graph path: stage all activation chunks, poison output chunks, launch cached graph, sync once, reduce all.
            const auto tp = Clock::now();
            auto &act_b = sess->act_bo[0];
            auto &out_b = sess->out_bo[0];
            for (size_t c = 0; c < chunks; ++c) {
                uint8_t *ap = act_b.ptr + c * 2048;
                std::memset(ap, 0, 2048);
                std::memcpy(ap, q->qx + metas[c].g0 * 64, metas[c].ng * 64);
            }
            act_b.flush_range(0, chunks * 2048);
            std::memset(out_b.ptr, 0xa5, chunks * chunk_out_bytes);
            out_b.flush_range(0, chunks * chunk_out_bytes);
            sess->stats.act_upload_bytes += chunks * 2048;
            sess->stats.act_prep_ns += ns_since(tp);

            const WeightKey wkey{reinterpret_cast<uintptr_t>(q->weights), q->op, q->rows, q->cols, rounds};
            const auto ts = Clock::now();
            auto gx = sess->get_or_build_graph(wkey, *wentry, 0, exe, chunk_out_bytes);
            hrx_check(hrx_graph_exec_launch(gx, sess->stream), "graph_exec_launch");
            const auto tsync = Clock::now();
            sess->stats.dispatch_submit_ns += ns_between(ts, tsync);
            hrx_check(hrx_stream_synchronize(sess->stream), "graph_sync");
            const auto tend = Clock::now();
            sess->stats.sync_wait_ns += ns_between(tsync, tend);

            out_b.invalidate_range(0, chunks * chunk_out_bytes);
            sess->stats.output_readback_bytes += chunks * chunk_out_bytes;
            const auto tread = Clock::now();
            sess->stats.readback_ns += ns_between(tend, tread);

            const auto tred = Clock::now();
            for (size_t c = 0; c < chunks; ++c) {
                const auto *dots = reinterpret_cast<const int32_t *>(out_b.ptr + c * chunk_out_bytes);
                sess->reduce_chunk(q, metas[c].g0, metas[c].ng, metas[c].t0, metas[c].nt, slots, dots, candidate);
            }
            sess->stats.reduce_ns += ns_since(tred);
        } else if (wentry && use_double && chunks > 1) {
            // Pipelined double-buffer path: overlap CPU reduction of chunk c-1 with NPU execution of chunk c.
            for (size_t c = 0; c < chunks; ++c) {
                const uint32_t cur = static_cast<uint32_t>(c & 1);
                const auto tp = Clock::now();
                auto &act_b = sess->act_bo[cur];
                auto &out_b = sess->out_bo[cur];
                std::memset(act_b.ptr, 0, 2048);
                std::memcpy(act_b.ptr, q->qx + metas[c].g0 * 64, metas[c].ng * 64);
                act_b.flush_range(0, 2048);
                std::memset(out_b.ptr, 0xa5, chunk_out_bytes);
                out_b.flush_range(0, chunk_out_bytes);
                sess->stats.act_upload_bytes += 2048;
                sess->stats.act_prep_ns += ns_since(tp);

                const auto ts = Clock::now();
                hrx_buffer_ref_t refs[3] = {
                    wentry->refs[c],
                    hrx_buffer_ref_t{act_b.handle, 0, 2048},
                    hrx_buffer_ref_t{out_b.handle, 0, chunk_out_bytes},
                };
                hrx_check(hrx_stream_dispatch(sess->stream, exe.exe, exe.ordinal, &sess->dispatch_cfg,
                                              nullptr, 0, refs, 3, HRX_DISPATCH_FLAG_NONE), "dispatch_db");
                hrx_check(hrx_event_record(sess->events[cur], sess->stream), "event_record");
                hrx_check(hrx_stream_flush(sess->stream), "stream_flush");
                sess->stats.dispatch_submit_ns += ns_since(ts);

                if (c > 0) {
                    const uint32_t prev = static_cast<uint32_t>((c - 1) & 1);
                    const auto tw = Clock::now();
                    hrx_check(hrx_event_synchronize(sess->events[prev]), "event_sync_prev");
                    const auto trb = Clock::now();
                    sess->stats.sync_wait_ns += ns_between(tw, trb);
                    sess->out_bo[prev].invalidate_range(0, chunk_out_bytes);
                    sess->stats.output_readback_bytes += chunk_out_bytes;
                    const auto tred = Clock::now();
                    sess->stats.readback_ns += ns_between(trb, tred);
                    const auto *dots = reinterpret_cast<const int32_t *>(sess->out_bo[prev].ptr);
                    sess->reduce_chunk(q, metas[c - 1].g0, metas[c - 1].ng, metas[c - 1].t0, metas[c - 1].nt,
                                       slots, dots, candidate);
                    sess->stats.reduce_ns += ns_since(tred);
                }
            }
            const uint32_t last = static_cast<uint32_t>((chunks - 1) & 1);
            const auto tw = Clock::now();
            hrx_check(hrx_event_synchronize(sess->events[last]), "event_sync_last");
            const auto trb = Clock::now();
            sess->stats.sync_wait_ns += ns_between(tw, trb);
            sess->out_bo[last].invalidate_range(0, chunk_out_bytes);
            sess->stats.output_readback_bytes += chunk_out_bytes;
            const auto tred = Clock::now();
            sess->stats.readback_ns += ns_between(trb, tred);
            const auto *dots = reinterpret_cast<const int32_t *>(sess->out_bo[last].ptr);
            sess->reduce_chunk(q, metas[chunks - 1].g0, metas[chunks - 1].ng, metas[chunks - 1].t0,
                               metas[chunks - 1].nt, slots, dots, candidate);
            sess->stats.reduce_ns += ns_since(tred);
        } else if (wentry && use_async) {
            // Batched async stream path with cached weights: prep all acts -> submit all chunks -> 1 sync -> reduce.
            const auto tp = Clock::now();
            auto &act_b = sess->act_bo[0];
            auto &out_b = sess->out_bo[0];
            for (size_t c = 0; c < chunks; ++c) {
                uint8_t *ap = act_b.ptr + c * 2048;
                std::memset(ap, 0, 2048);
                std::memcpy(ap, q->qx + metas[c].g0 * 64, metas[c].ng * 64);
            }
            act_b.flush_range(0, chunks * 2048);
            std::memset(out_b.ptr, 0xa5, chunks * chunk_out_bytes);
            out_b.flush_range(0, chunks * chunk_out_bytes);
            sess->stats.act_upload_bytes += chunks * 2048;
            sess->stats.act_prep_ns += ns_since(tp);

            const auto ts = Clock::now();
            for (size_t c = 0; c < chunks; ++c) {
                hrx_buffer_ref_t refs[3] = {
                    wentry->refs[c],
                    hrx_buffer_ref_t{act_b.handle, c * 2048, 2048},
                    hrx_buffer_ref_t{out_b.handle, c * chunk_out_bytes, chunk_out_bytes},
                };
                hrx_check(hrx_stream_dispatch(sess->stream, exe.exe, exe.ordinal, &sess->dispatch_cfg,
                                              nullptr, 0, refs, 3, HRX_DISPATCH_FLAG_NONE), "dispatch_async");
            }
            const auto tsync = Clock::now();
            sess->stats.dispatch_submit_ns += ns_between(ts, tsync);
            hrx_check(hrx_stream_synchronize(sess->stream), "sync_async");
            const auto tend = Clock::now();
            sess->stats.sync_wait_ns += ns_between(tsync, tend);

            out_b.invalidate_range(0, chunks * chunk_out_bytes);
            sess->stats.output_readback_bytes += chunks * chunk_out_bytes;
            const auto tread = Clock::now();
            sess->stats.readback_ns += ns_between(tend, tread);

            const auto tred = Clock::now();
            for (size_t c = 0; c < chunks; ++c) {
                const auto *dots = reinterpret_cast<const int32_t *>(out_b.ptr + c * chunk_out_bytes);
                sess->reduce_chunk(q, metas[c].g0, metas[c].ng, metas[c].t0, metas[c].nt, slots, dots, candidate);
            }
            sess->stats.reduce_ns += ns_since(tred);
        } else {
            // Sequential per-chunk path (used for uncached baseline OR cache-hit sequential sync).
            auto &act_b = sess->act_bo[0];
            auto &out_b = sess->out_bo[0];
            for (size_t c = 0; c < chunks; ++c) {
                hrx_buffer_ref_t wref{};
                if (wentry) {
                    wref = wentry->refs[c];
                } else {
                    if (!use_cache) ++sess->stats.weight_cache_misses;
                    const auto tw = Clock::now();
                    sess->pack_chunk(q, metas[c].g0, metas[c].ng, metas[c].t0, metas[c].nt,
                                     stride, chunk_weight_bytes, sess->transient_w_bo.ptr);
                    sess->transient_w_bo.flush_range(0, chunk_weight_bytes);
                    sess->stats.weight_upload_bytes += chunk_weight_bytes;
                    sess->stats.weight_upload_ns += ns_since(tw);
                    wref = hrx_buffer_ref_t{sess->transient_w_bo.handle, 0, chunk_weight_bytes};
                }
                const auto tp = Clock::now();
                std::memset(act_b.ptr, 0, 2048);
                std::memcpy(act_b.ptr, q->qx + metas[c].g0 * 64, metas[c].ng * 64);
                act_b.flush_range(0, 2048);
                std::memset(out_b.ptr, 0xa5, chunk_out_bytes);
                out_b.flush_range(0, chunk_out_bytes);
                sess->stats.act_upload_bytes += 2048;
                sess->stats.act_prep_ns += ns_since(tp);

                const auto ts = Clock::now();
                hrx_buffer_ref_t refs[3] = {
                    wref,
                    hrx_buffer_ref_t{act_b.handle, 0, 2048},
                    hrx_buffer_ref_t{out_b.handle, 0, chunk_out_bytes},
                };
                hrx_check(hrx_stream_dispatch(sess->stream, exe.exe, exe.ordinal, &sess->dispatch_cfg,
                                              nullptr, 0, refs, 3, HRX_DISPATCH_FLAG_NONE), "dispatch_seq");
                const auto tsync = Clock::now();
                sess->stats.dispatch_submit_ns += ns_between(ts, tsync);
                hrx_check(hrx_stream_synchronize(sess->stream), "sync_seq");
                const auto tend = Clock::now();
                sess->stats.sync_wait_ns += ns_between(tsync, tend);

                out_b.invalidate_range(0, chunk_out_bytes);
                sess->stats.output_readback_bytes += chunk_out_bytes;
                const auto tred = Clock::now();
                sess->stats.readback_ns += ns_between(tend, tred);
                const auto *dots = reinterpret_cast<const int32_t *>(out_b.ptr);
                sess->reduce_chunk(q, metas[c].g0, metas[c].ng, metas[c].t0, metas[c].nt, slots, dots, candidate);
                sess->stats.reduce_ns += ns_since(tred);
            }
        }

        if (std::any_of(candidate.begin(), candidate.end(), [](float v) { return !std::isfinite(v); }))
            return -4;
        std::memcpy(out, candidate.data(), count * sizeof(float));
        ++sess->stats.npu_calls;
        ++sess->stats.calls_by_op[q->op];
        sess->stats.npu_ns_by_op[q->op] += ns_since(call_start);
        return 0;
    } catch (...) {
        ++sess->stats.cpu_fallbacks;
        return -3;
    }
}

extern "C" DG_EXPORT int dg_resident_close(void *handle) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess) return -1;
    sess->close();
    delete sess;
    return 0;
}

extern "C" DG_EXPORT int32_t dg_argmax_f32(const float *logits, size_t n) {
    if (!logits || n == 0) return -1;
    size_t best_i = 0;
    float best_v = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = i;
        }
    }
    return static_cast<int32_t>(best_i);
}
