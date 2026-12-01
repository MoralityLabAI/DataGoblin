// Persistent multi-op Windows AMD NPU2 HRX execution session (NPU-RESIDENT-02..10 & NH-03).
// Supports multiple executables (stream-8/32/280), unified zero-PDI-switch stream-32 scheduling,
// bounded LRU weight/packet/scale caching with eviction and stale-weight / incompatible-packet
// rejection, runtime-dispatched AVX-512/AVX2 bitwise-exact FP32 reduction, async chunk batching,
// HRX graph exec caching, double-buffered pipelined reduction, and full Stage A-E telemetry.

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
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#include <intrin.h>
#define DG_HAS_X86_SIMD 1
#else
#define DG_HAS_X86_SIMD 0
#endif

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
    // NH-03 flags (backward-compatible extension bits):
    DG_RES_OPT_FAST_REDUCE = 1u << 6,        // Cached FP32 scales + AVX-512/AVX2 bitwise-exact reduction
    DG_RES_OPT_SKIP_OUT_POISON = 1u << 7,    // Skip 0xa5 output memset+flush in production mode
    DG_RES_OPT_CHECK_WEIGHT_DIGEST = 1u << 8,// Full content hash verification on cache lookup
    DG_RES_OPT_UNIFIED_STREAM32 = 1u << 9,   // Run gate_up (9x32) & down (5x32) on stream-32 (0 PDI switch)
    DG_RES_OPT_REJECT_STALE_ERROR = 1u << 10,// Return -6 on stale cached weight instead of auto-refresh
    DG_RES_OPT_STRICT_PACKET_COMPAT = 1u << 11, // Return -7 on incompatible packet reuse at same pointer
};

enum PolicyMode : uint32_t {
    DG_POLICY_ALL_ENABLED = 0,
    DG_POLICY_LATENCY_AUTO = 1,
    DG_POLICY_HYBRID_MLP = 2,
};

static constexpr int DG_RES_POLICY_SKIP_TO_CPU = 10;

// ABI v1 config (32 bytes, preserved for backward compatibility).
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

// ABI v1 stats (preserved for backward compatibility).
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

// NH-03 extended detailed stats (Stage A-E timers, cache eviction/invalidation, per-op breakdown, device telemetry).
struct ResidentDetailedStats {
    uint32_t abi_version;
    uint32_t struct_bytes;
    // Device & session setup / amortization
    uint64_t setup_total_ns;
    uint64_t setup_init_ns;
    uint64_t setup_exe_ns;
    uint64_t setup_alloc_ns;
    uint64_t session_cache_hits;
    uint64_t session_cache_misses;
    // Weight preparation & packet construction
    uint64_t packet_build_ns;
    uint64_t scale_prep_ns;
    uint64_t digest_check_ns;
    uint64_t weight_upload_bytes;
    // Buffer allocation & synchronization
    uint64_t buf_alloc_ns;
    uint64_t buf_flush_ns;
    uint64_t buf_invalidate_ns;
    uint64_t act_stage_ns;
    uint64_t out_poison_ns;
    uint64_t buffer_alloc_count;
    uint64_t buffer_reuse_count;
    // Dispatch, readback, reduction
    uint64_t dispatch_submit_ns;
    uint64_t dispatch_wait_ns;
    uint64_t readback_ns;
    uint64_t reduce_ns;
    // Bounded cache & invalidation counters
    uint64_t weight_cache_hits;
    uint64_t weight_cache_misses;
    uint64_t weight_cache_evictions;
    uint64_t graph_cache_hits;
    uint64_t graph_cache_misses;
    uint64_t graph_cache_evictions;
    uint64_t cache_invalidations;
    uint64_t stale_weight_rejections;
    uint64_t incompatible_packet_rejections;
    uint64_t cache_resident_bytes;
    uint64_t cache_peak_bytes;
    uint64_t scale_cache_bytes;
    uint64_t max_cache_bytes;
    // Per-op breakdown (index 1=gate_up, 2=down, 3=qkv, 4=o)
    uint64_t op_calls[5];
    uint64_t op_chunks[5];
    uint64_t op_total_ns[5];
    uint64_t op_weight_prep_ns[5];
    uint64_t op_act_prep_ns[5];
    uint64_t op_dispatch_submit_ns[5];
    uint64_t op_dispatch_wait_ns[5];
    uint64_t op_readback_ns[5];
    uint64_t op_reduce_ns[5];
    uint64_t op_min_call_ns[5];
    uint64_t op_max_call_ns[5];
    uint64_t op_warm_calls[5];
    uint64_t op_warm_chunks[5];
    uint64_t op_warm_total_ns[5];
    uint64_t op_warm_dispatch_wait_ns[5];
    uint64_t op_warm_reduce_ns[5];
    // Device & host capability telemetry
    uint64_t device_total_memory_bytes;
    uint64_t device_free_memory_bytes;
    int32_t device_memory_info_status;
    int32_t device_total_memory_status;
    uint32_t device_compute_units;
    uint32_t cpu_simd_level; // 0=scalar, 1=AVX2+FMA, 2=AVX-512F
};

namespace {

using Clock = std::chrono::steady_clock;

int64_t ns_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

int64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

uint32_t detect_cpu_simd_level() {
#if DG_HAS_X86_SIMD
    int regs[4] = {};
    __cpuid(regs, 0);
    if (regs[0] < 7) return 0;
    __cpuid(regs, 1);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    const bool fma = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) return 0;
    const unsigned long long xcr0 = _xgetbv(0);
    const bool ymm_ok = (xcr0 & 0x6ull) == 0x6ull;
    if (!ymm_ok) return 0;
    __cpuidex(regs, 7, 0);
    const bool avx2 = (regs[1] & (1 << 5)) != 0;
    const bool avx512f = (regs[1] & (1 << 16)) != 0;
    const bool zmm_ok = (xcr0 & 0xE6ull) == 0xE6ull;
    if (avx512f && zmm_ok) return 2;
    if (avx2) return 1;
#endif
    return 0;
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

inline uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    return h;
}

// Fast ~1us fingerprint over boundaries + 64 strided 8-byte words of weights and scales.
uint64_t compute_quick_fingerprint(const uint8_t *w, size_t w_bytes,
                                   const uint16_t *s, size_t s_count) {
    uint64_t h = 0x517cc1b727220a95ull ^ uint64_t(w_bytes) ^ (uint64_t(s_count) << 32);
    auto sample_bytes = [&](const uint8_t *p, size_t n) {
        if (n >= 8) {
            uint64_t v0 = 0, v1 = 0, vm = 0;
            std::memcpy(&v0, p, 8);
            std::memcpy(&v1, p + n - 8, 8);
            std::memcpy(&vm, p + (n / 2) - 4, 8);
            h = mix64(h, v0);
            h = mix64(h, vm);
            h = mix64(h, v1);
            const size_t words = n / 8;
            const size_t step = std::max<size_t>(1, words / 64);
            for (size_t i = 0; i < words; i += step) {
                uint64_t vw = 0;
                std::memcpy(&vw, p + i * 8, 8);
                h = mix64(h, vw);
            }
        } else {
            for (size_t i = 0; i < n; ++i) h = mix64(h, p[i]);
        }
    };
    sample_bytes(w, w_bytes);
    sample_bytes(reinterpret_cast<const uint8_t *>(s), s_count * sizeof(uint16_t));
    return h;
}

// Full 64-bit content digest over every byte (used on cache insert and strict digest check).
uint64_t compute_full_digest(const uint8_t *p, size_t n) {
    uint64_t h0 = 0x243f6a8885a308d3ull ^ n;
    uint64_t h1 = 0x13198a2e03707344ull;
    uint64_t h2 = 0xa4093822299f31d0ull;
    uint64_t h3 = 0x082efa98ec4e6c89ull;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t a, b, c, d;
        std::memcpy(&a, p + i, 8);
        std::memcpy(&b, p + i + 8, 8);
        std::memcpy(&c, p + i + 16, 8);
        std::memcpy(&d, p + i + 24, 8);
        h0 = (h0 ^ a) * 0x9e3779b185ebca87ull;
        h1 = (h1 ^ b) * 0xc2b2ae3d27d4eb4full;
        h2 = (h2 ^ c) * 0x165667b19e3779f9ull;
        h3 = (h3 ^ d) * 0x85ebca77c2b2ae63ull;
    }
    uint64_t h = mix64(mix64(h0, h1), mix64(h2, h3));
    for (; i < n; ++i) h = mix64(h, p[i]);
    return h;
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

struct ChunkMeta {
    size_t g0, ng, t0, nt;
};

using WeightKey = std::tuple<uintptr_t, uintptr_t, uint32_t, uint32_t, uint32_t, uint32_t, unsigned>;
using GraphKey = std::tuple<WeightKey, uint32_t>;

struct WeightEntry {
    MappedBuffer buf;
    size_t total_bytes = 0;
    size_t chunk_bytes = 0;
    size_t chunks = 0;
    uint64_t epoch = 0;
    uint64_t quick_fp = 0;
    uint64_t full_w_hash = 0;
    uint64_t full_s_hash = 0;
    size_t raw_w_bytes = 0;
    size_t scale_count = 0;
    std::vector<hrx_buffer_ref_t> refs;
    std::vector<ChunkMeta> metas;
    std::vector<float> scales_f32;
    std::list<WeightKey>::iterator lru_it;
};

static constexpr size_t kMaxChunks = 16;
static constexpr size_t kMaxSlots = 4 * 280;
static constexpr size_t kMaxChunkWeightBytes = kMaxSlots * 16384; // 18,350,080 B
static constexpr size_t kMaxTotalOutBytes = 16 * 128 * 2048;      // 4,194,304 B (covers 1x280 & 16x32)

unsigned choose_rounds(uint32_t tiles, uint32_t flags) {
    if ((flags & DG_RES_OPT_UNIFIED_STREAM32) != 0) {
        if (tiles <= 32) return 8;
        return 32;
    }
    if (tiles <= 32) return 8;
    if (tiles <= 256) return 32;
    return 280;
}

bool policy_prefers_cpu(const Request *q, const ResidentConfig &cfg) {
    if (cfg.policy_mode == DG_POLICY_ALL_ENABLED) return false;
    if (cfg.policy_mode == DG_POLICY_HYBRID_MLP) {
        return q->op == 3 || q->op == 4;
    }
    if (cfg.policy_mode == DG_POLICY_LATENCY_AUTO) {
        if (cfg.cpu_isa == 3) return true;
        const uint64_t macs = uint64_t(q->rows) * uint64_t(q->cols);
        if (q->rows <= 512 || macs < 8ull * 1024ull * 1024ull) return true;
        return false;
    }
    return false;
}

#if DG_HAS_X86_SIMD
__declspec(noinline) bool reduce_chunk_avx512(
    const Request *q, size_t g0, size_t ng, size_t t0, size_t nt,
    size_t slots, const int32_t *dots, const float *scales_f32, float *candidate) {
    const size_t groups = q->k_pad / 64;
    const __m512i v_min = _mm512_set1_epi32(-122880);
    const __m512i v_max = _mm512_set1_epi32(122880);
    const __m512i v_zero = _mm512_setzero_si512();
    const bool fused = (q->fused != 0);

    for (size_t t = 0; t < slots; ++t) {
        const int32_t *tdots = dots + t * 512;
        if (t >= nt) {
            for (size_t g = 0; g < 32; ++g) {
                const __m512i vi = _mm512_loadu_si512(tdots + g * 16);
                if (_mm512_cmpneq_epi32_mask(vi, v_zero)) return false;
            }
            continue;
        }
        const size_t row_base = (t0 + t) * 16;
        __m512 acc = _mm512_loadu_ps(candidate + row_base);
        const float *tscales = scales_f32 + ((t0 + t) * groups + g0) * 16;
        for (size_t g = 0; g < ng; ++g) {
            const __m512i vi = _mm512_loadu_si512(tdots + g * 16);
            if (_mm512_cmplt_epi32_mask(vi, v_min) | _mm512_cmpgt_epi32_mask(vi, v_max)) {
                return false;
            }
            const __m512 fv = _mm512_cvtepi32_ps(vi);
            const __m512 d = _mm512_loadu_ps(tscales + g * 16);
            const __m512 sx = _mm512_set1_ps(q->sx[g0 + g]);
            const __m512 bx = _mm512_set1_ps(q->bx[g0 + g]);
            if (fused) {
                const __m512 z = _mm512_fmadd_ps(fv, sx, bx);
                acc = _mm512_fmadd_ps(d, z, acc);
            } else {
                const __m512 z = _mm512_add_ps(_mm512_mul_ps(fv, sx), bx);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(d, z));
            }
        }
        _mm512_storeu_ps(candidate + row_base, acc);
        for (size_t g = ng; g < 32; ++g) {
            const __m512i vi = _mm512_loadu_si512(tdots + g * 16);
            if (_mm512_cmpneq_epi32_mask(vi, v_zero)) return false;
        }
    }
    return true;
}

__declspec(noinline) bool reduce_chunk_avx2(
    const Request *q, size_t g0, size_t ng, size_t t0, size_t nt,
    size_t slots, const int32_t *dots, const float *scales_f32, float *candidate) {
    const size_t groups = q->k_pad / 64;
    const __m256i v_min = _mm256_set1_epi32(-122880);
    const __m256i v_max = _mm256_set1_epi32(122880);
    const bool fused = (q->fused != 0);

    for (size_t t = 0; t < slots; ++t) {
        const int32_t *tdots = dots + t * 512;
        if (t >= nt) {
            for (size_t g = 0; g < 32; ++g) {
                const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tdots + g * 16));
                const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tdots + g * 16 + 8));
                const __m256i any = _mm256_or_si256(lo, hi);
                if (!_mm256_testz_si256(any, any)) return false;
            }
            continue;
        }
        const size_t row_base = (t0 + t) * 16;
        __m256 acc0 = _mm256_loadu_ps(candidate + row_base);
        __m256 acc1 = _mm256_loadu_ps(candidate + row_base + 8);
        const float *tscales = scales_f32 + ((t0 + t) * groups + g0) * 16;
        for (size_t g = 0; g < ng; ++g) {
            const __m256i vi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tdots + g * 16));
            const __m256i vi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tdots + g * 16 + 8));
            const __m256i bad0 = _mm256_or_si256(_mm256_cmpgt_epi32(vi0, v_max), _mm256_cmpgt_epi32(v_min, vi0));
            const __m256i bad1 = _mm256_or_si256(_mm256_cmpgt_epi32(vi1, v_max), _mm256_cmpgt_epi32(v_min, vi1));
            const __m256i bad = _mm256_or_si256(bad0, bad1);
            if (!_mm256_testz_si256(bad, bad)) return false;

            const __m256 fv0 = _mm256_cvtepi32_ps(vi0);
            const __m256 fv1 = _mm256_cvtepi32_ps(vi1);
            const __m256 d0 = _mm256_loadu_ps(tscales + g * 16);
            const __m256 d1 = _mm256_loadu_ps(tscales + g * 16 + 8);
            const __m256 sx = _mm256_set1_ps(q->sx[g0 + g]);
            const __m256 bx = _mm256_set1_ps(q->bx[g0 + g]);
            if (fused) {
                acc0 = _mm256_fmadd_ps(d0, _mm256_fmadd_ps(fv0, sx, bx), acc0);
                acc1 = _mm256_fmadd_ps(d1, _mm256_fmadd_ps(fv1, sx, bx), acc1);
            } else {
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, _mm256_add_ps(_mm256_mul_ps(fv0, sx), bx)));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, _mm256_add_ps(_mm256_mul_ps(fv1, sx), bx)));
            }
        }
        _mm256_storeu_ps(candidate + row_base, acc0);
        _mm256_storeu_ps(candidate + row_base + 8, acc1);
        for (size_t g = ng; g < 32; ++g) {
            const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tdots + g * 16));
            const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tdots + g * 16 + 8));
            const __m256i any = _mm256_or_si256(lo, hi);
            if (!_mm256_testz_si256(any, any)) return false;
        }
    }
    return true;
}
#endif

struct ResidentSession {
    ResidentConfig cfg{};
    bool live_hrx = false;
    uint32_t cpu_simd_level = 0;
    std::array<float, 65536> f16_lut{};
    hrx_device_t dev = nullptr;
    hrx_stream_t stream = nullptr;
    std::array<ExeSlot, 3> exes{}; // 8, 32, 280 rounds

    // Double-buffered activation & output staging buffers.
    std::array<MappedBuffer, 2> act_bo{};
    std::array<MappedBuffer, 2> out_bo{};
    std::array<hrx_event_t, 2> events{};

    // Single reusable transient weight buffer for uncached mode or oversized tensor fallback.
    MappedBuffer transient_w_bo{};

    // Bounded LRU resident weight/packet/scale cache.
    size_t max_weight_cache_bytes = 480ull * 1024ull * 1024ull;
    uint64_t weight_epoch = 1;
    std::list<WeightKey> lru_list;
    std::map<WeightKey, WeightEntry> weight_cache;
    std::map<uintptr_t, WeightKey> ptr_last_key;
    std::map<GraphKey, hrx_graph_exec_t> graph_cache;

    hrx_dispatch_config_t dispatch_cfg{};
    std::vector<uint8_t> scratch_packet;
    std::vector<int32_t> scratch_dots;
    std::vector<float> scratch_candidate;
    std::vector<float> scratch_scales_f32;
    uint64_t attempt_seq = 0;
    std::array<bool, 5> op_seen_warm{};
    ResidentStats stats{};
    ResidentDetailedStats detailed{};

    const ExeSlot &exe_for_rounds(unsigned rounds) const {
        for (const auto &s : exes) {
            if (s.rounds == rounds) return s;
        }
        throw std::runtime_error("missing executable for rounds");
    }

    void init_detailed_bounds() {
        detailed.abi_version = 1;
        detailed.struct_bytes = sizeof(ResidentDetailedStats);
        detailed.max_cache_bytes = max_weight_cache_bytes;
        detailed.cpu_simd_level = cpu_simd_level;
        for (size_t i = 0; i < 5; ++i) {
            detailed.op_min_call_ns[i] = std::numeric_limits<uint64_t>::max();
            detailed.op_max_call_ns[i] = 0;
        }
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

    bool validate_and_convert_scales(const uint16_t *scales, size_t count, std::vector<float> &out_f32) const {
        out_f32.resize(count);
        for (size_t j = 0; j < count; ++j) {
            const float dv = f16_lut[scales[j]];
            if (!std::isfinite(dv) || dv < 0.0f) return false;
            out_f32[j] = dv;
        }
        return true;
    }

    void release_graphs_for_weight(const WeightKey &wkey) {
        for (auto it = graph_cache.begin(); it != graph_cache.end(); ) {
            if (std::get<0>(it->first) == wkey) {
                if (it->second) hrx_graph_exec_release(it->second);
                it = graph_cache.erase(it);
                ++detailed.graph_cache_evictions;
            } else {
                ++it;
            }
        }
    }

    void evict_entry(std::map<WeightKey, WeightEntry>::iterator it, bool is_eviction) {
        const WeightKey key = it->first;
        release_graphs_for_weight(key);
        const size_t buf_bytes = it->second.buf.bytes;
        const size_t scale_bytes = it->second.scales_f32.size() * sizeof(float);
        it->second.buf.release();
        if (detailed.cache_resident_bytes >= buf_bytes) detailed.cache_resident_bytes -= buf_bytes;
        else detailed.cache_resident_bytes = 0;
        if (stats.weight_alloc_bytes >= buf_bytes) stats.weight_alloc_bytes -= buf_bytes;
        else stats.weight_alloc_bytes = 0;
        if (detailed.scale_cache_bytes >= scale_bytes) detailed.scale_cache_bytes -= scale_bytes;
        else detailed.scale_cache_bytes = 0;
        lru_list.erase(it->second.lru_it);
        weight_cache.erase(it);
        if (is_eviction) ++detailed.weight_cache_evictions;
    }

    void enforce_cache_budget(size_t incoming_bytes) {
        while (detailed.cache_resident_bytes + incoming_bytes > max_weight_cache_bytes && !lru_list.empty()) {
            const WeightKey victim_key = lru_list.back();
            auto vit = weight_cache.find(victim_key);
            if (vit != weight_cache.end()) {
                evict_entry(vit, true);
            } else {
                lru_list.pop_back();
            }
        }
    }

    size_t invalidate_by_weights_ptr(const void *weights_ptr) {
        const uintptr_t waddr = reinterpret_cast<uintptr_t>(weights_ptr);
        size_t removed = 0;
        for (auto it = weight_cache.begin(); it != weight_cache.end(); ) {
            if (std::get<0>(it->first) == waddr) {
                auto cur = it++;
                evict_entry(cur, false);
                ++removed;
            } else {
                ++it;
            }
        }
        ptr_last_key.erase(waddr);
        ++detailed.cache_invalidations;
        return removed;
    }

    size_t invalidate_all() {
        size_t removed = weight_cache.size();
        while (!weight_cache.empty()) {
            evict_entry(weight_cache.begin(), false);
        }
        ptr_last_key.clear();
        ++weight_epoch;
        ++detailed.cache_invalidations;
        return removed;
    }

    // Lookup or populate cached weights + packet metadata + validated FP32 scales.
    // Returns 0 with *out_entry populated (or nullptr if oversized/uncacheable),
    // or negative error code (-2 bad scale, -6 stale weight rejected, -7 incompatible packet rejected).
    int get_or_prepare_weights(const Request *q, unsigned rounds, size_t chunks,
                               size_t chunk_weight_bytes, bool need_hrx_buf,
                               const WeightEntry **out_entry) {
        *out_entry = nullptr;
        const size_t groups = q->k_pad / 64;
        const size_t tiles = (q->rows + 15) / 16;
        const size_t slots = 4 * size_t(rounds);
        const size_t stride = q->k_pad * 8;
        const size_t raw_w_bytes = tiles * stride;
        const size_t scale_count = tiles * groups * 16;
        const uintptr_t waddr = reinterpret_cast<uintptr_t>(q->weights);
        const uintptr_t saddr = reinterpret_cast<uintptr_t>(q->scales);

        const WeightKey key{waddr, saddr, q->op, q->rows, q->cols, q->k_pad, rounds};

        // Detect incompatible packet reuse at the same weights pointer.
        auto pit = ptr_last_key.find(waddr);
        if (pit != ptr_last_key.end() && pit->second != key) {
            ++detailed.incompatible_packet_rejections;
            if ((cfg.flags & DG_RES_OPT_STRICT_PACKET_COMPAT) != 0) {
                return -7;
            }
        }

        auto it = weight_cache.find(key);
        if (it != weight_cache.end()) {
            const auto td = Clock::now();
            bool stale = (it->second.epoch != weight_epoch);
            if (!stale) {
                const uint64_t qfp = compute_quick_fingerprint(q->weights, raw_w_bytes, q->scales, scale_count);
                if (qfp != it->second.quick_fp) stale = true;
            }
            if (!stale && (cfg.flags & DG_RES_OPT_CHECK_WEIGHT_DIGEST) != 0) {
                const uint64_t fh_w = compute_full_digest(q->weights, raw_w_bytes);
                const uint64_t fh_s = compute_full_digest(reinterpret_cast<const uint8_t *>(q->scales),
                                                          scale_count * sizeof(uint16_t));
                if (fh_w != it->second.full_w_hash || fh_s != it->second.full_s_hash) stale = true;
            }
            detailed.digest_check_ns += ns_since(td);

            if (!stale) {
                // LRU touch: move to front.
                lru_list.splice(lru_list.begin(), lru_list, it->second.lru_it);
                ++stats.weight_cache_hits;
                ++detailed.weight_cache_hits;
                ++detailed.buffer_reuse_count;
                ptr_last_key[waddr] = key;
                *out_entry = &it->second;
                return 0;
            }

            // Stale cached weight detected -> reject and evict!
            ++detailed.stale_weight_rejections;
            evict_entry(it, false);
            if ((cfg.flags & DG_RES_OPT_REJECT_STALE_ERROR) != 0) {
                return -6;
            }
        }

        const size_t total_bytes = need_hrx_buf ? (chunks * chunk_weight_bytes) : 0;
        if (need_hrx_buf && total_bytes > max_weight_cache_bytes) {
            ++stats.weight_cache_misses;
            ++detailed.weight_cache_misses;
            return 0; // Too large for cache budget -> caller uses transient_w_bo.
        }

        ++stats.weight_cache_misses;
        ++detailed.weight_cache_misses;

        // Validate and pre-convert scales to FP32.
        const auto ts = Clock::now();
        WeightEntry entry;
        if (!validate_and_convert_scales(q->scales, scale_count, entry.scales_f32)) {
            return -2;
        }
        detailed.scale_prep_ns += ns_since(ts);

        const auto td = Clock::now();
        entry.epoch = weight_epoch;
        entry.raw_w_bytes = raw_w_bytes;
        entry.scale_count = scale_count;
        entry.quick_fp = compute_quick_fingerprint(q->weights, raw_w_bytes, q->scales, scale_count);
        entry.full_w_hash = compute_full_digest(q->weights, raw_w_bytes);
        entry.full_s_hash = compute_full_digest(reinterpret_cast<const uint8_t *>(q->scales),
                                                scale_count * sizeof(uint16_t));
        detailed.digest_check_ns += ns_since(td);

        entry.total_bytes = total_bytes;
        entry.chunk_bytes = chunk_weight_bytes;
        entry.chunks = chunks;
        entry.metas.reserve(chunks);
        for (size_t g0 = 0; g0 < groups; g0 += 32) {
            const size_t ng = std::min(size_t(32), groups - g0);
            for (size_t t0 = 0; t0 < tiles; t0 += slots) {
                const size_t nt = std::min(slots, tiles - t0);
                entry.metas.push_back(ChunkMeta{g0, ng, t0, nt});
            }
        }

        if (need_hrx_buf) {
            enforce_cache_budget(total_bytes);
            const auto ta = Clock::now();
            entry.buf.allocate(stream, total_bytes);
            detailed.buf_alloc_ns += ns_since(ta);
            ++stats.buffer_alloc_count;
            ++detailed.buffer_alloc_count;
            stats.weight_alloc_bytes += total_bytes;
            detailed.cache_resident_bytes += total_bytes;
            detailed.cache_peak_bytes = std::max(detailed.cache_peak_bytes, detailed.cache_resident_bytes);

            const auto tp = Clock::now();
            entry.refs.resize(chunks);
            for (size_t c = 0; c < chunks; ++c) {
                const size_t off = c * chunk_weight_bytes;
                pack_chunk(q, entry.metas[c].g0, entry.metas[c].ng, entry.metas[c].t0, entry.metas[c].nt,
                           stride, chunk_weight_bytes, entry.buf.ptr + off);
                entry.refs[c] = hrx_buffer_ref_t{entry.buf.handle, off, chunk_weight_bytes};
            }
            const auto tpf = Clock::now();
            const uint64_t pack_ns = ns_between(tp, tpf);
            detailed.packet_build_ns += pack_ns;
            stats.packet_ns += pack_ns;

            entry.buf.flush_range(0, total_bytes);
            const uint64_t flush_ns = ns_since(tpf);
            detailed.buf_flush_ns += flush_ns;
            stats.weight_upload_bytes += total_bytes;
            detailed.weight_upload_bytes += total_bytes;
            stats.weight_upload_ns += (pack_ns + flush_ns);
        }

        detailed.scale_cache_bytes += entry.scales_f32.size() * sizeof(float);
        lru_list.push_front(key);
        entry.lru_it = lru_list.begin();
        ptr_last_key[waddr] = key;
        auto [inserted, _] = weight_cache.emplace(key, std::move(entry));
        *out_entry = &inserted->second;
        return 0;
    }

    hrx_graph_exec_t get_or_build_graph(const WeightKey &wkey, const WeightEntry &wentry,
                                        uint32_t act_slot, const ExeSlot &exe,
                                        size_t chunk_out_bytes, bool single_act_slice) {
        const GraphKey gkey{wkey, act_slot};
        auto it = graph_cache.find(gkey);
        if (it != graph_cache.end()) {
            ++stats.graph_cache_hits;
            ++detailed.graph_cache_hits;
            return it->second;
        }
        ++stats.graph_cache_misses;
        ++detailed.graph_cache_misses;
        hrx_graph_t g = nullptr;
        hrx_check(hrx_graph_create(dev, 0, &g), "graph_create");
        hrx_graph_node_t prev = nullptr;
        try {
            for (size_t c = 0; c < wentry.chunks; ++c) {
                hrx_buffer_ref_t refs[3] = {
                    wentry.refs[c],
                    hrx_buffer_ref_t{act_bo[act_slot].handle, single_act_slice ? 0 : (c * 2048), 2048},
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

    void reduce_chunk_scalar(const Request *q, size_t g0, size_t ng, size_t t0, size_t nt,
                             size_t slots, const int32_t *dots, const float *scales_f32,
                             std::vector<float> &candidate) {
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
                    const size_t sidx = ((t0 + t) * groups + group) * 16 + r;
                    const float d = scales_f32 ? scales_f32[sidx] : f16_lut[q->scales[sidx]];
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

    void reduce_chunk(const Request *q, size_t g0, size_t ng, size_t t0, size_t nt,
                      size_t slots, const int32_t *dots, const float *scales_f32,
                      std::vector<float> &candidate) {
#if DG_HAS_X86_SIMD
        if (scales_f32 && (cfg.flags & DG_RES_OPT_FAST_REDUCE) != 0) {
            if (cpu_simd_level >= 2) {
                if (!reduce_chunk_avx512(q, g0, ng, t0, nt, slots, dots, scales_f32, candidate.data()))
                    throw std::runtime_error("invalid NPU dot word or nonzero padding");
                return;
            }
            if (cpu_simd_level >= 1) {
                if (!reduce_chunk_avx2(q, g0, ng, t0, nt, slots, dots, scales_f32, candidate.data()))
                    throw std::runtime_error("invalid NPU dot word or nonzero padding");
                return;
            }
        }
#endif
        reduce_chunk_scalar(q, g0, ng, t0, nt, slots, dots, scales_f32, candidate);
    }

    void close() {
        for (auto &kv : graph_cache) {
            if (kv.second) hrx_graph_exec_release(kv.second);
        }
        graph_cache.clear();
        for (auto &kv : weight_cache) {
            kv.second.buf.release();
        }
        weight_cache.clear();
        lru_list.clear();
        ptr_last_key.clear();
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
    sess->cpu_simd_level = detect_cpu_simd_level();
    for (uint32_t b = 0; b < 65536; ++b) {
        sess->f16_lut[b] = half_to_f32(static_cast<uint16_t>(b));
    }
    sess->cfg = *cfg;
    if (cfg->max_weight_cache_mb > 0) {
        sess->max_weight_cache_bytes = size_t(cfg->max_weight_cache_mb) * 1024ull * 1024ull;
    }
    sess->init_detailed_bounds();
    sess->detailed.session_cache_misses = 1;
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
        static bool g_hrx_gpu_initialized = false;
        static hrx_device_t g_shared_dev = nullptr;
        if (!g_hrx_gpu_initialized) {
            hrx_status_t st_init = hrx_gpu_initialize(0);
            if (!hrx_status_is_ok(st_init)) {
                const int code = hrx_status_code(st_init);
                hrx_status_ignore(st_init);
                if (code != HRX_STATUS_ALREADY_EXISTS) {
                    throw std::runtime_error("initialize status " + std::to_string(code));
                }
            }
            int count = 0;
            hrx_check(hrx_gpu_device_count(&count), "device_count");
            if (count != 1) throw std::runtime_error("expected exactly one HRX XDNA accelerator");
            hrx_check(hrx_gpu_device_get(0, &g_shared_dev), "device_get");
            g_hrx_gpu_initialized = true;
        }
        hrx_device_retain(g_shared_dev);
        sess->dev = g_shared_dev;

        // Query device memory & compute unit telemetry cleanly (ignore unsupported status codes).
        {
            uint64_t tmem = 0;
            hrx_status_t st = hrx_device_get_property(
                sess->dev, HRX_DEVICE_PROPERTY_TOTAL_MEMORY, &tmem, sizeof(tmem));
            if (hrx_status_is_ok(st)) {
                sess->detailed.device_total_memory_status = 0;
                sess->detailed.device_total_memory_bytes = tmem;
            } else {
                sess->detailed.device_total_memory_status = hrx_status_code(st);
                hrx_status_ignore(st);
            }
            size_t fbytes = 0, tbytes = 0;
            st = hrx_device_memory_info(sess->dev, &fbytes, &tbytes);
            if (hrx_status_is_ok(st)) {
                sess->detailed.device_memory_info_status = 0;
                sess->detailed.device_free_memory_bytes = fbytes;
                if (tbytes) sess->detailed.device_total_memory_bytes = tbytes;
            } else {
                sess->detailed.device_memory_info_status = hrx_status_code(st);
                hrx_status_ignore(st);
            }
            uint32_t cus = 0;
            st = hrx_device_get_property(sess->dev, HRX_DEVICE_PROPERTY_COMPUTE_UNITS, &cus, sizeof(cus));
            if (hrx_status_is_ok(st)) sess->detailed.device_compute_units = cus;
            else hrx_status_ignore(st);
        }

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
            sess->out_bo[s].allocate(sess->stream, kMaxTotalOutBytes);
            // Clean host cache lines once so production skip-poison never writes back dirty lines.
            std::memset(sess->out_bo[s].ptr, 0, kMaxTotalOutBytes);
            sess->out_bo[s].flush_range(0, kMaxTotalOutBytes);
            hrx_check(hrx_event_create(sess->dev, HRX_EVENT_FLAG_NONE, &sess->events[s]), "event_create");
            sess->stats.buffer_alloc_count += 2;
            sess->detailed.buffer_alloc_count += 2;
        }
        sess->transient_w_bo.allocate(sess->stream, kMaxChunkWeightBytes);
        ++sess->stats.buffer_alloc_count;
        ++sess->detailed.buffer_alloc_count;
        const auto t3 = Clock::now();

        sess->live_hrx = true;
        sess->stats.setup_init_ns = ns_between(t0, t1);
        sess->stats.setup_exe_ns = ns_between(t1, t2);
        sess->stats.setup_alloc_ns = ns_between(t2, t3);
        sess->stats.setup_total_ns = ns_between(t0, t3);

        sess->detailed.setup_init_ns = sess->stats.setup_init_ns;
        sess->detailed.setup_exe_ns = sess->stats.setup_exe_ns;
        sess->detailed.setup_alloc_ns = sess->stats.setup_alloc_ns;
        sess->detailed.setup_total_ns = sess->stats.setup_total_ns;
        sess->detailed.buf_alloc_ns = sess->stats.setup_alloc_ns;

        if (out_stats) *out_stats = sess->stats;
        return sess;
    } catch (const std::exception &e) {
        std::cerr << "dg_resident_open failed: " << e.what() << std::endl;
        sess->close();
        delete sess;
        return nullptr;
    } catch (...) {
        std::cerr << "dg_resident_open failed: unknown exception" << std::endl;
        sess->close();
        delete sess;
        return nullptr;
    }
}

extern "C" DG_EXPORT int dg_resident_set_config(void *handle, const ResidentConfig *cfg) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess || !cfg || cfg->abi_version != 1 || cfg->struct_bytes != sizeof(ResidentConfig)) return -1;
    const bool was_offline = (sess->cfg.flags & DG_RES_MODE_OFFLINE_CPU) != 0;
    const bool req_offline = (cfg->flags & DG_RES_MODE_OFFLINE_CPU) != 0;
    if (was_offline != req_offline) return -1;
    sess->cfg = *cfg;
    if (cfg->max_weight_cache_mb > 0) {
        sess->max_weight_cache_bytes = size_t(cfg->max_weight_cache_mb) * 1024ull * 1024ull;
        sess->detailed.max_cache_bytes = sess->max_weight_cache_bytes;
        sess->enforce_cache_budget(0);
    }
    sess->attempt_seq = 0;
    return 0;
}

extern "C" DG_EXPORT int dg_resident_get_stats(void *handle, ResidentStats *out) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess || !out) return -1;
    *out = sess->stats;
    return 0;
}

extern "C" DG_EXPORT int dg_resident_get_detailed_stats(void *handle, ResidentDetailedStats *out) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess || !out) return -1;
    *out = sess->detailed;
    for (size_t i = 0; i < 5; ++i) {
        if (out->op_min_call_ns[i] == std::numeric_limits<uint64_t>::max()) {
            out->op_min_call_ns[i] = 0;
        }
    }
    return 0;
}

extern "C" DG_EXPORT int dg_resident_invalidate_weights(void *handle, const void *weights_ptr) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess || !weights_ptr) return -1;
    return static_cast<int>(sess->invalidate_by_weights_ptr(weights_ptr));
}

extern "C" DG_EXPORT int dg_resident_invalidate_all(void *handle) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess) return -1;
    return static_cast<int>(sess->invalidate_all());
}

extern "C" DG_EXPORT int dg_resident_reset_stats(void *handle) {
    auto *sess = static_cast<ResidentSession *>(handle);
    if (!sess) return -1;
    sess->attempt_seq = 0;
    sess->op_seen_warm.fill(false);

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

    const auto d_res = sess->detailed.cache_resident_bytes;
    const auto d_peak = sess->detailed.cache_peak_bytes;
    const auto d_scale = sess->detailed.scale_cache_bytes;
    const auto d_tmem = sess->detailed.device_total_memory_bytes;
    const auto d_fmem = sess->detailed.device_free_memory_bytes;
    const auto d_mstat = sess->detailed.device_memory_info_status;
    const auto d_tmstat = sess->detailed.device_total_memory_status;
    const auto d_cu = sess->detailed.device_compute_units;
    sess->detailed = ResidentDetailedStats{};
    sess->init_detailed_bounds();
    sess->detailed.setup_total_ns = setup_total;
    sess->detailed.setup_init_ns = setup_init;
    sess->detailed.setup_exe_ns = setup_exe;
    sess->detailed.setup_alloc_ns = setup_alloc;
    sess->detailed.buffer_alloc_count = alloc_cnt;
    sess->detailed.cache_resident_bytes = d_res;
    sess->detailed.cache_peak_bytes = d_res;
    sess->detailed.scale_cache_bytes = d_scale;
    sess->detailed.device_total_memory_bytes = d_tmem;
    sess->detailed.device_free_memory_bytes = d_fmem;
    sess->detailed.device_memory_info_status = d_mstat;
    sess->detailed.device_total_memory_status = d_tmstat;
    sess->detailed.device_compute_units = d_cu;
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
    const unsigned rounds = choose_rounds(static_cast<uint32_t>(tiles), sess->cfg.flags);
    const size_t slots = 4 * size_t(rounds);
    const size_t stride = q->k_pad * 8;
    const size_t chunk_weight_bytes = slots * 16384;
    const size_t chunk_out_words = slots * 512;
    const size_t chunk_out_bytes = chunk_out_words * sizeof(int32_t);
    const size_t chunks = ((tiles + slots - 1) / slots) * ((groups + 31) / 32);

    if (tiles * stride + tiles * groups * 32 > 32 * 1024 * 1024 ||
        chunks == 0 || chunks > kMaxChunks || chunks * chunk_out_bytes > kMaxTotalOutBytes) {
        return -1;
    }

    try {
        for (size_t k = 0; k < q->k_pad; ++k) {
            if (q->qx[k] == -128 || (k >= q->cols && q->qx[k])) return -2;
        }
        for (size_t g = 0; g < groups; ++g) {
            if (!std::isfinite(q->sx[g]) || q->sx[g] < 0 || !std::isfinite(q->bx[g])) return -2;
        }

        const bool use_cache = (sess->cfg.flags & DG_RES_OPT_WEIGHT_CACHE) != 0;
        const bool use_fast_reduce = (sess->cfg.flags & DG_RES_OPT_FAST_REDUCE) != 0;
        const WeightEntry *wentry = nullptr;
        const float *scales_f32_ptr = nullptr;

        const auto tw_prep0 = Clock::now();
        if (use_cache) {
            const int wrc = sess->get_or_prepare_weights(
                q, rounds, chunks, chunk_weight_bytes, sess->live_hrx, &wentry);
            if (wrc != 0) return wrc;
            if (wentry) scales_f32_ptr = wentry->scales_f32.data();
        }
        if (!scales_f32_ptr) {
            const auto ts = Clock::now();
            if (!sess->validate_and_convert_scales(q->scales, tiles * groups * 16, sess->scratch_scales_f32)) {
                return -2;
            }
            sess->detailed.scale_prep_ns += ns_since(ts);
            if (use_fast_reduce) scales_f32_ptr = sess->scratch_scales_f32.data();
        }
        const uint64_t call_weight_prep_ns = ns_since(tw_prep0);

        sess->scratch_candidate.assign(tiles * 16, 0.0f);
        auto &candidate = sess->scratch_candidate;

        uint64_t call_act_prep_ns = 0;
        uint64_t call_submit_ns = 0;
        uint64_t call_wait_ns = 0;
        uint64_t call_readback_ns = 0;
        uint64_t call_reduce_ns = 0;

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
                    const uint64_t pns = ns_since(tp);
                    sess->stats.packet_ns += pns;
                    sess->detailed.packet_build_ns += pns;
                    const auto td = Clock::now();
                    for (size_t t = 0; t < slots; ++t) {
                        dg_q4p16_dots(sess->scratch_packet.data() + t * 16384, act, sess->scratch_dots.data() + t * 512);
                    }
                    const uint64_t dns = ns_since(td);
                    sess->stats.dispatch_submit_ns += dns;
                    call_submit_ns += dns;
                    const auto tr = Clock::now();
                    sess->reduce_chunk(q, g0, ng, t0, nt, slots, sess->scratch_dots.data(), scales_f32_ptr, candidate);
                    const uint64_t rns = ns_since(tr);
                    sess->stats.reduce_ns += rns;
                    call_reduce_ns += rns;
                }
            }
            if (std::any_of(candidate.begin(), candidate.end(), [](float v) { return !std::isfinite(v); }))
                return -4;
            std::memcpy(out, candidate.data(), count * sizeof(float));
            const uint64_t call_ns = ns_since(call_start);
            ++sess->stats.offline_calls;
            ++sess->stats.calls_by_op[q->op];
            sess->stats.npu_ns_by_op[q->op] += call_ns;
            ++sess->detailed.session_cache_hits;
            ++sess->detailed.op_calls[q->op];
            sess->detailed.op_chunks[q->op] += chunks;
            sess->detailed.op_total_ns[q->op] += call_ns;
            sess->detailed.op_weight_prep_ns[q->op] += call_weight_prep_ns;
            sess->detailed.op_dispatch_submit_ns[q->op] += call_submit_ns;
            sess->detailed.op_reduce_ns[q->op] += call_reduce_ns;
            sess->detailed.dispatch_submit_ns += call_submit_ns;
            sess->detailed.reduce_ns += call_reduce_ns;
            return 0;
        }

        ++sess->detailed.session_cache_hits;
        const auto &exe = sess->exe_for_rounds(rounds);
        const bool use_async = (sess->cfg.flags & DG_RES_OPT_ASYNC_BATCH) != 0;
        const bool use_graph = (sess->cfg.flags & DG_RES_OPT_GRAPH_EXEC) != 0;
        const bool use_double = (sess->cfg.flags & DG_RES_OPT_DOUBLE_BUFFER) != 0;
        const bool skip_poison = ((sess->cfg.flags & DG_RES_MODE_PRODUCTION) != 0) &&
                                 ((sess->cfg.flags & DG_RES_OPT_SKIP_OUT_POISON) != 0);

        std::array<ChunkMeta, kMaxChunks> metas{};
        if (wentry) {
            for (size_t c = 0; c < chunks; ++c) metas[c] = wentry->metas[c];
        } else {
            size_t c_idx = 0;
            for (size_t g0 = 0; g0 < groups; g0 += 32) {
                const size_t ng = std::min(size_t(32), groups - g0);
                for (size_t t0 = 0; t0 < tiles; t0 += slots) {
                    const size_t nt = std::min(slots, tiles - t0);
                    metas[c_idx++] = ChunkMeta{g0, ng, t0, nt};
                }
            }
        }
        // When all chunks share g0==0 (e.g. gate_up 9x32 with groups==32), stage only 1 activation slice!
        const bool single_act_slice = (groups <= 32);

        auto stage_acts_and_poison = [&](MappedBuffer &act_b, MappedBuffer &out_b,
                                         size_t start_c, size_t n_c, bool share_single) {
            const auto tp0 = Clock::now();
            const size_t act_slices = share_single ? 1 : n_c;
            for (size_t i = 0; i < act_slices; ++i) {
                const auto &m = metas[start_c + i];
                uint8_t *ap = act_b.ptr + i * 2048;
                std::memcpy(ap, q->qx + m.g0 * 64, m.ng * 64);
                if (m.ng < 32) std::memset(ap + m.ng * 64, 0, (32 - m.ng) * 64);
            }
            const auto tp1 = Clock::now();
            act_b.flush_range(0, act_slices * 2048);
            const auto tp2 = Clock::now();
            sess->detailed.act_stage_ns += ns_between(tp0, tp1);
            sess->detailed.buf_flush_ns += ns_between(tp1, tp2);
            sess->stats.act_upload_bytes += act_slices * 2048;

            if (!skip_poison) {
                const auto tpo0 = Clock::now();
                std::memset(out_b.ptr, 0xa5, n_c * chunk_out_bytes);
                const auto tpo1 = Clock::now();
                out_b.flush_range(0, n_c * chunk_out_bytes);
                const auto tpo2 = Clock::now();
                sess->detailed.out_poison_ns += ns_between(tpo0, tpo1);
                sess->detailed.buf_flush_ns += ns_between(tpo1, tpo2);
            }
            const uint64_t total_ap = ns_since(tp0);
            sess->stats.act_prep_ns += total_ap;
            call_act_prep_ns += total_ap;
        };

        if (wentry && use_graph) {
            auto &act_b = sess->act_bo[0];
            auto &out_b = sess->out_bo[0];
            sess->detailed.buffer_reuse_count += 2;
            stage_acts_and_poison(act_b, out_b, 0, chunks, single_act_slice);

            const WeightKey wkey{
                reinterpret_cast<uintptr_t>(q->weights),
                reinterpret_cast<uintptr_t>(q->scales),
                q->op, q->rows, q->cols, q->k_pad, rounds
            };
            const auto ts = Clock::now();
            auto gx = sess->get_or_build_graph(wkey, *wentry, 0, exe, chunk_out_bytes, single_act_slice);
            hrx_check(hrx_graph_exec_launch(gx, sess->stream), "graph_exec_launch");
            const auto tsync = Clock::now();
            call_submit_ns += ns_between(ts, tsync);
            hrx_check(hrx_stream_synchronize(sess->stream), "graph_sync");
            const auto tend = Clock::now();
            call_wait_ns += ns_between(tsync, tend);

            out_b.invalidate_range(0, chunks * chunk_out_bytes);
            sess->stats.output_readback_bytes += chunks * chunk_out_bytes;
            const auto tread = Clock::now();
            const uint64_t rb_ns = ns_between(tend, tread);
            call_readback_ns += rb_ns;
            sess->detailed.buf_invalidate_ns += rb_ns;

            const auto tred = Clock::now();
            for (size_t c = 0; c < chunks; ++c) {
                const auto *dots = reinterpret_cast<const int32_t *>(out_b.ptr + c * chunk_out_bytes);
                sess->reduce_chunk(q, metas[c].g0, metas[c].ng, metas[c].t0, metas[c].nt,
                                   slots, dots, scales_f32_ptr, candidate);
            }
            call_reduce_ns += ns_since(tred);
        } else if (wentry && use_double && chunks > 1) {
            for (size_t c = 0; c < chunks; ++c) {
                const uint32_t cur = static_cast<uint32_t>(c & 1);
                auto &act_b = sess->act_bo[cur];
                auto &out_b = sess->out_bo[cur];
                sess->detailed.buffer_reuse_count += 2;
                stage_acts_and_poison(act_b, out_b, c, 1, false);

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
                call_submit_ns += ns_since(ts);

                if (c > 0) {
                    const uint32_t prev = static_cast<uint32_t>((c - 1) & 1);
                    const auto tw = Clock::now();
                    hrx_check(hrx_event_synchronize(sess->events[prev]), "event_sync_prev");
                    const auto trb = Clock::now();
                    call_wait_ns += ns_between(tw, trb);
                    sess->out_bo[prev].invalidate_range(0, chunk_out_bytes);
                    sess->stats.output_readback_bytes += chunk_out_bytes;
                    const auto tred = Clock::now();
                    const uint64_t rb_ns = ns_between(trb, tred);
                    call_readback_ns += rb_ns;
                    sess->detailed.buf_invalidate_ns += rb_ns;
                    const auto *dots = reinterpret_cast<const int32_t *>(sess->out_bo[prev].ptr);
                    sess->reduce_chunk(q, metas[c - 1].g0, metas[c - 1].ng, metas[c - 1].t0, metas[c - 1].nt,
                                       slots, dots, scales_f32_ptr, candidate);
                    call_reduce_ns += ns_since(tred);
                }
            }
            const uint32_t last = static_cast<uint32_t>((chunks - 1) & 1);
            const auto tw = Clock::now();
            hrx_check(hrx_event_synchronize(sess->events[last]), "event_sync_last");
            const auto trb = Clock::now();
            call_wait_ns += ns_between(tw, trb);
            sess->out_bo[last].invalidate_range(0, chunk_out_bytes);
            sess->stats.output_readback_bytes += chunk_out_bytes;
            const auto tred = Clock::now();
            const uint64_t rb_ns = ns_between(trb, tred);
            call_readback_ns += rb_ns;
            sess->detailed.buf_invalidate_ns += rb_ns;
            const auto *dots = reinterpret_cast<const int32_t *>(sess->out_bo[last].ptr);
            sess->reduce_chunk(q, metas[chunks - 1].g0, metas[chunks - 1].ng, metas[chunks - 1].t0,
                               metas[chunks - 1].nt, slots, dots, scales_f32_ptr, candidate);
            call_reduce_ns += ns_since(tred);
        } else if (wentry && use_async) {
            auto &act_b = sess->act_bo[0];
            auto &out_b = sess->out_bo[0];
            sess->detailed.buffer_reuse_count += 2;
            stage_acts_and_poison(act_b, out_b, 0, chunks, single_act_slice);

            const auto ts = Clock::now();
            for (size_t c = 0; c < chunks; ++c) {
                hrx_buffer_ref_t refs[3] = {
                    wentry->refs[c],
                    hrx_buffer_ref_t{act_b.handle, single_act_slice ? 0 : (c * 2048), 2048},
                    hrx_buffer_ref_t{out_b.handle, c * chunk_out_bytes, chunk_out_bytes},
                };
                hrx_check(hrx_stream_dispatch(sess->stream, exe.exe, exe.ordinal, &sess->dispatch_cfg,
                                              nullptr, 0, refs, 3, HRX_DISPATCH_FLAG_NONE), "dispatch_async");
            }
            const auto tsync = Clock::now();
            call_submit_ns += ns_between(ts, tsync);
            hrx_check(hrx_stream_synchronize(sess->stream), "sync_async");
            const auto tend = Clock::now();
            call_wait_ns += ns_between(tsync, tend);

            out_b.invalidate_range(0, chunks * chunk_out_bytes);
            sess->stats.output_readback_bytes += chunks * chunk_out_bytes;
            const auto tread = Clock::now();
            const uint64_t rb_ns = ns_between(tend, tread);
            call_readback_ns += rb_ns;
            sess->detailed.buf_invalidate_ns += rb_ns;

            const auto tred = Clock::now();
            for (size_t c = 0; c < chunks; ++c) {
                const auto *dots = reinterpret_cast<const int32_t *>(out_b.ptr + c * chunk_out_bytes);
                sess->reduce_chunk(q, metas[c].g0, metas[c].ng, metas[c].t0, metas[c].nt,
                                   slots, dots, scales_f32_ptr, candidate);
            }
            call_reduce_ns += ns_since(tred);
        } else {
            auto &act_b = sess->act_bo[0];
            auto &out_b = sess->out_bo[0];
            for (size_t c = 0; c < chunks; ++c) {
                hrx_buffer_ref_t wref{};
                if (wentry) {
                    wref = wentry->refs[c];
                } else {
                    if (!use_cache) {
                        ++sess->stats.weight_cache_misses;
                        ++sess->detailed.weight_cache_misses;
                    }
                    sess->detailed.buffer_reuse_count += 1;
                    const auto tw = Clock::now();
                    sess->pack_chunk(q, metas[c].g0, metas[c].ng, metas[c].t0, metas[c].nt,
                                     stride, chunk_weight_bytes, sess->transient_w_bo.ptr);
                    const auto twf = Clock::now();
                    const uint64_t pns = ns_between(tw, twf);
                    sess->stats.packet_ns += pns;
                    sess->detailed.packet_build_ns += pns;
                    sess->transient_w_bo.flush_range(0, chunk_weight_bytes);
                    const uint64_t fns = ns_since(twf);
                    sess->detailed.buf_flush_ns += fns;
                    sess->stats.weight_upload_bytes += chunk_weight_bytes;
                    sess->detailed.weight_upload_bytes += chunk_weight_bytes;
                    sess->stats.weight_upload_ns += (pns + fns);
                    wref = hrx_buffer_ref_t{sess->transient_w_bo.handle, 0, chunk_weight_bytes};
                }
                sess->detailed.buffer_reuse_count += 2;
                stage_acts_and_poison(act_b, out_b, c, 1, false);

                const auto ts = Clock::now();
                hrx_buffer_ref_t refs[3] = {
                    wref,
                    hrx_buffer_ref_t{act_b.handle, 0, 2048},
                    hrx_buffer_ref_t{out_b.handle, 0, chunk_out_bytes},
                };
                hrx_check(hrx_stream_dispatch(sess->stream, exe.exe, exe.ordinal, &sess->dispatch_cfg,
                                              nullptr, 0, refs, 3, HRX_DISPATCH_FLAG_NONE), "dispatch_seq");
                const auto tsync = Clock::now();
                call_submit_ns += ns_between(ts, tsync);
                hrx_check(hrx_stream_synchronize(sess->stream), "sync_seq");
                const auto tend = Clock::now();
                call_wait_ns += ns_between(tsync, tend);

                out_b.invalidate_range(0, chunk_out_bytes);
                sess->stats.output_readback_bytes += chunk_out_bytes;
                const auto tred = Clock::now();
                const uint64_t rb_ns = ns_between(tend, tred);
                call_readback_ns += rb_ns;
                sess->detailed.buf_invalidate_ns += rb_ns;
                const auto *dots = reinterpret_cast<const int32_t *>(out_b.ptr);
                sess->reduce_chunk(q, metas[c].g0, metas[c].ng, metas[c].t0, metas[c].nt,
                                   slots, dots, scales_f32_ptr, candidate);
                call_reduce_ns += ns_since(tred);
            }
        }

        if (std::any_of(candidate.begin(), candidate.end(), [](float v) { return !std::isfinite(v); }))
            return -4;
        std::memcpy(out, candidate.data(), count * sizeof(float));

        const uint64_t call_ns = ns_since(call_start);
        sess->stats.dispatch_submit_ns += call_submit_ns;
        sess->stats.sync_wait_ns += call_wait_ns;
        sess->stats.readback_ns += call_readback_ns;
        sess->stats.reduce_ns += call_reduce_ns;
        ++sess->stats.npu_calls;
        ++sess->stats.calls_by_op[q->op];
        sess->stats.npu_ns_by_op[q->op] += call_ns;

        sess->detailed.dispatch_submit_ns += call_submit_ns;
        sess->detailed.dispatch_wait_ns += call_wait_ns;
        sess->detailed.readback_ns += call_readback_ns;
        sess->detailed.reduce_ns += call_reduce_ns;

        const uint32_t op = q->op;
        ++sess->detailed.op_calls[op];
        sess->detailed.op_chunks[op] += chunks;
        sess->detailed.op_total_ns[op] += call_ns;
        sess->detailed.op_weight_prep_ns[op] += call_weight_prep_ns;
        sess->detailed.op_act_prep_ns[op] += call_act_prep_ns;
        sess->detailed.op_dispatch_submit_ns[op] += call_submit_ns;
        sess->detailed.op_dispatch_wait_ns[op] += call_wait_ns;
        sess->detailed.op_readback_ns[op] += call_readback_ns;
        sess->detailed.op_reduce_ns[op] += call_reduce_ns;
        if (call_ns < sess->detailed.op_min_call_ns[op]) sess->detailed.op_min_call_ns[op] = call_ns;
        if (call_ns > sess->detailed.op_max_call_ns[op]) sess->detailed.op_max_call_ns[op] = call_ns;
        if (sess->op_seen_warm[op]) {
            ++sess->detailed.op_warm_calls[op];
            sess->detailed.op_warm_chunks[op] += chunks;
            sess->detailed.op_warm_total_ns[op] += call_ns;
            sess->detailed.op_warm_dispatch_wait_ns[op] += call_wait_ns;
            sess->detailed.op_warm_reduce_ns[op] += call_reduce_ns;
        } else {
            sess->op_seen_warm[op] = true;
        }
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
