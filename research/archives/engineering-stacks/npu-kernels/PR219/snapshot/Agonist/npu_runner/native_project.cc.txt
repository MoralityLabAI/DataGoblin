#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define DG_EXPORT __declspec(dllexport)
#else
#define DG_EXPORT __attribute__((visibility("default")))
#endif

// Same ABI as the source-pinned Rust shadow_projection::Request, version 1.
struct Request {
    uint32_t abi_version, struct_bytes, physical, visit, position, op, first_row;
    uint32_t rows, cols, k_pad, full_rows, fused, split_active;
    const uint8_t *weights;
    const uint16_t *scales;
    const int8_t *qx;
    const float *sx, *bx;
};
using Dispatch = int (*)(void *, const uint8_t *, size_t, const int8_t *, size_t,
                         int32_t *, size_t, int64_t *, size_t);
using Clock = std::chrono::steady_clock;
static int64_t ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

extern "C" void dg_q4p16_dots(const uint8_t *, const int8_t *, int32_t *);

static float half(uint16_t bits) {
    // Every finite binary16 value is represented exactly in FP32.
    const unsigned e = (bits>>10)&31u, m = bits&1023u;
    uint32_t f = uint32_t(bits&0x8000u)<<16;
    if (e == 31) f |= 0x7f800000u | (m<<13);
    else if (e) f |= ((e+112u)<<23) | (m<<13);
    else if (m) {
        unsigned v = m, exp = 113;
        while (!(v&1024u)) { v <<= 1; --exp; }
        f |= (exp<<23) | ((v&1023u)<<13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static int cpu_dispatch(void *, const uint8_t *w, size_t wb, const int8_t *x, size_t xb,
                        int32_t *y, size_t yw, int64_t *times, size_t nt) {
    if (xb != 2048 || wb%16384 || yw != wb/32 || nt != 4) return -1;
    const auto start = Clock::now();
    for (size_t t=0; t<wb/16384; ++t) dg_q4p16_dots(w+t*16384, x, y+t*512);
    times[0]=0; times[1]=ns(start); times[2]=0; times[3]=times[1];
    return 0;
}

static int project(const Request *q, float *out, size_t count, unsigned rounds,
                   void *ctx, Dispatch dispatch, int64_t *timings, size_t timing_count) {
    if (!q || !out || !dispatch || !timings || q->abi_version != 1 || q->struct_bytes != sizeof(Request) ||
        q->first_row || q->rows != q->full_rows || !q->rows || q->rows > 32768 || count != q->rows ||
        !q->cols || q->cols > 16384 || q->k_pad != (q->cols+63)/64*64 ||
        (q->op != 1 && q->op != 2) || q->fused > 1 || q->split_active > q->fused ||
        !q->weights || !q->scales || !q->qx || !q->sx || !q->bx ||
        (rounds != 8 && rounds != 32 && rounds != 280)) return -1;
    const size_t groups=q->k_pad/64, tiles=(q->rows+15)/16, slots=4*rounds;
    const size_t stride=q->k_pad*8, weight_bytes=slots*16384, dot_words=slots*512;
    const size_t calls=((tiles+slots-1)/slots)*((groups+31)/32);
    if (tiles*stride+tiles*groups*32 > 32*1024*1024 || calls > 5 || timing_count != calls*6) return -1;
    try {
        for (size_t k=0;k<q->k_pad;++k)
            if (q->qx[k] == -128 || (k>=q->cols && q->qx[k])) return -2;
        for (size_t g=0;g<groups;++g)
            if (!std::isfinite(q->sx[g]) || q->sx[g]<0 || !std::isfinite(q->bx[g])) return -2;
        // Precheck every weight scale before touching the device.
        for (size_t j=0;j<tiles*groups*16;++j)
            if (!std::isfinite(half(q->scales[j])) || half(q->scales[j])<0) return -2;
        std::vector<float> candidate(tiles*16, 0.0f);
        std::vector<uint8_t> packet;
        std::vector<int32_t> dots(dot_words);
        size_t call=0;
        for (size_t g0=0;g0<groups;g0+=32) {
            const size_t ng=std::min(size_t(32),groups-g0);
            int8_t act[2048]={};
            std::memcpy(act,q->qx+g0*64,ng*64);
            for (size_t t0=0;t0<tiles;t0+=slots) {
                const auto start=Clock::now();
                const size_t nt=std::min(slots,tiles-t0);
                const uint8_t *w;
                if (groups==32 && nt==slots) w=q->weights+t0*stride;
                else {
                    packet.assign(weight_bytes,0);
                    for (size_t t=0;t<nt;++t) {
                        auto *dest=packet.data()+t*16384;
                        std::memcpy(dest,q->weights+(t0+t)*stride+g0*512,ng*512);
                        std::memset(dest+ng*512,0x88,(32-ng)*512);
                    }
                    w=packet.data();
                }
                std::fill(dots.begin(),dots.end(),INT32_MIN);
                int64_t *tm=timings+call*6;
                tm[0]=ns(start);
                if (dispatch(ctx,w,weight_bytes,act,2048,dots.data(),dot_words,tm+1,4)) return -3;
                if (tm[1]<0 || tm[2]<0 || tm[3]<0 || tm[4]<0 || tm[1]+tm[2]+tm[3]!=tm[4]) return -3;
                const auto reduce=Clock::now();
                for (size_t t=0;t<slots;++t) {
                    for (size_t g=0;g<32;++g) {
                        for (size_t r=0;r<16;++r) {
                            const int32_t v=dots[t*512+g*16+r];
                            if (v < -122880 || v > 122880 || ((t>=nt || g>=ng) && v!=0)) return -4;
                            if (t>=nt || g>=ng) continue;
                            const size_t row=(t0+t)*16+r, group=g0+g;
                            const float d=half(q->scales[((t0+t)*groups+group)*16+r]);
                            if (q->fused) {
                                const float z=std::fma(float(v),q->sx[group],q->bx[group]);
                                candidate[row]=std::fma(d,z,candidate[row]);
                            } else {
                                candidate[row]+=d*(float(v)*q->sx[group]+q->bx[group]);
                            }
                        }
                    }
                }
                tm[5]=ns(reduce);
                ++call;
            }
        }
        if (call!=calls || std::any_of(candidate.begin(),candidate.end(),[](float v){return !std::isfinite(v);}))
            return -4;
        std::memcpy(out,candidate.data(),count*sizeof(float));
        return 0;
    } catch (...) { return -5; }
}

extern "C" DG_EXPORT int dg_project_native(const Request *q, float *out, size_t count, unsigned rounds,
                            void *ctx, Dispatch dispatch, int64_t *timings, size_t timing_count) {
    if (!ctx || !dispatch) return -1;
    return project(q,out,count,rounds,ctx,dispatch,timings,timing_count);
}

extern "C" DG_EXPORT int dg_project_cpu(const Request *q, float *out, size_t count, unsigned rounds,
                            void *ctx, Dispatch dispatch, int64_t *timings, size_t timing_count) {
    if (ctx || dispatch) return -1;
    return project(q,out,count,rounds,nullptr,cpu_dispatch,timings,timing_count);
}
