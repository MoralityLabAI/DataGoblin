#include <stdint.h>

// Q4P16: 32 groups of 64 K values, 16 output rows per tile.
// Each 16-byte quarter of a packed chunk stores four rows of eight nibbles.
// Low/high nibble order maps to activation lanes [0,4,1,5,2,6,3,7].
// The host keeps the original scale and bias reduction, with no ABI changes.
#ifndef DG_HOST_TEST
#include <aie_api/aie.hpp>

static inline aie::vector<int16, 32> activation_lanes(const int8_t *x) {
    alignas(16) int16 lanes[8];
    for (unsigned j = 0; j < 4; ++j) {
        lanes[2*j] = x[j];
        lanes[2*j+1] = x[j+4];
    }
    const auto v = aie::load_v<8>(lanes);
    return aie::concat(v, v, v, v);
}

static inline aie::vector<int16, 32> weight_lanes(const uint8_t *p) {
    const auto nibbles = aie::load_v<16>(p).template cast_to<uint4>();
    const auto bytes = aie::unpack(nibbles);
    return aie::unpack(bytes).template cast_to<int16>();
}

static inline void finish(const aie::accum<acc32, 32>& a, int32_t *out) {
    const auto v32 = a.template to_vector<int32>();
    const auto v16 = aie::add(aie::filter_even(v32), aie::filter_odd(v32));
    const auto v8 = aie::add(aie::filter_even(v16), aie::filter_odd(v16));
    const auto v4 = aie::add(aie::filter_even(v8), aie::filter_odd(v8));
    aie::store_v(out, v4);
}

extern "C" void dg_q4p16_dots(const uint8_t *packed, const int8_t *qx, int32_t *out) {
    for (unsigned g = 0; g < 32; ++g) {
        auto a0 = aie::zeros<acc32, 32>();
        auto a1 = aie::zeros<acc32, 32>();
        auto a2 = aie::zeros<acc32, 32>();
        auto a3 = aie::zeros<acc32, 32>();
        for (unsigned c = 0; c < 8; ++c) {
            const auto *p = packed + (g*8+c)*64;
            const auto x = activation_lanes(qx + g*64+c*8);
            a0 = aie::mac(a0, weight_lanes(p), x);
            a1 = aie::mac(a1, weight_lanes(p+16), x);
            a2 = aie::mac(a2, weight_lanes(p+32), x);
            a3 = aie::mac(a3, weight_lanes(p+48), x);
        }
        finish(a0, out+g*16);
        finish(a1, out+g*16+4);
        finish(a2, out+g*16+8);
        finish(a3, out+g*16+12);
    }
}
#else
// Portable emulation of the vector lane schedule; only for host qualification.
extern "C" void dg_q4p16_dots(const uint8_t *packed, const int8_t *qx, int32_t *out) {
    for (unsigned g = 0; g < 32; ++g) {
        int32_t acc[4][32] = {};
        for (unsigned c = 0; c < 8; ++c) {
            const auto *p = packed + (g*8+c)*64;
            const auto *x = qx + g*64+c*8;
            for (unsigned q = 0; q < 4; ++q) {
                for (unsigned lane = 0; lane < 32; ++lane) {
                    const unsigned j = lane%8;
                    const unsigned nib = (p[q*16+lane/2] >> ((lane%2)*4)) & 15u;
                    acc[q][lane] += int32_t(nib)*x[j/2+(j%2)*4];
                }
            }
        }
        for (unsigned q = 0; q < 4; ++q) {
            for (unsigned r = 0; r < 4; ++r) {
                int32_t sum = 0;
                for (unsigned j = 0; j < 8; ++j) sum += acc[q][8*r+j];
                out[g*16+q*4+r] = sum;
            }
        }
    }
}
#endif
