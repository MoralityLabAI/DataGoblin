#include <cmath>
#include <cstdint>

// Host only. Existing CPU quantizer supplies sx, bx and decoded f16 scales d.
// Accumulator is initialized by caller and carried across successive K chunks.
// Build with -ffp-contract=off: scalar and explicit FMA policies stay distinct.
extern "C" void dg_q4p16_accumulate(const int32_t *dots, const float *d,
        const float *sx, const float *bx, unsigned groups, int fused, float *acc) {
    for (unsigned g = 0; g < groups; ++g) {
        for (unsigned r = 0; r < 16; ++r) {
            unsigned k = g*16+r;
            if (fused) {
                float t = std::fma(float(dots[k]), sx[g], bx[g]);
                acc[r] = std::fma(d[k], t, acc[r]);
            } else {
                acc[r] += d[k] * (float(dots[k]) * sx[g] + bx[g]);
            }
        }
    }
}
