#include "session256.h"

// Eight adjacent output rows share the same activation. Contiguous packed
// weight lanes permit SIMD across independent sums (no horizontal reduction).
// Valid activation magnitude <= 32768; |dot| <= 256*128*32768 = 2^30.
extern "C" void dg_row256(const int8_t *w, const int32_t *state, int32_t *dots) {
    if (!state[DG_S_N]) {
        for (int i = 0; i < DG_S_ROWS; ++i) dots[i] = 0;
        return;
    }
    for (int r = 0; r < DG_S_ROWS; r += DG_S_LANES) {
        int32_t sum[DG_S_LANES] = {};
        for (int j = 0; j < DG_S_N; ++j) {
            const int32_t x = state[j];
            const int8_t *p = w + r * DG_S_N + j * DG_S_LANES;
            for (int l = 0; l < DG_S_LANES; ++l) sum[l] += int32_t(p[l]) * x;
        }
        for (int l = 0; l < DG_S_LANES; ++l) dots[r+l] = sum[l];
    }
}
