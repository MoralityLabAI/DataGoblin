#include "session256.h"

extern "C" void dg_pack256(const int8_t *rowmajor, int8_t *packed) {
    for (int r = 0; r < DG_S_N; r += DG_S_LANES)
        for (int j = 0; j < DG_S_N; ++j)
            for (int l = 0; l < DG_S_LANES; ++l)
                packed[r*DG_S_N+j*DG_S_LANES+l] = rowmajor[(r+l)*DG_S_N+j];
}
extern "C" void dg_session256_cpu(const int8_t *packed, const int32_t *input, int32_t *output) {
    int32_t state[DG_S_WORDS], dots[DG_S_SHARDS][DG_S_ROWS];
    dg_session_init(input,output);
    for (int r = 0; r < DG_S_JOBS*DG_S_ROUNDS; ++r) {
        dg_session_emit(input,output,state);
        for (int s = 0; s < DG_S_SHARDS; ++s)
            dg_row256(packed+s*DG_S_SHARD_WEIGHT,state,dots[s]);
        dg_session_advance(input,output,dots[0],dots[1],dots[2],dots[3]);
    }
    dg_session_finish(output);
}
