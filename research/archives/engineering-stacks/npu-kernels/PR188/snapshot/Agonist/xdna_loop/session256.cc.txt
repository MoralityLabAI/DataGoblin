#include "session256.h"

namespace {
constexpr int N = DG_S_N, P = DG_S_WORDS, C = 260;
bool valid(const int32_t *p) {
    if (p[N] < 1 || p[N+1] < p[N] || p[N+1] > DG_S_ROUNDS || p[N+2] < 0 || p[N+2] > 65535)
        return false;
    for (int i = 0; i < N; ++i) if (p[i] < -32768 || p[i] > 32767) return false;
    return true;
}
bool active(const int32_t *p, const int32_t *q) {
    return q[N+3] == 0 && !q[N+2] && q[N] < p[N+1];
}
}
extern "C" void dg_session_init(const int32_t *input, int32_t *output) {
    for (int i = 0; i < DG_S_BATCH; ++i) output[i] = 0;
    for (int j = 0; j < DG_S_JOBS; ++j) {
        const int32_t *p = input + j*P;
        int32_t *q = output + j*P;
        if (!valid(p)) { q[N+3] = -1; continue; }
        for (int i = 0; i < N; ++i) q[i] = p[i];
    }
}
extern "C" void dg_session_emit(const int32_t *input, const int32_t *output, int32_t *state) {
    for (int i = 0; i < P; ++i) state[i] = 0;
    const int round = output[C];
    if (round < 0 || round >= DG_S_JOBS*DG_S_ROUNDS) return;
    const int offset = (round / DG_S_ROUNDS)*P;
    const int32_t *p = input + offset, *q = output + offset;
    if (!active(p,q)) return;
    for (int i = 0; i < N; ++i) state[i] = q[i];
    state[N] = 1;
}
extern "C" void dg_session_advance(const int32_t *input, int32_t *output, const int32_t *d0,
                                    const int32_t *d1, const int32_t *d2, const int32_t *d3) {
    const int round = output[C];
    if (round < 0 || round >= DG_S_JOBS*DG_S_ROUNDS) return;
    const int offset = (round / DG_S_ROUNDS)*P;
    const int32_t *p = input + offset;
    int32_t *q = output + offset;
    if (active(p,q)) {
        const int32_t *ds[DG_S_SHARDS] = {d0,d1,d2,d3};
        int32_t delta = 0;
        for (int i = 0; i < N; ++i) {
            int32_t v = q[i] + ds[i/DG_S_ROWS][i%DG_S_ROWS] / 256;
            if (v > 32767) v = 32767;
            if (v < -32768) v = -32768;
            int32_t d = v - q[i];
            if (d < 0) d = -d;
            if (d > delta) delta = d;
            q[i] = v;
        }
        ++q[N];
        q[N+1] = delta;
        q[N+2] = int(q[N] >= p[N] && delta <= p[N+2]);
    }
    output[C] = round + 1;
}
extern "C" void dg_session_finish(int32_t *output) { output[C] = 0; }
extern "C" void dg_session_advance_joined(const int32_t *input, int32_t *output, const int32_t *dots) {
    dg_session_advance(input, output, dots, dots+DG_S_ROWS, dots+2*DG_S_ROWS, dots+3*DG_S_ROWS);
}
