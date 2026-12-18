#include <stdint.h>

// ABI: 4096 i8 weights, 128 i32 input words, 128 i32 output words.
// Input [64..66]: minimum, maximum, tolerance. Output [64..67]:
// completed passes, last max delta, converged, status (0 or -1).
extern "C" void dg_tile64(const int8_t *w, const int32_t *in, int32_t *out) {
    constexpr int N = 64;
    int32_t a[N], b[N];
    for (int i = 0; i < 128; ++i) out[i] = 0;
    const int32_t lo = in[64], hi = in[65], tol = in[66];
    out[67] = -1;
    if (lo < 1 || hi < lo || hi > 64 || tol < 0 || tol > 65535) return;
    for (int i = 0; i < N; ++i) {
        if (in[i] < -32768 || in[i] > 32767) return;
        a[i] = in[i];
    }
    for (int32_t k = 1; k <= hi; ++k) {
        int32_t delta = 0;
        for (int i = 0; i < N; ++i) {
            int32_t s = 0; // |s| <= 64*128*32768 = 2^28
            for (int j = 0; j < N; ++j) s += int32_t(w[i*N+j]) * a[j];
            int32_t v = a[i] + s / 256;
            if (v > 32767) v = 32767;
            if (v < -32768) v = -32768;
            b[i] = v;
            int32_t d = v - a[i];
            if (d < 0) d = -d;
            if (d > delta) delta = d;
        }
        for (int i = 0; i < N; ++i) a[i] = b[i];
        out[64] = k;
        out[65] = delta;
        if (k >= lo && delta <= tol) {
            out[66] = 1;
            break;
        }
    }
    for (int i = 0; i < N; ++i) out[i] = a[i];
    out[67] = 0;
}
