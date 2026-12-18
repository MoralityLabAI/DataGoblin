#include <cassert>
#include <cstdio>
#include <cstdint>
extern "C" {
#include "xdna_loop.h"
void dg_tile64(const int8_t *, const int32_t *, int32_t *);
}

static uint32_t rng = 0x482032adu;
static uint32_t next() { rng = rng * 1664525u + 1013904223u; return rng; }

int main() {
    int8_t w[4096];
    int32_t in[128] = {}, out[128];
    unsigned cases = 0;
    for (int seed = 0; seed < 64; ++seed) {
        for (int i = 0; i < 4096; ++i) {
            switch (seed % 8) {
                case 0: w[i] = 0; break;
                case 1: w[i] = i / 64 == i % 64 ? -128 : 0; break;
                case 2: w[i] = -128; break;
                case 3: w[i] = 127; break;
                case 4: w[i] = static_cast<int8_t>(int(next() % 7u) - 3); break;
                default: w[i] = static_cast<int8_t>(int((next() >> 16) % 256u) - 128);
            }
        }
        for (int i = 0; i < 64; ++i) {
            in[i] = int((next() >> 8) % 65536u) - 32768;
            if (seed % 8 == 2) in[i] = -32768;
            if (seed % 8 == 3) in[i] = 32767;
        }
        const int policies[][3] = {{1,1,0},{2,2,0},{3,3,0},{4,4,0},
            {8,8,0},{16,16,0},{32,32,0},{64,64,0},{1,64,0},
            {2,8,8},{3,16,256},{4,64,65535}};
        struct dg_q8 q = {w, 64};
        for (const auto &p : policies) {
            int16_t state[64], scratch[64];
            for (int i = 0; i < 64; ++i) state[i] = static_cast<int16_t>(in[i]);
            in[64] = p[0]; in[65] = p[1]; in[66] = p[2];
            dg_tile64(w, in, out);
            struct dg_loop_stats stats;
            assert(dg_loop_run(state, scratch, 64, p[0], p[1], p[2],
                               dg_q8_step, &q, &stats) == 0);
            for (int i = 0; i < 64; ++i) assert(out[i] == state[i]);
            assert(out[64] == int(stats.steps) && out[65] == int(stats.max_delta));
            assert(out[66] == stats.converged && out[67] == 0);
            for (int i = 68; i < 128; ++i) assert(out[i] == 0);
            ++cases;
        }
    }
    in[64] = 0; dg_tile64(w, in, out); assert(out[67] == -1 && out[64] == 0);
    in[64] = 1; in[65] = 65; dg_tile64(w, in, out); assert(out[67] == -1);
    in[65] = 1; in[66] = -1; dg_tile64(w, in, out); assert(out[67] == -1);
    in[66] = 65536; dg_tile64(w, in, out); assert(out[67] == -1);
    in[66] = 0; in[0] = 32768; dg_tile64(w, in, out); assert(out[67] == -1);
    std::printf("PASS: %u tile64 cases, %u state coordinates, 5 invalid controls\n", cases, cases*64);
}
