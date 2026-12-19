#include <stdint.h>

// CPU runner Q4P16 tile: [group=32][chunk=8][row=16][byte=4].
// The low/high nibbles encode adjacent groups of four K values, +8 biased.
// Return raw unsigned-nibble dot sums, group-major, preserving host scale order.
extern "C" void dg_q4p16_dots(const uint8_t *packed, const int8_t *qx, int32_t *out) {
    for (int g = 0; g < 32; ++g) {
        int32_t acc[16] = {};
        for (int c = 0; c < 8; ++c) {
            const uint8_t *p = packed + (g * 8 + c) * 64;
            const int8_t *x = qx + g * 64 + c * 8;
            for (int r = 0; r < 16; ++r) {
                int32_t sum = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t v = p[4*r+j];
                    sum += int32_t(v & 15) * x[j] + int32_t(v >> 4) * x[4+j];
                }
                acc[r] += sum;
            }
        }
        for (int r = 0; r < 16; ++r) out[g*16+r] = acc[r];
    }
}
