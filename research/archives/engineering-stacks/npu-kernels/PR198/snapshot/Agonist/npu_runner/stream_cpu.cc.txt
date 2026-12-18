#include <cstddef>
#include <cstdint>

extern "C" void dg_q4p16_dots(const uint8_t *, const int8_t *, int32_t *);

// CPU emulation of the ordered 4-worker packet stream. This is not a timing model.
extern "C" int dg_q4p16_stream_cpu(const uint8_t *w, const int8_t *x, int32_t *out, unsigned rounds) {
    if (!w || !x || !out || (rounds != 8 && rounds != 32 && rounds != 280)) return -1;
    for (unsigned t = 0; t < 4 * rounds; ++t)
        dg_q4p16_dots(w + size_t(t)*16384, x, out + size_t(t)*512);
    return 0;
}
