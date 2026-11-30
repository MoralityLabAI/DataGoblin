/* PKM-19: packed row gather, contiguous scalar loop suitable for auto-vectorization.
 * Callers validate bounds, shapes, dtype and contiguity before calling. */
#include <stddef.h>
#include <stdint.h>

void gather_f32(const float *bank, const int32_t *ids, const float *weights,
                float *out, size_t batch, size_t top, size_t width) {
    for (size_t b = 0; b < batch; ++b) {
        float *dst = out + b * width;
        for (size_t d = 0; d < width; ++d) dst[d] = 0;
        for (size_t k = 0; k < top; ++k) {
            size_t i = b * top + k;
            const float *row = bank + (size_t)ids[i] * width;
            float w = weights[i];
            for (size_t d = 0; d < width; ++d) dst[d] += w * row[d];
        }
    }
}

void gather_i8(const int8_t *bank, const float *scales, const int32_t *ids,
               const float *weights, float *out, size_t batch, size_t top, size_t width) {
    for (size_t b = 0; b < batch; ++b) {
        float *dst = out + b * width;
        for (size_t d = 0; d < width; ++d) dst[d] = 0;
        for (size_t k = 0; k < top; ++k) {
            size_t i = b * top + k;
            const int8_t *row = bank + (size_t)ids[i] * width;
            float w = weights[i] * scales[ids[i]];
            for (size_t d = 0; d < width; ++d) dst[d] += w * (float)row[d];
        }
    }
}
