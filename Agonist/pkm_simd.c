/* PKM-28: AVX2 gathers, with scalar tail; caller validates all buffers. */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

void gather_f32(const float *bank, const int32_t *ids, const float *weights,
                float *out, size_t batch, size_t top, size_t width) {
    for (size_t b = 0; b < batch; ++b) {
        float *dst = out + b * width;
        size_t d = 0;
        for (; d + 8 <= width; d += 8) {
            __m256 sum = _mm256_setzero_ps();
            for (size_t k = 0; k < top; ++k) {
                size_t i = b * top + k;
                const float *row = bank + (size_t)ids[i] * width + d;
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(row), _mm256_set1_ps(weights[i])));
            }
            _mm256_storeu_ps(dst + d, sum);
        }
        for (; d < width; ++d) {
            float sum = 0;
            for (size_t k = 0; k < top; ++k) {
                size_t i = b * top + k;
                sum += bank[(size_t)ids[i] * width + d] * weights[i];
            }
            dst[d] = sum;
        }
    }
}

void gather_i8(const int8_t *bank, const float *scales, const int32_t *ids,
               const float *weights, float *out, size_t batch, size_t top, size_t width) {
    for (size_t b = 0; b < batch; ++b) {
        float *dst = out + b * width;
        size_t d = 0;
        for (; d + 8 <= width; d += 8) {
            __m256 sum = _mm256_setzero_ps();
            for (size_t k = 0; k < top; ++k) {
                size_t i = b * top + k;
                const int8_t *row = bank + (size_t)ids[i] * width + d;
                __m128i v = _mm_loadl_epi64((const __m128i *)row);
                __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(f, _mm256_set1_ps(weights[i] * scales[ids[i]])));
            }
            _mm256_storeu_ps(dst + d, sum);
        }
        for (; d < width; ++d) {
            float sum = 0;
            for (size_t k = 0; k < top; ++k) {
                size_t i = b * top + k;
                sum += (float)bank[(size_t)ids[i] * width + d] * (weights[i] * scales[ids[i]]);
            }
            dst[d] = sum;
        }
    }
}
