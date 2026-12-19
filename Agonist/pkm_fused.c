/* PKM-37: fused weighted int8 read and gated residual, with scalar tail.
 * Caller checks dimensions, indices, nonaliasing and AVX2 support. */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

void residual(const float *gather, const float *hidden, const float *gate,
              float *out, size_t batch, size_t width) {
    for(size_t b=0;b<batch;++b) {
        for(size_t d=0;d<width;++d) {
            size_t i=b*width+d;
            out[i]=hidden[i]+gate[b]*gather[i];
        }
    }
}

void fused_i8(const int8_t *bank,const float *scale,const int32_t *ids,
              const float *weights,const float *hidden,const float *gate,
              float *out,size_t batch,size_t top,size_t width) {
    for(size_t b=0;b<batch;++b) {
        size_t d=0;
        __m256 g=_mm256_set1_ps(gate[b]);
        for(;d+8<=width;d+=8) {
            __m256 sum=_mm256_setzero_ps();
            for(size_t k=0;k<top;++k) {
                size_t i=b*top+k, row=(size_t)ids[i];
                __m128i v=_mm_loadl_epi64((const __m128i *)(bank+row*width+d));
                __m256 val=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
                sum=_mm256_add_ps(sum,_mm256_mul_ps(val,_mm256_set1_ps(weights[i]*scale[row])));
            }
            _mm256_storeu_ps(out+b*width+d,_mm256_add_ps(_mm256_loadu_ps(hidden+b*width+d),_mm256_mul_ps(g,sum)));
        }
        for(;d<width;++d) {
            float sum=0;
            for(size_t k=0;k<top;++k) {
                size_t i=b*top+k,row=(size_t)ids[i];
                sum+=(float)bank[row*width+d]*(weights[i]*scale[row]);
            }
            out[b*width+d]=hidden[b*width+d]+gate[b]*sum;
        }
    }
}
