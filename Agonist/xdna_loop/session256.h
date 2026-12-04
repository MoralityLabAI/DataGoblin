#ifndef DG_SESSION256_H
#define DG_SESSION256_H
#include <stdint.h>
#define DG_S_N 256
#define DG_S_SHARDS 4
#define DG_S_ROWS 64
#define DG_S_LANES 8
#define DG_S_WORDS 272
#define DG_S_JOBS 4
#define DG_S_ROUNDS 8
#define DG_S_BATCH (DG_S_WORDS * DG_S_JOBS)
#define DG_S_WEIGHT (DG_S_N * DG_S_N)
#define DG_S_SHARD_WEIGHT (DG_S_N * DG_S_ROWS)
#ifdef __cplusplus
extern "C" {
#endif
/* Each packet: 256 i16-range state values in i32; input [256..258] = min/max/tolerance;
 * output [256..259] = steps/delta/converged/status. Remaining words zero at completion.
 * Internal round counter uses batch output word 260, reset by finish. All buffers disjoint. */
void dg_pack256(const int8_t *rowmajor, int8_t *packed);
void dg_row256(const int8_t *w, const int32_t *state, int32_t *dots);
void dg_session_init(const int32_t *input, int32_t *output);
void dg_session_emit(const int32_t *input, const int32_t *output, int32_t *state);
void dg_session_advance(const int32_t *input, int32_t *output, const int32_t *d0,
                        const int32_t *d1, const int32_t *d2, const int32_t *d3);
void dg_session_advance_joined(const int32_t *input, int32_t *output, const int32_t *dots);
void dg_session_finish(int32_t *output);
void dg_session256_cpu(const int8_t *packed, const int32_t *input, int32_t *output);
#ifdef __cplusplus
}
#endif
#endif
