#ifndef DG_XDNA_LOOP_H
#define DG_XDNA_LOOP_H
#include <stddef.h>
#include <stdint.h>
#define DG_LOOP_MAX_WIDTH 4096u
#define DG_LOOP_MAX_STEPS 64u
/* Buffers must be disjoint; weights are row-major signed Q8 (scale 1/256).
 * Step returns zero on success. On failure state retains the last completed step.
 * The caller owns buffers, their sizes, and backend context lifetime. */
typedef int (*dg_step_fn)(void *, const int16_t *, int16_t *, size_t);
struct dg_q8 { const int8_t *weights; size_t width; };
struct dg_loop_stats { unsigned steps; unsigned max_delta; int converged; };
int dg_q8_step(void *ctx, const int16_t *in, int16_t *out, size_t n);
int dg_loop_run(int16_t *state, int16_t *scratch, size_t n,
                unsigned min_steps, unsigned max_steps, unsigned tolerance,
                dg_step_fn step, void *ctx, struct dg_loop_stats *stats);
#endif
