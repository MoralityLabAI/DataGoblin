#ifndef DG_ASYNC256_H
#define DG_ASYNC256_H
#include "dynamic256.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Serial caller, four worker threads, one command and one reply slot per worker.
 * Load copies weights; failure poisons context except invalid caller arguments.
 * All caller buffers disjoint; fault is optional and intended only for testing. */
struct dg_async;
enum dg_async_fault_kind {
    DG_A_DROP_COMMAND=1, DG_A_DROP_REPLY, DG_A_STALL, DG_A_STALE_REPLY,
    DG_A_DUPLICATE_REPLY, DG_A_CORRUPT_REPLY, DG_A_BAD_DOT, DG_A_BAD_COMMAND, DG_A_CORRUPT_COMMAND
};
/* phase: 1 BEGIN, 2 ROUND, 3 END. step: zero for BEGIN, 1..8 otherwise. */
struct dg_async_fault { unsigned kind, shard, phase, step; };
struct dg_async *dg_async_create(void);
void dg_async_free(struct dg_async *ctx);
int dg_async_load(struct dg_async *ctx, const int8_t *weights);
int dg_async_run(struct dg_async *ctx, const int32_t *input, int32_t *output,
                 struct dg_dyn_stats *stats, unsigned timeout_ms, const struct dg_async_fault *fault);
#ifdef __cplusplus
}
#endif
#endif
