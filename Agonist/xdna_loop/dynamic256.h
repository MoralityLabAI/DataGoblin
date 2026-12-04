#ifndef DG_DYNAMIC256_H
#define DG_DYNAMIC256_H
#include "session256.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Serial context; caller owns disjoint input/output packets and stats.
 * load copies a row-major 256x256 matrix. No hardware backend is implied.
 * Failed run leaves output/stats unchanged. Internal protocol failure poisons context. */
struct dg_dyn;
struct dg_dyn_stats {
    uint64_t epoch, request, rounds, frames, payload_bytes, header_bytes;
};
struct dg_dyn *dg_dyn_create(void);
void dg_dyn_free(struct dg_dyn *ctx);
int dg_dyn_load(struct dg_dyn *ctx, const int8_t *weights);
int dg_dyn_run(struct dg_dyn *ctx, const int32_t *input, int32_t *output, struct dg_dyn_stats *stats);
#ifdef __cplusplus
}
#endif
#endif
