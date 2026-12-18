#include "xdna_loop.h"
#include <errno.h>
#include <string.h>

int dg_q8_step(void *ctx, const int16_t *in, int16_t *out, size_t n) {
    const struct dg_q8 *q = ctx;
    if (!q || !q->weights || !in || !out || in == out || !n ||
        n > DG_LOOP_MAX_WIDTH || q->width != n) return -EINVAL;
    for (size_t i = 0; i < n; ++i) {
        int64_t acc = 0;
        for (size_t j = 0; j < n; ++j)
            acc += (int64_t)q->weights[i*n+j] * in[j];
        int64_t v = in[i] + acc / 256; /* truncate toward zero */
        if (v > INT16_MAX) v = INT16_MAX;
        if (v < INT16_MIN) v = INT16_MIN;
        out[i] = (int16_t)v;
    }
    return 0;
}

int dg_loop_run(int16_t *state, int16_t *scratch, size_t n,
                unsigned min_steps, unsigned max_steps, unsigned tolerance,
                dg_step_fn step, void *ctx, struct dg_loop_stats *stats) {
    if (!stats) return -EINVAL;
    *stats = (struct dg_loop_stats){0};
    if (!state || !scratch || state == scratch || !step || !n ||
        n > DG_LOOP_MAX_WIDTH || !min_steps || min_steps > max_steps ||
        max_steps > DG_LOOP_MAX_STEPS || tolerance > UINT16_MAX) return -EINVAL;
    for (unsigned k = 0; k < max_steps; ++k) {
        int rc = step(ctx, state, scratch, n);
        if (rc) return rc;
        unsigned delta = 0;
        for (size_t i = 0; i < n; ++i) {
            int32_t d = (int32_t)scratch[i] - state[i];
            unsigned a = (unsigned)(d < 0 ? -d : d);
            if (a > delta) delta = a;
        }
        memcpy(state, scratch, n * sizeof(*state));
        stats->steps = k + 1;
        stats->max_delta = delta;
        if (stats->steps >= min_steps && delta <= tolerance) {
            stats->converged = 1;
            break;
        }
    }
    return 0;
}
